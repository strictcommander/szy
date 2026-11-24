"""仅在v4结束后对照旧坐标检查候选和拒绝原因，不回写识别结果。"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path
import cv2
import numpy as np


ROOT = Path('/home/em/szy')
RUN = ROOT/'v4/tmp/frame_000135-frame_000870_v4_20261120_061312'
STEM = 'frame_000135-frame_000870'
OLD = ROOT/'v3.1/analysis/frame_000135-frame_000870_vs_v1_20261120/results'
FOLDERS = {'v1': ROOT/'v1/results',
           'v3': ROOT/'v3/results/frame_000135-frame_000870_auto_v3_20261119',
           'v31': ROOT/'v3.1/results/frame_000135-frame_000870_auto_propagation_v4_20261119'}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def key(r):
    return r['相机'], int(r['图片名'][6:12])


def point(r, x, y):
    if r[x] == '' or r[y] == '':
        return None
    return float(r[x]), 2999-float(r[y])


def contains(markers, p):
    if p is None:
        return []
    return [m['id'] for m in markers if cv2.pointPolygonTest(
        np.asarray(m['white_contour_top'], np.float32), p, False) >= 0]


def distribution(values):
    a = np.asarray([v for v in values if v is not None], float)
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
                p95=float(np.quantile(a, .95)), maximum=float(a.max())) if len(a) else dict(n=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    tables = {v: {key(r): r for r in read(p/(STEM+'_坐标明细.csv'))} for v, p in FOLDERS.items()}
    obs = {(r['camera'], r['frame']): r for r in json.loads((RUN/'observations.json').read_text())}
    expected = {(c, f) for c in ['BC-PC01-C0','BC-PC01-C1','BC-PC08-C0','BC-PC08-C1'] for f in range(135, 871)}
    if set(obs) != expected or any(set(t) != expected for t in tables.values()):
        raise ValueError('比较源缺少相机帧号')
    rows = []
    for k in sorted(obs):
        # 只对至少一个旧版接受的画面做后验定位对照。
        if not any(t[k]['识别状态'] == '1' for t in tables.values()):
            continue
        c, f = k
        d = json.loads((RUN/'detections'/f'{c}_{f:06d}.json').read_text())
        o = obs[k]
        r = dict(camera=c, frame=f, v4_accepted=int(o['identified']), reason=o['reason'],
                 v4_candidate_count=len(d['markers']), independent_identity_ok=int(d['identity']['ok']),
                 reference_frame=o['reference_frame'], reference_distance=abs(f-o['reference_frame']),
                 reference_kind=o['reference_kind'], model_visibility=o['visibility_logit'],
                 boundary_residual=(o.get('association') or {}).get('boundary_affine_residual'),
                 boundary_visible_fraction=(o.get('association') or {}).get('visible_boundary_fraction'))
        for v, tab in tables.items():
            old = tab[k]
            accepted = old['识别状态'] == '1'
            r[v+'_accepted'] = int(accepted)
            if not accepted:
                continue
            formal = point(old, 'x_像素', 'y_像素')
            center = point(old, '轮廓中心x_像素', '轮廓中心y_像素')
            fh = contains(d['markers'], formal)
            ch = contains(d['markers'], center)
            r[v+'_formal_contained_candidates'] = len(fh)
            r[v+'_center_contained_candidates'] = len(ch)
            r[v+'_center_candidate_ids'] = '|'.join(map(str,ch))
            r[v+'_center_available'] = int(center is not None)
            r[v+'_raw_model_to_old_center_px'] = math.dist((o['raw_x_top'],o['raw_y_top']),center) if center is not None and o['raw_x_top'] is not None else None
            # 这只是历史测量与本次候选的对应证据，不是右翼真值。
            if o['identified']:
                r[v+'_v4_selected_contains_old_center'] = int(o['candidate_id'] in ch) if center is not None else None
                r[v+'_formal_disagreement_px'] = math.dist((o['x_top'],o['y_top']),formal)
        rows.append(r)
    groups = {}
    for label, subset in {
        'v1_accepted_v4_missing':[r for r in rows if r['v1_accepted'] and not r['v4_accepted']],
        'v31_accepted_v4_missing':[r for r in rows if r['v31_accepted'] and not r['v4_accepted']],
        'v3_accepted_v4_missing':[r for r in rows if r['v3_accepted'] and not r['v4_accepted']],
    }.items():
        version = label.split('_accepted')[0]
        groups[label] = dict(n=len(subset),
            center_candidate_counts=dict(collections.Counter(str(r.get(version+'_center_contained_candidates')) for r in subset)),
            formal_candidate_counts=dict(collections.Counter(str(r.get(version+'_formal_contained_candidates')) for r in subset)),
            reasons=dict(collections.Counter(r['reason'] for r in subset)),
            reference_distance=distribution([r['reference_distance'] for r in subset]),
            model_to_old_center=distribution([r.get(version+'_raw_model_to_old_center_px') for r in subset]),
            by_reason={reason:dict(n=len(part),candidate_present=sum(r.get(version+'_center_contained_candidates',0)>0 for r in part),
                                   model_to_old_center=distribution([r.get(version+'_raw_model_to_old_center_px') for r in part]))
                       for reason in sorted({r['reason'] for r in subset})
                       for part in [[r for r in subset if r['reason']==reason]]})
    # 从旧审查的95条失败清单读取分组，不影响任何本次识别输入。
    cases=read(OLD/'detector_filter_cases.csv')
    old95={(r['camera'],int(r['frame'])) for r in cases}
    if len(old95)!=95:
        raise ValueError('历史候选失败组不是95个唯一画面')
    chosen=[r for r in rows if (r['camera'],r['frame']) in old95]
    groups['old95_candidates']=dict(n=len(chosen),accepted=sum(r['v4_accepted'] for r in chosen),
        old_center_contained_counts=dict(collections.Counter(str(r['v1_center_contained_candidates']) for r in chosen)),
        remaining_with_candidate=sum(not r['v4_accepted'] and r['v1_center_contained_candidates']>0 for r in chosen),
        remaining_without_candidate=sum(not r['v4_accepted'] and r['v1_center_contained_candidates']==0 for r in chosen))
    if len(chosen)!=95:
        raise ValueError('候选失败组未完全纳入')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (args.output_dir/'missing_candidate_evidence.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    summary=dict(groups=groups,rows=len(rows),
        scope='旧版接受记录与已完成v4候选的后验对应；旧坐标不是真值；轮廓不包含旧中心仅表示此对应方法没有支持，不能单凭它断言图像无点',
        sources={'v4_run':str(RUN),'old_detector_group':str(OLD/'detector_filter_cases.csv')})
    with (args.output_dir/'missing_candidate_summary.json').open('x',encoding='utf-8') as f:
        json.dump(summary,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
