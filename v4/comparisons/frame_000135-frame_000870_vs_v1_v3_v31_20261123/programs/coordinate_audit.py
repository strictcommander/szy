"""完成识别后的坐标与白孔一致性比较，不生成或修改任何识别结果。"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


VERSIONS = ('v1', 'v3', 'v31', 'v4')
CAMERAS = ('BC-PC01-C0', 'BC-PC01-C1', 'BC-PC08-C0', 'BC-PC08-C1')
STEM = 'frame_000135-frame_000870'
FOLDERS = {
    'v1': 'v1/results',
    'v3': 'v3/results/frame_000135-frame_000870_auto_v3_20261119',
    'v31': 'v3.1/results/frame_000135-frame_000870_auto_propagation_v4_20261119',
    'v4': 'v4/results/frame_000135-frame_000870_v4_20261120_061312',
}
V4_RUN = 'v4/tmp/frame_000135-frame_000870_v4_20261120_061312'
OLD_SCAN = 'v2.1/tmp/frame_000135-frame_000870_auto_v2_20261119/detections'


def num(value):
    if value in ('', None):
        return None
    out = float(value)
    if not math.isfinite(out):
        raise ValueError('记录包含非有限数值')
    return out


def load_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    out = {}
    for r in rows:
        key = (r['相机'], int(r['图片名'][6:12]))
        if key in out:
            raise ValueError('相机帧号重复')
        if r['识别状态'] not in ('0', '1'):
            raise ValueError('识别状态不合法')
        accepted = r['识别状态'] == '1'
        p = (num(r['x_像素']), num(r['y_像素']))
        if accepted:
            if None in p or not (0 <= p[0] <= 4095 and 0 <= p[1] <= 2999):
                raise ValueError('正式坐标缺失或越界')
            p = (p[0], 2999 - p[1])
        elif p != (None, None):
            raise ValueError('未接受记录含正式坐标')
        else:
            p = None
        out[key] = dict(accepted=accepted, point=p, confidence=r['圆心确定度'])
    expected = {(c, f) for c in CAMERAS for f in range(135, 871)}
    if set(out) != expected or len(rows) != 2944:
        raise ValueError('完整画面键集合不符')
    return out


def distribution(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {'n': 0}
    if not np.isfinite(a).all():
        raise ValueError('统计量包含非有限数值')
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
                p95=float(np.quantile(a, .95)), p99=float(np.quantile(a, .99)),
                max=float(a.max()), rms=float(np.sqrt(np.mean(a * a))),
                within_1=int((a <= 1).sum()), within_2=int((a <= 2).sum()),
                above_5=int((a > 5).sum()), above_10=int((a > 10).sum()),
                above_20=int((a > 20).sum()))


def hits(markers, point):
    if point is None:
        return []
    return [m for m in markers if cv2.pointPolygonTest(
        np.asarray(m['white_contour_top'], np.float32).reshape(-1, 2), point, False) >= 0]


def clear(marker):
    return min(marker['ellipse_axes_px']) >= 8 and marker['ellipse_residual'] <= .05


def write_csv(path, records):
    fields = list(dict.fromkeys(k for r in records for k in r)) or ['empty']
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        if len(list(csv.DictReader(stream))) != len(records):
            raise ValueError('输出CSV记录数不符')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/home/em/szy'))
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    root, out = args.root, args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    sources = {v: root / d / (STEM + '_坐标明细.csv') for v, d in FOLDERS.items()}
    tables = {v: load_rows(p) for v, p in sources.items()}
    v4_json = root / V4_RUN / 'observations.json'
    records = json.loads(v4_json.read_text())
    observations = {(r['camera'], r['frame']): r for r in records}
    if len(records) != 2944 or set(observations) != set(tables['v4']):
        raise ValueError('v4识别记录缺失或重复')

    all_rows, pair_rows, suspects = [], [], []
    common_four, old_common_clear, v4_clear = [], [], []
    confidence_counts = {}
    checked_coordinates = 0
    for key in sorted(tables['v4']):
        camera, frame = key
        old = json.loads((root / OLD_SCAN / f'{camera}_{frame:06d}.json').read_text())
        newer = json.loads((root / V4_RUN / 'detections' / f'{camera}_{frame:06d}.json').read_text())
        obs = observations[key]
        if bool(obs['identified']) != tables['v4'][key]['accepted']:
            raise ValueError('v4 CSV和JSON接受状态不一致')
        result = dict(camera=camera, frame=frame, old_candidate_count=len(old['markers']),
                      v4_candidate_count=len(newer['markers']),
                      old_geometry_ok=old['identity']['ok'],
                      v4_identity_method=obs.get('identity_method'),
                      v4_reference_kind=obs.get('reference_kind'),
                      v4_reference_frame=obs.get('reference_frame'),
                      v4_same_frame_reference=int(obs.get('reference_frame') == frame),
                      v4_reason=obs.get('reason'))
        matched = {}
        for v in VERSIONS:
            row = tables[v][key]
            containing = hits(old['markers'], row['point'])
            marker = containing[0] if len(containing) == 1 else None
            matched[v] = marker
            result.update({f'{v}_accepted': int(row['accepted']),
                           f'{v}_old_white_regions': len(containing),
                           f'{v}_old_marker_id': marker['id'] if marker else None,
                           f'{v}_confidence': row['confidence']})
            if marker:
                result[f'{v}_reference_center_distance_px'] = math.dist(row['point'], marker['center_top'])
                result[f'{v}_reference_clear'] = int(clear(marker))

        old_all = all(tables[v][key]['accepted'] for v in VERSIONS[:3])
        old_same = old_all and all(matched[v] is not None for v in VERSIONS[:3])
        old_same = old_same and len({matched[v]['id'] for v in VERSIONS[:3]}) == 1
        old_is_clear = old_same and clear(matched['v1'])
        result['old_three_common_clear'] = int(old_is_clear)
        all_same = all(tables[v][key]['accepted'] and matched[v] is not None for v in VERSIONS)
        all_same = all_same and len({matched[v]['id'] for v in VERSIONS}) == 1
        result['four_common_same_clear'] = int(all_same and clear(matched['v1']))

        if obs['identified']:
            formal = tables['v4'][key]['point']
            if math.dist(formal, (obs['x_top'], obs['y_top'])) > 1e-8:
                raise ValueError('v4 JSON与CSV正式坐标不一致')
            selected = [m for m in newer['markers'] if m['id'] == obs['candidate_id']]
            if len(selected) != 1 or math.dist(formal, selected[0]['center_top']) > 1e-8:
                raise ValueError('v4正式坐标不是指定候选的图像中心')
            checked_coordinates += 1
            new_marker = selected[0]
            raw = (obs['raw_x_top'], obs['raw_y_top'])
            result['v4_formal_raw_distance_px'] = math.dist(formal, raw)
            result['v4_uncertainty_px'] = obs['center_uncertainty_px']
            result['v4_min_axis_px'] = min(obs['ellipse_axes_px'])
            result['v4_measurement_residual'] = obs['ellipse_residual']
            # 用固定的旧灰度阈值轮廓做统一参照；它不是实体圆心真值。
            if matched['v4']:
                marker = matched['v4']
                result['v4_raw_reference_center_distance_px'] = math.dist(raw, marker['center_top'])
                result['old_center_inside_v4_contour'] = int(bool(hits([new_marker], tuple(marker['center_top']))))
                result['v4_old_center_disagreement_px'] = math.dist(new_marker['center_top'], marker['center_top'])
                if clear(marker):
                    v4_clear.append(result)
                if old['identity']['ok']:
                    conflict = marker['id'] != old['identity']['marker']['id']
                    result['v4_old_geometry_conflict'] = int(conflict)
                    if conflict:
                        suspects.append(dict(camera=camera, frame=frame, baseline='old_geometry',
                                             evidence='v4坐标落入另一旧白孔，与旧几何身份判断冲突'))
            if old_is_clear:
                result['v4_distance_to_old_three_center_px'] = math.dist(formal, matched['v1']['center_top'])
                result['v4_raw_distance_to_old_three_center_px'] = math.dist(raw, matched['v1']['center_top'])

        if old_is_clear:
            if not obs['identified']:
                result['old_three_cohort_v4_status'] = 'missing'
            elif matched['v4'] is None:
                result['old_three_cohort_v4_status'] = 'no_unique_old_contour'
            elif matched['v4']['id'] != matched['v1']['id']:
                result['old_three_cohort_v4_status'] = 'different_old_white_region'
            else:
                result['old_three_cohort_v4_status'] = 'same_old_white_region'
            old_common_clear.append(result)
        if result['four_common_same_clear']:
            common_four.append(result)

        for old_v in VERSIONS[:3]:
            a, b = tables[old_v][key], tables['v4'][key]
            category = {(True, True): 'both_accepted', (True, False): 'lost',
                        (False, True): 'added', (False, False): 'both_missing'}[a['accepted'], b['accepted']]
            comparison = dict(camera=camera, frame=frame, baseline=old_v, category=category)
            if a['accepted'] and b['accepted']:
                comparison['coordinate_disagreement_px'] = math.dist(a['point'], b['point'])
                ma, mb = matched[old_v], matched['v4']
                if ma is None or mb is None:
                    comparison['region_relation'] = 'unresolved_no_unique_old_contour'
                elif ma['id'] != mb['id']:
                    comparison['region_relation'] = 'different_old_white_region'
                    suspects.append(dict(camera=camera, frame=frame, baseline=old_v,
                                         evidence='双方坐标分别落入不同旧白孔',
                                         coordinate_disagreement_px=comparison['coordinate_disagreement_px']))
                else:
                    comparison['region_relation'] = 'same_old_white_region'
                    comparison['reference_clear'] = int(clear(ma))
                    comparison['baseline_reference_distance_px'] = math.dist(a['point'], ma['center_top'])
                    comparison['v4_reference_distance_px'] = math.dist(b['point'], ma['center_top'])
                    comparison['v4_raw_reference_distance_px'] = math.dist((obs['raw_x_top'], obs['raw_y_top']), ma['center_top'])
                if comparison['region_relation'].startswith('unresolved') and comparison['coordinate_disagreement_px'] > 20:
                    suspects.append(dict(camera=camera, frame=frame, baseline=old_v,
                                         evidence='双方相距超过20px且没有唯一公共旧白孔；只是排查标记，不判误识别',
                                         coordinate_disagreement_px=comparison['coordinate_disagreement_px']))
            pair_rows.append(comparison)
        all_rows.append(result)

    # 固定保留旧共同组的分母，防止只统计新版接受点而隐藏退步。
    if len(old_common_clear) != 947:
        raise ValueError(f'旧三版统一清晰组应为947，实为{len(old_common_clear)}，需先查数据变化')
    by_camera = {}
    for c in ('ALL', *CAMERAS):
        selected = [r for r in common_four if c == 'ALL' or r['camera'] == c]
        by_camera[c] = {v: distribution([r[f'{v}_reference_center_distance_px'] for r in selected]) for v in VERSIONS}
        by_camera[c]['v4_raw_model'] = distribution([r['v4_raw_reference_center_distance_px'] for r in selected])
    # 同帧参考可能影响模型点表现，因此单列排除此类参考后的共同组，不将其混称跟踪精度。
    cross_frame_four = [r for r in common_four if not r['v4_same_frame_reference']]
    cross_frame_stats = {
        v: distribution([r[f'{v}_reference_center_distance_px'] for r in cross_frame_four])
        for v in VERSIONS
    }
    cross_frame_stats['v4_raw_model'] = distribution([
        r['v4_raw_reference_center_distance_px'] for r in cross_frame_four])
    pairs = {}
    for old_v in VERSIONS[:3]:
        relevant = [r for r in pair_rows if r['baseline'] == old_v]
        common = [r for r in relevant if r['category'] == 'both_accepted']
        selected = [r for r in common if r.get('reference_clear') == 1]
        changes = [r['v4_reference_distance_px'] - r['baseline_reference_distance_px'] for r in selected]
        pairs[old_v] = dict(categories=dict(collections.Counter(r['category'] for r in relevant)),
                           common_region_relation=dict(collections.Counter(r['region_relation'] for r in common)),
                           all_common_coordinate_disagreement=distribution([r['coordinate_disagreement_px'] for r in common]),
                           same_clear_n=len(selected),
                           baseline_same_clear=distribution([r['baseline_reference_distance_px'] for r in selected]),
                           v4_same_clear=distribution([r['v4_reference_distance_px'] for r in selected]),
                           v4_raw_same_clear=distribution([r['v4_raw_reference_distance_px'] for r in selected]),
                           closer_to_reference=sum(x < -1e-9 for x in changes),
                           farther_from_reference=sum(x > 1e-9 for x in changes),
                           equal_to_reference=sum(abs(x) <= 1e-9 for x in changes))
    accepted_v4 = [r for r in all_rows if r['v4_accepted']]
    summary = dict(
        population_camera_frames=2944,
        old_three_fixed_clear_cohort=dict(n=len(old_common_clear), v4_status=dict(collections.Counter(r['old_three_cohort_v4_status'] for r in old_common_clear))),
        four_common_same_clear_n=len(common_four), four_common_same_clear_by_camera=by_camera,
        four_common_same_clear_excluding_v4_same_frame_reference=dict(
            n=len(cross_frame_four),
            excluded=len(common_four) - len(cross_frame_four),
            coordinate_statistics=cross_frame_stats),
        pair_comparisons=pairs,
        v4_accepted=len(accepted_v4),
        v4_raw_to_formal=distribution([r['v4_formal_raw_distance_px'] for r in accepted_v4]),
        v4_old_contour_match_counts=dict(collections.Counter(str(r['v4_old_white_regions']) for r in accepted_v4)),
        v4_old_geometry_checked=sum('v4_old_geometry_conflict' in r for r in accepted_v4),
        v4_old_geometry_conflicts=sum(r.get('v4_old_geometry_conflict', 0) for r in accepted_v4),
        v4_identity_methods=dict(collections.Counter(r['v4_identity_method'] for r in accepted_v4)),
        v4_reference_kinds=dict(collections.Counter(r['v4_reference_kind'] for r in accepted_v4)),
        v4_same_frame_reference_accepted=sum(r['v4_same_frame_reference'] for r in accepted_v4),
        v4_confidence=dict(collections.Counter(r['v4_confidence'] for r in accepted_v4)),
        v4_uncertainty_sensitivity=distribution([r['v4_uncertainty_px'] for r in accepted_v4]),
        v4_center_reference_disagreement_on_all_clear=distribution([r['v4_old_center_disagreement_px'] for r in v4_clear]),
        suspicious_unique_camera_frames=len({(r['camera'], r['frame']) for r in suspects}),
        suspicious_evidence_records=len(suspects),
        limitations=[
            '旧阈值白孔中心是固定的图像测量参照，不是真值；比较的是统一测量一致性，不是实体圆心绝对精度。',
            '旧缓存由v2.1扫描产生，属于旧自动检测算法；只在v4识别结束后使用，没有参与v4初始化或补点。',
            '新版正式点来自图像边缘测量，旧版正式点来自MoSE3；不能用新版自身测量中心作为零误差证明。',
            '共同清晰组偏向容易画面，已另列固定947组的新缺失；新增点没有旧轮廓时保持未知，不算误识别。',
            '落入不同旧白孔只证明版本间目标不一致，不能据此断定哪版正确；旧几何判断也不是真值。',
            '2px是统一描述阈值，未由独立真实标注校准。v4的不确定度是重拟合敏感性，不是置信区间。',
            'v4可确认由图像测量质量决定，旧版本还约束模型点偏差，二者标签数量不可直接比较。',
        ],
        sources={**{v: str(p) for v, p in sources.items()}, 'v4_observations': str(v4_json),
                 'measurement_reference': str(root / OLD_SCAN)},
        validation=dict(passed=4 + 1 + checked_coordinates + 1, failed=0,
                        description='四版唯一完整键、v4JSON完整键、每个v4接受点正式坐标和候选一致、旧947组重算一致；文件读回另做四项检查')
    )
    write_csv(out / 'coordinate_matching.csv', all_rows)
    write_csv(out / 'coordinate_pairs.csv', pair_rows)
    write_csv(out / 'coordinate_old947.csv', old_common_clear)
    write_csv(out / 'coordinate_suspects.csv', suspects)
    summary['validation']['passed'] += 4
    with (out / 'coordinate_summary.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
