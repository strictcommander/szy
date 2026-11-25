"""识别结束后的完整性检查和独立标注对照，不向识别进程提供标签。"""
import runtime
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from PIL import Image
from common import save_new,now
from annotations import latest


def summarize(run,dataset):
    work=runtime.ROOT/'tmp'/run;output=runtime.ROOT/'results'/run
    records=[json.loads(line) for line in (work/'observations.jsonl').read_text(encoding='utf-8').splitlines()]
    rows=[row for record in records for row in record['rows']]
    manifest=json.loads((work/'manifest.json').read_text(encoding='utf-8'))
    counts=Counter(row['reason'] for row in rows)
    status=json.loads((work/'background/status.json').read_text(encoding='utf-8'))
    if not status.get('export_complete'):raise ValueError('导出尚未完成')
    marked=list((output/'原图标记').glob('*/*'));quad=list((output/'四视角图').glob('*.jpg'))
    if len(marked)!=len(records):raise ValueError('标记图数量不完整')
    frames_by_camera={cam:{f['index'] for f in manifest['frames'] if f['camera']==cam} for cam in {f['camera'] for f in manifest['frames']}}
    expected_quad=len(set.intersection(*frames_by_camera.values()))
    if len(quad)!=expected_quad:raise ValueError('四视角图数量不完整')
    for path in marked:
        with Image.open(path) as image:
            if image.size!=(4096,3000):raise ValueError('标记图尺寸错误：'+str(path))
    tables={}
    for path in output.glob('*.csv'):
        with path.open(encoding='utf-8-sig',newline='') as stream:tables[path.name]=sum(1 for _ in csv.DictReader(stream))
    if len(tables)!=3 or sorted(tables.values())!=sorted([len(rows),len(rows),len(records)]):raise ValueError('最终表格数量或行数错误')
    labels=runtime.ROOT/'datasets'/dataset
    indexed={(r['camera'],r['frame'],r['identity']):r for r in rows}
    comparisons=[]
    data=json.loads((labels/'manifest.json').read_text(encoding='utf-8'))
    for sample in data['samples']:
        label=latest(labels,sample['id'])
        if label is None:continue
        for identity,truth in label['points'].items():
            result=indexed.get((sample['camera'],sample['frame'],identity))
            if result is None:continue
            visible=truth['state']=='measurable';accepted=result['identified']
            error=math.hypot(result['x_top']-truth['xy'][0],result['y_top']-truth['xy'][1]) if accepted and visible else None
            other=[name for name,point in label['points'].items() if name!=identity and point['state']=='measurable' and accepted
                and math.hypot(result['x_top']-point['xy'][0],result['y_top']-point['xy'][1])<=20]
            comparisons.append(dict(sample=sample['id'],split=sample['split'],identity=identity,visible=visible,accepted=accepted,
                manual_annotation_distance_px=error,within_20px=error is not None and error<=20,
                wrong_identity_evidence=bool(other) and (error is None or error>20)))
    evaluation={}
    for split in ('train','val','test'):
        selected=[r for r in comparisons if r['split']==split];visible=sum(r['visible'] for r in selected)
        evaluation[split]=dict(visible_points=visible,accepted_points=sum(r['accepted'] for r in selected),
            accepted_within_20px=sum(r['within_20px'] for r in selected),
            invisible_accepted=sum(r['accepted'] and not r['visible'] for r in selected),
            wrong_identity_evidence=sum(r['wrong_identity_evidence'] for r in selected))
    timing=json.loads((work/'summary.json').read_text())
    report=dict(created_at=now(),run=run,images=len(records),point_records=len(rows),accepted=sum(r['identified'] for r in rows),
        missing=sum(not r['identified'] for r in rows),reasons=dict(counts),marked_images=len(marked),four_view_images=len(quad),
        tables=tables,evaluation=evaluation,timing=timing,model_quality=manifest['model_quality'],
        annotation_note='目视标注只用于本次试跑检查；不是亚像素或三维精度真值',production_accuracy_verified=False,
        output_path=str(output),read_other_version_results=False)
    save_new(work/'final_report.json',report);save_new(work/'annotation_comparison.json',comparisons)
    print(json.dumps(report,ensure_ascii=False,indent=2));return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--dataset',required=True)
    a=p.parse_args();summarize(a.run,a.dataset)
