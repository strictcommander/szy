"""独立时间段验证并保存试跑模型；评估完成不等于达到正式验收要求。"""
import runtime
import argparse
import json
from pathlib import Path
import shutil
import time
import cv2
import numpy as np
from common import IDENTITIES,save_new,now
from annotations import latest
from frames import read_gray


def evaluate(weights,dataset,name):
    if Path(name).name!=name:raise ValueError('模型名称错误')
    source=runtime.ROOT/'datasets'/dataset
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    if manifest['source']!='original_images_only':raise ValueError('评估样本来源错误')
    config=json.loads((runtime.ROOT/'configs/default.json').read_text(encoding='utf-8'))
    from ultralytics import YOLO
    import torch
    torch.set_num_threads(4);cv2.setNumThreads(1)
    model=YOLO(str(weights),task='pose')
    if list(model.model.kpt_shape)!=[4,3]:raise ValueError('不是四点模型')
    reports=[]
    for sample in manifest['samples']:
        if sample['split'] not in ('val','test'):continue
        label=latest(source,sample['id'])
        if label is None:continue
        gray=read_gray(sample['image']);start=time.perf_counter()
        result=model.predict(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR),imgsz=config['network_image_size'],rect=False,
            conf=config['network_object_confidence'],half=True,device='0',verbose=False,save=False,max_det=10)[0]
        elapsed=(time.perf_counter()-start)*1000
        points={}
        if len(result.boxes)==1:
            xy=result.keypoints.xy[0].cpu().numpy();scores=result.keypoints.conf[0].cpu().numpy()
            points={n:dict(xy=p.tolist(),score=float(s)) for n,p,s in zip(IDENTITIES,xy,scores)}
        rows=[]
        for n in IDENTITIES:
            truth=label['points'][n];prediction=points.get(n)
            visible=truth['state']=='measurable'
            supplied=prediction is not None and prediction['score']>=config['network_point_confidence']
            error=float(np.linalg.norm(np.array(prediction['xy'])-truth['xy'])) if supplied and visible else None
            other=[other for other in IDENTITIES if other!=n and label['points'][other]['state']=='measurable'
                   and supplied and np.linalg.norm(np.array(prediction['xy'])-label['points'][other]['xy'])<=40]
            rows.append(dict(identity=n,visible=visible,prediction_available=supplied,error_px=error,
                within_search_gate=error is not None and error<=40,
                wrong_identity_evidence=bool(other) and (error is None or error>40)))
        reports.append(dict(sample=sample['id'],split=sample['split'],detections=len(result.boxes),points=points,rows=rows,network_ms=elapsed))
    metrics={}
    for split in ('val','test'):
        rows=[r for report in reports if report['split']==split for r in report['rows']]
        visible=sum(r['visible'] for r in rows);correct=sum(r['within_search_gate'] for r in rows)
        metrics[split]=dict(images=sum(r['split']==split for r in reports),visible_points=visible,
            points_within_40px=correct,coarse_recall=correct/visible if visible else None,
            invisible_point_predictions=sum(r['prediction_available'] and not r['visible'] for r in rows),
            wrong_identity_evidence=sum(r['wrong_identity_evidence'] for r in rows))
    output=runtime.ROOT/'models'/name;output.mkdir()
    report=dict(created_at=now(),metrics=metrics,samples=reports,annotation_precision='visual review, not subpixel ground truth',
        independent_capture_test=False,production_accuracy_verified=False)
    save_new(output/'evaluation.json',report)
    shutil.copyfile(weights,output/'weights.pt')
    save_new(output/'model.json',dict(status='pilot_evaluated',weights='weights.pt',identity_order=IDENTITIES,
        label_source='independent_reviewed_originals',dataset=dataset,evaluation='evaluation.json',
        training_weights=str(weights),created_at=now(),production_accuracy_verified=False))
    print(json.dumps(metrics,ensure_ascii=False));return output


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--dataset',required=True);p.add_argument('--name',required=True)
    a=p.parse_args();evaluate(a.weights,a.dataset,a.name)
