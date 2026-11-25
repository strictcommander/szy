"""读取明确发布的自定义四点模型；不存在时直接失败，不使用人体权重识别飞机。"""
import runtime
import json
from pathlib import Path
import time
import cv2
import numpy as np
from common import IDENTITIES


class PoseModel:
    def __init__(self,release,config,device='0',trial=False):
        release=Path(release).resolve(strict=True)
        self.metadata=json.loads((release/'model.json').read_text(encoding='utf-8'))
        if (self.metadata.get('identity_order')!=list(IDENTITIES)
            or self.metadata.get('status')!=('pilot_evaluated' if trial else 'validated')
            or self.metadata.get('label_source')!='independent_reviewed_originals'):
            raise ValueError('模型未通过独立四点数据验证，不能用于正式识别')
        if trial and not (release/'evaluation.json').is_file():raise ValueError('试跑模型缺少独立评估记录')
        weights=(release/self.metadata['weights']).resolve(strict=True)
        if not weights.is_relative_to(release):raise ValueError('模型权重路径越界')
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(4)
        self.model=YOLO(str(weights),task='pose')
        if list(self.model.model.kpt_shape)!=[4,3]:
            raise ValueError('模型必须输出四个具有有效性分数的关键点')
        self.config,self.device=config,device
        self.calls=0;self.batch_calls=0

    def predict(self,gray,box):
        return self.predict_many([gray],[box])[0]

    def predict_many(self,grays,boxes):
        if not grays or len(grays)!=len(boxes):raise ValueError('模型批输入数量不一致')
        start=time.perf_counter()
        images=[cv2.cvtColor(gray[t:b,l:r],cv2.COLOR_GRAY2BGR) for gray,(l,t,r,b) in zip(grays,boxes)]
        results=self.model.predict(images,imgsz=self.config['network_image_size'],rect=False,
             conf=self.config['network_object_confidence'],device=self.device,verbose=False,
             half=self.device!='cpu',save=False,stream=False,max_det=10)
        elapsed=time.perf_counter()-start;self.calls+=len(images);self.batch_calls+=1
        if len(results)!=len(images):raise RuntimeError('模型批输出数量不一致')
        return [self._result(result,image,box,elapsed) for result,image,box in zip(results,images,boxes)]

    def _result(self,result,image,box,elapsed):
        left,top,right,bottom=box
        if len(result.boxes)!=1:
            return dict(ok=False,reason='no_unique_aircraft',points={},network_ms=elapsed*1000,crop=list(box))
        xy=result.keypoints.xy[0].cpu().numpy();scores=result.keypoints.conf[0].cpu().numpy()
        bbox=result.boxes.xyxy[0].cpu().tolist()
        if xy.shape!=(4,2) or scores.shape!=(4,) or not all(np.isfinite(x).all() for x in (xy,scores,bbox)):
            raise ValueError('模型输出形状错误或包含非有限数')
        if not (0<=bbox[0]<bbox[2]<=image.shape[1] and 0<=bbox[1]<bbox[3]<=image.shape[0]):
            raise ValueError('模型整机框越出输入范围')
        return dict(ok=True,reason='pose_available',bbox=[bbox[0]+left,bbox[1]+top,bbox[2]+left,bbox[3]+top],
            object_score=float(result.boxes.conf[0].cpu()),network_ms=elapsed*1000,crop=list(box),
            points={name:dict(center_top=[float(p[0])+left,float(p[1])+top],score=float(s))
                    for name,p,s in zip(IDENTITIES,xy,scores)})
