"""随机四点网络的纯计算测速，不产生识别坐标，也不评价准确率。"""
import runtime
import argparse
import json
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from common import save_new,now
from catalog import catalog
from frames import read_gray


def main(name,repetitions):
    if Path(name).name!=name or repetitions<5:raise ValueError('参数错误')
    output=runtime.ROOT/'tests'/name;output.mkdir()
    import torch
    from ultralytics.nn.tasks import PoseModel,yaml_model_load
    cv2.setNumThreads(1);torch.set_num_threads(2)
    cfg=yaml_model_load('yolo11n-pose.yaml');cfg['nc']=1;cfg['kpt_shape']=[4,3]
    model=PoseModel(cfg,verbose=False).eval().to('cuda').fuse(verbose=False).half()
    cameras=catalog(runtime.ROOT/'inputs');paths=[frames[0].path for frames in cameras.values()]
    report=dict(created_at=now(),kind='random_weights_compute_only',trained=False,accuracy_evaluated=False,
        gpu=torch.cuda.get_device_name(),repetitions=repetitions,source='original_images_only',cases=[])
    def stats(values):return dict(p50=float(np.percentile(values,50)),p95=float(np.percentile(values,95)),p99=float(np.percentile(values,99)),maximum=max(values))
    def preprocess(path,size):
        gray=read_gray(path)
        scaled=cv2.resize(gray,(size,int(size*gray.shape[0]/gray.shape[1])))
        canvas=np.zeros((size,size),np.uint8);canvas[:scaled.shape[0],:]=scaled
        return cv2.cvtColor(canvas,cv2.COLOR_GRAY2RGB).transpose(2,0,1)
    with torch.inference_mode(),ThreadPoolExecutor(max_workers=4) as pool:
        for size in (640,960):
            for batch in (1,4):
                x=torch.zeros((batch,3,size,size),dtype=torch.float16,device='cuda')
                for _ in range(5):model(x)
                torch.cuda.synchronize();forward=[]
                for _ in range(repetitions):
                    start=time.perf_counter();model(x);torch.cuda.synchronize();forward.append((time.perf_counter()-start)*1000)
                end_to_end=[]
                for _ in range(repetitions):
                    start=time.perf_counter()
                    futures=[pool.submit(preprocess,path,size) for path in paths[:batch]]
                    images=[future.result() for future in futures]
                    tensor=torch.from_numpy(np.stack(images)).to('cuda',dtype=torch.float16)/255
                    model(tensor);torch.cuda.synchronize();end_to_end.append((time.perf_counter()-start)*1000)
                case=dict(input_size=size,batch=batch,decode_workers=4,forward_ms=stats(forward),read_preprocess_forward_ms=stats(end_to_end))
                report['cases'].append(case);print(json.dumps(case),flush=True)
    report['not_included']=['trained_detection_postprocessing','point_measurement','LK','association','output_publication','camera_acquisition','four_camera_live_scheduling']
    save_new(output/'benchmark.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--repetitions',type=int,default=20)
    a=p.parse_args();main(a.name,a.repetitions)
