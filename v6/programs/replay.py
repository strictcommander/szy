"""逐帧回放入口：每张图处理一次，不节流、不跳帧，逐帧落盘后计时。"""
import runtime
import argparse
import json
from pathlib import Path
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
import cv2
import numpy as np
from catalog import catalog
from common import now,save_new,atomic_status
from isolation import install
from pose import PoseModel
from tracker import Tracker
from frames import read_gray


def replay(inputs,release,run,first,last,device,trial=False):
    root=runtime.ROOT
    runtime.require_verified_vision()
    if not run or Path(run).name!=run:raise ValueError('运行名必须是单个目录名')
    if trial and '试跑' not in run:raise ValueError('试跑模型的运行名必须包含试跑')
    # 缺模型直接失败，不能留下伪装成识别完成的空结果。
    if not (release/'model.json').is_file():raise FileNotFoundError('尚无验证过的四点模型：'+str(release))
    work=root/'tmp'/run;work.mkdir()
    background=work/'background';background.mkdir()
    config=json.loads((root/'configs/default.json').read_text(encoding='utf-8'))
    save_new(work/'config.json',config)
    sources=work/'programs';sources.mkdir()
    for path in (root/'programs').glob('*.py'):(sources/path.name).write_text(path.read_text(encoding='utf-8'),encoding='utf-8')
    audit=install(root,inputs,work,release)
    status=dict(phase='starting',started_at=now(),pid=os.getpid(),completed_images=0,completed=False,
                mode='offline_batch4_parallel_cpu_replay',live_capture_latency_measured=False,frame_skipping=False,
                model_quality='pilot_not_production_accepted' if trial else 'validated')
    def update(**changes):
        status.update(changes,updated_at=now());atomic_status(background/'status.json',status)
    atomic_status(root/'当前运行.json',dict(run=run,status_path=str(background/'status.json')))
    update()
    try:
        cameras=catalog(inputs)
        selected={cam:[f for f in fs if first<=f.index<=last] for cam,fs in cameras.items()}
        if any(not fs for fs in selected.values()):raise ValueError('所选范围有相机无原图')
        save_new(work/'manifest.json',dict(inputs=str(inputs.resolve()),model=str(release.resolve()),model_quality=status['model_quality'],
            frames=[dict(camera=f.camera,index=f.index,timestamp=f.timestamp,path=str(f.path)) for fs in selected.values() for f in fs]))
        model=PoseModel(release,config,device,trial=True) if trial else PoseModel(release,config,device)
        cv2.setNumThreads(1)
        trackers={cam:Tracker(model,config) for cam in selected}
        # 同一相机始终有序；一次最多四张，不把批次对应关系当作采集同步。
        schedule=list(zip_longest(*(selected[cam] for cam in sorted(selected))))
        expected=sum(map(len,selected.values()))
        durations=[];start=time.perf_counter()
        update(phase='recognizing',expected_images=expected)
        def decode(frame):
            began=time.perf_counter();gray=read_gray(frame.path)
            return gray,(time.perf_counter()-began)*1000
        with ThreadPoolExecutor(max_workers=4) as pool, (work/'observations.jsonl').open('x',encoding='utf-8') as output, (work/'timings.jsonl').open('x',encoding='utf-8') as timings:
            for batch in schedule:
                frames=[f for f in batch if f is not None];began=time.perf_counter()
                decoded=list(pool.map(decode,frames));grays=[x[0] for x in decoded]
                boxes=[trackers[f.camera].search_box(f,g)[0] for f,g in zip(frames,grays)]
                predictions=model.predict_many(grays,boxes)
                futures=[pool.submit(trackers[f.camera].process,f,g,p) for f,g,p in zip(frames,grays,predictions)]
                for frame,(_,decode_ms),future in zip(frames,decoded,futures):
                    record=future.result();record.update(camera=frame.camera,frame=frame.index,timestamp=frame.timestamp)
                    for row in record['rows']:row['model_quality']=status['model_quality']
                    output.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');output.flush()
                    duration=(time.perf_counter()-began)*1000;durations.append(duration)
                    timings.write(json.dumps(dict(camera=frame.camera,frame=frame.index,decode_ms=decode_ms,
                        processing_ms=record['processing_ms'],network_ms=record['network_ms'],record_ready_ms=duration,
                        target_missed=duration>config['latency_target_ms']))+'\n');timings.flush()
                    update(completed_images=len(durations),camera=frame.camera,frame=frame.index,last_record_ready_ms=duration)
        wall=time.perf_counter()-start
        if len(durations)!=expected or model.calls!=expected:raise RuntimeError('逐帧计数不一致')
        save_new(work/'summary.json',dict(images=len(durations),model_calls=model.calls,wall_seconds=wall,
            aggregate_images_per_second=len(durations)/wall,record_ready_ms=dict(p50=float(np.percentile(durations,50)),
            p95=float(np.percentile(durations,95)),p99=float(np.percentile(durations,99)),maximum=max(durations)),
            target_misses=sum(t>config['latency_target_ms'] for t in durations),latency_target_ms=config['latency_target_ms'],
            live_capture_latency_measured=False,scheduler='batch4_parallel_cpu',network_batches=model.batch_calls,audit=audit))
        update(phase='recognition_complete',completed=False,recognition_complete=True,export_complete=False,wall_seconds=wall)
    except BaseException as error:
        update(phase='failed',completed=False,error=repr(error),traceback=traceback.format_exc());raise
    return work


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,default=runtime.ROOT/'inputs')
    p.add_argument('--model',type=Path,required=True);p.add_argument('--run',required=True)
    p.add_argument('--first',type=int,default=135);p.add_argument('--last',type=int,default=870);p.add_argument('--device',default='0')
    p.add_argument('--trial',action='store_true')
    a=p.parse_args();print(replay(a.inputs,a.model,a.run,a.first,a.last,a.device,a.trial))
