"""仅从原始图片序列全图检测，不读取旧结果或人为种子。"""
import argparse, concurrent.futures, json, os, time
from pathlib import Path
import cv2
import numpy as np
from marker_detector import detect_markers, identify_aircraft, CONFIG

def discover(input_root):
    cameras=sorted(p.name for p in input_root.iterdir() if p.is_dir() and any(p.glob('frame_*.bmp')))
    if len(cameras)!=4:raise ValueError('输入必须包含四个相机图片目录')
    indices={}
    for camera in cameras:
        values=[]
        for path in (input_root/camera).glob('frame_*.bmp'):
            index=int(path.stem.removeprefix('frame_'))
            if path.name!=f'frame_{index:06d}.bmp':raise ValueError('原图文件名必须为frame_六位编号.bmp')
            values.append(index)
        indices[camera]=sorted(values)
    frames=indices[cameras[0]]
    if not frames or any(v!=frames for v in indices.values()):raise ValueError('四相机原始图片编号不一致')
    if frames!=list(range(frames[0],frames[-1]+1)):raise ValueError('输入序列编号不连续')
    return cameras,frames

def inventory(input_root,cameras,frames):
    out={}
    for c in cameras:
        for f in frames:
            p=input_root/c/f'frame_{f:06d}.bmp';st=p.stat()
            out[f'{c}/{p.name}']=[st.st_size,st.st_mtime_ns]
    return out

def analyze_one(job):
    cv2.setNumThreads(1)
    start=time.perf_counter()
    camera,frame,path=job
    gray=cv2.imread(path,cv2.IMREAD_UNCHANGED)
    if gray is None or gray.shape!=(3000,4096) or gray.dtype!=np.uint8:raise ValueError('原图读取失败或尺寸不符：'+path)
    markers=detect_markers(gray)
    identity=identify_aircraft(markers,gray)
    return dict(camera=camera,frame=frame,source=path,markers=markers,identity=identity,seconds=time.perf_counter()-start)

def scan(input_root,run_dir,workers):
    cameras,frames=discover(input_root)
    run_dir.mkdir()
    (run_dir/'detections').mkdir()
    config=dict(input_root=str(input_root),cameras=cameras,frames=frames,detector=CONFIG,detector_source=Path(__file__).with_name('marker_detector.py').read_text(),input_inventory=inventory(input_root,cameras,frames),workers=workers,manual_seed=None)
    (run_dir/'configuration.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    jobs=[(c,f,str(input_root/c/f'frame_{f:06d}.bmp')) for f in frames for c in cameras]
    start=time.perf_counter();counts={c:0 for c in cameras}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(analyze_one,j):j for j in jobs}
        try:
            for number,future in enumerate(concurrent.futures.as_completed(futures),1):
                row=future.result();counts[row['camera']]+=int(row['identity']['ok'])
                target=run_dir/'detections'/f"{row['camera']}_{row['frame']:06d}.json"
                with target.open('x',encoding='utf-8') as stream:json.dump(row,stream,ensure_ascii=False)
                if number%32==0 or number==len(jobs):print(json.dumps(dict(event='scan',completed=number,total=len(jobs),identity_seeds=counts,seconds=time.perf_counter()-start)),flush=True)
        except BaseException:
            for future in futures:future.cancel()
            raise
    if inventory(input_root,cameras,frames)!=config['input_inventory']:raise RuntimeError('扫描期间原始图片清单发生变化')
    result=dict(status='complete',images=len(jobs),identity_seeds=counts,wall_seconds=time.perf_counter()-start)
    with (run_dir/'scan_complete.json').open('x',encoding='utf-8') as stream:json.dump(result,stream,ensure_ascii=False,indent=2)
    return config,result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-root',type=Path,required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if not 1<=args.workers<=16:raise ValueError('工作进程数超出范围')
    scan(args.input_root.resolve(),args.run_dir.resolve(),args.workers)
