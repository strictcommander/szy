#!/usr/bin/env python3
"""按已核验的可见段执行短窗口；正式坐标只取MoSE3输出，失败直接停止该段递推。"""
import os,sys,json,time,math
from pathlib import Path
import cv2
from marker_measurement import measure_marker
ROOT=Path(__file__).resolve().parents[1]
JOBS=ROOT/"tmp/extension_jobs"
STATE=ROOT/"tmp/extension_sequence"
STATE.mkdir(exist_ok=True)
CAMS=["BC-PC01-C0","BC-PC01-C1","BC-PC08-C0","BC-PC08-C1"]
CACHE={p:json.loads(p.read_text()) for p in STATE.glob("job_*.json")}
BASE=json.loads((ROOT/"tmp/measurements.json").read_text())["observations"]
def atomic(p,data):
    if p.exists():raise FileExistsError(str(p))
    tmp=p.with_suffix(p.suffix+".writing")
    with tmp.open("x",encoding="utf-8") as f:json.dump(data,f,ensure_ascii=False)
    if p.exists():raise FileExistsError(str(p))
    tmp.rename(p)
def src(cam,f):return ROOT/"inputs"/cam/f"frame_{f:06d}.bmp"
def wait_images(cam,frames):
    for f in frames:
        while not src(cam,f).exists():
            time.sleep(2)
def crop_for(p):
    l=max(0,min(3096,round(p[0])-500));t=max(0,min(2000,round(p[1])-500))
    return [l,t,l+1000,t+1000]
def evaluate(row,job,ref):
    im=cv2.imread(str(src(row["camera"],row["frame"])),0)
    if im is None or im.shape!=(3000,4096):raise ValueError("原图尺寸不符")
    xy=[row["x_top"],row["y_top"]];m=measure_marker(im,xy)
    detected=row["visibility_logit"]>0 and m["ok"]
    reason="MoSE3短窗关联；模型点位于唯一封闭白色内孔；尚需逐帧目标身份复核" if detected else ("模型判不可见" if row["visibility_logit"]<=0 else m["reason"])
    return dict(camera=row["camera"],frame=row["frame"],source=str(src(row["camera"],row["frame"])),
        x_top=xy[0] if detected else None,y_top=xy[1] if detected else None,
        raw_x_top=xy[0],raw_y_top=xy[1],identified=bool(detected),
        visibility_logit=row["visibility_logit"],reference_frame=ref,clip_id=job["clip_id"],
        drift_px=m.get("verification_distance_px"),
        center_confidence=("可确认" if m["verification_distance_px"]<=2 and m["ellipse_residual"]<=.05 and m["ellipse_axes_px"][1]>=8 else "不确定") if detected else "无法判断",
        reason=reason,display_center_top=m.get("ellipse_center_top",xy),
        identity_audit="pending",**{k:v for k,v in m.items() if k not in ("ok","reason")})
def get_done(n):
    p=JOBS/f"{n:04d}_done.json"
    pid=json.loads((ROOT/"tmp/extension_worker_pid.json").read_text())["pid"]
    while not p.exists():
        if not Path(f"/proc/{pid}").exists():raise RuntimeError("GPU作业器已停止")
        time.sleep(.3)
    return json.loads(p.read_text())
class DependencyPending(Exception):pass
def find_obs(cam,frame):
    if frame<=200:
        data=BASE
    else:
        data=[]
        for item in CACHE.values():data+=item["observations"]
    matches=[x for x in data if x["camera"]==cam and x["frame"]==frame]
    if not matches:raise DependencyPending()
    if len(matches)!=1:raise ValueError(f"参考点记录非唯一：{cam} {frame} {len(matches)}")
    o=matches[0]
    if not o["identified"]:raise RuntimeError(f"参考点未通过核验：{cam} {frame}")
    return o["ellipse_center_top"]
def seed_point(branch):
    if "point" in branch:
        p=branch["point"];im=cv2.imread(str(src(branch["camera"],branch["seed"])),0);m=measure_marker(im,p)
        if not m["ok"]:raise RuntimeError(f"独立初始化点未落在唯一白孔：{branch}")
        return m["ellipse_center_top"]
    return find_obs(branch["camera"],branch["seed"])
def consume(n,job,include_seed=False):
    done=get_done(n);rows=done["rows"];obs=[];audits=[]
    for i,row in enumerate(rows):
        d=evaluate(row,job,job["entries"][0]["frame"])
        if i==0 and not include_seed:audits.append(d)
        else:obs.append(d)
    timing=done["timing"];timing["scope"]="frame_000201-frame_000870";timing["purpose"]="formal"
    out=dict(observations=obs,audits=audits,timing=timing,job=job)
    atomic(STATE/f"job_{n:04d}.json",out)
    CACHE[STATE/f"job_{n:04d}.json"]=out
    return out
def run_branch(branch):
    name=branch["name"];bp=STATE/f"branch_{name}.json"
    if bp.exists():return True
    cam=branch["camera"];seed=branch["seed"];end=branch["end"];direction=1 if end>seed else -1
    if not src(cam,seed).exists():return False
    try:point=seed_point(branch)
    except DependencyPending:return False
    ref=seed;targets=list(range(branch.get("start",seed+direction),end+direction,direction))
    include=branch.get("include_seed",False);used=[]
    for k in range(0,len(targets),6):
        fs=targets[k:k+6]
        if not all(src(cam,f).exists() for f in [ref]+fs):return False
        previous=[v for v in CACHE.values() if v["job"].get("segment_name")==name and v["job"].get("window_index")==k]
        if len(previous)>1:raise RuntimeError("重复窗口")
        n=max([int(p.stem) for p in JOBS.glob("*.json") if p.stem.isdigit()],default=-1)+1
        crop=crop_for(point)
        job=dict(segment_name=name,window_index=k,clip_id=f"{cam}_{name}_{ref:06d}_{fs[-1]:06d}",camera=cam,anchor_top=point,
            entries=[dict(camera=cam,frame=f,crop=crop) for f in [ref]+fs])
        if previous:
            out=previous[0]
            if out["job"]!=job:raise RuntimeError("已有窗口与计划不同")
            n=int(next(p.stem.split("_")[-1] for p,v in CACHE.items() if v["job"]==job))
        else:
            atomic(JOBS/f"{n:04d}.json",job)
            out=consume(n,job,include_seed=include and k==0)
        used.append(n)
        endpoint=out["observations"][-1]
        if not previous:print(json.dumps(dict(event="window",branch=name,through=fs[-1],identified=sum(o["identified"] for o in out["observations"]),images=len(out["observations"]),job=n)),flush=True)
        if branch["mode"]=="chain" and k+6<len(targets):
            if not endpoint["identified"]:raise RuntimeError(f"短窗端点未通过核验，停止递推：{cam} {fs[-1]}")
            point=endpoint["ellipse_center_top"];ref=fs[-1]
        if not previous and k+6<len(targets):return False
    atomic(bp,dict(branch=branch,jobs=used))
    return True
def main():
    started=time.perf_counter()
    for n in [0,1]:
        if not (STATE/f"job_{n:04d}.json").exists():
            job=json.loads((JOBS/f"{n:04d}.json").read_text());consume(n,job)
    branches=json.loads((ROOT/"programs/extension_segments.json").read_text())
    while True:
        pending=0
        for branch in branches:
            if not run_branch(branch):pending+=1
        if not pending:break
        time.sleep(2)
    atomic(STATE/"complete.json",dict(branches=len(branches),wall_seconds=time.perf_counter()-started))
    print(json.dumps(dict(event="sequence_complete",branches=len(branches))),flush=True)
if __name__=="__main__":main()
