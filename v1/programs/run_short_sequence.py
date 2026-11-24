#!/usr/bin/env python3
"""短窗口控制与独立轮廓核验。参考点可以重新测量，正式结果始终保留模型预测。"""
import os,json,time,math,sys
from pathlib import Path
import cv2
from marker_measurement import measure_marker
ROOT=Path(os.environ.get("MOSE3_TASK_ROOT",Path(__file__).resolve().parents[1]));JOBS=ROOT/"tmp"/"jobs"
CAMS=["BC-PC01-C0","BC-PC01-C1","BC-PC08-C0","BC-PC08-C1"]
def write_json(p,v):
    if p.exists():
        if json.loads(p.read_text())!=v:raise RuntimeError("已有作业内容不一致："+str(p))
        return
    with p.open("x",encoding="utf-8") as f:json.dump(v,f,ensure_ascii=False,indent=2)
def get_done(k):
    p=JOBS/f"{k:04d}_done.json"
    while not p.exists():
        if not Path(f"/proc/{WORKER_PID}").exists():raise RuntimeError("GPU作业器已停止")
        time.sleep(.5)
    return json.loads(p.read_text())
def crop_for(pt):
    l=max(0,min(3096,round(pt[0])-500));t=max(0,min(2000,round(pt[1])-500))
    return [l,t,l+1000,t+1000]
def evaluate(row,clip,ref):
    im=cv2.imread(str(ROOT/"inputs"/row["camera"]/f'frame_{row["frame"]:06d}.bmp'),0)
    m=measure_marker(im,[row["x_top"],row["y_top"]])
    detected=row["visibility_logit"]>0 and m["ok"]
    d={"camera":row["camera"],"frame":row["frame"],
       "source":str(ROOT/"inputs"/row["camera"]/f'frame_{row["frame"]:06d}.bmp'),
       "x_top":row["x_top"],"y_top":row["y_top"],"raw_x_top":row["x_top"],"raw_y_top":row["y_top"],
       "identified":detected,"visibility_logit":row["visibility_logit"],"reference_frame":ref,
       "clip_id":clip,"drift_px":m.get("verification_distance_px"),
       "center_confidence":"可确认" if detected and m["verification_distance_px"]<=2.0 and m["ellipse_residual"]<=0.05 and m["ellipse_axes_px"][1]>=8 else ("不确定" if detected else "无法判断"),
       "reason":"模型可见；唯一封闭黑底白点核验通过，坐标保留模型预测" if detected else ("模型判不可见" if row["visibility_logit"]<=0 else m["reason"]),
       "display_center_top":m.get("ellipse_center_top",[row["x_top"],row["y_top"]]) if 0<=row["x_top"]<4096 and 0<=row["y_top"]<3000 else None,
       **{k:v for k,v in m.items() if k not in ["ok","reason"]}}
    return d
WORKER_PID=int(os.environ.get("MOSE3_WORKER_PID","0"))
def main():
    started=time.perf_counter();records={};audits=[];timings=[];state={};job_num=2
    for k,cam in enumerate(CAMS[:2]):
        done=get_done(k);timings.append(done["timing"])
        for row in done["rows"]:
            d=evaluate(row,done["job"]["clip_id"],135);records[cam,row["frame"]]=d
        endpoint=records[cam,141]
        if not endpoint["identified"]:raise RuntimeError(f"{cam} 首窗锚点未通过核验")
        state[cam]=(141,endpoint["ellipse_center_top"])
    while any(f<200 for f,p in state.values()):
        for cam in CAMS[:2]:
            ref,pt=state[cam]
            if ref>=200:continue
            end=min(ref+6,200);crop=crop_for(pt)
            job={"clip_id":f"{cam}_short_{ref:06d}-{end:06d}","camera":cam,"anchor_top":pt,
                 "entries":[{"camera":cam,"frame":f,"crop":crop} for f in range(ref,end+1)]}
            write_json(JOBS/f"{job_num:04d}.json",job)
            done=get_done(job_num);timings.append(done["timing"]);job_num+=1
            for row in done["rows"]:
                d=evaluate(row,job["clip_id"],ref)
                if row["frame"]==ref:
                    old=records[cam,ref];delta=math.hypot(d["x_top"]-old["x_top"],d["y_top"]-old["y_top"])
                    old["overlap_delta_px"]=delta;audits.append(d)
                else:records[cam,row["frame"]]=d
            endpoint=records[cam,end]
            write_json(ROOT/"tmp"/f"controller_checkpoint_v3_{cam}_{end:06d}.json",{"observations":list(records.values()),"timings":timings,"audits":audits})
            print(json.dumps({"camera":cam,"through":end,"identified":endpoint["identified"],"distance":endpoint["drift_px"]}),flush=True)
            if not endpoint["identified"]:raise RuntimeError(f"{cam} frame_{end:06d} 参考点核验失败；禁止继续递推")
            state[cam]=(end,endpoint["ellipse_center_top"])
    # PC08无可见本相机参考，以同组PC01可见目标作跨视角查询；最终可见性另由逐帧图像审核判定。
    for cam in CAMS[2:]:
        for start in range(135,201,6):
            end=min(start+5,200)
            job={"clip_id":f"{cam}_cross_{start:06d}-{end:06d}","camera":cam,
                 "anchor_top":[2437.234085083008,566.033889770508],
                 "entries":[{"camera":CAMS[0],"frame":135,"crop":[1937,66,2937,1066]}]+[
                     {"camera":cam,"frame":f,"crop":[0,0,2000,2000]} for f in range(start,end+1)]}
            write_json(JOBS/f"{job_num:04d}.json",job);done=get_done(job_num);job_num+=1;timings.append(done["timing"])
            for row in done["rows"][1:]:
                records[cam,row["frame"]]={"camera":cam,"frame":row["frame"],
                   "source":str(ROOT/"inputs"/cam/f'frame_{row["frame"]:06d}.bmp'),
                   "x_top":None,"y_top":None,"raw_x_top":row["x_top"],"raw_y_top":row["y_top"],
                   "identified":False,"center_confidence":"无法判断","reason":"逐帧图像核验：目标标记面不可见；模型预测不作为有效观测",
                   "visibility_logit":row["visibility_logit"],"reference_frame":135,"reference_camera":CAMS[0],
                   "clip_id":job["clip_id"],"drift_px":None,"display_center_top":None}
            print(json.dumps({"camera":cam,"through":end}),flush=True)
    data={"observations":list(records.values()),"timings":timings,"audits":audits,"controller_wall_seconds":time.perf_counter()-started}
    write_json(ROOT/"tmp"/"short_complete.json",data)
    (JOBS/"STOP").write_text("stop")
    print(json.dumps({"event":"complete","records":len(records),"jobs":job_num}),flush=True)
if __name__=="__main__":main()
