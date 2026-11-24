#!/usr/bin/env python3
"""合并经逐帧身份核验的新增观测，原135–200记录逐项保留。"""
from pathlib import Path
import json,csv,time,math,copy,argparse
ROOT=Path(__file__).resolve().parents[1]
CAMS=["BC-PC01-C0","BC-PC01-C1","BC-PC08-C0","BC-PC08-C1"]
def read_json(p):return json.loads(p.read_text(encoding="utf-8"))
def require_finished_jobs(consumed_ids):
    """最终合并必须等调度完成，且每个已发布作业均已计算并消费。"""
    jobs_dir=ROOT/"tmp/extension_jobs"
    state_dir=ROOT/"tmp/extension_sequence"
    complete=state_dir/"complete.json"
    if not complete.is_file():
        raise ValueError("最终合并被拒绝：调度尚未写入 complete.json")
    completion=read_json(complete)
    branches=read_json(ROOT/"programs/extension_segments.json")
    if completion.get("branches")!=len(branches):
        raise ValueError("最终合并被拒绝：完成标记与当前分支数量不一致")
    for branch in branches:
        p=state_dir/f"branch_{branch['name']}.json"
        if not p.is_file() or read_json(p).get("branch")!=branch:
            raise ValueError(f"最终合并被拒绝：分支未完成或计划已变更：{branch['name']}")
    if list(jobs_dir.glob("*.writing")) or list(state_dir.glob("*.writing")):
        raise ValueError("最终合并被拒绝：仍有未发布完成的作业或状态文件")
    jobs={int(p.stem):p for p in jobs_dir.glob("*.json") if p.stem.isdigit()}
    done={int(p.stem.split("_")[0]):p for p in jobs_dir.glob("*_done.json")}
    states={int(p.stem.split("_")[-1]):p for p in state_dir.glob("job_*.json")}
    if not jobs or set(jobs)!=set(done) or set(jobs)!=set(states) or set(jobs)!=consumed_ids:
        raise ValueError(f"最终合并被拒绝：作业/完成/消费编号不一致，排队={len(jobs)}，完成={len(done)}，状态={len(states)}，本次读取={len(consumed_ids)}")
    if set(jobs)!=set(range(max(jobs)+1)):
        raise ValueError("最终合并被拒绝：作业编号存在缺口")
    for n,p in jobs.items():
        job=read_json(p)
        if read_json(done[n]).get("job")!=job or read_json(states[n]).get("job")!=job:
            raise ValueError(f"最终合并被拒绝：第{n}号作业内容与完成/消费记录不符")
    return len(jobs)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--final",action="store_true");ap.add_argument("--check-only",action="store_true");ap.add_argument("--output",default="tmp/merged_extension.json");a=ap.parse_args()
    base=read_json(ROOT/"tmp/baseline_archive/measurements_frame_000135-frame_000200.json")
    metadata=copy.deepcopy(base["metadata"]);metadata["frames"]=list(range(135,871))
    visdoc=read_json(ROOT/"tmp/extension_visibility_audit.json");vis={}
    for cam,spans in visdoc["cameras"].items():
        for span in spans:
            for f in range(span["start"],span["end"]+1):
                if (cam,f) in vis:raise ValueError("图像可见性审核重叠")
                if not 201<=f<=870:raise ValueError("审核帧超范围")
                if span["visibility"] not in ("visible","thin","not_visible","ambiguous"):raise ValueError("审核状态错误")
                vis[cam,f]=span
    qa={}
    for p in sorted((ROOT/"tmp").glob("extension_identity_audit_*.json")):
        d=read_json(p)
        for row in d["observations"]:
            key=row["camera"],row["frame"]
            if key in qa and qa[key]["identity"]!=row["identity"]:raise ValueError("身份审核结论冲突")
            if row["identity"] not in ("correct","wrong","unresolved"):raise ValueError("身份审核状态错误")
            qa[key]=row
    verified={}
    p=ROOT/"tmp/extension_input_verified.jsonl"
    if p.exists():
        blob=p.read_bytes()
        for line in blob.split(b"\n")[:-1]:
            d=json.loads(line);key=d["camera"],d["frame"]
            if key in verified:raise ValueError("输入核验记录重复")
            verified[key]=d
    stamps={}
    for cam in CAMS:
        with (ROOT/"inputs"/cam/"frames.csv").open(newline="",encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        by={int(x["index"]):x for x in rows}
        for frame in range(135,871):
            x=by[frame]
            if x["file"]!=f"frame_{frame:06d}.bmp":raise ValueError("时间戳文件名不符")
            stamps[cam,frame]=(x["timestamp"],(int(x["timestamp"])-int(by[135]["timestamp"]))/1e9)
    modeled={};timings=[];queries=[]
    state_paths=sorted((ROOT/"tmp/extension_sequence").glob("job_*.json"))
    for p in state_paths:
        d=read_json(p);timings.append(d["timing"]);queries+=d["audits"]
        for o in d["observations"]:
            key=o["camera"],o["frame"]
            if key in modeled:raise ValueError(f"模型正式观测重复：{key}")
            modeled[key]=o
    overlaps={}
    for q in queries:
        key=q["camera"],q["frame"];o=modeled.get(key)
        if o and o["identified"]:
            delta=math.hypot(q["raw_x_top"]-o["raw_x_top"],q["raw_y_top"]-o["raw_y_top"])
            overlaps[key]=max(delta,overlaps.get(key,0))
    obs=copy.deepcopy(base["observations"]);counts={"pending_visibility":0,"pending_source":0,"pending_model":0,"pending_identity":0}
    for frame in range(201,871):
        for cam in CAMS:
            key=cam,frame
            if key not in vis:counts["pending_visibility"]+=1;continue
            if key not in verified:counts["pending_source"]+=1;continue
            audit=vis[key];visibility=audit["visibility"];o=copy.deepcopy(modeled.get(key))
            if o is None:
                if visibility!="not_visible":counts["pending_model"]+=1;continue
                o=dict(camera=cam,frame=frame,source=str(ROOT/"inputs"/cam/f"frame_{frame:06d}.bmp"),
                    x_top=None,y_top=None,raw_x_top=None,raw_y_top=None,identified=False,
                    visibility_logit=None,reference_frame=frame,clip_id="逐帧可见性审核",
                    drift_px=None,center_confidence="无法判断",display_center_top=None,
                    reason="逐帧查看目标标记面不可见，本帧没有有效坐标",identity_audit="not_applicable")
            if visibility in ("not_visible","ambiguous"):
                o.update(identified=False,x_top=None,y_top=None,center_confidence="无法判断",display_center_top=None,
                    identity_audit="not_applicable",reason=("逐帧核验白点不可见；不采用模型原始预测" if visibility=="not_visible" else "只剩模糊残迹，图像不能确认目标白点；不生成有效坐标"))
            elif o["identified"]:
                if key not in qa:counts["pending_identity"]+=1;continue
                identity=qa[key]["identity"];o["identity_audit"]=identity
                if identity!="correct":
                    o.update(identified=False,x_top=None,y_top=None,center_confidence="无法判断",
                        reason="模型预测未通过同一右主翼标记身份核验："+qa[key].get("reason",identity))
                else:
                    o["reason"]="MoSE3短窗定位；逐帧复核为同一右主翼白点；坐标保留原始模型输出"
                    if o["center_confidence"]=="不确定":o["reason"]+="；未满足图像中心验收标准"
            else:
                o["identity_audit"]="no_accepted_prediction"
                o["reason"]="图中白点可见，但本次定位未通过核验："+o["reason"]
            o["image_visibility"]=visibility;o["visibility_audit_reason"]=audit.get("reason","")
            o["timestamp"],o["time_seconds_since_frame135"]=stamps[key]
            h=verified[key]
            o["source_sha256"]=h.get("sha256",h.get("server_sha256"))
            if key in overlaps:o["overlap_delta_px"]=overlaps[key]
            display=o.get("display_center_top")
            if display is not None and not (0<=display[0]<=metadata["width"]-1 and 0<=display[1]<=metadata["height"]-1):
                o["display_center_top"]=None
            obs.append(o)
    metadata["notes"]=[
        "目标为手持运动飞机自身右主翼的唯一黑底白圆点；本次扩展201–870，保留135–200旧264条观测。",
        "MoSE3采用FP32、关闭TF32、一次加载；每窗参考图加最多6张目标图。连续清晰区间更新参考，极薄边缘使用同段清晰参考。",
        "分段初始化使用经过人工身份核验的450、518、620及850帧；各相机独立跟踪，最终按同编号合并四视角。",
        "所有新增图像逐帧查看可见性；已接受模型预测另做目标身份复核。不可见期间不补点。",
        "正式x、y是MoSE3原始预测，未用轮廓中心替换、平滑或插值；左下角像素中心(0,0)，x向右，y向上，y=2999-y_top。",
        "图像可见但定位失败与目标不可见在明细原因中分别记录。未识别的原图版保持原BMP字节不变，已识别版只添加红点。",
        "可确认是沿用的工程验收条件：与独立图像椭圆中心距离≤2px、归一化残差≤0.05、短轴≥8px；它不是概率或真实物理圆心误差。",
        "图像椭圆中心不保证等于物理圆心的透视投影；本次只输出二维像素观测，未计算三维坐标。",
        "图像中心差和重叠窗口差用于检查定位一致性；逐帧目标身份核验用于检查换点漂移。没有人工亚像素真值，不能据此声明绝对定位精度。",
        "时间从各相机自身frame135起算，原始硬件tick保留；使用用户确认的同编号同步组。",
        "旧66组与新增670组耗时分开记录；上传等待、图像审核、GPU前向和导出分别统计。无可见目标的审核跳过段不计入模型处理图像数量。",
    ]
    metadata["timing_scopes"]=[dict(scope="frame_000135-frame_000200",frames=list(range(135,201)),metrics={k:base["metadata"].get(k) for k in ("model_load_seconds","compute_seconds","processing_wall_seconds","render_seconds","validation_seconds","upload_seconds")},notes={k:"原批次，原耗时原样保留" for k in ("model_load_seconds","compute_seconds","processing_wall_seconds","render_seconds","validation_seconds","upload_seconds")})]
    for k in ("total_wall_seconds","processing_wall_seconds","compute_seconds","model_load_seconds","validation_seconds","render_seconds","upload_seconds"):metadata.pop(k,None)
    extra=ROOT/"tmp/extension_final_metrics.json"
    if extra.exists():metadata.update(read_json(extra))
    oldtimings=copy.deepcopy(base["timings"])
    for t in oldtimings:t["scope"]="frame_000135-frame_000200"
    data=dict(metadata=metadata,observations=sorted(obs,key=lambda x:(x["frame"],CAMS.index(x["camera"]))),timings=oldtimings+timings)
    if a.final:require_finished_jobs({int(p.stem.split("_")[-1]) for p in state_paths})
    if a.final and len(obs)!=2944:raise ValueError(f"合并尚未完成：{len(obs)} /2944，{counts}")
    if a.final and any(o["identity_audit"]=="pending" for o in obs if o["frame"]>=201):raise ValueError("尚有身份待审")
    if a.check_only:
        # 部分批次只要求现有完整四视角组，不伪造全量观测或工作簿。
        from render_merged_report import check_baseline,read_data,fill_timing_sheet,crop_box
        from openpyxl import Workbook
        keys={(o["camera"],o["frame"]) for o in obs}
        ready=[f for f in metadata["frames"] if all((cam,f) in keys for cam in CAMS)]
        protected=check_baseline(data,ROOT/"tmp/baseline_archive/measurements_frame_000135-frame_000200.json")
        parsed,cameras,index=read_data(ROOT/"tmp/merged_extension.json",ready,True,source_data=data)
        for f in ready:
            for cam in cameras:crop_box(index[cam,f],384,metadata["width"],metadata["height"])
        book=Workbook()
        fill_timing_sheet(book.active,parsed,metadata["frames"])
        book.close()
        print(json.dumps(dict(check_only=True,observations=len(index),complete_groups=len(ready),
            first_complete_frame=min(ready) if ready else None,last_complete_frame=max(ready) if ready else None,
            protected_legacy_records=protected,timings=len(timings),pending=counts,files_written=0),ensure_ascii=False))
        return
    out=(ROOT/a.output).resolve()
    if not out.is_relative_to((ROOT/"tmp").resolve()):raise ValueError("合并数据只能写任务tmp")
    tmp=out.with_suffix(".writing")
    with tmp.open("w",encoding="utf-8") as f:json.dump(data,f,ensure_ascii=False)
    tmp.replace(out)
    print(json.dumps(dict(observations=len(obs),new=len(obs)-264,identified=sum(o["identified"] for o in obs),pending=counts,modeled=len(modeled),output=str(out)),ensure_ascii=False))
if __name__=="__main__":main()
