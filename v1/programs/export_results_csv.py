#!/usr/bin/env python3
"""导出数值识别标志的CSV；坐标原点为左下像素中心，不改变模型坐标。"""
from pathlib import Path
from collections import defaultdict
import argparse,csv,io,json
ROOT=Path(__file__).resolve().parents[1]
DETAIL=["图片名","相机","识别状态","圆心确定度","x_像素","y_像素","原始模型x_像素","原始模型y_像素","轮廓中心x_像素","轮廓中心y_像素","中心差_像素","轮廓长轴_像素","轮廓短轴_像素","轮廓残差","模型可见性分数","相对时间_秒","原始时间戳","图像可见性","原因","参考图片名","片段编号"]
TIME=["记录类型","统计范围","用途","相机","片段编号","图片编号","图像数量","加载_秒","特征提取_秒","联合处理_秒","输出头_秒","模型前向合计_秒","读图_秒","CPU到GPU传输_秒","处理历时_秒","上传_秒","图片导出累计进程_秒","核验_秒","说明"]
TMAP={"load_seconds":"加载_秒","feature_seconds":"特征提取_秒","joint_seconds":"联合处理_秒","head_seconds":"输出头_秒","total_seconds":"模型前向合计_秒","read_seconds":"读图_秒","transfer_seconds":"CPU到GPU传输_秒"}
def filename(f):return f"frame_{f:06d}.bmp"
def bottom(y,h):return None if y is None else h-1-y
def encode(header,rows):
    stream=io.StringIO(newline="");writer=csv.writer(stream,lineterminator="\r\n")
    writer.writerow(header);writer.writerows([["" if x is None else x for x in row] for row in rows])
    return stream.getvalue().encode("utf-8-sig")
def build(data):
    m=data["metadata"];cams=m["cameras"];frames=m["frames"];h=m["height"]
    index={}
    for o in data["observations"]:
        key=o["camera"],o["frame"]
        if key in index:raise ValueError("重复观测")
        if type(o["identified"]) is not bool:raise ValueError("识别状态必须为布尔值")
        index[key]=o
    if set(index)!={(c,f) for c in cams for f in frames}:raise ValueError("相机帧覆盖不完整")
    grid_header=["图片名"]+[col for cam in cams for col in (cam+"_识别状态",cam+"_圆心确定度")]
    grid=[];detail=[]
    for f in frames:
        row=[filename(f)]
        for cam in cams:
            o=index[cam,f];row.extend([int(o["identified"]),o["center_confidence"]])
            point=o.get("ellipse_center_top") or [None,None];axes=o.get("ellipse_axes_px") or [None,None]
            detail.append([filename(f),cam,int(o["identified"]),o["center_confidence"],
                o["x_top"] if o["identified"] else None,bottom(o["y_top"],h) if o["identified"] else None,
                o.get("raw_x_top"),bottom(o.get("raw_y_top"),h),point[0],bottom(point[1],h),
                o.get("verification_distance_px",o.get("drift_px")),axes[0],axes[1],o.get("ellipse_residual"),
                o.get("visibility_logit"),o.get("time_seconds_since_frame135"),o.get("timestamp"),
                o.get("image_visibility",""),o["reason"],filename(o["reference_frame"]),o["clip_id"]])
        grid.append(row)
    timing=[];groups=defaultdict(list)
    for t in data["timings"]:
        purpose=t.get("purpose","formal");scope=t.get("scope",f"frame_{frames[0]:06d}-frame_{frames[-1]:06d}")
        label="诊断" if purpose=="diagnostic" else "正式"
        r={"记录类型":"作业","统计范围":scope,"用途":label,"相机":t["camera"],"片段编号":t["clip_id"],
           "图片编号":";".join(filename(f) for f in t["frames"]),"图像数量":len(t["frames"])}
        for key,col in TMAP.items():r[col]=t.get(key)
        timing.append(r);groups[scope,label].append(t)
    for (scope,label),ts in groups.items():
        r={"记录类型":"模型汇总","统计范围":scope,"用途":label,"图像数量":sum(len(t["frames"]) for t in ts),
           "说明":"汇总同范围同用途作业；图像数量含重复参考图。不要与作业行再次相加。"}
        for key,col in TMAP.items():
            values=[t.get(key) for t in ts]
            r[col]=sum(values) if all(v is not None for v in values) else None
        timing.append(r)
    scopes=m.get("timing_scopes") or [dict(scope=f"frame_{frames[0]:06d}-frame_{frames[-1]:06d}",metrics=m,notes={})]
    for scope in scopes:
        v=scope["metrics"];r={"记录类型":"批次统计","统计范围":scope["scope"],
            "加载_秒":v.get("model_load_seconds"),"模型前向合计_秒":v.get("compute_seconds"),
            "读图_秒":v.get("read_seconds"),"CPU到GPU传输_秒":v.get("transfer_seconds"),
            "处理历时_秒":v.get("processing_wall_seconds"),"上传_秒":v.get("upload_seconds"),
            "图片导出累计进程_秒":v.get("render_seconds"),"核验_秒":v.get("validation_seconds"),
            "说明":"；".join(f"{k}:{value}" for k,value in scope.get("notes",{}).items())}
        timing.append(r)
    notes=["识别状态1=识别，0=未识别；圆心确定度独立保留。","坐标单位像素，左下角像素中心为(0,0)，x向右，y向上；y=图像高度-1-y_top。","CSV不存储底色；原始预测列保留未通过核验的模型输出，有效坐标列只在识别为1时给出。"]+m.get("notes",[])
    for note in notes:timing.append({"记录类型":"说明","说明":note})
    return {"识别结果":(grid_header,grid),"坐标明细":(DETAIL,detail),"运行时间":(TIME,[[r.get(c) for c in TIME] for r in timing])}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--input",default="tmp/merged_extension.json");ap.add_argument("--output-root",default="results");a=ap.parse_args()
    data=json.loads((ROOT/a.input).read_text(encoding="utf-8"));m=data["metadata"]
    target=(ROOT/a.output_root).resolve()
    if not target.is_relative_to(ROOT.resolve()):raise ValueError("输出只能位于服务器任务目录")
    tables=build(data);prefix=f"frame_{m['frames'][0]:06d}-frame_{m['frames'][-1]:06d}"
    outputs=[(target/f"{prefix}_{name}.csv",header,rows,encode(header,rows)) for name,(header,rows) in tables.items()]
    if any(p.exists() for p,_,_,_ in outputs):raise FileExistsError("拒绝覆盖CSV")
    target.mkdir(parents=True,exist_ok=True);report=[]
    for p,header,rows,blob in outputs:
        with p.open("xb") as f:f.write(blob)
        with p.open(encoding="utf-8-sig",newline="") as f:actual=list(csv.reader(f))
        expected=[header]+[["" if x is None else str(x) for x in row] for row in rows]
        if actual!=expected:raise ValueError("CSV往返内容不一致："+str(p))
        report.append(dict(path=str(p),data_rows=len(rows),columns=len(header)))
    print(json.dumps(dict(files=report,passed=3,failed=0),ensure_ascii=False))
if __name__=="__main__":main()
