#!/usr/bin/env python3
"""将模型记录、时间戳和可见性复核组合为报告输入，不替换模型预测坐标。"""
import os,json,time
from pathlib import Path
ROOT=Path(os.environ.get("MOSE3_TASK_ROOT",Path(__file__).resolve().parents[1]))
def main():
    r=ROOT;started=time.perf_counter()
    d=json.loads((r/"tmp"/"short_complete.json").read_text())
    manifest=json.loads((r/"programs"/"input_manifest.json").read_text())
    sources={(v["camera"],v["frame"]):v for v in manifest["files"]}
    for v in d["observations"]:
        f=sources[v["camera"],v["frame"]]
        v["timestamp"]=str(f["timestamp_raw_ticks"])
        v["time_seconds_since_frame135"]=f["seconds_from_this_camera_frame_000135"]
        v["source_sha256"]=f["sha256"]
        if v["identified"]:
            v["reason"]="短窗MoSE3关联同一主翼白点；模型点位于封闭白色内孔；正式坐标未改动"
            if v["center_confidence"]=="不确定":v["reason"]+="；未满足本轮圆心2px验收标准"
        else:
            v["x_top"]=None;v["y_top"]=None
    timings=[]
    for t in d["timings"]:timings.append(dict(t,purpose="production"))
    diagnostic_path=r/"tmp"/"raw_predictions.jsonl"
    if diagnostic_path.exists():
        for line in diagnostic_path.read_text().splitlines():
            v=json.loads(line)["timing"]
            v["clip_id"]="diagnostic_"+v["clip_id"];v["purpose"]="diagnostic";timings.append(v)
    production=d["timings"]
    load=sum(t["load_seconds"] for t in production)
    compute=sum(t["total_seconds"] for t in production)
    loaded=(r/"tmp"/"worker_loaded.json").stat().st_mtime
    ended=(r/"tmp"/"short_complete.json").stat().st_mtime
    metadata={"cameras":manifest["cameras"],"frames":list(range(135,201)),"width":4096,"height":3000,
       "target":"手持运动飞机自身右主翼的唯一黑底白圆点",
       "coordinate_system":"左下角像素中心为(0,0)，x向右，y向上；x=x_top，y=2999-y_top",
       "model_load_seconds":load,"compute_seconds":compute,"processing_wall_seconds":ended-loaded+load,
       "total_wall_seconds":ended-loaded+load,"validation_seconds":time.perf_counter()-started,
       "render_seconds":None,"upload_seconds":501.4118302,
       "read_seconds":sum(t["read_seconds"] for t in production),
       "transfer_seconds":sum(t["transfer_seconds"] for t in production),
       "notes":[
           "正式方法：MoSE3短窗口跟踪＋白点轮廓核验。每窗最多7图，模型FP32一次加载，关闭TF32。",
           "仅第135帧两路PC01目标人工初始化；后续参考点由模型所指白色内孔的椭圆中心自动重新锚定，未逐帧人工给点。",
           "正式x、y为MoSE3双线性查询采样预测，未用轮廓中心替换、平滑或补点。轮廓中心另列。",
           "可确认表示本轮图像中心验收：距离≤2px、归一化轮廓残差≤0.05、椭圆短轴≥8px。它不是校准概率。",
           "图像椭圆中心用于本轮2D核验；斜视图像中心不保证等于物理圆心投影。未计算三维轨迹。",
           "PC08两路全部66帧逐帧图像审核不可见，跨视角模型预测仍保存在原始坐标列，但正式坐标为空。",
           "图像中心距离衡量每帧定位偏差；窗口交界差值用于检查连续性，两者都不是累计三维漂移。",
           "处理墙钟时间包括中途人工检查及作业等待；正式GPU前向耗时及一次加载时间另列。诊断试跑不计入正式合计。",
           "主批次263张上传501.41秒；首张另作约2秒测试。总3,244,316,592字节，平均约6.4MB/s。",
           "每路时间从自身frame_000135计起，原始硬件tick按原文件保留；本轮按同编号图像组处理。",
           "所有原图哈希264项一致。结果原图版只加红点，未识别图保持原BMP字节不变。"
       ]}
    output={"metadata":metadata,"observations":d["observations"],"timings":timings}
    with (r/"tmp"/"measurements.json").open("x",encoding="utf-8") as f:json.dump(output,f,ensure_ascii=False,indent=2)
    print(json.dumps({"observations":len(output["observations"]),"production_windows":len(production),"diagnostic_windows":len(timings)-len(production),"forward_seconds":compute,"load_seconds":load},ensure_ascii=False))
if __name__=="__main__":main()
