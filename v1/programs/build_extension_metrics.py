#!/usr/bin/env python3
"""汇总本轮实际计时，不把并行进程秒当作实际历时。"""
from pathlib import Path
import json,time
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def main():
    if not (ROOT/"tmp/extension_sequence/complete.json").exists():raise RuntimeError("模型调度尚未结束")
    base=read(ROOT/"tmp/baseline_archive/measurements_frame_000135-frame_000200.json")
    merged=read(ROOT/"tmp/merged_extension.json")
    states=[read(p) for p in sorted((ROOT/"tmp/extension_sequence").glob("job_*.json"))]
    totals={k:sum(s["timing"].get(k,0) for s in states) for k in ["feature_seconds","joint_seconds","head_seconds","total_seconds","read_seconds","transfer_seconds"]}
    if abs(totals["feature_seconds"]+totals["joint_seconds"]+totals["head_seconds"]-totals["total_seconds"])>1e-5:raise ValueError("三步计时不等于前向合计")
    loaded=read(ROOT/"tmp/extension_worker_loaded.json")
    upload=read(ROOT/"tmp/extension_upload_summary.json")
    renderings=[read(p) for p in (ROOT/"tmp").glob("export_*_timing.json")]
    if any(x["exit_code"] for x in renderings):raise RuntimeError("存在失败导出")
    exported=[f for x in renderings for f in range(x["start"],x["end"]+1)]
    if sorted(exported)!=list(range(201,871)):raise ValueError("导出批次未恰好覆盖新增670组")
    first=(ROOT/"tmp/extension_worker_loaded.json").stat().st_mtime-loaded["load_seconds"]
    finished=ROOT/"tmp/extension_worker_finished.json"
    if not finished.exists():raise RuntimeError("GPU作业器尚未正常结束")
    model_wall=finished.stat().st_mtime-first
    metrics=dict(compute_seconds=totals["total_seconds"],model_load_seconds=loaded["load_seconds"],
        processing_wall_seconds=model_wall,upload_seconds=upload["seconds"],
        read_seconds=totals["read_seconds"],transfer_seconds=totals["transfer_seconds"],
        render_seconds=sum(x["seconds"] for x in renderings))
    notes=dict(compute_seconds="新增670组正式GPU前向之和；不含等待",
        model_load_seconds="本轮常驻加载一次",
        processing_wall_seconds="模型驻留历时，包含等待上传及人工核验",
        upload_seconds="32.935GB；平均18.10MB/s",
        render_seconds="并行导出各进程耗时之和，不是实际历时",
        read_seconds="各GPU作业读图、裁剪、缩放之和",
        transfer_seconds="CPU到GPU拷贝及同步之和")
    scopes=[dict(scope="frame_000135-frame_000200",frames=list(range(135,201)),metrics=base["metadata"],notes={}),
        dict(scope="frame_000201-frame_000870",frames=list(range(201,871)),metrics=metrics,notes=notes)]
    report_notes=[n for n in merged["metadata"]["notes"] if not n.startswith("新增670组GPU三步")]
    report_notes.append(f'新增670组GPU三步：特征提取{totals["feature_seconds"]:.3f}s，联合处理{totals["joint_seconds"]:.3f}s，输出头{totals["head_seconds"]:.3f}s；合计{totals["total_seconds"]:.3f}s。')
    out=dict(timing_scopes=scopes,notes=report_notes,extension_gpu_stage_totals=totals,
        extension_model_jobs=len(states),extension_modeled_target_images=sum(len(s["observations"]) for s in states),
        extension_upload_bytes=upload["bytes"],extension_render_process_seconds=metrics["render_seconds"])
    p=ROOT/"tmp/extension_final_metrics.json"
    with p.open("x",encoding="utf-8") as f:json.dump(out,f,ensure_ascii=False)
    print(json.dumps(dict(jobs=len(states),totals=totals,load_seconds=loaded["load_seconds"],model_wall_seconds=model_wall),ensure_ascii=False))
if __name__=="__main__":main()
