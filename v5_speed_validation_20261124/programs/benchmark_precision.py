"""从原图重做小样本检测，交替比较三种计算精度，不读取旧识别结果。"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import time

import runtime_environment
import numpy as np
from common_v5 import FULL, IDENTITIES, crop, dump_new, entry, now
from association_v4 import reference_queries
from association_v5 import build_reference, region_candidates, slice_prediction
from scan_v5 import scan, inventory


def main(args):
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    frames = list(range(135, 141)) + list(range(529, 535))
    config, scan_result = scan(args.input_root, run, workers=8, selected_frames=frames)
    detections = {}
    for p in (run / "detections").glob("*.json"):
        row = json.loads(p.read_text(encoding="utf-8"))
        detections[row["camera"], row["frame"]] = row
    cases = []
    # 覆盖初始清晰片段和后段，各相机只按本轮几何结果选择查询，不使用旧坐标。
    for first in (135, 529):
        groups = []
        for camera in config["cameras"]:
            rows = [detections[camera, f] for f in range(first, first + 6)]
            refs = [r for d in rows if (r := build_reference(d)) is not None]
            if not refs:
                continue
            ref = max(refs, key=lambda r: (len(r["eligible_identities"]), -r["detection"]["frame"]))
            groups.append((rows, ref))
        if not groups:
            raise RuntimeError(f"本轮{first}片段没有独立几何参考")
        # 两段都取最多两个不同相机，控制本次验证的额外计算量。
        for rows, ref in groups[:2]:
            source = ref["detection"]
            names = list(ref["eligible_identities"])
            markers = [ref["markers_by_identity"][n] for n in names]
            cases.append(dict(kind="full", entries=[entry(source, FULL)] + [entry(d, FULL) for d in rows],
                              queries=np.vstack([reference_queries(m) for m in markers]).tolist(),
                              identities=names, query_frame_idx=0))
            name = "main_right" if "main_right" in names else names[0]
            # 局部对照窗口的裁图也完全取自本轮独立几何；缺测帧不虚构裁图。
            local_rows = []
            for d in rows:
                other = build_reference(d)
                if other is not None and name in other["eligible_identities"]:
                    local_rows.append((d, other["markers_by_identity"][name]))
            if not local_rows:
                raise RuntimeError("参考本身未能生成局部图")
            marker = ref["markers_by_identity"][name]
            local_entries = [entry(source, crop(marker["center_top"]))]
            local_entries += [entry(d, crop(m["center_top"])) for d, m in local_rows]
            cases.append(dict(kind="local", entries=local_entries,
                              queries=reference_queries(marker).tolist(), identities=[name], query_frame_idx=0))
            target, measured = local_rows[-1]
            cases.append(dict(kind="reverse", entries=[local_entries[0], entry(target, crop(measured["center_top"]))],
                              queries=reference_queries(measured).tolist(), identities=[name], query_frame_idx=1))
    dump_new(run / "cases.json", cases)
    from mose3_runtime_v4 import ModelRunner
    import torch
    runner = ModelRunner(precision="bf16")
    (run / "predictions").mkdir()
    results = {}
    timings = {p: [] for p in ("fp32", "tf32", "bf16")}
    # 每种精度先预热，再交替执行，降低首次初始化和并行任务波动对计时的影响。
    def infer(case, precision):
        runner.precision = precision
        torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
        torch.backends.cudnn.allow_tf32 = precision == "tf32"
        return runner.infer(case["entries"], case["queries"], case["query_frame_idx"])
    for precision in timings:
        infer(cases[-1], precision)
    for index, case in enumerate(cases):
        for repeat in range(2):
            order = ("fp32", "bf16", "tf32") if (index + repeat) % 2 == 0 else ("tf32", "bf16", "fp32")
            for precision in order:
                out = infer(case, precision)
                timings[precision].append(out["timing"]["total_seconds"])
                dump_new(run / "predictions" / f"{index:03d}_{precision}_{repeat}.json", out)
                if repeat == 0:
                    results[index, precision] = out
                print(json.dumps(dict(event="benchmark", case=index+1, cases=len(cases), repeat=repeat,
                                      kind=case["kind"], precision=precision,
                                      seconds=out["timing"]["total_seconds"])), flush=True)
    comparisons = {}
    for precision in ("tf32", "bf16"):
        center_errors, query_errors = [], []
        same_sets = changed_sets = visible_centers = 0
        visible_errors = []
        per_kind = {}
        for index, case in enumerate(cases):
            for old, new in zip(results[index, "fp32"]["rows"], results[index, precision]["rows"]):
                d = detections[old["camera"], old["frame"]]
                for i, name in enumerate(case["identities"]):
                    a, b = slice_prediction(old, i), slice_prediction(new, i)
                    delta = np.linalg.norm(np.asarray(a["point_tracks_top"])-np.asarray(b["point_tracks_top"]), axis=1)
                    center_errors.append(float(delta[0])); query_errors.extend(delta.tolist())
                    if a["visibility_logit"] > 0:
                        visible_centers += 1; visible_errors.append(float(delta[0]))
                    left = sorted(m["id"] for m in region_candidates(d["markers"], a)[0])
                    right = sorted(m["id"] for m in region_candidates(d["markers"], b)[0])
                    same_sets += left == right; changed_sets += left != right
                    stats = per_kind.setdefault(case["kind"], dict(same=0, changed=0, baseline_nonempty=0,
                                                                  changed_nonempty=0, centers=[]))
                    stats["same"] += left == right; stats["changed"] += left != right
                    stats["baseline_nonempty"] += bool(left)
                    stats["changed_nonempty"] += bool(left) and left != right
                    stats["centers"].append(float(delta[0]))
        for value in per_kind.values():
            errors = value.pop("centers")
            value["center_delta_p95_px"] = float(np.quantile(errors, .95))
        comparisons[precision] = dict(region_candidate_sets_same=same_sets, region_candidate_sets_changed=changed_sets,
            center_delta_median_px=float(np.median(center_errors)), center_delta_p95_px=float(np.quantile(center_errors, .95)),
            center_delta_max_px=max(center_errors), baseline_visible_centers=visible_centers,
            visible_center_delta_p95_px=float(np.quantile(visible_errors, .95)) if visible_errors else None,
            by_kind=per_kind, comparison_reference="同一次新原图扫描，重新运行FP32；不是独立真值")
    seconds = {p: sum(v) for p, v in timings.items()}
    if inventory(args.input_root, config["cameras"], frames) != config["input_inventory"]:
        raise RuntimeError("测试期间原图发生变化")
    summary = dict(status="complete", finished=now(), cases=len(cases), measured_calls=sum(map(len, timings.values())),
        warmup_calls=3, inference_seconds=seconds, speedup_vs_fp32={p: seconds["fp32"]/v for p,v in seconds.items()},
        comparisons=comparisons, scan=scan_result, compute_wait_inserted=False, accuracy_verified=False,
        concurrent_task="原v5识别继续运行，交替计时仍会受共享GPU负载影响",
        passed=sum(v["region_candidate_sets_same"] for v in comparisons.values()),
        failed=sum(v["region_candidate_sets_changed"] for v in comparisons.values()))
    dump_new(run / "benchmark_complete.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    main(parser.parse_args())
