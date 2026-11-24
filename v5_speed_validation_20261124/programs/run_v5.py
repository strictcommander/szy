"""从原图独立扫描，四点几何参考、双向区域对应、一对一身份分配。"""
import runtime_environment
import argparse
import json
from pathlib import Path
import time

import numpy as np
from common_v5 import IDENTITIES, NAMES, NUMBERS, WIDTH, HEIGHT, FULL, dump_new, crop, entry, now
from association_v4 import reference_queries, reliable_for_reference
from association_v5 import CONFIG, seed_markers, build_reference, query_fits, slice_prediction, region_candidates, combine_references

WINDOW_TARGETS = 6


def choose_references(block, references):
    """选窗口两侧最近的独立四点参考；只排序，不把时间距离作为身份凭据。"""
    if not references:
        return []
    first, last = block[0]["frame"], block[-1]["frame"]
    before = [r for r in references if r["detection"]["frame"] <= first]
    after = [r for r in references if r["detection"]["frame"] >= last]
    chosen = []
    if before:
        chosen.append(max(before, key=lambda r: r["detection"]["frame"]))
    if after:
        chosen.append(min(after, key=lambda r: r["detection"]["frame"]))
    if not chosen:
        chosen = [min(references, key=lambda r: (max(abs(r["detection"]["frame"]-first),
                                                    abs(r["detection"]["frame"]-last)), r["detection"]["frame"]))]
    return list({r["detection"]["frame"]: r for r in chosen}.values())


def choose_identity_references(block, roots):
    """身份来自完整四点几何，参考测量质量逐点独立；同帧参考合并计算。"""
    grouped = {}
    for name in IDENTITIES:
        eligible = [r for r in roots if name in r["eligible_identities"]]
        for reference in choose_references(block, eligible):
            frame = reference["detection"]["frame"]
            if frame not in grouped:
                grouped[frame] = dict(reference, selected_identities=[])
            grouped[frame]["selected_identities"].append(name)
    return [grouped[frame] for frame in sorted(grouped)]


def main(args):
    from scan_v5 import scan, discover, inventory
    from input_isolation import install_input_isolation
    started = time.perf_counter()
    inputs = args.input_root.resolve(strict=True)
    task = Path(__file__).resolve().parents[1]
    run = args.run_dir.resolve()
    if not run.is_relative_to(task / "results"):
        raise ValueError("v5运行记录必须放在本版本results目录下")
    cameras, available = discover(inputs)
    frames = available if args.first_frame is None else [f for f in available if args.first_frame <= f <= args.last_frame]
    if not frames or frames != list(range(frames[0], frames[-1]+1)):
        raise ValueError("输入帧必须连续且非空")
    required_name = f"frame_{frames[0]:06d}-frame_{frames[-1]:06d}"
    if required_name not in run.name:
        raise ValueError("运行目录名必须包含实际输入帧范围")
    run.mkdir(parents=True, exist_ok=True)
    if any((run / name).exists() for name in ("configuration.json", "detections", "observations.json", "jobs")):
        raise FileExistsError("每次v5识别必须从原图重新扫描，禁止复用已有运行")
    audit = install_input_isolation(inputs, run / "input_audit.json")
    print(json.dumps(dict(event="started", at=now(), version="v5", fresh_start=True,
                          images=len(cameras)*len(frames), observations=len(cameras)*len(frames)*4)), flush=True)
    config, scan_info = scan(inputs, run, args.workers, frames)
    detections, roots = {}, {camera: [] for camera in cameras}
    for camera in cameras:
        for frame in frames:
            d = json.loads((run / "detections" / f"{camera}_{frame:06d}.json").read_text(encoding="utf-8"))
            if (d["camera"], d["frame"]) != (camera, frame) or Path(d["source"]).resolve(strict=True) != inputs/camera/f"frame_{frame:06d}.bmp":
                raise ValueError("检测记录与本轮原图索引不一致")
            detections[camera, frame] = d
            reference = build_reference(d)
            if reference is not None:
                roots[camera].append(reference)
    seeds = [dict(camera=camera, frame=r["detection"]["frame"],
                  candidates={name: marker["id"] for name, marker in r["markers_by_identity"].items()},
                  eligible_identities=r["eligible_identities"])
             for camera in cameras for r in roots[camera]]
    dump_new(run / "automatic_seeds.json", seeds)
    if not seeds:
        raise RuntimeError("全序列没有四点身份明确且至少一个点测量合格的参考；停止识别")
    tracking = dict(version="v5", identities=IDENTITIES, identity_names=NAMES, point_numbers=NUMBERS,
                    fresh_start=True, scan_reused=False, old_results_used=False, manual_seed=None,
                    marker_surface="upper_only", surface_source="user_confirmed_20261124",
                    reference_policy="四点几何定身份，各点独立选择窗口前后合格测量参考；不传播模型身份作为新参考",
                    window_targets=WINDOW_TARGETS, reverse_context="同一参考与目标的局部图对，目标为查询帧",
                    association=CONFIG, assignment="所有最大基数二分图匹配中共同的边才接受",
                    two_reference_rule="有有效证据的参考必须存在共同解释，否则拒绝",
                    internal_coordinates="原图左上角像素中心，x向右y向下",
                    export_coordinates="原图左下角像素中心，x向右y向上",
                    model_forward="correspondence_only_v4.2", compute_precision=args.precision,
                    accuracy_verified=False)
    dump_new(run / "tracking_configuration.json", tracking)
    (run / "jobs").mkdir()
    from mose3_runtime_v4 import ModelRunner
    runner = ModelRunner(precision=args.precision)
    observations, timings = [], []
    job_number = 0

    def infer(entries, markers, purpose, query_index=0):
        nonlocal job_number
        queries = np.vstack([reference_queries(m) for m in markers])
        result = runner.infer(entries, queries, query_index)
        job_id = f"{job_number:06d}_{purpose}"
        result.update(job_id=job_id, purpose=purpose)
        dump_new(run / "jobs" / f"{job_id}.json", result)
        timings.append(dict(result["timing"], job_id=job_id, purpose=purpose,
                            camera=entries[0]["camera"], frames=[e["frame"] for e in entries],
                            image_count=len(entries), query_marker_count=len(markers)))
        job_number += 1
        print(json.dumps(dict(event="inference", job=job_number, purpose=purpose,
                              camera=entries[0]["camera"], frames=[e["frame"] for e in entries],
                              accepted_so_far=sum(o["identified"] for o in observations))), flush=True)
        return result

    for camera in cameras:
        for offset in range(0, len(frames), WINDOW_TARGETS):
            block = [detections[camera, f] for f in frames[offset:offset+WINDOW_TARGETS]]
            references = choose_identity_references(block, roots[camera])
            evidence = [{name: [] for name in IDENTITIES} for _ in block]
            attempts = [{name: [] for name in IDENTITIES} for _ in block]
            per_reference = []
            own_maps = [seed_markers(d) for d in block]
            for reference in references:
                source = reference["detection"]
                source_markers = reference["markers_by_identity"]
                selected_names = reference["selected_identities"]
                relation = [{name: [] for name in IDENTITIES} for _ in block]
                boxes = {name: {} for name in IDENTITIES}
                coarse_needed = []
                for i, d in enumerate(block):
                    if not d["markers"]:
                        continue
                    if own_maps[i] is not None:
                        for name in selected_names:
                            if name in own_maps[i]:
                                boxes[name][i] = crop(own_maps[i][name]["center_top"])
                            else:
                                attempts[i][name].append(dict(reference_frame=source["frame"], reason="当前几何身份没有唯一的白点测量映射"))
                    else:
                        coarse_needed.append(i)
                if coarse_needed:
                    coarse_entries = [entry(source, FULL)] + [entry(block[i], FULL) for i in coarse_needed]
                    coarse = infer(coarse_entries, [source_markers[name] for name in selected_names], "four_point_coarse")
                    for position, i in enumerate(coarse_needed, 1):
                        for index, name in enumerate(selected_names):
                            prediction = slice_prediction(coarse["rows"][position], index)
                            x, y = prediction["x_top"], prediction["y_top"]
                            if 0 <= x < WIDTH and 0 <= y < HEIGHT:
                                boxes[name][i] = crop([x, y])
                            else:
                                attempts[i][name].append(dict(reference_frame=source["frame"], reason="全图模型定位超出原图", coarse_job=coarse["job_id"]))
                for name in selected_names:
                    eligible = sorted(boxes[name])
                    if not eligible:
                        continue
                    source_marker = source_markers[name]
                    source_box = crop(source_marker["center_top"])
                    fine_entries = [entry(source, source_box)] + [entry(block[i], boxes[name][i]) for i in eligible]
                    forward = infer(fine_entries, [source_marker], "forward_"+name)
                    for position, i in enumerate(eligible, 1):
                        prediction = slice_prediction(forward["rows"][position], 0)
                        choices, reason, diagnostic = region_candidates(block[i]["markers"], prediction)
                        attempt = dict(reference_frame=source["frame"], forward_job=forward["job_id"],
                                       forward_prediction=prediction, forward_diagnostic=diagnostic,
                                       reason=reason, backward=[])
                        attempts[i][name].append(attempt)
                        if own_maps[i] is not None:
                            choices = [m for m in choices if m["id"] == own_maps[i][name]["id"]]
                            if not choices:
                                attempt["reason"] = "模型区域未支持当前独立几何身份"
                        choices = [m for m in choices if query_fits(m, boxes[name][i])]
                        if not choices:
                            continue
                        # 反向从目标实测区域重新查询，使用同一局部裁图对，不倒置正向预测。
                        reverse_entries = [entry(source, source_box), entry(block[i], boxes[name][i])]
                        backward = infer(reverse_entries, choices, "backward_"+name, 1)
                        for index, candidate in enumerate(choices):
                            reverse_prediction = slice_prediction(backward["rows"][0], index)
                            back_choices, back_reason, back_diagnostic = region_candidates(source["markers"], reverse_prediction)
                            returned = [m["id"] for m in back_choices]
                            valid = returned == [source_marker["id"]]
                            check = dict(candidate_id=candidate["id"], backward_job=backward["job_id"],
                                         returned_candidates=returned, expected_candidate=source_marker["id"],
                                         valid=valid, reason=back_reason, diagnostic=back_diagnostic)
                            attempt["backward"].append(check)
                            if valid:
                                relation[i][name].append(candidate["id"])
                                evidence[i][name].append(dict(candidate_id=candidate["id"], reference_frame=source["frame"],
                                                              forward_job=forward["job_id"], backward_job=backward["job_id"],
                                                              raw_center_top=[prediction["x_top"], prediction["y_top"]]))
                        attempt["reason"] = "双向证据已检查"
                per_reference.append(relation)
            output = []
            for i, d in enumerate(block):
                combined = combine_references([relation[i] for relation in per_reference])
                indexed = {m["id"]: m for m in d["markers"]}
                for name in IDENTITIES:
                    candidate_id = combined["fixed"].get(name)
                    marker = indexed[candidate_id] if candidate_id is not None else None
                    supported = [e for e in evidence[i][name] if e["candidate_id"] == candidate_id] if marker else []
                    if marker:
                        reason, status = "正反向区域对应通过，四身份一对一分配无歧义", "accepted"
                    elif not any(name in r["selected_identities"] for r in references):
                        reason, status = "本相机没有该点的合格四点几何身份参考", "no_reference"
                    elif not d["markers"]:
                        reason, status = "当前原图没有白点测量", "no_measurement"
                    elif name in combined["reference_conflicts"]:
                        reason, status = "前后独立参考给出的身份冲突", "reference_conflict"
                    elif name in combined["ambiguous"]:
                        reason, status = "存在多个同阶一对一匹配，身份未确定", "ambiguous"
                    else:
                        reason, status = "没有通过完整双向检查的对应", "correspondence_rejected"
                    center = marker["center_top"] if marker else [None, None]
                    output.append(dict(camera=camera, frame=d["frame"], source=d["source"], identity_id=name,
                                       identity_name=NAMES[name], point_number=NUMBERS[name], identified=marker is not None,
                                       status=status, reason=reason, candidate_id=candidate_id, x_top=center[0], y_top=center[1],
                                       measurement=marker, center_reliable=reliable_for_reference(marker) if marker else False,
                                       coordinate_source="image_measurement" if marker else None,
                                       evidence=supported, attempts=attempts[i][name], assignment=combined,
                                       observed_surface="upper", accuracy_verified=False))
            observations.extend(output)
            block_name = f"{camera}_{block[0]['frame']:06d}_{block[-1]['frame']:06d}"
            dump_new(run / f"block_{block_name}.json", output)
            print(json.dumps(dict(event="tracking", camera=camera, through=block[-1]["frame"],
                                  processed=len(observations), total=len(detections)*4,
                                  accepted=sum(o["identified"] for o in observations), jobs=job_number)), flush=True)
    observations.sort(key=lambda row: (row["frame"], row["camera"], NUMBERS[row["identity_id"]]))
    expected = {(c, f, name) for c in cameras for f in frames for name in IDENTITIES}
    actual = [(o["camera"], o["frame"], o["identity_id"]) for o in observations]
    if len(actual) != len(expected) or set(actual) != expected:
        raise RuntimeError("四点观测索引缺失或重复")
    if inventory(inputs, cameras, frames) != config["input_inventory"]:
        raise RuntimeError("运行期间原图清单发生改变")
    if {p.name: p.read_text(encoding="utf-8") for p in Path(__file__).resolve().parent.glob("*.py")} != config["program_sources"]:
        raise RuntimeError("识别期间程序源码发生改变")
    metadata = dict(tracking, cameras=cameras, frames=frames, input_root=str(inputs),
                    scan=scan_info, automatic_seeds_by_camera={c: len(roots[c]) for c in cameras},
                    automatic_seeds_by_identity={c: {name: sum(name in r["eligible_identities"] for r in roots[c]) for name in IDENTITIES} for c in cameras},
                    load_seconds=runner.load_seconds, gpu=runner.gpu_name,
                    image_cache=runner.image_cache.statistics(), wall_seconds=time.perf_counter()-started,
                    center_definition="原图白斑影像椭圆中心，未验证实体圆心投影误差")
    dump_new(run / "observations.json", observations)
    dump_new(run / "timings.json", timings)
    dump_new(run / "metadata.json", metadata)
    dump_new(run / "input_audit.json", audit.snapshot())
    complete = dict(status="complete", version="v5", observations=len(observations), jobs=job_number,
                    identified=sum(o["identified"] for o in observations),
                    by_identity={name: sum(o["identified"] for o in observations if o["identity_id"] == name) for name in IDENTITIES},
                    wall_seconds=time.perf_counter()-started, accuracy_verified=False)
    dump_new(run / "recognition_complete.json", complete)
    print(json.dumps(dict(event="recognition_complete", **complete)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--precision", choices=("fp32", "tf32", "bf16"), default="bf16")
    parser.add_argument("--first-frame", type=int)
    parser.add_argument("--last-frame", type=int)
    args = parser.parse_args()
    if (args.first_frame is None) != (args.last_frame is None):
        parser.error("首帧和末帧必须同时指定")
    main(args)
