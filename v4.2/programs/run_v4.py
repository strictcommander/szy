"""v4.2：保留对应与测量规则，省去无关模型输出和整组必失败的推理。"""
from __future__ import annotations

import runtime_environment

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from association_v4 import CONFIG as ASSOCIATION_CONFIG
from association_v4 import associate, ellipse_polygon, reference_queries, reliable_for_reference, seed_marker
from reference_policy_v42 import POLICY as REFERENCE_POLICY, select_reference


WINDOW_TARGETS = 6


def dump(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


def crop(point):
    left = max(0, min(3096, int(round(point[0])) - 500))
    top = max(0, min(2000, int(round(point[1])) - 500))
    return [left, top, left + 1000, top + 1000]


def entry(detection, box):
    return dict(camera=detection["camera"], frame=detection["frame"],
                path=detection["source"], crop=box)


def query_fits(marker, box):
    points = reference_queries(marker)
    low = np.asarray(box[:2]) - .5 + .5 * np.asarray([box[2]-box[0], box[3]-box[1]]) / 518
    high = np.asarray(box[:2]) - .5 + 517.5 * np.asarray([box[2]-box[0], box[3]-box[1]]) / 518
    return bool(np.all(points >= low) and np.all(points <= high))


def intersects_crop(marker, box):
    points = ellipse_polygon(marker)
    return bool(np.all(points.max(axis=0) >= box[:2]) and np.all(points.min(axis=0) < box[2:]))


def observation(detection, row, marker, reference, clip, reason, association=None):
    accepted = marker is not None
    raw = [row["x_top"], row["y_top"]] if row is not None else None
    center = marker["center_top"] if accepted else None
    confident = reliable_for_reference(marker) if accepted else False
    return dict(camera=detection["camera"], frame=detection["frame"], source=detection["source"],
                identified=accepted, x_top=float(center[0]) if accepted else None,
                y_top=float(center[1]) if accepted else None,
                raw_x_top=float(raw[0]) if raw is not None else None,
                raw_y_top=float(raw[1]) if raw is not None else None,
                visibility_logit=float(row["visibility_logit"]) if row is not None else None,
                ellipse_center_top=center, ellipse_axes_px=sorted(marker["ellipse_axes_px"], reverse=True) if accepted else None,
                ellipse_residual=float(marker["ellipse_residual"]) if accepted else None,
                verification_distance_px=math.dist(raw, center) if raw is not None and accepted else None,
                center_confidence=("可确认" if confident else "不确定") if accepted else "无法判断",
                center_uncertainty_px=marker.get("center_uncertainty_px") if accepted else None,
                measurement_quality=marker.get("measurement_quality") if accepted else None,
                measurement_method=marker.get("measurement_method") if accepted else None,
                candidate_id=marker["id"] if accepted else None,
                coordinate_source="image_measurement" if accepted else None,
                center_definition="原图白斑的影像椭圆中心；不等同实体圆心的透视投影",
                reason=reason, association=association,
                reference_frame=reference["detection"]["frame"] if reference else None,
                reference_camera=reference["detection"]["camera"] if reference else None,
                reference_kind=reference["kind"] if reference else None,
                reference_distance_frames=abs(detection["frame"]-reference["detection"]["frame"]) if reference else None,
                reference_max_frame_distance=reference["window_max_frame_distance"] if reference else None,
                reference_root_frame=reference["root_frame"] if reference else None,
                reference_propagation_hops=reference["propagation_hops"] if reference else None,
                identity_method="independent_geometry_checked" if detection["identity"].get("ok") else "mose3_region_correspondence",
                clip_id=clip)


def certain_rejection(detection):
    """只识别与模型输出无关的失败，不删除仍有机会的目标或竞争候选。"""
    if not detection["markers"]:
        return "本帧没有独立白点测量"
    if detection["identity"].get("ok") and seed_marker(detection) is None:
        return "当前独立身份无法唯一对应新白点测量"
    return None


def accepted_reference(detection, marker, reference):
    """记录参考来源和传播长度，选择规则与上一版本一致。"""
    independent = bool(detection["identity"].get("ok"))
    return dict(detection=detection, marker=marker,
        kind="independent_geometry" if independent else "previous_window_measurement",
        root_frame=detection["frame"] if independent else reference["root_frame"],
        propagation_hops=0 if independent else reference["propagation_hops"]+1)


def main(args):
    from scan_v4 import scan, discover, inventory
    from input_isolation import install_input_isolation

    started = time.perf_counter()
    input_root = args.input_root.resolve(strict=True)
    run = args.run_dir.resolve()
    task = Path(__file__).resolve().parents[1]
    if not run.is_relative_to(task) or run.is_relative_to(task / "programs") or run.is_relative_to(input_root):
        raise ValueError("运行记录必须位于当前 v4.2 的独立目录")
    if not 1 <= args.workers <= 16:
        raise ValueError("扫描工作进程数超出范围")
    cameras, frames = discover(input_root)
    if f"frame_{frames[0]:06d}-frame_{frames[-1]:06d}" not in run.name:
        raise ValueError("运行目录名必须包含实际输入帧范围")
    run.mkdir(parents=True, exist_ok=True)
    if (run / "observations.json").exists() or (run / "jobs").exists():
        raise FileExistsError("拒绝覆盖已有识别记录：" + str(run))
    audit = install_input_isolation(input_root, run / "input_audit.json")
    scan_reused = (run / "scan_complete.json").exists()
    if not scan_reused:
        config, scan_info = scan(input_root, run, args.workers)
    else:
        config = json.loads((run / "configuration.json").read_text(encoding="utf-8"))
        scan_info = json.loads((run / "scan_complete.json").read_text(encoding="utf-8"))
    if config.get("version") != "v4.2" or config["input_root"] != str(input_root):
        raise ValueError("扫描并非当前 v4.2 原图运行")
    if config.get("environment") != runtime_environment.VERSIONS:
        raise ValueError("扫描与识别使用了不同的图像依赖")
    if config["cameras"] != cameras or config["frames"] != frames:
        raise ValueError("扫描相机和帧范围不符")
    if config["input_inventory"] != inventory(input_root, cameras, frames):
        raise ValueError("扫描输入清单已发生改变")
    if config.get("detector_source") != Path(__file__).with_name("detector_v4.py").read_text(encoding="utf-8"):
        raise ValueError("扫描检测器与当前程序不符")
    if config.get("identity_source") != Path(__file__).with_name("identity_geometry.py").read_text(encoding="utf-8"):
        raise ValueError("扫描身份解析器与当前程序不符")
    detections = {}
    roots = {camera: [] for camera in cameras}
    for camera in cameras:
        for frame in frames:
            detection = json.loads((run / "detections" / f"{camera}_{frame:06d}.json").read_text(encoding="utf-8"))
            if (detection["camera"], detection["frame"]) != (camera, frame):
                raise ValueError("检测记录索引错误")
            expected = input_root / camera / f"frame_{frame:06d}.bmp"
            if Path(detection["source"]).resolve(strict=True) != expected.resolve(strict=True):
                raise ValueError("检测记录来源不是当前原图")
            detections[camera, frame] = detection
            marker = seed_marker(detection)
            if marker is not None and reliable_for_reference(marker) and query_fits(marker, [0, 0, 4096, 3000]) and query_fits(marker, crop(marker["center_top"])):
                roots[camera].append(dict(detection=detection, marker=marker, kind="independent_geometry",
                                          root_frame=frame, propagation_hops=0))
    root_records = [dict(camera=camera, frame=r["detection"]["frame"], candidate_id=r["marker"]["id"],
                         point=r["marker"]["center_top"]) for camera in cameras for r in roots[camera]]
    dump(run / "automatic_seeds.json", root_records)
    if not root_records:
        raise RuntimeError("全序列没有唯一且可测的自动右翼初始化；停止，不生成伪坐标")
    (run / "jobs").mkdir()
    dump(run / "tracking_configuration.json", dict(window_targets=WINDOW_TARGETS,
         association=ASSOCIATION_CONFIG, raw_model_coordinate_retained=True,
         formal_coordinate_source="independent_raw_image_measurement", reference_tree=False,
         retry_failed_targets=False, old_results_used=False, manual_seed=None,
         model_forward="correspondence_only_v4.2", all_failed_window_elision=True,
         mixed_window_target_members_not_pruned=True, reference_policy=REFERENCE_POLICY))
    from mose3_runtime_v4 import ModelRunner
    runner = ModelRunner()
    timings, observations = [], []
    job_number = 0
    skipped_windows = []

    def infer(entries, marker, purpose, camera):
        nonlocal job_number
        result = runner.infer(entries, reference_queries(marker), 0)
        result.update(purpose=purpose, job_number=job_number)
        job_id = f"{job_number:05d}_{purpose}"
        dump(run / "jobs" / f"{job_id}.json", result)
        timings.append(dict(result["timing"], purpose=purpose, camera=camera,
                            frames=[e["frame"] for e in entries], image_count=len(entries), clip_id=job_id))
        job_number += 1
        return result

    for camera in cameras:
        current = None
        for offset in range(0, len(frames), WINDOW_TARGETS):
            block = [detections[camera, f] for f in frames[offset:offset + WINDOW_TARGETS]]
            clip = f"{camera}_{block[0]['frame']:06d}_{block[-1]['frame']:06d}"
            reference = select_reference(block, current, roots[camera])
            if reference is None:
                output = [observation(d, None, None, None, clip, "本相机序列没有可靠的自动右翼身份") for d in block]
                observations.extend(output)
                dump(run / f"block_{clip}.json", output)
                print(json.dumps(dict(event="tracking", camera=camera, through=block[-1]["frame"],
                                      processed=len(observations), total=len(detections), accepted=0, jobs=job_number)), flush=True)
                continue
            reference = dict(reference, window_max_frame_distance=max(
                abs(reference["detection"]["frame"]-d["frame"]) for d in block))
            source, source_marker = reference["detection"], reference["marker"]
            impossible = [certain_rejection(detection) for detection in block]
            if all(reason is not None for reason in impossible) and any(d["markers"] for d in block):
                # 仅跳过整组必失败窗口；混合窗口一帧不删，保持跨帧注意力上下文。
                output = [observation(d, None, None, reference, clip, reason)
                          for d, reason in zip(block, impossible)]
                current = None
                skipped_windows.append(dict(clip_id=clip, camera=camera,
                    frames=[d["frame"] for d in block], reasons=impossible))
                observations.extend(output)
                dump(run / f"block_{clip}.json", output)
                print(json.dumps(dict(event="tracking", camera=camera, through=block[-1]["frame"],
                    processed=len(observations), total=len(detections), accepted=0, jobs=job_number,
                    skipped="all_targets_certainly_rejected"), ensure_ascii=False), flush=True)
                continue
            boxes, rows, reasons = {}, {}, {}
            coarse_targets = []
            for i, detection in enumerate(block):
                if not detection["markers"]:
                    reasons[i] = "本帧没有独立白点测量"
                    continue
                own = seed_marker(detection)
                if own is not None:
                    boxes[i] = crop(own["center_top"])
                else:
                    coarse_targets.append((i, detection))
            if coarse_targets:
                entries = [entry(source, [0, 0, 4096, 3000])] + [entry(d, [0, 0, 4096, 3000]) for _, d in coarse_targets]
                coarse = infer(entries, source_marker, "coarse", camera)
                for (i, detection), row in zip(coarse_targets, coarse["rows"][1:]):
                    rows[i] = row
                    point = [row["x_top"], row["y_top"]]
                    if not (0 <= point[0] < 4096 and 0 <= point[1] < 3000):
                        reasons[i] = "全图模型定位在原图外"
                        continue
                    box = crop(point)
                    if not any(intersects_crop(m, box) for m in detection["markers"]):
                        reasons[i] = "全图模型对应区域没有独立白点测量"
                        continue
                    boxes[i] = box
            eligible = sorted(boxes)
            associated = {}
            if eligible:
                entries = [entry(source, crop(source_marker["center_top"]))] + [entry(block[i], boxes[i]) for i in eligible]
                fine = infer(entries, source_marker, "region_correspondence", camera)
                for i, row in zip(eligible, fine["rows"][1:]):
                    rows[i] = row
                    marker, reason, diagnostic = associate(block[i], row)
                    reasons[i] = reason
                    associated[i] = (marker, diagnostic)
            output, next_references = [], []
            for i, detection in enumerate(block):
                marker, diagnostic = associated.get(i, (None, None))
                row = observation(detection, rows.get(i), marker, reference, clip, reasons[i], diagnostic)
                output.append(row)
                if marker is not None and reliable_for_reference(marker) and query_fits(marker, [0, 0, 4096, 3000]) and query_fits(marker, crop(marker["center_top"])):
                    next_references.append(accepted_reference(detection, marker, reference))
            # 仅保留上一窗最后一个可靠观测，失败窗口不生成参考，也不重复试跑。
            current = next_references[-1] if next_references else None
            observations.extend(output)
            dump(run / f"block_{clip}.json", output)
            print(json.dumps(dict(event="tracking", camera=camera, through=block[-1]["frame"],
                                  processed=len(observations), total=len(detections),
                                  accepted=sum(x["identified"] for x in output), jobs=job_number), ensure_ascii=False), flush=True)
    observations.sort(key=lambda row: (row["frame"], row["camera"]))
    expected = {(c, f) for c in cameras for f in frames}
    actual = [(o["camera"], o["frame"]) for o in observations]
    if len(actual) != len(expected) or set(actual) != expected:
        raise RuntimeError("识别观测缺失或重复")
    if inventory(input_root, cameras, frames) != config["input_inventory"]:
        raise RuntimeError("运行期间原图清单改变")
    metadata = dict(version="v4.2", input_root=str(input_root), frames=frames, cameras=cameras,
                    load_seconds=runner.load_seconds, gpu=runner.gpu_name,
                    image_preparation_cache=runner.image_cache.statistics(),
                    scan=scan_info, scan_root=str(run), scan_reused=scan_reused,
                    detection_process_seconds=sum(d["seconds"] for d in detections.values()),
                    automatic_seed_count=len(root_records), automatic_seeds_by_camera={c: len(roots[c]) for c in cameras},
                    processing_wall_seconds=time.perf_counter() - started,
                    manual_seed=None, old_results_used=False,
                    coordinate_system="原图左下角像素中心；x向右；y向上",
                    formal_coordinate_source="原图灰度边缘测得的白斑影像中心",
                    physical_circle_center_projection_certified=False,
                    association_configuration=ASSOCIATION_CONFIG,
                    model_forward="correspondence_only_v4.2",
                    skipped_all_failed_windows=skipped_windows,
                    mixed_window_target_members_not_pruned=True,
                    reference_policy=REFERENCE_POLICY,
                    non_equivalent_changes=["参考改为合格候选中最小最大时间跨度；原图独立参考可以来自后续帧",
                                            "整组必失败窗口省去模型计算，对应原始模型坐标留空"],
                    method="独立白点检测和几何初始化；合格参考最小最大时间跨度；MoSE3二维专用前向保留中心及边界关联；原图中心测量；无递归参考池、无失败重试、无插值")
    dump(run / "observations.json", observations)
    dump(run / "timings.json", timings)
    dump(run / "metadata.json", metadata)
    dump(run / "input_audit.json", audit.snapshot())
    complete = dict(status="complete", observations=len(observations),
                    identified=sum(o["identified"] for o in observations), jobs=job_number,
                    wall_seconds=time.perf_counter() - started)
    dump(run / "recognition_complete.json", complete)
    print(json.dumps(dict(event="recognition_complete", **complete), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args())
