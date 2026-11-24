"""四点统一编号图、整图四视角和逐点坐标表；所有输出独占新建。"""
import runtime_environment
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
from common_v5 import IDENTITIES, NAMES, NUMBERS, WIDTH, HEIGHT, dump_new, read_json

DETAIL_HEADER = ["图片名", "相机", "标记编号", "物理身份", "身份名称", "识别状态", "状态", "x_像素", "y_像素",
                 "原图x_top", "原图y_top", "中心可确认", "候选编号", "原因", "参考帧", "原始模型坐标_左上",
                 "中心测量不确定度_像素", "测量方法", "原图路径"]
TIMING_HEADER = ["模型调用编号", "用途", "相机", "帧号", "图像数", "查询标记数", "特征提取_秒", "联合处理_秒",
                 "输出头_秒", "模型前向_秒", "读图_秒", "传输_秒", "本次历时_秒", "显存峰值_GiB"]


def validate_rows(rows, config):
    expected = {(c, f, identity) for c in config["cameras"] for f in config["frames"] for identity in IDENTITIES}
    actual, occupied = {}, set()
    for row in rows:
        key = row["camera"], row["frame"], row["identity_id"]
        if key not in expected or key in actual:
            raise ValueError("四点观测含额外或重复索引")
        if row["point_number"] != NUMBERS[key[2]] or row["identity_name"] != NAMES[key[2]]:
            raise ValueError("物理身份编号不一致")
        if Path(row["source"]).resolve(strict=True) != Path(config["input_root"])/key[0]/f"frame_{key[1]:06d}.bmp":
            raise ValueError("结果引用的原图不是本轮输入")
        if type(row["identified"]) is not bool:
            raise ValueError("识别状态必须是布尔值")
        if row["identified"]:
            x, y = row["x_top"], row["y_top"]
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y)) or not (0 <= x < WIDTH and 0 <= y < HEIGHT):
                raise ValueError("接受坐标非有限或超出原图")
            if row["measurement"]["center_top"] != [x, y] or row["candidate_id"] != row["measurement"]["id"]:
                raise ValueError("正式坐标不是当前白点测量中心")
            occupied_key = key[:2] + (row["candidate_id"],)
            if occupied_key in occupied:
                raise ValueError("同一白点被多个身份占用")
            occupied.add(occupied_key)
            if not row["evidence"] or any(e["candidate_id"] != row["candidate_id"] or not e["backward_job"] for e in row["evidence"]):
                raise ValueError("接受观测缺少双向证据")
        elif any(row[field] is not None for field in ("x_top", "y_top", "candidate_id", "measurement", "coordinate_source")):
            raise ValueError("未识别点不能带正式坐标或测量")
        actual[key] = row
    if set(actual) != expected:
        raise ValueError("四点观测索引不完整")
    return actual


def detail_row(row):
    measurement = row["measurement"] or {}
    return [f"frame_{row['frame']:06d}.bmp", row["camera"], row["point_number"], row["identity_id"], row["identity_name"],
            int(row["identified"]), row["status"], row["x_top"], HEIGHT-1-row["y_top"] if row["identified"] else None,
            row["x_top"], row["y_top"], int(row["center_reliable"]), row["candidate_id"], row["reason"],
            json.dumps([e["reference_frame"] for e in row["evidence"]]),
            json.dumps([e["raw_center_top"] for e in row["evidence"]]),
            measurement.get("center_uncertainty_px"), measurement.get("measurement_method"), row["source"]]


def read_gray(path):
    with Path(path).open("rb") as stream:
        image = cv2.imdecode(np.frombuffer(stream.read(), np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != (HEIGHT, WIDTH) or image.dtype != np.uint8:
        raise ValueError("原图格式不符合要求")
    return image


def write_png(path, image):
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("PNG编码失败")
    with Path(path).open("xb") as stream:
        stream.write(encoded.tobytes())


def draw_points(image, rows, scale=1, top_offset=0):
    for row in rows:
        if not row["identified"]:
            continue
        x = int(round((row["x_top"]+.5)*scale-.5))
        y = int(round((row["y_top"]+.5)*scale-.5)) + top_offset
        radius = 6 if scale == 1 else 4
        cv2.circle(image, (x, y), radius, (0, 0, 255), -1, cv2.LINE_8)
        tx = min(image.shape[1]-38, max(2, x+12))
        ty = min(image.shape[0]-4, max(top_offset+24, y-10))
        cv2.putText(image, str(row["point_number"]), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    1 if scale == 1 else .7, (0, 0, 255), 2, cv2.LINE_8)


def panel(gray, rows, camera, frame):
    image = np.zeros((840, 1024, 3), dtype=np.uint8)
    image[:90] = 32
    image[90:] = cv2.cvtColor(cv2.resize(gray, (1024, 750), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    cv2.putText(image, f"{camera}  frame_{frame:06d}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, .75, (255,255,255), 1, cv2.LINE_8)
    status = "  ".join(f"{r['point_number']}:{'OK' if r['identified'] else 'NA'}" for r in rows)
    cv2.putText(image, status, (16, 66), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 1, cv2.LINE_8)
    draw_points(image, rows, .25, 90)
    return image


def export_frame(frame, cameras, indexed, output):
    started = time.perf_counter()
    panels = []
    for camera in cameras:
        rows = [indexed[camera, frame, identity] for identity in IDENTITIES]
        gray = read_gray(rows[0]["source"])
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        draw_points(image, rows)
        write_png(output/"原图标记"/camera/f"frame_{frame:06d}.png", image)
        panels.append(panel(gray, rows, camera, frame))
    mosaic = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
    write_png(output/"四视角图"/f"frame_{frame:06d}_四视角.png", mosaic)
    return time.perf_counter()-started


def main(args):
    started = time.perf_counter()
    run = args.run_dir.resolve(strict=True)
    config = read_json(run/"configuration.json")
    complete = read_json(run/"recognition_complete.json")
    if complete["status"] != "complete" or config["version"] != "v5":
        raise ValueError("识别尚未完成")
    rows = read_json(run/"observations.json")
    indexed = validate_rows(rows, config)
    output = run/"artifacts"
    output.mkdir(exist_ok=False)
    for camera in config["cameras"]:
        (output/"原图标记"/camera).mkdir(parents=True)
    (output/"四视角图").mkdir()
    with (output/"四点坐标明细.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(DETAIL_HEADER)
        writer.writerows(detail_row(row) for row in rows)
    timings = read_json(run/"timings.json")
    with (output/"模型运行时间.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(TIMING_HEADER)
        for t in timings:
            writer.writerow([t["job_id"], t["purpose"], t["camera"], json.dumps(t["frames"]), t["image_count"], t["query_marker_count"],
                             t["feature_seconds"], t["joint_seconds"], t["head_seconds"], t["total_seconds"], t["read_seconds"],
                             t["transfer_seconds"], t["wall_seconds"], t["peak_gpu_gib"]])
    cv2.setNumThreads(1)
    cumulative = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(export_frame, f, config["cameras"], indexed, output) for f in config["frames"]]
        for number, future in enumerate(as_completed(futures), 1):
            cumulative += future.result()
            print(json.dumps(dict(event="export", completed=number, total=len(futures))), flush=True)
    manifest = dict(version="v5", cameras=config["cameras"], frames=config["frames"], identities=IDENTITIES,
                    identity_names=NAMES, point_numbers=NUMBERS, observations=len(rows),
                    original_images=len(config["cameras"])*len(config["frames"]), four_views=len(config["frames"]),
                    coordinate_system="左下角像素中心，x向右y向上；图像和x_top/y_top使用左上原点",
                    missing_coordinate="空字段，未插值或补点", accuracy_verified=False)
    dump_new(output/"结果说明.json", manifest)
    result = dict(status="complete", version="v5", output_dir=str(output), observations=len(rows),
                  files=len(list(output.rglob("*.png")))+3, wall_seconds=time.perf_counter()-started,
                  image_export_cumulative_thread_seconds=cumulative)
    dump_new(run/"export_complete.json", result)
    print(json.dumps(dict(event="export_complete", **result)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args())
