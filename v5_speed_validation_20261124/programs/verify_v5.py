"""独立核对四身份索引、模型证据、坐标换算、原图叠加与四视角。"""
import runtime_environment
import argparse
import csv
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
from common_v5 import IDENTITIES, NUMBERS, NAMES, WIDTH, HEIGHT, read_json, dump_new


def load_image(path, flag=cv2.IMREAD_COLOR):
    with Path(path).open("rb") as stream:
        image = cv2.imdecode(np.frombuffer(stream.read(), np.uint8), flag)
    if image is None:
        raise ValueError("图片无法解码："+str(path))
    return image


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def check_overlay(original, actual, rows, scale=1, header=0):
    """独立重建允许的编号像素，逐像素比较，不从导出模块导入绘图函数。"""
    expected = original.copy()
    for identity in IDENTITIES:
        row = rows[identity]
        if not row["identified"]:
            continue
        px = round((row["x_top"]+.5)*scale-.5)
        py = round((row["y_top"]+.5)*scale-.5)+header
        cv2.circle(expected, (px, py), 6 if scale == 1 else 4, (0,0,255), cv2.FILLED, lineType=cv2.LINE_8)
        x_text = max(2, min(expected.shape[1]-38, px+12))
        y_text = max(header+24, min(expected.shape[0]-4, py-10))
        cv2.putText(expected, str(NUMBERS[identity]), (x_text, y_text), cv2.FONT_HERSHEY_SIMPLEX,
                    1 if scale == 1 else .7, (0,0,255), 2, cv2.LINE_8)
    check(np.array_equal(expected, actual), "编号图像素与原图、正式坐标不一致")


def main(args):
    started = time.perf_counter()
    run = args.run_dir.resolve(strict=True)
    config, metadata = read_json(run/"configuration.json"), read_json(run/"metadata.json")
    rows = read_json(run/"observations.json")
    output = run/"artifacts"
    check(config["version"] == "v5" and metadata["fresh_start"] and not metadata["scan_reused"] and not metadata["old_results_used"], "运行来源不是从原图开始的v5")
    expected = {(camera, frame, identity) for camera in config["cameras"] for frame in config["frames"] for identity in IDENTITIES}
    keys = [(r["camera"], r["frame"], r["identity_id"]) for r in rows]
    check(len(keys) == len(expected) and set(keys) == expected, "四点观测集合缺失或重复")
    indexed = dict(zip(keys, rows))
    with (output/"四点坐标明细.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    check(len(csv_rows) == len(rows), "坐标CSV行数错误")
    occupied = set()
    jobs = {}
    for csv_row, row in zip(csv_rows, rows):
        check(csv_row["图片名"] == f"frame_{row['frame']:06d}.bmp" and csv_row["相机"] == row["camera"] and csv_row["物理身份"] == row["identity_id"], "CSV记录顺序或身份错误")
        check(int(csv_row["标记编号"]) == NUMBERS[row["identity_id"]] and csv_row["身份名称"] == NAMES[row["identity_id"]], "CSV编号名称错误")
        check(csv_row["状态"] == row["status"] and csv_row["原因"] == row["reason"] and csv_row["原图路径"] == row["source"], "CSV状态、原因或来源错误")
        check(int(csv_row["识别状态"]) == int(row["identified"]) and int(csv_row["中心可确认"]) == int(row["center_reliable"]), "CSV识别状态错误")
        check(json.loads(csv_row["参考帧"]) == [e["reference_frame"] for e in row["evidence"]], "CSV参考帧错误")
        check(json.loads(csv_row["原始模型坐标_左上"]) == [e["raw_center_top"] for e in row["evidence"]], "CSV模型原始点错误")
        if row["identified"]:
            check(float(csv_row["x_像素"]) == row["x_top"] and float(csv_row["y_像素"]) == HEIGHT-1-row["y_top"], "CSV左下坐标换算错误")
            check(float(csv_row["原图x_top"]) == row["x_top"] and float(csv_row["原图y_top"]) == row["y_top"], "CSV原图坐标错误")
            candidate = row["candidate_id"]
            key = row["camera"], row["frame"], candidate
            check(key not in occupied, "同一候选被两个身份占用")
            occupied.add(key)
            detection = read_json(run/"detections"/f"{row['camera']}_{row['frame']:06d}.json")
            measured = [m for m in detection["markers"] if m["id"] == candidate]
            check(len(measured) == 1 and measured[0] == row["measurement"], "正式测量不来自当前原图检测")
            check(measured[0]["center_top"] == [row["x_top"], row["y_top"]] and row["coordinate_source"] == "image_measurement", "正式坐标来源错误")
            check(str(candidate) == csv_row["候选编号"], "CSV候选编号错误")
            for field, key_name in (("中心测量不确定度_像素", "center_uncertainty_px"), ("测量方法", "measurement_method")):
                value = measured[0].get(key_name)
                check(csv_row[field] == ("" if value is None else str(value)), "CSV测量字段错误")
            check(bool(row["evidence"]), "接受点缺少双向模型证据")
            for evidence in row["evidence"]:
                for field in ("forward_job", "backward_job"):
                    job_id = evidence[field]
                    if job_id not in jobs:
                        jobs[job_id] = read_json(run/"jobs"/(job_id+".json"))
                    job = jobs[job_id]
                    check(job["query_frame_idx"] == (0 if field == "forward_job" else 1), "模型查询方向错误")
                    check(any(item["frame"] == row["frame"] and item["camera"] == row["camera"] for item in job["entries"]), "模型作业没有包含当前原图")
                checks = [b for a in row["attempts"] for b in a.get("backward", []) if b["backward_job"] == evidence["backward_job"] and b["candidate_id"] == candidate]
                check(len(checks) == 1 and checks[0]["valid"] and checks[0]["returned_candidates"] == [checks[0]["expected_candidate"]], "反向证据没有返回唯一来源标记")
        else:
            check(all(row[field] is None for field in ("x_top", "y_top", "candidate_id", "measurement")), "缺失点含伪坐标")
            check(all(csv_row[field] == "" for field in ("x_像素", "y_像素", "原图x_top", "原图y_top", "候选编号")), "CSV缺失坐标不为空")
    timings = read_json(run/"timings.json")
    with (output/"模型运行时间.csv").open(encoding="utf-8-sig", newline="") as stream:
        time_rows = list(csv.DictReader(stream))
    check(len(time_rows) == len(timings) and len({t["job_id"] for t in timings}) == len(timings), "模型耗时重复或缺失")
    for csv_row, timing in zip(time_rows, timings):
        check(csv_row["模型调用编号"] == timing["job_id"] and json.loads(csv_row["帧号"]) == timing["frames"], "计时作业索引错误")
        fields = {"特征提取_秒":"feature_seconds", "联合处理_秒":"joint_seconds", "输出头_秒":"head_seconds", "模型前向_秒":"total_seconds",
                  "读图_秒":"read_seconds", "传输_秒":"transfer_seconds", "本次历时_秒":"wall_seconds", "显存峰值_GiB":"peak_gpu_gib"}
        for name, field in fields.items():
            value = float(csv_row[name])
            check(math.isfinite(value) and value >= 0 and value == timing[field], "模型计时内容错误")
    cv2.setNumThreads(1)
    image_count = 0
    for frame in config["frames"]:
        mosaic = load_image(output/"四视角图"/f"frame_{frame:06d}_四视角.png")
        check(mosaic.shape == (1680, 2048, 3), "四视角尺寸错误")
        for index, camera in enumerate(config["cameras"]):
            grouped = {identity: indexed[camera, frame, identity] for identity in IDENTITIES}
            source = load_image(Path(config["input_root"])/camera/f"frame_{frame:06d}.bmp", cv2.IMREAD_GRAYSCALE)
            check(source.shape == (HEIGHT, WIDTH), "原图尺寸错误")
            image = load_image(output/"原图标记"/camera/f"frame_{frame:06d}.png")
            check(image.shape == (HEIGHT, WIDTH, 3), "编号原图尺寸错误")
            check_overlay(cv2.cvtColor(source, cv2.COLOR_GRAY2BGR), image, grouped)
            y, x = (index//2)*840, (index%2)*1024
            tile = mosaic[y:y+840, x:x+1024]
            base = np.zeros((840,1024,3), np.uint8)
            base[:90] = 32
            base[90:] = cv2.cvtColor(cv2.resize(source,(1024,750),interpolation=cv2.INTER_AREA),cv2.COLOR_GRAY2BGR)
            cv2.putText(base, f"{camera}  frame_{frame:06d}", (16,30),cv2.FONT_HERSHEY_SIMPLEX,.75,(255,255,255),1,cv2.LINE_8)
            label = "  ".join(f"{NUMBERS[n]}:{'OK' if grouped[n]['identified'] else 'NA'}" for n in IDENTITIES)
            cv2.putText(base,label,(16,66),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),1,cv2.LINE_8)
            check_overlay(base,tile,grouped,.25,90)
            image_count += 1
        image_count += 1
        print(json.dumps(dict(event="verify", frame=frame, checked_images=image_count)),flush=True)
    from scan_v5 import inventory
    check(inventory(Path(config["input_root"]),config["cameras"],config["frames"]) == config["input_inventory"], "原图属性发生改变")
    audit = read_json(run/"input_audit.json")
    check(not audit["denied"], "识别发生禁止的数据访问")
    expected_sources = {str(Path(config["input_root"])/c/f"frame_{f:06d}.bmp") for c in config["cameras"] for f in config["frames"]}
    scan_sources = set()
    for c in config["cameras"]:
        for f in config["frames"]:
            d=read_json(run/"detections"/f"{c}_{f:06d}.json")
            check(d["input_audit"]["source_opened"] and not d["input_audit"]["denied"], "原图扫描审计错误")
            scan_sources.add(d["source"])
    check(scan_sources == expected_sources, "扫描没有覆盖本轮全部原图")
    result = dict(status="complete", version="v5", passed=len(rows)+image_count+len(timings)+3, failed=0,
                  observations=len(rows), images=image_count, model_calls=len(timings),
                  accuracy_verified=False, wall_seconds=time.perf_counter()-started,
                  scope="文件、索引、双向证据记录、坐标换算和图像叠加一致性；不代表独立物理精度验证")
    dump_new(run/"verification_complete.json",result)
    print(json.dumps(dict(event="verification_complete",**result)),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-dir",type=Path,required=True)
    main(parser.parse_args())
