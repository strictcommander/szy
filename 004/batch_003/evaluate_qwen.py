import time
PROCESS_START = time.perf_counter()
import collections
import csv
import datetime
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import traceback

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
DEPLOY = ROOT.parent.parent / "qwen3-vl-8b"
TZ = datetime.timezone(datetime.timedelta(hours=8))
PILOT_COUNT = 5
SAME_POINT_MAX_DISTANCE_PIXELS = 1.0


def now():
    return datetime.datetime.now(TZ).isoformat(timespec="milliseconds")


def log(event, **data):
    print(json.dumps({"time": now(), "event": event, **data}, ensure_ascii=False), flush=True)


def write_json(name, data):
    with (ROOT / name).open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def describe(values):
    if not values:
        return None
    return {"mean": statistics.fmean(values), "median": statistics.median(values),
            "min": min(values), "max": max(values),
            "population_std": statistics.pstdev(values)}


started = now()
log("BATCH_STARTED", batch=ROOT.name, pilot_count=PILOT_COUNT,
    same_point_max_distance_pixels=SAME_POINT_MAX_DISTANCE_PIXELS)
try:
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    import_seconds = time.perf_counter() - PROCESS_START

    # 原样复用第一批输入文字；本阶段不读取图二参考坐标。
    protocol = json.loads((INPUT / "protocol_batch_001.json").read_text(encoding="utf-8"))
    assert protocol["settings"]["do_sample"] is False
    assert protocol["settings"]["max_new_tokens"] == 128
    assert protocol["settings"]["torch"] == torch.__version__
    assert protocol["settings"]["transformers"] == transformers.__version__
    assert protocol["settings"]["ground_truth_2_exposed_to_model"] is False
    images = {}
    for entry in protocol["images"]:
        path = INPUT / entry["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        with Image.open(path) as picture:
            assert picture.size == (entry["width"], entry["height"])
            images[entry["file"]] = picture.convert("RGB")
    width, height = images["2.jpg"].size
    messages = []
    for message in protocol["messages"]:
        content = []
        for item in message["content"]:
            if item["type"] == "text":
                content.append({"type": "text", "text": item["text"]})
            else:
                assert item["type"] == "image"
                content.append({"type": "image", "image": images[Path(item["path"]).name]})
        messages.append({"role": message["role"], "content": content})
    strategy = {"pilot_count": PILOT_COUNT,
                "same_point_definition": "maximum pairwise Euclidean distance in original image pixels <= 1",
                "same_point_max_distance_pixels": SAME_POINT_MAX_DISTANCE_PIXELS,
                "stable_target_trials": 20, "otherwise_target_trials": 50,
                "pilot_trials_included_in_total": True}
    settings = dict(protocol["settings"])
    settings["gpu"] = torch.cuda.get_device_name(0)
    write_json("qwen_input.json", {"batch": ROOT.name, "images": protocol["images"],
                                  "messages": protocol["messages"], "settings": settings,
                                  "known_reference": protocol["known_reference"], "strategy": strategy})
    log("MODEL_INPUT", messages=protocol["messages"], images=protocol["images"],
        settings=settings, strategy=strategy)

    load_start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(DEPLOY / "models/Qwen3-VL-8B-Instruct"), local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(DEPLOY / "models/Qwen3-VL-8B-Instruct"), dtype=torch.bfloat16,
        device_map="cuda:0", attn_implementation="sdpa", local_files_only=True,
    ).eval()
    torch.cuda.synchronize()
    loading_seconds = time.perf_counter() - load_start
    log("MODEL_LOADED", seconds=loading_seconds)

    trials = []
    decision = None
    target_count = None
    with (ROOT / "raw_trials.jsonl").open("x", encoding="utf-8") as raw_log:
        for trial_number in range(1, 51):
            # 每次重新预处理并调用 generate，不传入历史输出或上次缓存。
            torch.cuda.reset_peak_memory_stats()
            judgment_started = now()
            judgment_start = time.perf_counter()
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt").to(model.device)
            torch.cuda.synchronize()
            preprocessing_seconds = time.perf_counter() - judgment_start
            input_tokens = inputs["input_ids"].shape[-1]
            generation_start = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=128, do_sample=False)
            torch.cuda.synchronize()
            generation_seconds = time.perf_counter() - generation_start
            generated = output[:, input_tokens:]
            raw = processor.batch_decode(generated, skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)[0]
            judgment_seconds = time.perf_counter() - judgment_start
            timing = {"judgment_started": judgment_started, "judgment_finished": now(),
                      "preprocessing_seconds": preprocessing_seconds,
                      "generation_seconds": generation_seconds,
                      "model_judgment_seconds": judgment_seconds,
                      "input_tokens": input_tokens, "output_tokens": generated.shape[-1],
                      "gpu_max_memory_allocated_bytes": torch.cuda.max_memory_allocated()}
            log("TRIAL_RAW_OUTPUT", trial=trial_number, raw_text=raw, timing=timing)
            # 严格解析原始坐标，禁止格式修补或坐标修正。
            prediction = json.loads(raw)
            assert isinstance(prediction, dict) and isinstance(prediction.get("found"), bool), prediction
            if prediction["found"]:
                for axis in ("x", "y"):
                    assert type(prediction[axis]) in (int, float) and math.isfinite(prediction[axis]), prediction
                    assert 0 <= prediction[axis] <= 1, prediction
            else:
                assert prediction.get("x") is None and prediction.get("y") is None, prediction
            trial = {"trial": trial_number, "prediction": prediction, "raw_model_output": raw, "timing": timing}
            trials.append(trial)
            raw_log.write(json.dumps(trial, ensure_ascii=False, allow_nan=False) + "\n")
            raw_log.flush()
            del inputs, output, generated

            if trial_number == PILOT_COUNT:
                all_found = all(item["prediction"]["found"] for item in trials)
                points = [(item["prediction"]["x"] * width,
                           item["prediction"]["y"] * height)
                          for item in trials if item["prediction"]["found"]]
                max_distance = max(math.dist(a, b) for a, b in itertools.combinations(points, 2)) if all_found else None
                stable = all_found and max_distance <= SAME_POINT_MAX_DISTANCE_PIXELS
                target_count = 20 if stable else 50
                decision = {**strategy, "pilot_all_reported_found": all_found,
                            "pilot_max_pairwise_distance_pixels": max_distance,
                            "pilot_classified_same_point": stable,
                            "pilot_unique_coordinate_count": len(set(points)),
                            "selected_total_trials": target_count, "decision_time": now()}
                write_json("pilot_decision.json", decision)
                log("PILOT_DECISION", **decision)
            if target_count is not None and trial_number >= target_count:
                break

    predictions_finished = now()
    log("ALL_PREDICTIONS_FROZEN", trials=len(trials))
    # 所有预测保存后，才读取图二参考坐标并计算整批误差。
    truth_document = json.loads((INPUT / "2.json").read_text(encoding="utf-8"))
    truth_record = truth_document["images"][0]
    assert (truth_record["width"], truth_record["height"]) == (width, height)
    truth = truth_record["normalized_center_bottom_left"]
    valid = []
    for trial in trials:
        pred = trial["prediction"]
        if not pred["found"]:
            trial["metrics"] = None
            continue
        dx, dy = pred["x"] - truth["x"], pred["y"] - truth["y"]
        norm_distance = math.hypot(dx, dy)
        trial["metrics"] = {
            "signed_normalized_error": {"x": dx, "y": dy},
            "absolute_normalized_error": {"x": abs(dx), "y": abs(dy)},
            "axis_relative_error_percent": {"x": abs(dx) / abs(truth["x"]) * 100,
                                            "y": abs(dy) / abs(truth["y"]) * 100},
            "normalized_euclidean_distance": norm_distance,
            "relative_l2_error_percent": norm_distance / math.hypot(truth["x"], truth["y"]) * 100,
            "pixel_euclidean_distance": math.hypot(width * dx, height * dy),
            "pixel_axis_absolute_error": {"x": abs(width * dx), "y": abs(height * dy)},
            "image_diagonal_error_percent": math.hypot(width * dx, height * dy) / math.hypot(width, height) * 100,
        }
        trial["pixel_center_top_left"] = {"x": pred["x"] * width, "y": (1-pred["y"]) * height}
        valid.append(trial)
    counts = collections.Counter((t["prediction"]["x"], t["prediction"]["y"]) for t in valid)
    frequencies = [{"x": xy[0], "y": xy[1], "count": count}
                   for xy, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
    errors = [t["metrics"]["pixel_euclidean_distance"] for t in valid]
    summary = {
        "n_trials": len(trials), "n_model_reported_found": len(valid),
        "n_model_reported_not_found": len(trials)-len(valid),
        "unique_coordinate_count": len(counts), "coordinate_frequencies": frequencies,
        "coordinate_statistics": {axis: describe([t["prediction"][axis] for t in valid]) for axis in ["x", "y"]},
        "pixel_error_statistics": describe(errors),
        "pixel_error_rmse": math.sqrt(statistics.fmean(e*e for e in errors)) if errors else None,
        "relative_l2_error_percent_statistics": describe([t["metrics"]["relative_l2_error_percent"] for t in valid]),
        "axis_relative_error_percent_statistics": {
            axis: describe([t["metrics"]["axis_relative_error_percent"][axis] for t in valid]) for axis in ["x", "y"]},
        "judgment_seconds_statistics": describe([t["timing"]["model_judgment_seconds"] for t in trials]),
        "generation_seconds_statistics": describe([t["timing"]["generation_seconds"] for t in trials]),
        "total_judgment_seconds": sum(t["timing"]["model_judgment_seconds"] for t in trials),
        "within_pixel_radius_counts": {str(radius): sum(error <= radius for error in errors) for radius in [1, 3, 5, 10]},
        "standard_deviation_definition": "population standard deviation, ddof=0",
    }
    timing = {"timezone": "Asia/Singapore", "run_started": started,
              "predictions_finished": predictions_finished, "library_import_seconds": import_seconds,
              "model_loading_seconds_once": loading_seconds,
              "batch_wall_seconds_including_model_loading": time.perf_counter() - PROCESS_START,
              "model_loaded_once": True, "service_restore_and_plotting_excluded": True}
    answer = {"batch": ROOT.name, "status": "completed", "target": "前舱门舷窗中心",
              "experiment": {"mode": "repeat_batch_001_protocol", "history_shared_between_trials": False,
                             "model_loaded_once": True, "do_sample": False, "stopping_rule": decision},
              "image": {"file": "2.jpg", "width": width, "height": height},
              "coordinate_system": {"origin": "bottom_left", "x_direction": "right", "y_direction": "up",
                                    "range": [0, 1], "pixel_conversion": {"x_from_left": "x*width", "y_from_top": "(1-y)*height"}},
              "reference": {"source": "inputs/2.json", "normalized_center_bottom_left": truth,
                            "pixel_center_top_left_from_file": truth_record["pixel_center_top_left"],
                            "annotation_method": truth_document["localization"]},
              "known_reference_image_1": protocol["known_reference"], "model": settings,
              "pilot_decision": decision, "summary": summary, "timing": timing, "trials": trials,
              "metric_definitions": {
                  "axis_relative_error_percent": "abs(prediction-reference)/abs(reference)*100 per axis",
                  "relative_l2_error_percent": "norm(prediction-reference)/norm(reference)*100; origin dependent",
                  "pixel_euclidean_distance": "sqrt((width*dx)^2+(height*dy)^2)",
                  "pixel_error_rmse": "sqrt(mean(pixel_euclidean_distance^2))"},
              "evaluation": {"ground_truth_hidden_until_all_predictions_frozen": True,
                             "coordinate_correction_applied": False,
                             "note": "固定图片和确定性生成的重复输出只用于观察重复性，不代表对新图片的准确率；人工参考为近似标注。"},
              "source_sha256": {name: hashlib.sha256((INPUT/name).read_bytes()).hexdigest()
                                for name in ["1.jpg", "2.jpg", "1.json", "2.json", "protocol_batch_001.json"]}}
    write_json("answer.json", answer)
    fields = ["trial", "found", "x", "y", "x_relative_error_percent", "y_relative_error_percent",
              "pixel_error", "relative_l2_error_percent", "judgment_seconds", "generation_seconds",
              "input_tokens", "output_tokens", "judgment_started", "judgment_finished"]
    with (ROOT / "results.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for trial in trials:
            pred, tm, error = trial["prediction"], trial["timing"], trial["metrics"]
            writer.writerow({"trial": trial["trial"], "found": pred["found"], "x": pred["x"], "y": pred["y"],
                "x_relative_error_percent": error["axis_relative_error_percent"]["x"] if error else None,
                "y_relative_error_percent": error["axis_relative_error_percent"]["y"] if error else None,
                "pixel_error": error["pixel_euclidean_distance"] if error else None,
                "relative_l2_error_percent": error["relative_l2_error_percent"] if error else None,
                "judgment_seconds": tm["model_judgment_seconds"], "generation_seconds": tm["generation_seconds"],
                "input_tokens": tm["input_tokens"], "output_tokens": tm["output_tokens"],
                "judgment_started": tm["judgment_started"], "judgment_finished": tm["judgment_finished"]})
    log("BATCH_COMPLETED", pilot_decision=decision, summary=summary, timing=timing)
except BaseException as exc:
    log("BATCH_FAILED", error_type=type(exc).__name__, error=str(exc))
    traceback.print_exc()
    raise
