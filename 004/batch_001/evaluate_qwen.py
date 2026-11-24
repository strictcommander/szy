import time
PROCESS_START = time.perf_counter()
import datetime
import hashlib
import json
import math
from pathlib import Path
import traceback

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
DEPLOY = ROOT.parent.parent / "qwen3-vl-8b"
BATCH = ROOT.name
TZ = datetime.timezone(datetime.timedelta(hours=8))

def now():
    return datetime.datetime.now(TZ).isoformat(timespec="milliseconds")

def log(event, **data):
    print(json.dumps({"time": now(), "event": event, **data}, ensure_ascii=False), flush=True)

def write_json(name, value):
    with (ROOT / name).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")

started = now()
log("RUN_STARTED", batch=BATCH, timezone="Asia/Singapore")
try:
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    import_seconds = time.perf_counter() - PROCESS_START
    # 此处只读取图一坐标，图二参考值在预测落盘后才读取。
    reference = json.loads((INPUT / "1.json").read_text(encoding="utf-8"))["images"][0]
    known = reference["normalized_center_bottom_left"]
    paths = [INPUT / "1.jpg", INPUT / "2.jpg"]
    images = []
    sizes = []
    for path in paths:
        with Image.open(path) as picture:
            sizes.append(picture.size)
            images.append(picture.convert("RGB"))
    prompt1 = (
        "你将看到同一架飞机的两张不同视角原图。请找同一个物理点：前舱门上小型黑色圆形舷窗的中心。"
        "目标是舷窗中心，不是整个舱门的中心，也不是驾驶舱玻璃。"
        "所有坐标都按整张图片归一化到0到1；左下角为原点，x向右，y向上。"
        f"下面是参考图一1.jpg，尺寸{sizes[0][0]}×{sizes[0][1]}。"
        f"图一中这个舷窗中心的已知坐标为x={known['x']:.6f}，y={known['y']:.6f}。"
        "请利用已知点识别舷窗及其所在舱门的外观。"
    )
    prompt2 = (
        f"下面是待定位的图二2.jpg，尺寸{sizes[1][0]}×{sizes[1][1]}。"
        "请在图二找到上述同一舷窗中心，独立估计它在图二中的归一化坐标。"
        "再次注意：原点在整张图二的左下角，y向上，坐标均在0到1之间。"
        "如果确认找到了，只输出一个JSON对象，包含found:true以及数值x和y。"
        "如果无法确认，输出found:false且x、y为null。不要输出解释或Markdown代码块。"
    )
    messages = [{"role": "user", "content": [
        {"type": "text", "text": prompt1},
        {"type": "image", "image": images[0]},
        {"type": "text", "text": prompt2},
        {"type": "image", "image": images[1]},
    ]}]
    evidence = [{"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                 "width": size[0], "height": size[1]} for p, size in zip(paths, sizes)]
    logged_messages = [{"role": "user", "content": [
        {"type": "text", "text": prompt1},
        {"type": "image", "path": "inputs/1.jpg"},
        {"type": "text", "text": prompt2},
        {"type": "image", "path": "inputs/2.jpg"},
    ]}]
    settings = {"model": "Qwen/Qwen3-VL-8B-Instruct", "dtype": "bfloat16",
                "attn_implementation": "sdpa", "do_sample": False, "max_new_tokens": 128,
                "torch": torch.__version__, "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0), "ground_truth_2_exposed_to_model": False}
    write_json("qwen_input.json", {"batch": BATCH, "images": evidence, "messages": logged_messages,
                                 "settings": settings, "known_reference": reference})
    log("MODEL_INPUT", images=evidence, messages=logged_messages, settings=settings)
    load_start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(DEPLOY / "models/Qwen3-VL-8B-Instruct"), local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(DEPLOY / "models/Qwen3-VL-8B-Instruct"),
        dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa", local_files_only=True,
    ).eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    log("MODEL_LOADED", seconds=load_seconds)
    judgment_started = now()
    judgment_start = time.perf_counter()
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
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
    judgment_finished = now()
    timing = {"timezone": "Asia/Singapore", "run_started": started,
              "judgment_started": judgment_started, "judgment_finished": judgment_finished,
              "library_import_seconds": import_seconds, "model_loading_seconds": load_seconds,
              "preprocessing_seconds": preprocessing_seconds, "generation_seconds": generation_seconds,
              "model_judgment_seconds": judgment_seconds,
              "call_total_seconds_including_model_loading": time.perf_counter() - PROCESS_START,
              "input_tokens": input_tokens, "output_tokens": generated.shape[-1],
              "generation_output_tokens_per_second": generated.shape[-1] / generation_seconds,
              "gpu_max_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
              "gpu_max_memory_reserved_bytes": torch.cuda.max_memory_reserved()}
    log("MODEL_RAW_OUTPUT", text=raw, timing=timing)
    with (ROOT / "qwen_raw_answer.txt").open("x", encoding="utf-8") as handle:
        handle.write(raw + "\n")
    write_json("qwen_response.json", {"raw_text": raw, "timing": timing})
    # 严格解析原始回答，不修补、不翻转、不替换模型坐标。
    prediction = json.loads(raw)
    assert isinstance(prediction, dict) and isinstance(prediction.get("found"), bool), prediction
    if prediction["found"]:
        for axis in ("x", "y"):
            assert type(prediction[axis]) in (int, float) and math.isfinite(prediction[axis]), prediction
            assert 0 <= prediction[axis] <= 1, prediction
    else:
        assert prediction.get("x") is None and prediction.get("y") is None, prediction
    log("PREDICTION_FROZEN", prediction=prediction)
    # 在模型原始输出已保存后，才打开图二的人工参考坐标进行评价。
    ground_truth_document = json.loads((INPUT / "2.json").read_text(encoding="utf-8"))
    ground_truth = ground_truth_document["images"][0]
    assert (ground_truth["width"], ground_truth["height"]) == sizes[1]
    gt = ground_truth["normalized_center_bottom_left"]
    width, height = sizes[1]
    metrics = None
    predicted_pixel = None
    if prediction["found"]:
        dx, dy = prediction["x"] - gt["x"], prediction["y"] - gt["y"]
        norm_l2 = math.hypot(dx, dy)
        pixel_distance = math.hypot(dx * width, dy * height)
        predicted_pixel = {"x": prediction["x"] * width, "y": (1 - prediction["y"]) * height}
        metrics = {
            "signed_normalized_error": {"x": dx, "y": dy},
            "absolute_normalized_error": {"x": abs(dx), "y": abs(dy)},
            "axis_relative_error_percent": {"x": abs(dx) / abs(gt["x"]) * 100,
                                            "y": abs(dy) / abs(gt["y"]) * 100},
            "normalized_euclidean_distance": norm_l2,
            "normalized_rmse": norm_l2 / math.sqrt(2),
            "relative_l2_error_percent": norm_l2 / math.hypot(gt["x"], gt["y"]) * 100,
            "pixel_euclidean_distance": pixel_distance,
            "pixel_axis_absolute_error": {"x": abs(dx) * width, "y": abs(dy) * height},
            "image_diagonal_error_percent": pixel_distance / math.hypot(width, height) * 100,
            "image_axis_error_percent": {"x": abs(dx) * 100, "y": abs(dy) * 100},
        }
    answer = {"batch": BATCH, "status": "completed" if prediction["found"] else "not_found",
              "target": "前舱门舷窗中心", "image": {"file": "2.jpg", "width": width, "height": height},
              "coordinate_system": {"origin": "bottom_left", "x_direction": "right", "y_direction": "up",
                                    "range": [0, 1], "pixel_conversion": {"x_from_left": "x * width", "y_from_top": "(1-y) * height"}},
              "prediction": {"found": prediction["found"],
                             "normalized_center_bottom_left": {"x": prediction["x"], "y": prediction["y"]},
                             "pixel_center_top_left": predicted_pixel, "raw_model_output": raw},
              "reference": {"source": "inputs/2.json", "normalized_center_bottom_left": gt,
                            "pixel_center_top_left_from_file": ground_truth["pixel_center_top_left"],
                            "pixel_center_top_left_from_normalized": {"x": gt["x"] * width, "y": (1-gt["y"]) * height},
                            "annotation_method": ground_truth_document["localization"]},
              "metrics": metrics,
              "metric_definitions": {
                  "axis_relative_error_percent": "|prediction_axis-reference_axis| / |reference_axis| * 100",
                  "relative_l2_error_percent": "norm(prediction-reference) / norm(reference) * 100; depends on coordinate origin",
                  "pixel_euclidean_distance": "sqrt((width*dx)^2 + (height*dy)^2)",
                  "image_diagonal_error_percent": "pixel_distance / sqrt(width^2+height^2) * 100"},
              "timing": timing, "model": settings, "known_reference_image_1": reference,
              "evaluation": {"n_image_pairs": 1, "ground_truth_hidden_during_inference": True,
                             "prediction_postprocessing": "strict JSON parsing only; no coordinate correction",
                             "note": "2.json为人工目视参考；本结果是单次预测，不能据此推断模型总体定位准确率。"},
              "source_sha256": {name: hashlib.sha256((INPUT/name).read_bytes()).hexdigest()
                                for name in ["1.jpg", "2.jpg", "1.json", "2.json"]}}
    write_json("answer.json", answer)
    log("EVALUATION_COMPLETED", prediction=prediction, reference=gt, metrics=metrics, timing=timing)
except BaseException as exc:
    log("RUN_FAILED", error_type=type(exc).__name__, error=str(exc))
    traceback.print_exc()
    raise
