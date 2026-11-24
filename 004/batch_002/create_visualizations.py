from pathlib import Path
import csv
import hashlib
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
answer_path = ROOT / "answer.json"
answer = json.loads(answer_path.read_text(encoding="utf-8"))
assert answer["prediction"]["found"], "模型没有返回有效坐标，不能绘制预测标记"
pred = answer["prediction"]["normalized_center_bottom_left"]
ref = answer["reference"]["normalized_center_bottom_left"]
metrics = answer["metrics"]
timing = answer["timing"]
width, height = answer["image"]["width"], answer["image"]["height"]

with Image.open(ROOT / "inputs/2.jpg") as image:
    original = image.convert("RGB")
assert original.size == (width, height)
px, py = pred["x"] * width, (1 - pred["y"]) * height
rx, ry = ref["x"] * width, (1 - ref["y"]) * height

# 红叉直接使用模型原始坐标，不使用人工参考修正位置。
marked = original.copy()
draw = ImageDraw.Draw(marked)
radius, stroke = 9, 3
draw.line([(px-radius, py-radius), (px+radius, py+radius)], fill=(255, 0, 0), width=stroke)
draw.line([(px-radius, py+radius), (px+radius, py-radius)], fill=(255, 0, 0), width=stroke)
marked_path = ROOT / "2_qwen_red_cross.png"
with marked_path.open("xb") as handle:
    marked.save(handle, format="PNG")

# 检查标记区域之外的原图像素完全不变。
before, after = np.asarray(original), np.asarray(marked)
outside = np.ones((height, width), dtype=bool)
left, right = max(0, math.floor(px-radius-stroke)), min(width, math.ceil(px+radius+stroke)+1)
top, bottom = max(0, math.floor(py-radius-stroke)), min(height, math.ceil(py+radius+stroke)+1)
outside[top:bottom, left:right] = False
assert np.array_equal(before[outside], after[outside])

font_path = Path("C:/Windows/Fonts/msyh.ttc")
assert font_path.is_file(), "缺少指定的中文字体"
font_manager.fontManager.addfont(str(font_path))
font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
blue, red, violet = "#0072B2", "#C62828", "#7251A3"

with plt.rc_context({"font.family": font_name, "font.size": 11,
                     "axes.unicode_minus": False, "figure.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False}):
    fig, axes = plt.subplots(2, 2, figsize=(15, 11.2), layout="constrained")
    fig.suptitle(
        "Qwen3-VL-8B 单图定位对比 | batch_002\n"
        f"中心偏差 {metrics['pixel_euclidean_distance']:.2f} 像素；二维相对误差 {metrics['relative_l2_error_percent']:.2f}%\n"
        f"判断耗时 {timing['model_judgment_seconds']:.3f} 秒；调用总耗时（含加载）{timing['call_total_seconds_including_model_loading']:.3f} 秒",
        fontsize=15, linespacing=1.55,
    )

    def image_panel(ax, zoom=False):
        ax.imshow(original, extent=(0, width, height, 0), interpolation="nearest")
        ax.plot([px, rx], [py, ry], color="#333333", linestyle="--", linewidth=1.2, zorder=4)
        ax.scatter([rx], [ry], s=160 if zoom else 110, marker="o", facecolors="none",
                   edgecolors=blue, linewidths=2.3, label="2.json 人工参考", zorder=6)
        ax.scatter([px], [py], s=160 if zoom else 110, marker="x", color=red,
                   linewidths=2.4, label="Qwen 原始预测", zorder=7)
        if zoom:
            margin = 36
            ax.set_xlim(max(0, min(px, rx)-margin), min(width, max(px, rx)+margin))
            ax.set_ylim(min(height, max(py, ry)+margin), max(0, min(py, ry)-margin))
            ax.set_title("B | 两点附近的原图裁剪（局部放大）", loc="left", pad=12)
            ax.annotate(f"{metrics['pixel_euclidean_distance']:.2f} px",
                        xy=((px+rx)/2, (py+ry)/2), xytext=(0, 28), textcoords="offset points",
                        ha="center", color="#222222", fontsize=12,
                        bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.94, "pad": 3})
        else:
            ax.set_xlim(0, width)
            ax.set_ylim(height, 0)
            ax.set_title("A | 图二全图位置对比", loc="left", pad=12)
            ax.set_xticks(np.linspace(0, width, 5))
            ax.set_yticks(np.linspace(height, 0, 5))
            ax.legend(loc="upper left", fontsize=10, framealpha=0.97)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value/width:.3f}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{1-value/height:.3f}"))
        ax.set_xlabel("归一化 x（向右）")
        ax.set_ylabel("归一化 y（向上）")

    image_panel(axes[0, 0])
    image_panel(axes[0, 1], zoom=True)

    ax = axes[1, 0]
    pos = np.arange(2)
    truth = ax.bar(pos-0.18, [ref["x"], ref["y"]], width=0.34, color=blue, label="人工参考")
    predicted = ax.bar(pos+0.18, [pred["x"], pred["y"]], width=0.34, color=red,
                       hatch="//", edgecolor="white", label="Qwen 预测")
    for bar in list(truth) + list(predicted):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.018,
                f"{bar.get_height():.6f}", ha="center", va="bottom", fontsize=11)
    ax.set(xticks=pos, xticklabels=["x", "y"], ylim=(0, 1), ylabel="归一化坐标")
    ax.set_title("C | 坐标数值对比（纵轴从 0 开始）", loc="left", pad=12)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    ax = axes[1, 1]
    values = [metrics["axis_relative_error_percent"]["x"],
              metrics["axis_relative_error_percent"]["y"], metrics["relative_l2_error_percent"]]
    bars = ax.bar(["x 方向", "y 方向", "二维 L2"], values, color=violet, width=0.55)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, value+0.12, f"{value:.3f}%", ha="center", va="bottom")
    ax.set_ylim(0, max(values)*1.35)
    ax.set_ylabel("相对误差（%）")
    ax.set_title("D | 相对误差", loc="left", pad=12)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.supxlabel(
        "蓝圈为人工参考，红叉为模型原始预测；本次只提供图二，未提供任何已知点坐标。\n"
        "坐标以整图左下角为原点；相对误差 = |预测−参考| / |参考| × 100%；二维 L2 按向量范数计算，依赖坐标原点。\n"
        "图二参考坐标未提供给模型；人工参考为近似标注，本图仅评价这张图片的一次预测。",
        fontsize=10,
    )
    for name in ["comparison.png", "comparison.svg"]:
        path = ROOT / name
        assert not path.exists(), path
        fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)

with (ROOT / "comparison_data.csv").open("x", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["axis", "reference", "qwen_prediction", "signed_error", "absolute_error", "relative_error_percent", "pixel_absolute_error"])
    for axis in ["x", "y"]:
        writer.writerow([axis, ref[axis], pred[axis], metrics["signed_normalized_error"][axis],
                         metrics["absolute_normalized_error"][axis], metrics["axis_relative_error_percent"][axis],
                         metrics["pixel_axis_absolute_error"][axis]])

answer["diagnostics"] = {
    "experiment_mode": "single_image_no_reference",
    "reference_image_1_provided": False,
    "reference_coordinates_provided": False,
    "visual_assessment": "预测落在图中右下方翼尖附近，未落在前舱门舷窗上。",
    "localization_success": False,
    "coordinate_correction_applied": False,
}
# 仅在推理完成后比较两批结果，前一批数据不会进入本批模型输入。
previous = json.loads((ROOT.parent / "batch_001/answer.json").read_text(encoding="utf-8"))
assert previous["source_sha256"]["2.jpg"] == answer["source_sha256"]["2.jpg"]
answer["previous_batch_comparison"] = {
    "previous_batch": "batch_001",
    "previous_condition": "two_images_with_known_reference_coordinate",
    "current_condition": "single_image_no_reference",
    "same_query_image_sha256": answer["source_sha256"]["2.jpg"],
    "previous_pixel_error": previous["metrics"]["pixel_euclidean_distance"],
    "current_pixel_error": metrics["pixel_euclidean_distance"],
    "pixel_error_change": metrics["pixel_euclidean_distance"] - previous["metrics"]["pixel_euclidean_distance"],
    "previous_relative_l2_error_percent": previous["metrics"]["relative_l2_error_percent"],
    "current_relative_l2_error_percent": metrics["relative_l2_error_percent"],
    "previous_judgment_seconds": previous["timing"]["model_judgment_seconds"],
    "current_judgment_seconds": timing["model_judgment_seconds"],
    "note": "每种条件只运行一次；模型加载受缓存影响，总调用耗时不用于判断条件优劣。",
}
answer["artifacts"] = {"comparison_chart": "comparison.png", "comparison_vector": "comparison.svg",
                       "marked_query_image": "2_qwen_red_cross.png", "qwen_log": "qwen_run.log",
                       "raw_model_output": "qwen_raw_answer.txt", "model_input": "qwen_input.json",
                       "source_data": "comparison_data.csv", "input_snapshot": "inputs/"}
answer["visualization"] = {"red_cross_center_pixel_top_left": {"x": px, "y": py},
                            "red_cross_arm_half_length_pixels": radius, "red_cross_stroke_pixels": stroke,
                            "marked_image_dimensions": [width, height],
                            "pixels_outside_annotation_unchanged": True}
answer_path.write_text(json.dumps(answer, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")

report = f"""# batch_002：Qwen3-VL-8B 单图直接定位测试

本次仅向模型提供图二和目标名称，没有提供图一、图一坐标或图二参考坐标。图二参考坐标只在原始输出保存后用于评价。

| 项目 | x | y |
|---|---:|---:|
| Qwen 对图二的原始预测 | {pred['x']:.6f} | {pred['y']:.6f} |
| 2.json 人工参考 | {ref['x']:.6f} | {ref['y']:.6f} |
| 相对误差 | {metrics['axis_relative_error_percent']['x']:.4f}% | {metrics['axis_relative_error_percent']['y']:.4f}% |

坐标均以整图左下角为原点，x 向右，y 向上，并归一化到 0～1。

- 中心距离：{metrics['pixel_euclidean_distance']:.4f} 像素。
- 二维相对误差：{metrics['relative_l2_error_percent']:.4f}%，定义为坐标差向量长度除以参考坐标向量长度。
- 相对于整图对角线的距离：{metrics['image_diagonal_error_percent']:.4f}%。
- 判断耗时：{timing['model_judgment_seconds']:.6f} 秒，包含图片预处理、生成及解码，排除模型加载。
- 其中生成耗时：{timing['generation_seconds']:.6f} 秒，已同步显卡计时。
- 调用总耗时：{timing['call_total_seconds_including_model_loading']:.6f} 秒，包含库导入和模型加载，不含文件上传、作图和后台服务恢复。
- 判断开始：{timing['judgment_started']}。
- 判断结束：{timing['judgment_finished']}。
- 输入 {timing['input_tokens']} token，输出 {timing['output_tokens']} token。

本次未准确定位：预测落在图中右下方翼尖附近，未落在前舱门舷窗上。模型原始坐标没有修正。
人工参考本身是目视近似标注；相对坐标误差依赖原点，因此同时提供像素距离。单次结果不能代表模型总体准确率。

## 与 batch_001 对比

| 条件 | 中心距离（像素） | 二维相对误差 | 判断耗时（秒） |
|---|---:|---:|---:|
| batch_001：两图及图一坐标 | {previous['metrics']['pixel_euclidean_distance']:.4f} | {previous['metrics']['relative_l2_error_percent']:.4f}% | {previous['timing']['model_judgment_seconds']:.6f} |
| batch_002：仅图二 | {metrics['pixel_euclidean_distance']:.4f} | {metrics['relative_l2_error_percent']:.4f}% | {timing['model_judgment_seconds']:.6f} |

两批使用相同的图二、模型权重和生成设置，每种条件只运行一次。

## 文件说明

- answer.json：原始预测、参考值、误差、计时、模型配置和可视化说明。
- qwen_run.log：本次原生单图推理完整日志，含输入文字、图片校验值和原始回答。
- qwen_input.json：模型输入和运行参数；图二参考坐标未出现在输入中。
- qwen_raw_answer.txt、qwen_response.json：未经修正的回答及计时。
- comparison.png、comparison.svg：全图、局部放大、坐标和误差对比。
- 2_qwen_red_cross.png：图二原尺寸另存图，只在模型预测处画红叉，其余像素不变。
- comparison_data.csv：绘图使用的数据。
- inputs/：本批次两个输入文件快照（2.jpg、2.json）。
- evaluate_qwen.py、run_batch.py、create_visualizations.py：推理、服务恢复和绘图代码。
- batch_lifecycle.log、service_restored.json：后台模型服务恢复记录。

模型权重仍位于 /home/em/szy/qwen3-vl-8b/models/Qwen3-VL-8B-Instruct，本批次没有复制权重。
"""
with (ROOT / "README.md").open("x", encoding="utf-8") as handle:
    handle.write(report)

# 核对坐标、误差、原始输入和计时之间的一致性。
raw = json.loads((ROOT / "qwen_raw_answer.txt").read_text(encoding="utf-8"))
assert raw["x"] == pred["x"] and raw["y"] == pred["y"]
assert math.isclose(math.hypot((pred["x"]-ref["x"])*width, (pred["y"]-ref["y"])*height),
                    metrics["pixel_euclidean_distance"], abs_tol=1e-10)
assert 0 < timing["generation_seconds"] <= timing["model_judgment_seconds"] <= timing["call_total_seconds_including_model_loading"]
for name, expected in answer["source_sha256"].items():
    assert hashlib.sha256((ROOT / "inputs" / name).read_bytes()).hexdigest() == expected
    assert hashlib.sha256((ROOT.parent / name).read_bytes()).hexdigest() == expected
with Image.open(marked_path) as marked_check:
    assert marked_check.size == original.size

provenance = {"batch": ROOT.name, "source": "answer.json", "model_calls": 1,
              "original_images_modified": False, "coordinate_origin": "bottom_left",
              "annotation": answer["visualization"],
              "figure_description": "蓝圈显示2.json人工参考，红叉显示Qwen原始预测；四个面板给出全图、原图裁剪、坐标值及相对误差。"}
with (ROOT / "visualization_provenance.json").open("x", encoding="utf-8") as handle:
    json.dump(provenance, handle, ensure_ascii=False, indent=2)
print(json.dumps({"checks_passed": 6, "checks_failed": 0,
                  "prediction": pred, "reference": ref,
                  "pixel_error": metrics["pixel_euclidean_distance"],
                  "judgment_seconds": timing["model_judgment_seconds"]}, ensure_ascii=False))
