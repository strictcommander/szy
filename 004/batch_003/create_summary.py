from pathlib import Path
import collections
import csv
import hashlib
import itertools
import json
import math
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
answer = json.loads((ROOT / "answer.json").read_text(encoding="utf-8"))
summary, timing, decision = answer["summary"], answer["timing"], answer["pilot_decision"]
trials = answer["trials"]
valid = [trial for trial in trials if trial["prediction"]["found"]]
assert valid, "本批没有有效预测坐标，不能绘制坐标点"
width, height = answer["image"]["width"], answer["image"]["height"]
ref = answer["reference"]["normalized_center_bottom_left"]
xs = [trial["prediction"]["x"] for trial in valid]
ys = [trial["prediction"]["y"] for trial in valid]
pixels = [(x*width, y*height) for x, y in zip(xs, ys)]
spread = max((math.dist(a, b) for a, b in itertools.combinations(pixels, 2)), default=0.0)
mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
bias_x, bias_y = (mean_x-ref["x"])*width, (mean_y-ref["y"])*height
analysis = {
    "mean_normalized_prediction": {"x": mean_x, "y": mean_y},
    "mean_pixel_bias_bottom_left": {"x": bias_x, "y": bias_y},
    "distance_of_mean_prediction_from_reference_pixels": math.hypot(bias_x, bias_y),
    "all_prediction_max_pairwise_distance_pixels": spread,
    "unique_coordinates": summary["unique_coordinate_count"],
    "all_coordinates_identical": summary["unique_coordinate_count"] == 1,
    "conclusion": "20次预测完全重合，但均没有正确定位舷窗；重复一致不等于定位准确。",
    "interpretation_scope": "相同图片、相同提示和确定性解码的重复性实验，不能据此估计新图片准确率。",
}
assert summary["n_trials"] == 20 and summary["unique_coordinate_count"] == 1
font_path = Path("C:/Windows/Fonts/msyh.ttc")
assert font_path.is_file()
font_manager.fontManager.addfont(str(font_path))
font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
blue, red = "#0072B2", "#C62828"
with Image.open(ROOT / "inputs/2.jpg") as image:
    photo = image.convert("RGB")
assert photo.size == (width, height)

with plt.rc_context({"font.family": font_name, "font.size": 11,
                     "axes.unicode_minus": False, "figure.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False}):
    fig, axes = plt.subplots(2, 2, figsize=(15, 11.7), layout="constrained")
    fig.suptitle(
        "Qwen3-VL-8B 重复定位误差汇总 | batch_003\n"
        f"共 {summary['n_trials']} 次，{summary['unique_coordinate_count']} 个不同坐标；中心距离均值 {summary['pixel_error_statistics']['mean']:.2f} px，标准差 {summary['pixel_error_statistics']['population_std']:.2f} px\n"
        f"判断平均 {summary['judgment_seconds_statistics']['mean']:.3f} 秒，总计 {summary['total_judgment_seconds']:.3f} 秒；所有预测均显示在本图",
        fontsize=15, linespacing=1.5,
    )

    ax = axes[0, 0]
    ax.imshow(photo, extent=(0, width, height, 0), interpolation="nearest")
    ax.scatter([ref["x"]*width], [(1-ref["y"])*height], marker="o", s=120,
               facecolors="none", edgecolors=blue, linewidths=2.4, label="2.json 人工参考", zorder=5)
    ax.scatter([x*width for x in xs], [(1-y)*height for y in ys], marker="x", s=100,
               color=red, linewidths=2.2, label=f"全部 {len(valid)} 次预测（重合）", zorder=6)
    ax.annotate(f"{len(valid)} 次重合", xy=(mean_x*width, (1-mean_y)*height),
                xytext=(-25, 35), textcoords="offset points", ha="center", color=red,
                arrowprops={"arrowstyle": "-", "color": red},
                bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.95})
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_xticks(np.linspace(0, width, 5))
    ax.set_yticks(np.linspace(height, 0, 5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value/width:.2f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{1-value/height:.2f}"))
    ax.set_xlabel("归一化 x（向右）")
    ax.set_ylabel("归一化 y（向上）")
    ax.set_title("A | 图二上的全部预测位置", loc="left", pad=12)
    ax.legend(loc="upper left", fontsize=10, framealpha=0.97)

    ax = axes[0, 1]
    ax.scatter(xs, ys, marker="x", s=120, color=red, linewidths=2.2,
               label=f"模型输出，共 {len(valid)} 次", zorder=5)
    ax.scatter([ref["x"]], [ref["y"]], marker="o", s=140, facecolors="none",
               edgecolors=blue, linewidths=2.4, label="人工参考", zorder=6)
    ax.annotate("", xy=(mean_x, mean_y), xytext=(ref["x"], ref["y"]),
                arrowprops={"arrowstyle": "->", "linestyle": "--", "color": "#444444"})
    ax.annotate(f"{len(valid)} 次完全重合\n({mean_x:.6f}, {mean_y:.6f})", xy=(mean_x, mean_y),
                xytext=(0, 18), textcoords="offset points", ha="center", fontsize=11, color=red)
    ax.annotate(f"{math.hypot(bias_x,bias_y):.2f} px", xy=((mean_x+ref["x"])/2, (mean_y+ref["y"])/2),
                xytext=(0, -24), textcoords="offset points", ha="center",
                bbox={"facecolor": "white", "edgecolor": "#cccccc"})
    ax.set_xlim(max(0, min(xs+[ref["x"]])-36/width), min(1, max(xs+[ref["x"]])+36/width))
    ax.set_ylim(max(0, min(ys+[ref["y"]])-36/height), min(1, max(ys+[ref["y"]])+36/height))
    ax.set_aspect(height/width)
    ax.set_xlabel("归一化 x（向右）")
    ax.set_ylabel("归一化 y（向上）")
    ax.set_title("B | 坐标放大对比（未添加抖动）", loc="left", pad=12)
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", fontsize=10)

    ids = [trial["trial"] for trial in trials]
    errors = [trial["metrics"]["pixel_euclidean_distance"] if trial["metrics"] else np.nan for trial in trials]
    ax = axes[1, 0]
    ax.plot(ids, errors, "o-", color=red, linewidth=1.5, markersize=5)
    ax.set_xlim(0.5, len(trials)+0.5)
    ax.set_ylim(0, max(value for value in errors if math.isfinite(value))*1.25)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    ax.set_xlabel("识别序号（包含前 5 次试跑）")
    ax.set_ylabel("距人工参考的中心距离（像素）")
    ax.set_title("C | 每一次的定位误差", loc="left", pad=12)
    ax.text(0.98, 0.95,
            f"最小 = 最大 = {summary['pixel_error_statistics']['mean']:.2f} px\nRMSE = {summary['pixel_error_rmse']:.2f} px",
            transform=ax.transAxes, ha="right", va="top", fontsize=11)
    ax.grid(alpha=0.2)

    ax = axes[1, 1]
    latencies = [trial["timing"]["model_judgment_seconds"] for trial in trials]
    ax.plot(ids, latencies, "o-", color=blue, linewidth=1.5, markersize=5)
    ax.set_xlim(0.5, len(trials)+0.5)
    ax.set_ylim(0, max(latencies)*1.2)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    ax.set_xlabel("识别序号")
    ax.set_ylabel("判断耗时（秒，不含模型加载）")
    ax.set_title("D | 每一次的判断耗时", loc="left", pad=12)
    ax.text(0.98, 0.95,
            f"平均 {statistics.fmean(latencies):.3f} s\n范围 {min(latencies):.3f}～{max(latencies):.3f} s",
            transform=ax.transAxes, ha="right", va="top", fontsize=11)
    ax.grid(alpha=0.2)
    fig.supxlabel(
        f"试跑 5 次最大间距 {decision['pilot_max_pairwise_distance_pixels']:.2f} px，按 ≤1 px 规则累计到 {len(trials)} 次；同点重合不做视觉位移。\n"
        f"平均相对误差：x {summary['axis_relative_error_percent_statistics']['x']['mean']:.3f}%，y {summary['axis_relative_error_percent_statistics']['y']['mean']:.3f}%，二维 L2 {summary['relative_l2_error_percent_statistics']['mean']:.3f}%；距离参考 ≤5 px：{summary['within_pixel_radius_counts']['5']}/{len(trials)}。\n"
        "左下角原点，x 向右、y 向上；固定输入及确定性生成，重复一致不等于定位准确。标准差按本批总体计算（ddof=0）。",
        fontsize=10,
    )
    output = ROOT / "summary.png"
    assert not output.exists()
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)

answer["error_analysis"] = analysis
answer["artifacts"] = {"summary_chart": "summary.png", "all_trials_csv": "results.csv",
                       "raw_trials": "raw_trials.jsonl", "qwen_log": "qwen_run.log",
                       "model_input": "qwen_input.json", "pilot_decision": "pilot_decision.json"}
(ROOT / "answer.json").write_text(json.dumps(answer, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")

report = f"""# batch_003：第一批规则下的重复定位

模型输入与 batch_001 的文字和两张图片完全一致，提供图一已知舷窗坐标，不提供图二参考坐标。
模型加载一次，每次重新调用 generate，不传入上次回答；沿用 BF16、SDPA、do_sample=False、max_new_tokens=128。

## 次数决策

先运行 5 次，最大两点间距为 {decision['pilot_max_pairwise_distance_pixels']:.6f} 像素。
预先声明的规则为：最大间距不超过 1 像素且五次都报告找到目标，累计到 20 次；否则累计到 50 次。
因此本批共完成 {summary['n_trials']} 次，包含前 5 次，不额外再加 20 次。

## 结果与误差

- {summary['n_model_reported_found']} 次报告找到目标，{summary['n_model_reported_not_found']} 次报告未找到。
- {summary['unique_coordinate_count']} 个不同坐标；{summary['n_trials']} 次均为 ({mean_x:.6f}, {mean_y:.6f})。
- 图二人工参考：({ref['x']:.6f}, {ref['y']:.6f})，以左下角为原点，x 向右、y 向上。
- 平均中心距离：{summary['pixel_error_statistics']['mean']:.6f} 像素。
- 最小/最大距离：{summary['pixel_error_statistics']['min']:.6f} / {summary['pixel_error_statistics']['max']:.6f} 像素。
- 本批中心距离标准差：{summary['pixel_error_statistics']['population_std']:.6f} 像素；RMSE：{summary['pixel_error_rmse']:.6f} 像素。
- 坐标均值相对参考偏移：x={bias_x:.6f} 像素、y={bias_y:.6f} 像素（左下角坐标；负 x 表示向左，正 y 表示向上）。
- 平均相对误差：x={summary['axis_relative_error_percent_statistics']['x']['mean']:.6f}%，y={summary['axis_relative_error_percent_statistics']['y']['mean']:.6f}%，二维 L2={summary['relative_l2_error_percent_statistics']['mean']:.6f}%。
- 距离参考不超过 1、3、5、10 像素的次数均为 0。

本批输出虽然完全一致，但持续偏离舷窗中心，因此没有正确定位目标。
固定输入和确定性生成下的零离散，只表示这一批输出重复，不表示模型对目标的定位可信，也不能推广到新图片。
人工参考是近似标注；归一化相对误差依赖坐标原点，因此同时报告原图像素距离。

## 计时

- 判断平均 {summary['judgment_seconds_statistics']['mean']:.6f} 秒，中位数 {summary['judgment_seconds_statistics']['median']:.6f} 秒。
- 判断最小/最大 {summary['judgment_seconds_statistics']['min']:.6f} / {summary['judgment_seconds_statistics']['max']:.6f} 秒。
- {len(trials)} 次判断合计 {summary['total_judgment_seconds']:.6f} 秒。
- 模型加载一次，耗时 {timing['model_loading_seconds_once']:.6f} 秒。
- 批次总耗时 {timing['batch_wall_seconds_including_model_loading']:.6f} 秒，含库导入及加载，不含服务恢复、传输和绘图。
- 时区：Asia/Singapore；开始 {timing['run_started']}，全部预测结束 {timing['predictions_finished']}。

## 文件

- summary.png：唯一汇总图片，显示全部预测位置、坐标放大、逐次误差与逐次计时，没有为每次另存图片。
- answer.json：全批原始预测、各次误差、统计量、停止决策和计时。
- results.csv：每次识别的数据表。
- qwen_run.log：完整输入、每次原始回答、计时、试跑决策和汇总日志。
- raw_trials.jsonl：在读取图二参考坐标前逐次保存的回答。
- pilot_decision.json：5 次试跑后的次数决策。
- qwen_input.json、inputs/：模型输入及本批输入快照。
- evaluate_qwen.py、run_batch.py、create_summary.py：推理、服务恢复和绘图代码。
- batch_lifecycle.log、service_restored.json：后台服务恢复记录。
"""
with (ROOT / "README.md").open("x", encoding="utf-8") as handle:
    handle.write(report)

# 核对原始回答、逐次指标、输入快照、计时和汇总之间的一致性。
assert len(trials) == decision["selected_total_trials"] == summary["n_trials"]
raw_trials = [json.loads(line) for line in (ROOT / "raw_trials.jsonl").read_text(encoding="utf-8").splitlines()]
assert len(raw_trials) == len(trials)
for original, trial in zip(raw_trials, trials):
    assert original["prediction"] == trial["prediction"] and original["timing"] == trial["timing"]
    assert json.loads(trial["raw_model_output"]) == trial["prediction"]
    p = trial["prediction"]
    actual_error = math.hypot((p["x"]-ref["x"])*width, (p["y"]-ref["y"])*height)
    assert math.isclose(actual_error, trial["metrics"]["pixel_euclidean_distance"], abs_tol=1e-10)
    assert 0 < trial["timing"]["generation_seconds"] <= trial["timing"]["model_judgment_seconds"]
assert math.isclose(statistics.fmean(errors), summary["pixel_error_statistics"]["mean"], abs_tol=1e-10)
with (ROOT / "results.csv").open(encoding="utf-8", newline="") as handle:
    assert len(list(csv.DictReader(handle))) == len(trials)
for name, digest in answer["source_sha256"].items():
    assert hashlib.sha256((ROOT / "inputs" / name).read_bytes()).hexdigest() == digest
    source = ROOT.parent / "batch_001/qwen_input.json" if name == "protocol_batch_001.json" else ROOT.parent / name
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
assert len(list(ROOT.glob("*.png"))) == 1
with Image.open(ROOT / "summary.png") as image:
    figure = {"width": image.width, "height": image.height, "mode": image.mode}
provenance = {"batch": ROOT.name, "source": "answer.json", "model_calls": len(trials),
              "all_predictions_plotted": True, "position_jitter_applied": False,
              "overlap_frequency_labels": summary["coordinate_frequencies"],
              "coordinate_origin": "bottom_left", "original_images_modified": False,
              "figure": figure, "error_standard_deviation_ddof": 0,
              "description": "一张图展示图二全部预测、重合次数、与人工参考的坐标差、逐次像素误差及判断耗时。"}
with (ROOT / "visualization_provenance.json").open("x", encoding="utf-8") as handle:
    json.dump(provenance, handle, ensure_ascii=False, indent=2)
print(json.dumps({"checks_passed": 6, "checks_failed": 0, "trials": len(trials),
                  "unique_coordinates": summary["unique_coordinate_count"],
                  "mean_pixel_error": summary["pixel_error_statistics"]["mean"], "figure": figure}))
