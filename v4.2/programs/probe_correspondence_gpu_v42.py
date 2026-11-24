"""从当前原图自动选窗口，对比完整和二维专用前向的所有像素输出与耗时。"""
import runtime_environment

import argparse
import json
from pathlib import Path
import time

import torch

from input_isolation import install_input_isolation
from mose3_correspondence_v42 import forward_correspondence
from mose3_runtime_v4 import ModelRunner
from scan_v4 import discover


def save(path, content):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(content, stream, ensure_ascii=False, indent=2, allow_nan=False)


def evaluate(model, images, mode, query_frame_idx):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        output = (model(images, query_frame_idx=query_frame_idx) if mode == "full"
                  else forward_correspondence(model, images, query_frame_idx))
        torch.cuda.synchronize()
        seconds = time.perf_counter()-started
        peak = torch.cuda.max_memory_allocated()/1024**3
        # 逐像素比较，不能只比较最后抽取的十七个点。
        values = {key: output[key].detach().cpu().clone()
                  for key in ("tracks_pix_norm", "visibility_logits")}
        if any(not torch.isfinite(value).all().item() for value in values.values()):
            raise RuntimeError("GPU 对照产生非有限输出")
    del output
    return values, dict(mode=mode, seconds=seconds, peak_gpu_gib=peak)


def main(args):
    root = args.input_root.resolve(strict=True)
    project = Path(__file__).resolve().parents[1]
    cameras, frames = discover(root)
    output = args.output_root.resolve()
    if not output.is_relative_to(project / "tests"):
        raise ValueError("GPU 对照必须保存在当前版本 tests 内")
    output.mkdir(parents=True, exist_ok=True)
    test = output / (f"frame_{frames[0]:06d}-frame_{frames[-1]:06d}_gpu_pruning_{time.time_ns()}")
    test.mkdir()
    audit = install_input_isolation(root, test / "input_audit.json")
    if len(frames) < 7:
        raise RuntimeError("GPU 对照需至少七张原图，以覆盖生产最大窗口")
    # 这是数值等价测试；只按文件序号均匀取图，不检测或手选目标。
    selected = [frames[i*(len(frames)-1)//6] for i in range(7)]
    save(test / "selection.json", dict(cameras=cameras, frames=selected,
        old_results_used=False, selection="按文件序号均匀取七帧；局部测试使用图像中央固定千像素裁图"))
    runner = ModelRunner()
    records = []
    checks = 0
    # 同时覆盖两帧与最大生产窗口，覆盖全图和局部；不改变任一批次成员。
    case_index = 0
    for length in (2, 7):
        for region, box in (("full", [0, 0, 4096, 3000]), ("crop", [1548, 1000, 2548, 2000])):
            camera = cameras[case_index % len(cameras)]
            case_index += 1
            chosen_frames = [selected[0], selected[-1]] if length == 2 else selected
            entries = [dict(camera=camera, frame=f, path=str(root/camera/f"frame_{f:06d}.bmp"), crop=box)
                       for f in chosen_frames]
            images = runner.image_cache.prepare_batch(entries, (518, 518)).cuda()
            for query_frame_idx in (0, length-1):
                # 每种形状及参考位置单独预热，避免首次运行费用影响对比。
                for mode in ("full", "pruned"):
                    warmup, _ = evaluate(runner.model, images, mode, query_frame_idx)
                    del warmup
                for repeat in range(args.repeats):
                    order = ("full", "pruned") if repeat % 2 == 0 else ("pruned", "full")
                    results, timings = {}, {}
                    for mode in order:
                        results[mode], timings[mode] = evaluate(runner.model, images, mode, query_frame_idx)
                    comparisons = {}
                    for key in results["full"]:
                        left, right = results["full"][key], results["pruned"][key]
                        same = torch.equal(left, right)
                        comparisons[key] = dict(exact_equal=same, maximum_absolute_difference=float((left-right).abs().max()))
                        checks += 1
                    row = dict(camera=camera, region=region, image_count=length, repeat=repeat,
                               query_frame_idx=query_frame_idx, frames=chosen_frames,
                               comparisons=comparisons, timings=timings)
                    records.append(row)
                    save(test / f"case_{region}_{length}_query_{query_frame_idx}_{repeat}.json", row)
                    print(json.dumps(dict(event="gpu_pruning_case", **row), ensure_ascii=False), flush=True)
                    if not all(item["exact_equal"] for item in comparisons.values()):
                        raise RuntimeError("二维专用前向与完整模型输出不完全相同，停止发布")
                    del results
            del images
    save(test / "input_audit.json", audit.snapshot())
    summary = dict(status="complete", checks_passed=checks, checks_failed=0,
                   gpu=runner.gpu_name, records=records, old_results_used=False,
                   accuracy_verified=False, output=str(test))
    save(test / "gpu_pruning_complete.json", summary)
    print(json.dumps(dict(event="gpu_pruning_complete", output=str(test),
                         checks_passed=checks, checks_failed=0), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2, choices=range(1, 5))
    main(parser.parse_args())
