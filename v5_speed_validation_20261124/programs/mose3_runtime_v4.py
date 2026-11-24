"""四点共用一次稠密对应计算；支持显式选择FP32、TF32或BF16。"""
import math
import os
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_MODULE_LOADING"] = "LAZY"
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/em/szy/MoSE3/repo")
import numpy as np
import torch
from mose3.models.mose3 import MoSE3
from image_preparation_v41 import ImagePreparationCache
from mose3_correspondence_v42 import forward_correspondence


class ModelRunner:
    width = 518
    height = 518

    def __init__(self, precision="bf16"):
        if precision not in ("fp32", "tf32", "bf16"):
            raise ValueError("计算精度必须为fp32、tf32或bf16")
        self.precision = precision
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
        torch.backends.cudnn.allow_tf32 = precision == "tf32"
        if not torch.cuda.is_available():
            raise RuntimeError("GPU不可用")
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("GPU不支持BF16，停止测试")
        started = time.perf_counter()
        self.model = MoSE3.from_pretrained("/home/em/szy/MoSE3/weights", strict=True).float().eval().cuda()
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - started
        self.gpu_name = torch.cuda.get_device_name(0)
        self._marks = {}
        self.image_cache = ImagePreparationCache()

        def encoder_finished(module, args, output):
            torch.cuda.synchronize()
            self._marks["feature_end"] = time.perf_counter()

        self._encoder_hook = self.model.base.encoder.register_forward_hook(encoder_finished)
        decode = self.model._decode

        def timed_decode(*args, **kwargs):
            output = decode(*args, **kwargs)
            torch.cuda.synchronize()
            self._marks["joint_end"] = time.perf_counter()
            return output

        self.model._decode = timed_decode

    def infer(self, entries, query_points_top, query_frame_idx=0):
        wall_started = time.perf_counter()
        if not entries or not isinstance(query_frame_idx, int) or not 0 <= query_frame_idx < len(entries):
            raise ValueError("图像列表或参考帧索引错误")
        query = np.asarray(query_points_top, dtype=np.float64)
        if query.ndim != 2 or query.shape[1] != 2 or len(query) == 0 or not np.isfinite(query).all():
            raise ValueError("查询必须是有限的 N 乘 2 原图坐标")
        inputs = []
        for entry in entries:
            crop = list(entry["crop"])
            if len(crop) != 4 or any(type(x) is not int for x in crop):
                raise ValueError("裁图边界必须为四个整数")
            left, top, right, bottom = crop
            if not (0 <= left < right <= 4096 and 0 <= top < bottom <= 3000):
                raise ValueError("裁图边界超出原图")
            inputs.append(dict(camera=entry["camera"], frame=int(entry["frame"]),
                               path=str(entry["path"]), crop=crop))
        first = inputs[query_frame_idx]["crop"]
        scale = np.array([self.width / (first[2] - first[0]), self.height / (first[3] - first[1])])
        q = (query - first[:2] + .5) * scale - .5
        if np.any(q < 0) or np.any(q > [self.width - 1, self.height - 1]):
            raise ValueError("查询超出模型查询网格，拒绝外插")
        grid = torch.tensor((2 * q / [self.width - 1, self.height - 1] - 1)[None, None],
                            dtype=torch.float32, device="cuda")
        read_started = time.perf_counter()
        cpu = self.image_cache.prepare_batch(inputs, (self.width, self.height))
        read_seconds = time.perf_counter() - read_started
        transfer_started = time.perf_counter()
        imgs = cpu.cuda()
        torch.cuda.synchronize()
        transfer_seconds = time.perf_counter() - transfer_started
        torch.cuda.reset_peak_memory_stats()
        self._marks.clear()
        forward_started = time.perf_counter()
        with torch.inference_mode():
            # 与模型自带推理示例一致；输出头和原图圆心测量仍保持原精度。
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=self.precision == "bf16"):
                output = forward_correspondence(self.model, imgs, query_frame_idx=query_frame_idx)
            torch.cuda.synchronize()
            forward_finished = time.perf_counter()
            uv = torch.nn.functional.grid_sample(
                output["tracks_pix_norm"][0].permute(0, 3, 1, 2),
                grid.expand(len(inputs), -1, -1, -1), align_corners=True
            )[:, :, 0, :].permute(0, 2, 1)
            visibility = torch.nn.functional.grid_sample(
                output["visibility_logits"][0].unsqueeze(1),
                grid.expand(len(inputs), -1, -1, -1), align_corners=True
            )[:, 0, 0, :]
            center = torch.tensor([(self.width - 1) / 2, (self.height - 1) / 2], device="cuda")
            uv = (uv * (.5 * math.hypot(self.width, self.height)) + center).cpu().numpy()
            visibility = visibility.cpu().numpy()
        rows = []
        for entry, pixels, scores in zip(inputs, uv, visibility):
            box = entry["crop"]
            pixels = (pixels.astype(np.float64) + .5) * np.array(
                [(box[2] - box[0]) / self.width, (box[3] - box[1]) / self.height]) - .5 + box[:2]
            if not np.isfinite(pixels).all() or not np.isfinite(scores).all():
                raise RuntimeError("模型产生非有限输出")
            rows.append(dict(camera=entry["camera"], frame=entry["frame"],
                             x_top=float(pixels[0, 0]), y_top=float(pixels[0, 1]),
                             visibility_logit=float(scores[0]), point_tracks_top=pixels.tolist(),
                             point_visibility_logits=scores.astype(float).tolist()))
        feature_end, joint_end = self._marks["feature_end"], self._marks["joint_end"]
        if not forward_started <= feature_end <= joint_end <= forward_finished:
            raise RuntimeError("模型分步计时顺序不符")
        timing = dict(feature_seconds=feature_end - forward_started,
                      joint_seconds=joint_end - feature_end, head_seconds=forward_finished - joint_end,
                      total_seconds=forward_finished - forward_started,
                      read_seconds=read_seconds, transfer_seconds=transfer_seconds,
                      image_cache=self.image_cache.statistics(),
                      peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024 ** 3,
                      wall_seconds=time.perf_counter() - wall_started)
        timing["forward_mode"] = "correspondence_only_v4.2"
        timing["compute_precision"] = self.precision
        return dict(rows=rows, entries=inputs, query_points_top=query.tolist(),
                    query_frame_idx=query_frame_idx, timing=timing)
