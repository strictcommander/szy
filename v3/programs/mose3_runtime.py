"""MoSE3全精度运行器：只执行给定图像和查询点，不判断目标身份。"""
import math
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_MODULE_LOADING"] = "LAZY"
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/em/szy/MoSE3/repo")
import numpy as np
from PIL import Image
import torch
from mose3.models.mose3 import MoSE3


class ModelRunner:
    """单进程只加载一次模型；调用方负责保存输入和原始输出。"""

    width = 518
    height = 518

    def __init__(self):
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if not torch.cuda.is_available():
            raise RuntimeError("GPU不可用")
        started = time.perf_counter()
        self.model = MoSE3.from_pretrained(
            "/home/em/szy/MoSE3/weights", strict=True
        ).float().eval().cuda()
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - started
        self.gpu_name = torch.cuda.get_device_name(0)
        self._marks = {}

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

    def infer(self, entries, query_top, query_frame_idx=0):
        """各图可用不同裁图；查询与输出均为各自原图左上角像素坐标。"""
        wall_started = time.perf_counter()
        if not entries or not isinstance(query_frame_idx, int):
            raise ValueError("图像列表为空或参考帧索引类型不符")
        if not 0 <= query_frame_idx < len(entries):
            raise ValueError("参考帧索引越界")
        if len(query_top) != 2 or not all(math.isfinite(float(x)) for x in query_top):
            raise ValueError("查询点必须是两个有限数值")
        inputs = []
        for entry in entries:
            crop = list(entry["crop"])
            if len(crop) != 4 or any(not isinstance(x, int) for x in crop):
                raise ValueError("裁图边界必须为四个整数")
            left, top, right, bottom = crop
            if not (0 <= left < right <= 4096 and 0 <= top < bottom <= 3000):
                raise ValueError("裁图边界超出4096乘3000原图")
            inputs.append(dict(camera=entry["camera"], frame=int(entry["frame"]),
                               path=str(entry["path"]), crop=crop))
        first = inputs[query_frame_idx]["crop"]
        qx = (float(query_top[0]) - first[0] + .5) * self.width / (first[2] - first[0]) - .5
        qy = (float(query_top[1]) - first[1] + .5) * self.height / (first[3] - first[1]) - .5
        if not (0 <= qx <= self.width - 1 and 0 <= qy <= self.height - 1):
            raise ValueError("查询点超出模型查询网格，拒绝外插")
        grid = torch.tensor([[[[2 * qx / (self.width - 1) - 1,
                               2 * qy / (self.height - 1) - 1]]]],
                            dtype=torch.float32, device="cuda")
        read_started = time.perf_counter()
        images = []
        for entry in inputs:
            with Image.open(entry["path"]) as image:
                if image.size != (4096, 3000):
                    raise ValueError("原图尺寸不符：" + entry["path"])
                resized = image.convert("L").crop(entry["crop"]).resize(
                    (self.width, self.height), Image.Resampling.LANCZOS
                )
                array = np.asarray(resized, dtype=np.float32) / 255.
            images.append(torch.from_numpy(array).unsqueeze(0).expand(3, -1, -1).contiguous())
        cpu = torch.stack(images).unsqueeze(0)
        read_seconds = time.perf_counter() - read_started
        transfer_started = time.perf_counter()
        imgs = cpu.cuda()
        torch.cuda.synchronize()
        transfer_seconds = time.perf_counter() - transfer_started
        torch.cuda.reset_peak_memory_stats()
        self._marks.clear()
        forward_started = time.perf_counter()
        with torch.inference_mode():
            output = self.model(imgs, query_frame_idx=query_frame_idx)
            torch.cuda.synchronize()
            forward_finished = time.perf_counter()
            uv = torch.nn.functional.grid_sample(
                output["tracks_pix_norm"][0].permute(0, 3, 1, 2),
                grid.expand(len(inputs), -1, -1, -1), align_corners=True
            )[:, :, 0, 0]
            visibility = torch.nn.functional.grid_sample(
                output["visibility_logits"][0].unsqueeze(1),
                grid.expand(len(inputs), -1, -1, -1), align_corners=True
            )[:, 0, 0, 0]
            center = torch.tensor([(self.width - 1) / 2, (self.height - 1) / 2], device="cuda")
            uv = (uv * (.5 * math.hypot(self.width, self.height)) + center).cpu().numpy()
            visibility = visibility.cpu().numpy()
        rows = []
        for entry, pixel, score in zip(inputs, uv, visibility):
            crop = entry["crop"]
            x = (float(pixel[0]) + .5) * (crop[2] - crop[0]) / self.width - .5 + crop[0]
            y = (float(pixel[1]) + .5) * (crop[3] - crop[1]) / self.height - .5 + crop[1]
            score = float(score)
            if not all(math.isfinite(v) for v in [x, y, score]):
                raise RuntimeError("模型产生非有限输出")
            rows.append(dict(camera=entry["camera"], frame=entry["frame"],
                             x_top=x, y_top=y, visibility_logit=score))
        feature_end = self._marks["feature_end"]
        joint_end = self._marks["joint_end"]
        if not forward_started <= feature_end <= joint_end <= forward_finished:
            raise RuntimeError("模型分步计时顺序不符")
        timing = dict(feature_seconds=feature_end - forward_started,
                      joint_seconds=joint_end - feature_end,
                      head_seconds=forward_finished - joint_end,
                      total_seconds=forward_finished - forward_started,
                      read_seconds=read_seconds, transfer_seconds=transfer_seconds,
                      peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024 ** 3,
                      wall_seconds=time.perf_counter() - wall_started)
        return dict(rows=rows, timing=timing, entries=inputs,
                    query_top=[float(x) for x in query_top], query_frame_idx=query_frame_idx)
