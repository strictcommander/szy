"""缓存本轮原图和相同裁图的 CPU 输入，保持 v4 的逐像素处理顺序。"""
from collections import OrderedDict
import os
import stat

import numpy as np
from PIL import Image
import torch


class ImagePreparationCache:
    """仅用于单个模型执行器；缓存图像有界，文件属性记录覆盖本轮读过的原图。"""

    def __init__(self, source_size=(4096, 3000), gray_limit_bytes=128 * 1024 ** 2,
                 prepared_limit_bytes=256 * 1024 ** 2):
        self.source_size = tuple(source_size)
        if (len(self.source_size) != 2 or
                any(type(value) is not int or value <= 0 for value in self.source_size)):
            raise ValueError('原图尺寸必须为两个正整数')
        if type(gray_limit_bytes) is not int or gray_limit_bytes < np.prod(self.source_size):
            raise ValueError('灰度缓存容量至少应能容纳一张原图')
        if type(prepared_limit_bytes) is not int or prepared_limit_bytes <= 0:
            raise ValueError('模型输入缓存容量必须为正整数')
        self.gray_limit_bytes = gray_limit_bytes
        self.prepared_limit_bytes = prepared_limit_bytes
        self._gray = OrderedDict()
        self._prepared = OrderedDict()
        self._seen_files = {}
        self._gray_bytes = 0
        self._prepared_bytes = 0
        self._counts = dict(requests=0, gray_hits=0, gray_misses=0, prepared_hits=0,
                            prepared_misses=0, gray_evictions=0, prepared_evictions=0)

    @staticmethod
    def _attributes(info):
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('模型输入必须为普通文件')
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def _check_source(self, path):
        attributes = self._attributes(os.stat(path))
        previous = self._seen_files.get(path)
        if previous is not None and attributes != previous:
            raise RuntimeError('本轮原图文件发生变化，停止使用缓存：' + path)
        self._seen_files[path] = attributes
        return attributes

    def _get_gray(self, path, attributes):
        key = (path, attributes)
        if key in self._gray:
            self._counts['gray_hits'] += 1
            self._gray.move_to_end(key)
            return self._gray[key]
        self._counts['gray_misses'] += 1
        # 显式通过 Python 打开文件，保留原图输入审计；不读取任何既有识别结果。
        with open(path, 'rb') as stream:
            if self._attributes(os.fstat(stream.fileno())) != attributes:
                raise RuntimeError('打开原图时文件发生变化：' + path)
            with Image.open(stream) as image:
                if image.size != self.source_size:
                    raise ValueError('原图尺寸错误：' + path)
                gray = image.convert('L')
            if self._attributes(os.fstat(stream.fileno())) != attributes:
                gray.close()
                raise RuntimeError('读取原图时文件发生变化：' + path)
        try:
            self._check_source(path)
        except BaseException:
            gray.close()
            raise
        byte_count = gray.width * gray.height
        while self._gray_bytes + byte_count > self.gray_limit_bytes:
            _, discarded = self._gray.popitem(last=False)
            self._gray_bytes -= discarded.width * discarded.height
            discarded.close()
            self._counts['gray_evictions'] += 1
        self._gray[key] = gray
        self._gray_bytes += byte_count
        return gray

    def _prepare_one(self, entry, output_size):
        crop = tuple(entry['crop'])
        if len(crop) != 4 or any(type(value) is not int for value in crop):
            raise ValueError('裁图边界必须为四个整数')
        left, top, right, bottom = crop
        if not (0 <= left < right <= self.source_size[0] and
                0 <= top < bottom <= self.source_size[1]):
            raise ValueError('裁图边界超出原图')
        path = os.path.abspath(os.fspath(entry['path']))
        attributes = self._check_source(path)
        key = (path, attributes, crop, output_size)
        self._counts['requests'] += 1
        if key in self._prepared:
            self._counts['prepared_hits'] += 1
            self._prepared.move_to_end(key)
            return self._prepared[key]
        self._counts['prepared_misses'] += 1
        gray = self._get_gray(path, attributes)
        # 与 v4 相同：L 模式、原边界裁图、LANCZOS、float32 除以 255、三通道连续张量。
        with gray.crop(crop) as cropped:
            with cropped.resize(output_size, Image.Resampling.LANCZOS) as resized:
                array = np.asarray(resized, dtype=np.float32) / 255.
        tensor = torch.from_numpy(array).unsqueeze(0).expand(3, -1, -1).contiguous()
        self._check_source(path)
        byte_count = tensor.numel() * tensor.element_size()
        while self._prepared_bytes + byte_count > self.prepared_limit_bytes:
            _, discarded = self._prepared.popitem(last=False)
            self._prepared_bytes -= discarded.numel() * discarded.element_size()
            self._counts['prepared_evictions'] += 1
        self._prepared[key] = tensor
        self._prepared_bytes += byte_count
        return tensor

    def prepare_batch(self, entries, output_size=(518, 518)):
        output_size = tuple(output_size)
        if (len(output_size) != 2 or
                any(type(value) is not int or value <= 0 for value in output_size)):
            raise ValueError('模型输入尺寸必须为两个正整数')
        if output_size[0] * output_size[1] * 3 * 4 > self.prepared_limit_bytes:
            raise ValueError('模型输入缓存容量不足以容纳一个请求')
        if not entries:
            raise ValueError('模型输入图片列表不能为空')
        images = [self._prepare_one(entry, output_size) for entry in entries]
        # stack 与 v4 相同，创建独立批次；模型或调用方不会修改缓存中的张量。
        return torch.stack(images).unsqueeze(0)

    def statistics(self):
        return dict(self._counts, gray_resident_bytes=self._gray_bytes,
                    prepared_resident_bytes=self._prepared_bytes,
                    gray_limit_bytes=self.gray_limit_bytes,
                    prepared_limit_bytes=self.prepared_limit_bytes,
                    gray_entries=len(self._gray), prepared_entries=len(self._prepared),
                    source_files_seen=len(self._seen_files))

    def close(self):
        for image in self._gray.values():
            image.close()
        self._gray.clear()
        self._prepared.clear()
        self._gray_bytes = 0
        self._prepared_bytes = 0
