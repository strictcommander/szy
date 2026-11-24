"""验证缓存与 v4 输入逐元素相同，并检查文件变化及容量边界。"""
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch

from image_preparation_v41 import ImagePreparationCache


def original_batch(entries, output_size):
    """原样保留 v4 的输入构造过程，作为独立对照。"""
    images = []
    for entry in entries:
        with Image.open(entry['path']) as image:
            image = image.convert('L').crop(entry['crop']).resize(
                output_size, Image.Resampling.LANCZOS)
            array = np.asarray(image, dtype=np.float32) / 255.
        images.append(torch.from_numpy(array).unsqueeze(0).expand(3, -1, -1).contiguous())
    return torch.stack(images).unsqueeze(0)


class TestRuntimeCache(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='v41_input_cache_')
        self.root = Path(self.directory.name)
        self.size = (64, 48)
        self.paths = []
        rng = np.random.default_rng(417)
        for index in range(5):
            path = self.root / f'frame_{index:06d}.bmp'
            data = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
            Image.fromarray(data).save(path)
            self.paths.append(path)
        self.cache = ImagePreparationCache(source_size=self.size,
                                          gray_limit_bytes=2 * 64 * 48,
                                          prepared_limit_bytes=2 * 32 * 24 * 3 * 4)

    def tearDown(self):
        self.cache.close()
        self.directory.cleanup()

    def entry(self, index=0, crop=(0, 0, 64, 48)):
        return dict(path=str(self.paths[index]), crop=list(crop))

    def test_exact_original_outputs_and_cache_hits(self):
        entries = [self.entry(0), self.entry(0, (7, 9, 51, 45))]
        expected = original_batch(entries, (32, 24))
        first = self.cache.prepare_batch(entries, (32, 24))
        second = self.cache.prepare_batch(entries, (32, 24))
        self.assertTrue(torch.equal(expected, first))
        self.assertTrue(torch.equal(expected, second))
        stats = self.cache.statistics()
        self.assertEqual(stats['prepared_hits'], 2)
        self.assertEqual(stats['gray_misses'], 1)
        self.assertEqual(stats['gray_hits'], 1)

    def test_batch_changes_cannot_modify_cache(self):
        entries = [self.entry()]
        expected = original_batch(entries, (32, 24))
        batch = self.cache.prepare_batch(entries, (32, 24))
        batch.fill_(-1)
        self.assertTrue(torch.equal(expected, self.cache.prepare_batch(entries, (32, 24))))

    def test_keys_include_crop_size_and_source(self):
        for entries, size in [([self.entry(0)], (32, 24)),
                              ([self.entry(0, (1, 1, 64, 48))], (32, 24)),
                              ([self.entry(0)], (16, 12)),
                              ([self.entry(1)], (16, 12))]:
            self.assertTrue(torch.equal(original_batch(entries, size),
                                        self.cache.prepare_batch(entries, size)))
        self.assertEqual(self.cache.statistics()['prepared_hits'], 0)

    def test_bounded_eviction_and_reload_are_exact(self):
        for index in range(5):
            entries = [self.entry(index)]
            self.assertTrue(torch.equal(original_batch(entries, (32, 24)),
                                        self.cache.prepare_batch(entries, (32, 24))))
            stats = self.cache.statistics()
            self.assertLessEqual(stats['gray_resident_bytes'], stats['gray_limit_bytes'])
            self.assertLessEqual(stats['prepared_resident_bytes'], stats['prepared_limit_bytes'])
        self.assertEqual(self.cache.statistics()['gray_evictions'], 3)
        self.assertEqual(self.cache.statistics()['prepared_evictions'], 3)
        self.assertTrue(torch.equal(original_batch([self.entry(0)], (32, 24)),
                                    self.cache.prepare_batch([self.entry(0)], (32, 24))))

    def test_changed_source_rejected_after_eviction(self):
        for index in range(5):
            self.cache.prepare_batch([self.entry(index)], (32, 24))
        path = self.paths[0]
        before = path.stat()
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
        with self.assertRaisesRegex(RuntimeError, '原图文件发生变化'):
            self.cache.prepare_batch([self.entry(0)], (32, 24))

    def test_changed_source_during_preparation_rejected(self):
        resize = Image.Image.resize
        path = self.paths[0]

        def change_file(image, *args, **kwargs):
            before = path.stat()
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
            return resize(image, *args, **kwargs)

        with mock.patch.object(Image.Image, 'resize', change_file):
            with self.assertRaisesRegex(RuntimeError, '原图文件发生变化'):
                self.cache.prepare_batch([self.entry(0)], (32, 24))

    def test_invalid_input_fails_without_result(self):
        for crop in [(-1, 0, 4, 4), (0, 0, 65, 48), (2, 2, 2, 4), (0., 0, 4, 4)]:
            with self.assertRaises(ValueError):
                self.cache.prepare_batch([self.entry(0, crop)], (32, 24))
        with self.assertRaises(ValueError):
            self.cache.prepare_batch([], (32, 24))
        with self.assertRaises(ValueError):
            self.cache.prepare_batch([self.entry(0)], (320, 240))
        path = self.root / 'wrong_size.bmp'
        Image.new('L', (10, 10)).save(path)
        with self.assertRaisesRegex(ValueError, '原图尺寸错误'):
            self.cache.prepare_batch([dict(path=str(path), crop=[0, 0, 4, 4])], (32, 24))


if __name__ == '__main__':
    unittest.main()
