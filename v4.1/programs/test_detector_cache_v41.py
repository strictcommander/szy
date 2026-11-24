"""验证局部缓存只省重复计算，不改变候选、坐标、原图或原有诊断。"""
import math
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import detector_v4 as detector
from test_detector_v4 import synthetic


class DetectorCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def fit(self, shift=0.0):
        return (np.array([131.35 + shift, 120.65]), np.array([20.0, 12.0]),
                math.degrees(0.35), 0.0)

    def assert_profile_equal(self, first, second):
        self.assertEqual(first[1], second[1])
        if first[0] is None:
            self.assertIsNone(second[0])
            return
        self.assertEqual(first[0].keys(), second[0].keys())
        for key, value in first[0].items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(value, second[0][key])
            else:
                self.assertEqual(value, second[0][key])

    def test_complete_candidates_and_diagnostics_match_without_cache(self):
        scenes = [
            synthetic(),
            synthetic(center=(91.20, 135.70), patch="open"),
            synthetic(patch="offcenter"),
            synthetic(axes=(15.0, 2.5), angle=1.0, blur=0.45),
            synthetic(noise=2.0, contrast=65, blur=0.8),
            np.maximum(synthetic(center=(88.3, 119.7)), synthetic(center=(153.2, 120.8))),
            np.full((128, 192), 100, np.uint8),
            255 - synthetic(),
        ]
        for image in scenes:
            with self.subTest(shape=image.shape, sum=int(image.sum())):
                before = image.copy()
                expected = detector.detect_with_diagnostics(image, reuse_patches=False)
                performance = {}
                actual = detector.detect_with_diagnostics(image, performance=performance)
                self.assertEqual(expected, actual)
                np.testing.assert_array_equal(image, before)
                self.assertNotIn('patch_cache', actual[1])
                self.assertIn('patch_cache', performance)
                self.assertLessEqual(performance['patch_cache']['peak_array_bytes'], 32 * 1024 * 1024)

    def test_repeated_profile_uses_one_smoothing_without_coordinate_change(self):
        gray = synthetic()
        expected = detector._profile_edges(gray, self.fit())
        self.assertIsNone(expected[1])
        cache = detector._PatchCache(gray)
        with patch.object(detector.cv2, 'GaussianBlur', wraps=cv2.GaussianBlur) as blur:
            first = detector._profile_edges(gray, self.fit(), cache)
            second = detector._profile_edges(gray, self.fit(), cache)
            self.assertEqual(blur.call_count, 1)
        self.assert_profile_equal(expected, first)
        self.assert_profile_equal(expected, second)
        self.assertEqual(cache.hits, 1)
        self.assertEqual(cache.misses, 1)

    def test_same_patch_still_remeasures_different_profile(self):
        gray = synthetic()
        changed_fit = self.fit(shift=0.02)
        expected = detector._profile_edges(gray, changed_fit)
        self.assertIsNone(expected[1])
        cache = detector._PatchCache(gray)
        with patch.object(detector.cv2, 'GaussianBlur', wraps=cv2.GaussianBlur) as blur:
            detector._profile_edges(gray, self.fit(), cache)
            actual = detector._profile_edges(gray, changed_fit, cache)
            self.assertEqual(blur.call_count, 1)
        self.assert_profile_equal(expected, actual)

    def test_smoothing_parameter_is_part_of_cache_key(self):
        gray = synthetic(noise=1.0)
        bounds = (100, 90, 160, 150)
        cache = detector._PatchCache(gray)
        with patch.object(detector.cv2, 'GaussianBlur', wraps=cv2.GaussianBlur) as blur:
            first = cache.get(bounds, 0.60)
            changed = cache.get(bounds, 0.90)
            again = cache.get(bounds, 0.60)
            self.assertEqual(blur.call_count, 2)
        self.assertIs(first, again)
        self.assertFalse(np.array_equal(first[0], changed[0]))
        expected = detector._prepare_patch(gray, bounds, 0.90)
        np.testing.assert_array_equal(changed[0], expected[0])
        self.assertEqual(changed[1], expected[1])

    def test_eviction_and_oversized_patch_keep_exact_values(self):
        gray = synthetic(noise=1.0)
        bounds_a, bounds_b = (100, 100, 116, 116), (120, 120, 136, 136)
        cache = detector._PatchCache(gray, maximum_bytes=16 * 16 * 4)
        first = cache.get(bounds_a, 0.60)
        cache.get(bounds_b, 0.60)
        repeated = cache.get(bounds_a, 0.60)
        self.assertEqual(cache.evictions, 2)
        self.assertEqual(cache.hits, 0)
        np.testing.assert_array_equal(first[0], repeated[0])
        self.assertEqual(first[1], repeated[1])
        large_bounds = (100, 100, 117, 117)
        large = cache.get(large_bounds, 0.60)
        expected = detector._prepare_patch(gray, large_bounds, 0.60)
        np.testing.assert_array_equal(large[0], expected[0])
        self.assertEqual(large[1], expected[1])
        self.assertEqual(cache.oversized, 1)
        self.assertLessEqual(cache.peak_bytes, cache.maximum_bytes)
        self.assertEqual(len(cache.values), 1)

    def test_cached_array_cannot_be_overwritten(self):
        gray = synthetic()
        original = gray.copy()
        cache = detector._PatchCache(gray)
        bounds = (100, 90, 160, 150)
        value = cache.get(bounds, 0.60)
        expected = value[0].copy()
        with self.assertRaises(ValueError):
            value[0][0, 0] = 0
        np.testing.assert_array_equal(cache.get(bounds, 0.60)[0], expected)
        np.testing.assert_array_equal(gray, original)

    def test_cache_cannot_cross_image_objects(self):
        gray = synthetic()
        cache = detector._PatchCache(gray)
        detector._profile_edges(gray, self.fit(), cache)
        other = gray.copy()
        with self.assertRaisesRegex(ValueError, '另一张原图'):
            detector._profile_edges(other, self.fit(), cache)
        other.fill(50)
        own_cache = detector._PatchCache(other)
        self.assert_profile_equal(detector._profile_edges(other, self.fit()),
                                  detector._profile_edges(other, self.fit(), own_cache))
        self.assertEqual(own_cache.misses, 1)


if __name__ == '__main__':
    unittest.main()
