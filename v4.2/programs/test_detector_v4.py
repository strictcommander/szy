"""用已知影像中心的合成原图检查 v4 候选检测；不读取任何历史结果。"""
import json
import math
import unittest

import cv2
import numpy as np

from detector_v4 import detect_markers, detect_with_diagnostics


def synthetic(center=(131.35, 120.65), axes=(10.0, 6.0), angle=0.35,
              patch="none", noise=0.0, blur=0.70, contrast=205.0, shape=(256, 256)):
    """高分辨率积分成像，中心不是整数像素，避免测试仅验证栅格画圆。"""
    scale = 6
    yy, xx = np.mgrid[:shape[0] * scale, :shape[1] * scale]
    xx = (xx + 0.5) / scale - 0.5
    yy = (yy + 0.5) / scale - 0.5
    background = np.full(xx.shape, 20.0, dtype=np.float32)
    if patch == "offcenter":
        background.fill(160.0)
        black = ((xx > center[0] - 13) & (xx < center[0] + 43)
                 & (yy > center[1] - 25) & (yy < center[1] + 22))
        background[black] = 20.0
    elif patch == "open":
        background.fill(160.0)
        # 黑色区域直接连到画面左边，不存在独立完整方框。
        background[(xx < center[0] + 23) & (yy > center[1] - 19)
                   & (yy < center[1] + 22)] = 20.0
    c, s = math.cos(angle), math.sin(angle)
    u = (xx - center[0]) * c + (yy - center[1]) * s
    v = -(xx - center[0]) * s + (yy - center[1]) * c
    foreground = (u / axes[0]) ** 2 + (v / axes[1]) ** 2 <= 1.0
    background[foreground] = 20.0 + contrast
    if blur:
        background = cv2.GaussianBlur(background, (0, 0), blur * scale)
    image = cv2.resize(background, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    if noise:
        image += np.random.default_rng(8123).normal(0, noise, shape).astype(np.float32)
    return np.rint(np.clip(image, 0, 255)).astype(np.uint8)


class DetectorTests(unittest.TestCase):
    def target(self, image, center, maximum_error=0.35):
        markers, diagnostic = detect_with_diagnostics(image)
        nearby = [m for m in markers if np.linalg.norm(np.asarray(m["center_top"]) - center) < 3]
        self.assertEqual(len(nearby), 1, diagnostic)
        marker = nearby[0]
        self.assertLess(np.linalg.norm(np.asarray(marker["center_top"]) - center), maximum_error)
        self.assertGreater(marker["contrast"], 0)
        self.assertTrue(np.isfinite(marker["center_uncertainty_px"]))
        return marker

    def test_subpixel_center_without_square(self):
        center = (131.35, 120.65)
        marker = self.target(synthetic(center=center), center)
        self.assertTrue(marker["center_reliable"])

    def test_open_black_region(self):
        center = (91.20, 135.70)
        self.target(synthetic(center=center, patch="open"), center)

    def test_white_not_at_black_patch_center(self):
        center = (131.35, 120.65)
        self.target(synthetic(center=center, patch="offcenter"), center)

    def test_oblique_small_white_region(self):
        center = (128.3, 123.6)
        marker = self.target(synthetic(center=center, axes=(15.0, 2.5), angle=1.0, blur=0.45), center, 0.50)
        self.assertFalse(marker["center_reliable"])

    def test_noisy_moderate_contrast(self):
        center = (125.2, 130.8)
        self.target(synthetic(center=center, noise=2.0, contrast=65, blur=0.8), center, 0.50)

    def test_noise_only_has_no_marker(self):
        rng = np.random.default_rng(3182)
        image = np.rint(np.clip(rng.normal(100, 3, (256, 256)), 0, 255)).astype(np.uint8)
        self.assertEqual(detect_markers(image), [])

    def test_constant_image_has_no_marker(self):
        self.assertEqual(detect_markers(np.full((128, 192), 100, np.uint8)), [])

    def test_reject_dark_spot(self):
        self.assertEqual(detect_markers(255 - synthetic()), [])

    def test_two_white_regions_not_merged(self):
        center_a, center_b = (88.3, 119.7), (153.2, 120.8)
        image = np.maximum(synthetic(center=center_a), synthetic(center=center_b))
        self.target(image, center_a)
        self.target(image, center_b)

    def test_input_unchanged_and_output_serializable(self):
        image = synthetic()
        before = image.copy()
        markers, diagnostic = detect_with_diagnostics(image)
        self.assertTrue(np.array_equal(image, before))
        json.dumps(dict(markers=markers, diagnostics=diagnostic), allow_nan=False)

    def test_wrong_dtype_fails(self):
        with self.assertRaises(ValueError):
            detect_markers(np.ones((100, 100), np.float32))


if __name__ == "__main__":
    unittest.main()
