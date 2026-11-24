"""检查 v4.2 阈值融合的完整灰度范围及计时与识别结果的隔离。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import detector_v4 as detector
import identity_geometry as identity
from test_detector_v4 import synthetic


class ScanStagesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def test_all_gray_values_and_thresholds_match_original_binary(self):
        base = np.arange(256, dtype=np.uint8).reshape(16, 16)
        # 连续和非连续视图均覆盖每个灰度值，检查真正送入轮廓提取的图。
        for gray in (base, base[:, ::-1], base.T):
            before = gray.copy()
            seen = []

            def inspect_binary(binary, mode, method):
                threshold = len(seen)
                self.assertEqual(mode, cv2.RETR_TREE)
                self.assertEqual(method, cv2.CHAIN_APPROX_NONE)
                np.testing.assert_array_equal(binary, (gray < threshold).astype(np.uint8) * 255)
                self.assertEqual(binary.dtype, np.uint8)
                seen.append(threshold)
                return [], None

            with patch.dict(identity.CONFIG, thresholds=list(range(256))), \
                    patch.object(identity.cv2, 'findContours', side_effect=inspect_binary):
                self.assertEqual(identity.detect_markers(gray), [])
            self.assertEqual(seen, list(range(256)))
            np.testing.assert_array_equal(gray, before)

    def test_real_black_marker_records_match_original_threshold_expression(self):
        # 黑框轮廓面积约 44²；画布必须使其小于原检测规则的全图面积 1%。
        gray = np.full((512, 640), 190, np.uint8)
        self.assertGreater(44 * 44, identity.CONFIG['minimum_outer_area'])
        self.assertLess(44 * 44, gray.size * identity.CONFIG['maximum_outer_area_fraction'])
        for x, y, radius in ((75, 70, 12), (270, 80, 10), (105, 240, 9), (245, 240, 11)):
            cv2.rectangle(gray, (x - 22, y - 22), (x + 22, y + 22), 20, -1)
            cv2.circle(gray, (x, y), radius, 235, -1)
        gray = cv2.GaussianBlur(gray, (0, 0), 0.6)
        before = gray.copy()
        cv2.setRNGSeed(0)
        actual = identity.detect_markers(gray)

        def original_threshold(image, threshold, operation):
            self.assertEqual(operation, cv2.CMP_LT)
            return (image < threshold).astype(np.uint8) * 255

        cv2.setRNGSeed(0)
        with patch.object(identity.cv2, 'compare', side_effect=original_threshold):
            expected = identity.detect_markers(gray)
        self.assertGreaterEqual(len(actual), 4)
        self.assertEqual(actual, expected)
        np.testing.assert_array_equal(gray, before)

    def test_performance_record_does_not_change_candidates_or_diagnostics(self):
        gray = synthetic(noise=1.0)
        cv2.setRNGSeed(0)
        expected = detector.detect_with_diagnostics(gray)
        performance = {}
        cv2.setRNGSeed(0)
        actual = detector.detect_with_diagnostics(gray, performance=performance)
        self.assertEqual(actual, expected)
        self.assertEqual(set(performance), {'patch_cache', 'stage_seconds'})
        self.assertEqual(set(performance['stage_seconds']), {
            'mser', 'gray_edge_measurement', 'candidate_preparation', 'candidate_dedup'})
        self.assertTrue(all(np.isfinite(value) and value >= 0
                            for value in performance['stage_seconds'].values()))
        self.assertNotIn('stage_seconds', actual[1])
        self.assertTrue(all('stage_seconds' not in marker for marker in actual[0]))

    def test_scan_preserves_seed_and_detection_order_with_separate_timings(self):
        import scan_v4 as scan
        calls = []
        marker = {'id': 0}
        identity_result = {'ok': False, 'reason': '测试中没有身份凭据'}

        def seed(value):
            calls.append(('seed', value))

        def white(gray, *, performance):
            calls.append('white')
            performance.update(patch_cache={}, stage_seconds={
                'mser': 0.0, 'gray_edge_measurement': 0.0,
                'candidate_preparation': 0.0, 'candidate_dedup': 0.0})
            return [marker], {'candidates': 1}

        def black(gray):
            calls.append('black')
            return []

        def geometry(markers, gray):
            calls.append('geometry')
            return dict(identity_result)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'frame_000001.bmp'
            path.write_bytes(b'test')
            with patch.object(scan.cv2, 'imdecode', return_value=np.zeros((3000, 4096), np.uint8)), \
                    patch.object(scan.cv2, 'setRNGSeed', side_effect=seed), \
                    patch.object(scan.detector_v4, 'detect_with_diagnostics', side_effect=white), \
                    patch.object(scan.identity_geometry, 'detect_markers', side_effect=black), \
                    patch.object(scan.identity_geometry, 'identify_aircraft', side_effect=geometry):
                row = scan.analyze_one(('camera', 1, str(path)))
        self.assertEqual(calls, [('seed', 0), 'white', 'black', 'geometry'])
        self.assertEqual(row['markers'], [marker])
        self.assertEqual(row['identity'], dict(identity_result,
            role='仅从当前原图独立初始化；不作为普通帧白点检测条件'))
        times = row['optimization']['stage_seconds']
        self.assertTrue({'white_detector_total', 'black_frame_identity_evidence',
                         'four_point_geometry'}.issubset(times))
        self.assertTrue(all(np.isfinite(value) and value >= 0 for value in times.values()))
        self.assertNotIn('stage_seconds', row['identity'])
        self.assertNotIn('stage_seconds', row['detector_diagnostics'])


if __name__ == '__main__':
    unittest.main()
