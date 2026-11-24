"""验证必失败判定不会排除可接受帧，并核对参考来源记录。"""
import unittest
from unittest.mock import patch

from run_v4 import accepted_reference, certain_rejection, observation


class SchedulingTests(unittest.TestCase):
    def test_no_measurement_is_certain_failure(self):
        self.assertIsNotNone(certain_rejection(dict(markers=[], identity=dict(ok=False))))

    def test_unresolved_identity_cannot_pass_later(self):
        detection = dict(markers=[dict(id=1)], identity=dict(ok=True))
        with patch("run_v4.seed_marker", return_value=None):
            self.assertIn("无法唯一", certain_rejection(detection))

    def test_uncertain_measurement_is_not_predismissed(self):
        marker = dict(id=1, center_reliable=False)
        self.assertIsNone(certain_rejection(dict(markers=[marker], identity=dict(ok=False))))

    def test_unique_independent_candidate_is_not_predismissed(self):
        marker = dict(id=1)
        with patch("run_v4.seed_marker", return_value=marker):
            self.assertIsNone(certain_rejection(dict(markers=[marker], identity=dict(ok=True))))

    def test_propagation_increments_without_relabeling_root(self):
        previous = dict(root_frame=12, propagation_hops=3)
        result = accepted_reference(dict(frame=50, identity=dict(ok=False)), dict(id=7), previous)
        self.assertEqual((result["root_frame"], result["propagation_hops"]), (12, 4))
        self.assertEqual(result["kind"], "previous_window_measurement")

    def test_independent_identity_starts_own_root(self):
        previous = dict(root_frame=12, propagation_hops=3)
        result = accepted_reference(dict(frame=50, identity=dict(ok=True)), dict(id=7), previous)
        self.assertEqual((result["root_frame"], result["propagation_hops"]), (50, 0))
        self.assertEqual(result["kind"], "independent_geometry")

    def test_observation_logs_distance_and_reference_chain(self):
        detection = dict(camera="camera", frame=15, source="input.bmp", identity=dict(ok=False))
        reference = dict(detection=dict(camera="camera", frame=18), kind="previous_window_measurement",
                         root_frame=22, propagation_hops=2, window_max_frame_distance=6)
        result = observation(detection, None, None, reference, "clip", "缺失")
        self.assertEqual(result["reference_distance_frames"], 3)
        self.assertEqual(result["reference_max_frame_distance"], 6)
        self.assertEqual(result["reference_root_frame"], 22)
        self.assertEqual(result["reference_propagation_hops"], 2)


if __name__ == "__main__":
    unittest.main()
