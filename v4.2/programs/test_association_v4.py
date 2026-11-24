"""验证歧义拒绝、区域关联和原图测量与模型坐标的分离。"""
import unittest
import numpy as np
from association_v4 import associate, boundary_self_intersects, ellipse_polygon, reference_queries, seed_marker
from run_v4 import observation, select_reference


def marker(x, y, axes=(20, 12), marker_id=0, angle=0):
    return dict(id=marker_id, center_top=[x, y], ellipse_axes_px=list(axes),
                ellipse_angle_degrees=angle, ellipse_residual=0.01,
                center_reliable=True)


def prediction(item, center=None):
    points = reference_queries(item)
    if center is not None:
        points[0] = center
    return dict(point_tracks_top=points.tolist(), point_visibility_logits=[2.0]*len(points))


def detection(items, own=None):
    identity = dict(ok=False) if own is None else dict(ok=True, marker=own)
    return dict(markers=items, identity=identity)


class AssociationTests(unittest.TestCase):
    def test_exact_region_links(self):
        a = marker(100, 100)
        self.assertEqual(associate(detection([a]), prediction(a))[0]["id"], 0)

    def test_center_outside_does_not_veto_consistent_region(self):
        a = marker(100, 100)
        selected, _, _ = associate(detection([a]), prediction(a, center=[111, 100]))
        self.assertEqual(selected["center_top"], [100, 100])

    def test_displaced_region_can_overlap_without_center_containment(self):
        a = marker(100, 100, axes=(20, 20))
        predicted = marker(111, 100, axes=(20, 20))
        self.assertIsNotNone(associate(detection([a]), prediction(predicted))[0])

    def test_nearest_tiny_spot_does_not_replace_matching_region(self):
        target = marker(100, 100, marker_id=1)
        noise = marker(103, 100, axes=(2, 2), marker_id=2)
        selected, _, _ = associate(detection([noise, target]), prediction(target, center=[103, 100]))
        self.assertEqual(selected["id"], 1)

    def test_far_candidate_remains_missing(self):
        a = marker(100, 100)
        self.assertIsNone(associate(detection([marker(200, 200)]), prediction(a))[0])

    def test_two_compatible_candidates_are_ambiguous(self):
        a = marker(100, 100)
        d = detection([marker(95, 100, marker_id=1), marker(105, 100, marker_id=2)])
        self.assertIsNone(associate(d, prediction(a))[0])

    def test_near_equal_candidates_across_acceptance_threshold_are_rejected(self):
        from unittest.mock import patch
        a, b = marker(90, 100, marker_id=1), marker(110, 100, marker_id=2)
        with patch("association_v4.mutual_overlap", side_effect=[0.251, 0.249]):
            selected, reason, _ = associate(detection([a, b]), prediction(marker(100, 100)))
        self.assertIsNone(selected)
        self.assertIn("近似", reason)

    def test_ordered_boundary_crossing_is_not_hidden_by_convex_hull(self):
        self.assertTrue(boundary_self_intersects([[0, 0], [10, 10], [0, 10], [10, 0]]))
        self.assertFalse(boundary_self_intersects([[0, 0], [10, 0], [10, 10], [0, 10]]))

    def test_independent_identity_conflict_is_rejected(self):
        a, b = marker(100, 100, marker_id=1), marker(200, 100, marker_id=2)
        self.assertIsNone(associate(detection([a, b], b), prediction(a))[0])

    def test_collapsed_predicted_boundary_is_rejected(self):
        a = marker(100, 100)
        p = prediction(a)
        p["point_tracks_top"] = [[100, 100]] * len(p["point_tracks_top"])
        self.assertIsNone(associate(detection([a]), p)[0])

    def test_nonfinite_prediction_raises(self):
        a = marker(100, 100)
        p = prediction(a)
        p["point_tracks_top"][0][0] = float("nan")
        with self.assertRaises(ValueError):
            associate(detection([a]), p)

    def test_invisible_model_does_not_fabricate_association(self):
        a = marker(100, 100)
        p = prediction(a)
        p["point_visibility_logits"] = [-1.] * len(p["point_visibility_logits"])
        self.assertIsNone(associate(detection([a]), p)[0])

    def test_rotation_respects_axis_order(self):
        a = marker(100, 100, axes=(30, 10), angle=90)
        points = ellipse_polygon(a)
        self.assertAlmostEqual(np.ptp(points[:, 0]), 10.)
        self.assertAlmostEqual(np.ptp(points[:, 1]), 30.)

    def test_seed_requires_unique_new_measurement(self):
        a = marker(100, 100)
        self.assertIsNone(seed_marker(detection([a, marker(101, 100, marker_id=1)], a)))

    def test_formal_measurement_preserves_distinct_raw_model_coordinate(self):
        a = marker(100, 100)
        d = dict(camera="camera", frame=1, source="image.bmp", **detection([a]))
        model = dict(x_top=105., y_top=103., visibility_logit=2.)
        row = observation(d, model, a, None, "test", "test")
        self.assertEqual((row["x_top"], row["y_top"]), (100., 100.))
        self.assertEqual((row["raw_x_top"], row["raw_y_top"]), (105., 103.))
        self.assertAlmostEqual(row["verification_distance_px"], 34**0.5)

    def test_missing_observation_does_not_promote_model_prediction(self):
        d = dict(camera="camera", frame=1, source="image.bmp", **detection([]))
        row = observation(d, dict(x_top=10., y_top=20., visibility_logit=2.), None, None, "test", "无候选")
        self.assertFalse(row["identified"])
        self.assertIsNone(row["x_top"])
        self.assertEqual(row["raw_x_top"], 10.)
        self.assertEqual(row["center_confidence"], "无法判断")

    def test_measurement_confidence_is_independent_of_model_distance(self):
        a = marker(100, 100)
        a["center_reliable"] = False
        d = dict(camera="camera", frame=1, source="image.bmp", **detection([a]))
        row = observation(d, dict(x_top=100., y_top=100., visibility_logit=2.), a, None, "test", "test")
        self.assertEqual(row["center_confidence"], "不确定")

    def test_independent_identity_resets_window_reference(self):
        current = dict(detection=dict(frame=9, camera="camera"), kind="previous_window_measurement")
        root = dict(detection=dict(frame=12, camera="camera"), kind="independent_geometry")
        block = [dict(frame=f, camera="camera") for f in range(10, 16)]
        self.assertIs(select_reference(block, current, [root]), root)

    def test_window_continues_only_its_single_current_reference(self):
        current = dict(detection=dict(frame=9, camera="camera"), kind="previous_window_measurement")
        root = dict(detection=dict(frame=1, camera="camera"), kind="independent_geometry")
        block = [dict(frame=f, camera="camera") for f in range(10, 16)]
        self.assertIs(select_reference(block, current, [root]), current)

    def test_no_reference_remains_uninitialized(self):
        self.assertIsNone(select_reference([dict(frame=10, camera="camera")], None, []))


if __name__ == "__main__":
    unittest.main()
