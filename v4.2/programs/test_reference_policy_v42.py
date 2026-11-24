"""验证参考目标函数及明确的并列规则，不引入目标身份补丁。"""
import unittest

from reference_policy_v42 import select_reference


def reference(frame, independent=True):
    return dict(detection=dict(frame=frame, camera="camera"),
                kind="independent_geometry" if independent else "previous_window_measurement")


class ReferencePolicyTests(unittest.TestCase):
    def setUp(self):
        self.block = [dict(frame=frame, camera="camera") for frame in range(10, 16)]

    def test_future_root_can_be_closer_than_current(self):
        current, root = reference(1, False), reference(16)
        self.assertIs(select_reference(self.block, current, [root]), root)

    def test_current_remains_when_it_minimizes_maximum_distance(self):
        current, root = reference(9, False), reference(30)
        self.assertIs(select_reference(self.block, current, [root]), current)

    def test_independent_reference_wins_equal_distance(self):
        current, root = reference(9, False), reference(16)
        self.assertIs(select_reference(self.block, current, [root]), root)

    def test_earlier_frame_breaks_independent_tie(self):
        earlier, later = reference(12), reference(13)
        self.assertIs(select_reference(self.block, None, [later, earlier]), earlier)

    def test_every_root_participates_and_middle_minimizes_span(self):
        roots = [reference(frame) for frame in (0, 10, 11, 12, 13, 15, 20)]
        result = select_reference(self.block, reference(9, False), roots)
        self.assertEqual(result["detection"]["frame"], 12)

    def test_missing_roots_remain_missing_without_current(self):
        self.assertIsNone(select_reference(self.block, None, []))

    def test_current_works_without_root_list(self):
        current = reference(9, False)
        self.assertIs(select_reference(self.block, current, []), current)

    def test_invalid_window_fails(self):
        for block in ([], [dict(frame=2, camera="camera"), dict(frame=1, camera="camera")],
                      [dict(frame=2, camera="camera"), dict(frame=2, camera="camera")]):
            with self.assertRaises(ValueError):
                select_reference(block, None, [])

    def test_mixed_target_cameras_fail(self):
        with self.assertRaises(ValueError):
            select_reference([dict(frame=1, camera="left"), dict(frame=2, camera="right")], None, [])

    def test_different_camera_reference_fails(self):
        other = dict(detection=dict(frame=12, camera="other"), kind="independent_geometry")
        with self.assertRaises(ValueError):
            select_reference(self.block, None, [other])
        with self.assertRaises(ValueError):
            select_reference(self.block, other, [])


if __name__ == "__main__":
    unittest.main()
