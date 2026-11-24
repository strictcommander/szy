"""用合成记录验证比较器，不调用模型或读取实验原图。"""
import copy
import json
import os
from pathlib import Path
import time
import unittest

import compare_v41 as compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        parent = Path(os.environ.get('V4_TEST_ROOT', str(Path(__file__).resolve().parents[1] / 'tests')))
        parent.mkdir(parents=True, exist_ok=True)
        self.root = parent / f'frame_000001-frame_000002_comparison_{time.time_ns()}'
        self.root.mkdir()
        self.old, self.new = self.root / 'old', self.root / 'new'
        self.fixture(self.old)
        self.fixture(self.new)

    def fixture(self, run):
        run.mkdir()
        (run / 'detections').mkdir()
        (run / 'jobs').mkdir()
        config = dict(cameras=['camera_0'], frames=[1, 2], input_inventory={f'camera_0/frame_{frame:06d}.bmp': [12, 1] for frame in (1, 2)},
                      detector={'threshold': 1}, identity={'threshold': 2}, manual_seed=None,
                      prior_result_input=False, coordinate_definition='synthetic', version='ignored')
        self.write(run, 'configuration.json', config)
        observations = []
        diagnostics = dict(method='synthetic', mser_regions=1, measured_before_dedup=1, candidates=1,
                           rejected_by_reason={}, reliable_centers=1)
        for frame in (1, 2):
            source = f'/synthetic/input/camera_0/frame_{frame:06d}.bmp'
            row = dict(camera='camera_0', frame=frame, source=source, identified=frame == 1,
                       x_top=12.5 if frame == 1 else None, y_top=15.5 if frame == 1 else None,
                       raw_x_top=12.0, raw_y_top=16.0, reason='synthetic', reference_frame=1)
            observations.append(row)
            detection = dict(camera='camera_0', frame=frame, source=source,
                             markers=[{'id': 0, 'center_top': [12.5, 15.5]}], identity={'ok': True},
                             independent_identity_marker_count=4, detector_diagnostics=copy.deepcopy(diagnostics),
                             seconds=1.0, input_audit={'denied': []})
            self.write(run, f'detections/camera_0_{frame:06d}.json', detection)
        self.write(run, 'observations.json', observations)
        self.write(run, 'automatic_seeds.json', [{'camera': 'camera_0', 'frame': 1, 'candidate_id': 0}])
        self.write(run, 'tracking_configuration.json', {'window_targets': 6, 'old_results_used': False})
        entries = [dict(camera='camera_0', frame=frame, path=f'/synthetic/input/camera_0/frame_{frame:06d}.bmp',
                        crop=[0, 0, 4096, 3000]) for frame in (1, 2)]
        self.write(run, 'jobs/00000_coarse.json', dict(job_number=0, purpose='coarse', entries=entries,
                   query_points_top=[[12.5, 15.5]], query_frame_idx=0, rows=[{'x_top': 12.0}], timing={'total_seconds': 1}))
        self.write(run, 'timings.json', [{'total_seconds': 1, 'read_seconds': .1}])
        self.write(run, 'scan_complete.json', dict(status='complete', wall_seconds=1))
        self.write(run, 'recognition_complete.json', dict(status='complete', observations=2, jobs=1, wall_seconds=2))
        self.write(run, 'export_complete.json', dict(status='complete', observations=2, export_total_seconds=.2,
                                                   run_dir=str((run/'review_results').resolve())))
        self.write(run, 'verification_complete.json', dict(status='complete', observations=2, failed=0, wall_seconds=.3))

    @staticmethod
    def write(run, name, value):
        (run / name).write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')

    def test_same_semantics_ignores_timing_and_version(self):
        config = compare.read_json(self.new / 'configuration.json')
        config.update(version='v4.2', workers=8, scan_source='different implementation')
        self.write(self.new, 'configuration.json', config)
        detection = compare.read_json(self.new / 'detections/camera_0_000001.json')
        detection.update(seconds=.1, cache_statistics={'hits': 10})
        detection['detector_diagnostics']['cache_statistics'] = {'hits': 2}
        self.write(self.new, 'detections/camera_0_000001.json', detection)
        job = compare.read_json(self.new / 'jobs/00000_coarse.json')
        job['timing'] = {'total_seconds': .2, 'cache_hits': 1}
        self.write(self.new, 'jobs/00000_coarse.json', job)
        report = compare.compare_runs(self.new, self.old)
        self.assertTrue(report['equivalence_verified'])
        self.assertEqual(report['failed'], 0)
        self.assertEqual(report['observations'], 2)
        self.assertFalse(report['accuracy_verified'])

    def test_coordinate_difference_is_failure_without_tolerance(self):
        rows = compare.read_json(self.new / 'observations.json')
        rows[0]['x_top'] += 1e-12
        self.write(self.new, 'observations.json', rows)
        with self.assertRaisesRegex(ValueError, '等价比较失败'):
            compare.compare_runs(self.new, self.old)
        report = compare.read_json(self.new / 'comparison_report.json')
        self.assertEqual(report['failed'], 1)
        self.assertGreater(report['maximum_formal_center_shift_px'], 0)
        self.assertFalse((self.new / 'comparison_complete.json').exists())

    def test_reordered_candidates_fail(self):
        for run in (self.old, self.new):
            row = compare.read_json(run / 'detections/camera_0_000001.json')
            row['markers'].append({'id': 1, 'center_top': [22.5, 25.5]})
            if run == self.new:
                row['markers'].reverse()
            self.write(run, 'detections/camera_0_000001.json', row)
        with self.assertRaisesRegex(ValueError, '等价比较失败'):
            compare.compare_runs(self.new, self.old)
        self.assertEqual(compare.read_json(self.new / 'comparison_report.json')['differences'][0]['category'], 'detections')

    def test_changed_model_crop_fails(self):
        row = compare.read_json(self.new / 'jobs/00000_coarse.json')
        row['entries'][1]['crop'] = [1, 0, 4096, 3000]
        self.write(self.new, 'jobs/00000_coarse.json', row)
        with self.assertRaisesRegex(ValueError, '等价比较失败'):
            compare.compare_runs(self.new, self.old)
        self.assertEqual(compare.read_json(self.new / 'comparison_report.json')['differences'][0]['category'], 'jobs')

    def test_duplicate_observation_is_rejected(self):
        rows = compare.read_json(self.new / 'observations.json')
        self.write(self.new, 'observations.json', rows + rows[:1])
        with self.assertRaisesRegex(ValueError, '观测记录重复'):
            compare.compare_runs(self.new, self.old, comparison_mode='report')

    def test_baseline_not_read_before_verification(self):
        self.write(self.new, 'verification_complete.json', dict(status='failed', observations=2, failed=1))
        with self.assertRaisesRegex(ValueError, '尚未通过完整核验'):
            compare.compare_runs(self.new, self.root / 'baseline_does_not_exist')

    def test_refuse_existing_comparison_report(self):
        self.write(self.new, 'comparison_report.json', {'preserve': True})
        with self.assertRaises(FileExistsError):
            compare.compare_runs(self.new, self.old)
        self.assertEqual(compare.read_json(self.new / 'comparison_report.json'), {'preserve': True})

    def test_report_mode_retains_all_changes_and_coordinate_statistics(self):
        rows = compare.read_json(self.new / 'observations.json')
        rows[0].update(x_top=15.5, y_top=19.5, raw_x_top=18.0, raw_y_top=24.0, reason='changed')
        self.write(self.new, 'observations.json', rows)
        config = compare.read_json(self.new / 'configuration.json')
        config['opencv_rng_seed_per_image'] = 0
        self.write(self.new, 'configuration.json', config)
        report = compare.compare_runs(self.new, self.old, comparison_mode='report')
        self.assertEqual(report['status'], 'complete')
        self.assertEqual(report['failed'], 0)
        self.assertFalse(report['equivalence_verified'])
        self.assertEqual(report['difference_count'], 7)
        self.assertEqual(report['changed_records'], 2)
        fields = {row['field'] for row in report['differences'] if row['category'] == 'observations'}
        self.assertEqual(fields, {'$.x_top', '$.y_top', '$.raw_x_top', '$.raw_y_top', '$.reason'})
        self.assertEqual(report['common_accepted_formal_shift']['mean_px'], 5)
        self.assertEqual(report['common_accepted_raw_model_shift']['max_px'], 10)
        images = report['common_accepted_coordinate_changes'][0]['review_images']
        self.assertEqual(Path(images['baseline']['marked_image']), self.old/'review_results/原图标记/camera_0/frame_000001.png')
        self.assertEqual(Path(images['current']['four_view_image']), self.new/'review_results/四视角图/frame_000001_四视角.png')
        self.assertEqual(report['random_state_policy']['current']['per_image_seed'], 0)
        self.assertFalse(report['random_state_policy']['baseline']['recorded'])
        complete = compare.read_json(self.new/'comparison_complete.json')
        self.assertEqual(complete['difference_count'], 7)
        self.assertNotIn('differences', complete)
        self.assertNotIn('common_accepted_coordinate_changes', complete)
        self.assertEqual(Path(complete['report_path']), (self.new/'comparison_report.json').resolve())

    def test_report_mode_lists_added_and_regressed_frames(self):
        rows = compare.read_json(self.new / 'observations.json')
        rows[0].update(identified=False, x_top=None, y_top=None)
        rows[1].update(identified=True, x_top=20.0, y_top=30.0)
        self.write(self.new, 'observations.json', rows)
        report = compare.compare_runs(self.new, self.old, comparison_mode='report')
        self.assertEqual([(row['camera'], row['frame']) for row in report['added_acceptances']], [('camera_0', 2)])
        self.assertEqual([(row['camera'], row['frame']) for row in report['regressed_acceptances']], [('camera_0', 1)])
        added_images = report['added_acceptances'][0]['review_images']
        lost_images = report['regressed_acceptances'][0]['review_images']
        self.assertEqual(Path(added_images['baseline']['marked_image']).suffix, '.bmp')
        self.assertEqual(Path(added_images['current']['marked_image']).suffix, '.png')
        self.assertEqual(Path(lost_images['baseline']['marked_image']).suffix, '.png')
        self.assertEqual(Path(lost_images['current']['marked_image']).suffix, '.bmp')
        self.assertEqual((report['added_count'], report['regressed_count']), (1, 1))
        self.assertEqual(report['common_accepted'], 0)
        self.assertIsNone(report['maximum_formal_center_shift_px'])
        self.assertIsNone(report['common_accepted_formal_shift']['max_px'])
        self.assertFalse(report['accuracy_verified'])

    def test_report_mode_rejects_missing_required_file(self):
        (self.new/'observations.json').rename(self.new/'observations_test_saved.json')
        with self.assertRaises(FileNotFoundError):
            compare.compare_runs(self.new, self.old, comparison_mode='report')
        self.assertFalse((self.new/'comparison_complete.json').exists())

    def test_report_mode_rejects_nonfinite_numbers(self):
        text = (self.new/'observations.json').read_text(encoding='utf-8')
        for value in ('NaN', 'Infinity', '1e999'):
            with self.subTest(value=value):
                (self.new/'observations.json').write_text(text.replace('12.5', value, 1), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, '非有限数字'):
                    compare.compare_runs(self.new, self.old, comparison_mode='report')
                self.assertFalse((self.new/'comparison_complete.json').exists())

    def test_report_mode_rejects_different_frame_ranges(self):
        config = compare.read_json(self.old/'configuration.json')
        config['frames'] = [1]
        self.write(self.old, 'configuration.json', config)
        with self.assertRaisesRegex(ValueError, '相机或帧范围不一致'):
            compare.compare_runs(self.new, self.old, comparison_mode='report')

    def test_report_mode_rejects_missing_model_job(self):
        (self.new/'jobs/00000_coarse.json').rename(self.new/'saved_job_for_test.json')
        with self.assertRaisesRegex(ValueError, '作业清单缺失'):
            compare.compare_runs(self.new, self.old, comparison_mode='report')
        self.assertFalse((self.new/'comparison_complete.json').exists())

    def test_all_list_and_dictionary_changes_are_reported(self):
        before = {'values': [1, 2], 'removed': 3}
        after = {'values': [4, 5, 6], 'added': None}
        differences = list(compare.field_differences(before, after))
        self.assertEqual({row['field'] for row in differences},
                         {'$.values.length', '$.values[0]', '$.values[1]', '$.values[2]', '$.removed', '$.added'})
        added = next(row for row in differences if row['field'] == '$.added')
        self.assertFalse(added['baseline_present'])
        self.assertTrue(added['current_present'])

    def test_report_mode_retains_added_model_job(self):
        row = compare.read_json(self.new/'jobs/00000_coarse.json')
        row.update(job_number=1, purpose='region_correspondence')
        self.write(self.new, 'jobs/00001_region_correspondence.json', row)
        complete = compare.read_json(self.new/'recognition_complete.json')
        complete['jobs'] = 2
        self.write(self.new, 'recognition_complete.json', complete)
        self.write(self.new, 'timings.json', [{'total_seconds': 1, 'read_seconds': .1}]*2)
        report = compare.compare_runs(self.new, self.old, comparison_mode='report')
        self.assertEqual(report['added_job_names'], ['00001_region_correspondence.json'])
        added = next(value for value in report['differences'] if value['category'] == 'jobs')
        self.assertIsNone(added['baseline'])
        self.assertEqual(added['current']['purpose'], 'region_correspondence')
        self.assertEqual(report['current_jobs'], 2)
        self.assertFalse(report['equivalence_verified'])

    def test_requested_review_groups_are_complete_and_separate(self):
        groups = compare.review_groups()
        self.assertEqual(len(groups['user_requested_intervals_201']), 201)
        self.assertEqual(len(groups['historical_v3_to_v31_regressions_15']), 15)
        self.assertIn(('BC-PC01-C1', 526), groups['historical_v3_to_v31_regressions_15'])
        self.assertNotIn(('BC-PC01-C1', 526), groups['user_requested_intervals_201'])

    def test_focused_review_keeps_missing_evidence_and_coordinates(self):
        keys = [('BC-PC01-C0', 189), ('BC-PC08-C1', 414)]
        old, current, detections = {}, {}, {}
        for camera, frame in keys:
            row = dict(camera=camera, frame=frame, source=f'/input/{camera}/frame_{frame:06d}.bmp',
                       identified=True, x_top=10., y_top=20., raw_x_top=11., raw_y_top=21., reason='old')
            old[camera, frame] = row
            current[camera, frame] = dict(row)
            detections[camera, frame] = {'baseline': {'candidate_count': 4}, 'current': {'candidate_count': 5}}
        current[keys[0]].update(x_top=13., y_top=24., reason='new')
        current[keys[1]].update(identified=False, x_top=None, y_top=None, reason='association_ambiguous')
        report = compare.focused_review(old, current, detections, self.old, self.new)
        intervals = report['groups']['user_requested_intervals_201']
        historical = report['groups']['historical_v3_to_v31_regressions_15']
        self.assertEqual(intervals['compared_count'], 1)
        self.assertEqual(len(intervals['outside_input_range']), 200)
        self.assertEqual(intervals['rows'][0]['formal_coordinate_change']['distance_px'], 5)
        self.assertEqual(historical['acceptance_counts'], {'regressed': 1})
        self.assertEqual(historical['rows'][0]['current_observation']['reason'], 'association_ambiguous')
        self.assertIsNone(historical['rows'][0]['formal_coordinate_change'])
        self.assertFalse(report['accuracy_verified'])

    def test_report_mode_rejects_duplicate_model_job_number(self):
        row = compare.read_json(self.new/'jobs/00000_coarse.json')
        row['purpose'] = 'region_correspondence'
        self.write(self.new, 'jobs/00000_region_correspondence.json', row)
        complete = compare.read_json(self.new/'recognition_complete.json')
        complete['jobs'] = 2
        self.write(self.new, 'recognition_complete.json', complete)
        with self.assertRaisesRegex(ValueError, '作业编号重复'):
            compare.compare_runs(self.new, self.old, comparison_mode='report')
        self.assertFalse((self.new/'comparison_complete.json').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
