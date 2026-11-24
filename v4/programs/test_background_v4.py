"""导出/核验/后台故障测试；测试目录独立留存，不删除文件。"""
import csv
import json
import os
from pathlib import Path
import sys
import time
import unittest

import cv2
import numpy as np

import export_v4 as exporter
import verify_v4 as verifier
from supervisor_v4 import Controller, save_new


class BackgroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ.get('V4_TEST_ROOT', str(Path(__file__).resolve().parents[1]/'tests')))
        root.mkdir(parents=True, exist_ok=True)
        cls.root = root/f'frame_000001_background_selfcheck_{time.time_ns()}'
        cls.root.mkdir()
        cls.input = cls.root/'input'
        cls.input.mkdir()
        cls.observations = []
        cls.inventory = {}
        for index in range(4):
            camera = f'camera_{index}'
            directory = cls.input/camera
            directory.mkdir()
            source = directory/'frame_000001.bmp'
            gray = np.full((exporter.HEIGHT, exporter.WIDTH), 85+index, np.uint8)
            gray[1100:1300, 900:1100] = 30
            cv2.circle(gray, (1000, 1201), 16, 220, -1)
            ok, data = cv2.imencode('.bmp', gray)
            if not ok:
                raise RuntimeError('测试BMP编码失败')
            with source.open('xb') as stream:
                stream.write(data.tobytes())
            stat = source.stat()
            cls.inventory[f'{camera}/{source.name}'] = [stat.st_size, stat.st_mtime_ns]
            accepted = index < 2
            cls.observations.append(dict(camera=camera, frame=1, source=str(source), identified=accepted,
                x_top=1000.25 if accepted else None, y_top=1200.75 if accepted else None,
                raw_x_top=1004.25, raw_y_top=1197.75, visibility_logit=1.5,
                ellipse_center_top=[1000.25, 1200.75] if accepted else None,
                ellipse_axes_px=[32.0, 29.0] if accepted else None,
                ellipse_residual=0.01 if accepted else None,
                verification_distance_px=5.0 if accepted else None,
                center_confidence='可确认' if accepted else '无法判断',
                center_uncertainty_px=0.2 if accepted else None,
                measurement_method='synthetic_fixture', candidate_id=index if accepted else None,
                reason='合成接口测试', reference_frame=1, clip_id='synthetic', coordinate_source='image_measurement'))

    def fixture(self, label):
        run = self.root/('record_'+label)
        run.mkdir()
        output = self.root/('frame_000001_'+label)
        save_new(run/'observations.json', self.observations)
        save_new(run/'configuration.json', {'input_inventory': self.inventory})
        exporter.export_run(output, self.observations, [], {'load_seconds': 0}, self.input, run)
        return run, output

    def test_export_and_verify_image_coordinates(self):
        run, output = self.fixture('roundtrip')
        report = verifier.verify_run(run, output, self.input)
        self.assertEqual(report['passed'], 8)
        self.assertEqual(report['failed'], 0)
        self.assertEqual(report['identified'], 2)
        self.assertFalse(report['accuracy_verified'])

    def test_reject_existing_result_directory(self):
        output = self.root/'frame_000001_existing'
        output.mkdir()
        sentinel = output/'sentinel.txt'
        sentinel.write_text('preserve', encoding='utf-8')
        record = self.root/'record_existing'
        record.mkdir()
        with self.assertRaises(FileExistsError):
            exporter.export_run(output, self.observations, [], {'load_seconds': 0}, self.input, record)
        self.assertEqual(sentinel.read_text(), 'preserve')

    def test_reject_csv_coordinate_corruption(self):
        run, output = self.fixture('wrong_csv')
        path = output/'frame_000001_坐标明细.csv'
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.reader(stream))
        rows[1][5] = str(float(rows[1][5])+1)
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            csv.writer(stream).writerows(rows)
        with self.assertRaisesRegex(ValueError, '坐标或上下原点'):
            verifier.verify_run(run, output, self.input)
        self.assertFalse((run/'verification_complete.json').exists())

    def test_reject_changed_image_pixel(self):
        run, output = self.fixture('wrong_pixel')
        path = output/'原图标记/camera_0/frame_000001.png'
        data = cv2.imread(str(path), cv2.IMREAD_COLOR)
        data[20, 20] = [0, 255, 0]
        if not cv2.imwrite(str(path), data):
            raise RuntimeError('测试损坏图写入失败')
        with self.assertRaisesRegex(ValueError, '原图像素被改变'):
            verifier.verify_run(run, output, self.input)

    def test_missing_panel_ignores_failed_raw_position(self):
        row = dict(self.observations[2])
        gray = cv2.imread(row['source'], cv2.IMREAD_UNCHANGED)
        expected = exporter._panel(gray, row)
        row['raw_x_top'], row['raw_y_top'] = None, None
        actual = exporter._panel(gray, row)
        self.assertTrue(np.array_equal(actual, expected))

    @unittest.skipUnless(Path('/proc/self/stat').exists(), '服务器Linux进程监控测试')
    def test_worker_failure_stops_pipeline(self):
        controller = Controller(self.root/'monitor_fail', self.root/'frame_000001_monitor_fail', self.input,
                                poll_seconds=0.02, idle_timeout=5, stage_timeout=10)
        reached = []
        try:
            controller.run_command('intentional_failure', [sys.executable, '-u', '-c', "raise RuntimeError('intentional test failure')"])
            reached.append('downstream')
        except RuntimeError as error:
            controller.record_failure(error)
        state = json.loads((controller.control/'status.json').read_text())
        self.assertEqual(reached, [])
        self.assertEqual(state['status'], 'failed')
        self.assertNotEqual(state['worker_exit_code'], 0)
        self.assertIn('intentional test failure', (controller.control/'intentional_failure.log').read_text())
        self.assertFalse(state['notification']['available'])

    @unittest.skipUnless(Path('/proc/self/stat').exists(), '服务器Linux进程监控测试')
    def test_idle_worker_is_stopped(self):
        controller = Controller(self.root/'monitor_idle', self.root/'frame_000001_monitor_idle', self.input,
                                poll_seconds=0.02, idle_timeout=0.15, stage_timeout=10)
        try:
            controller.run_command('intentional_stall', [sys.executable, '-c', 'import time; time.sleep(30)'])
            self.fail('停滞进程未被检测')
        except TimeoutError as error:
            controller.record_failure(error)
        self.assertEqual(controller.state['status'], 'failed')
        self.assertIsNotNone(controller.child.poll())

    def test_supervisor_does_not_reuse_run_directory(self):
        path = self.root/'existing_control'
        path.mkdir()
        with self.assertRaises(FileExistsError):
            Controller(path, self.root/'frame_000001_never_output', self.input)


if __name__ == '__main__':
    unittest.main(verbosity=2)
