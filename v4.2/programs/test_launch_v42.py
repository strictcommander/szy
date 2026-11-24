"""用独立临时目录和假进程验证启动器，不启动真实识别任务。"""
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import launch_v42 as launcher


CAMERAS = ('BC-PC01-C0', 'BC-PC01-C1', 'BC-PC08-C0', 'BC-PC08-C1')


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='v42_launcher_')
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / 'v4.2'
        for name in ('programs', 'tests', 'tmp', 'results', 'dependencies', 'runtime_dependencies'):
            (self.root / name).mkdir(parents=True)
        self.sources = {'launch_v42.py': '# 启动器\n', 'supervisor_v4.py': '# 监控程序\n'}
        for name, source in self.sources.items():
            (self.root / 'programs' / name).write_text(source, encoding='utf-8')
        self.release = dict(status='ready', version='v4.2', program_sources=self.sources)
        self.write_release()
        for camera in CAMERAS:
            folder = self.base / 'input' / camera
            folder.mkdir(parents=True)
            for frame in (135, 136):
                (folder / f'frame_{frame:06d}.bmp').write_bytes(b'synthetic')
        python = self.base / 'MoSE3/.venv/bin/python'
        python.parent.mkdir(parents=True)
        python.write_text('synthetic', encoding='utf-8')
        self.moment = datetime(2026, 11, 23, 23, 0, 0, tzinfo=timezone(timedelta(hours=8)))

    def write_release(self):
        (self.root / 'tests/release_ready.json').write_text(json.dumps(self.release), encoding='utf-8')

    def write_pointer(self):
        record = dict(supervisor_pid=111, supervisor_start_ticks='123', original_metadata='preserve')
        (self.root / '当前运行.json').write_text(json.dumps(record), encoding='utf-8')
        return record

    def run_mock_launch(self, identities=None, exit_code=None):
        process = Mock(pid=222)
        process.poll.return_value = exit_code
        identity = identities or [dict(pid=222, start_ticks='456', state='R')]
        with patch.object(launcher, 'launch_lock', return_value=nullcontext()), \
                patch.object(launcher, 'datetime') as clock, \
                patch.object(launcher, 'ZoneInfo', return_value=self.moment.tzinfo), \
                patch.object(launcher, 'proc_identity', side_effect=identity), \
                patch.object(launcher.subprocess, 'Popen', return_value=process) as popen:
            clock.now.return_value = self.moment
            result = launcher.launch(self.root)
            return result, popen.call_args

    def test_check_is_read_only_and_does_not_start(self):
        before = {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        with patch.object(launcher.subprocess, 'Popen') as popen:
            checked = launcher.check_release(self.root)
            popen.assert_not_called()
        after = {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        self.assertEqual(before, after)
        self.assertEqual(checked['total_images'], 8)
        self.assertFalse((self.root / 'tmp/launch.lock').exists())

    def test_unready_release_is_rejected(self):
        self.release['status'] = 'testing'
        self.write_release()
        with self.assertRaisesRegex(ValueError, '尚未验证就绪'):
            launcher.check_release(self.root)

    def test_changed_or_added_program_is_rejected(self):
        (self.root / 'programs/supervisor_v4.py').write_text('# changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '发布记录不同'):
            launcher.check_release(self.root)

    def test_input_ranges_must_match(self):
        (self.base / 'input' / CAMERAS[0] / 'frame_000137.bmp').write_bytes(b'synthetic')
        with self.assertRaisesRegex(ValueError, '帧范围不一致'):
            launcher.check_release(self.root)

    def test_renamed_camera_directories_are_discovered(self):
        expected = []
        for index, camera in enumerate(CAMERAS):
            name = f'new_sequence_camera_{index}'
            (self.base / 'input' / camera).rename(self.base / 'input' / name)
            expected.append(name)
        checked = launcher.check_release(self.root)
        self.assertEqual(checked['cameras'], expected)
        self.assertEqual(checked['total_images'], 8)

    def test_extra_camera_is_rejected(self):
        extra = self.base / 'input' / 'fifth_camera'
        extra.mkdir()
        (extra / 'frame_000135.bmp').write_bytes(b'synthetic')
        with self.assertRaisesRegex(ValueError, '四个相机图片目录'):
            launcher.check_release(self.root)

    def test_active_same_identity_prevents_duplicate(self):
        self.write_pointer()
        with patch.object(launcher, 'proc_identity', return_value=dict(pid=111, start_ticks='123', state='S')), \
                patch.object(launcher.subprocess, 'Popen') as popen:
            with self.assertRaisesRegex(RuntimeError, '拒绝重复启动'):
                launcher.check_release(self.root)
            popen.assert_not_called()

    def test_reused_pid_does_not_block(self):
        self.write_pointer()
        with patch.object(launcher, 'proc_identity', return_value=dict(pid=111, start_ticks='999', state='R')):
            self.assertEqual(launcher.check_release(self.root)['status'], 'ready')

    def test_launch_has_monitoring_and_keeps_output_creation_to_exporter(self):
        result, call = self.run_mock_launch()
        self.assertFalse(Path(result['run_dir']).exists())
        self.assertFalse(Path(result['output_dir']).exists())
        self.assertTrue(Path(result['runtime_temp']).is_dir())
        self.assertTrue(call.kwargs['start_new_session'])
        self.assertEqual(call.kwargs['env']['PYTHONDONTWRITEBYTECODE'], '1')
        self.assertEqual(call.kwargs['env']['HF_HUB_OFFLINE'], '1')
        self.assertEqual(call.args[0], result['command'])
        self.assertIn('--baseline-run', result['command'])
        self.assertEqual(result['supervisor_start_ticks'], '456')
        self.assertEqual(json.loads((self.root / '当前运行.json').read_text(encoding='utf-8')), result)

    def test_finished_pointer_is_preserved_before_update(self):
        prior = self.write_pointer()
        self.run_mock_launch(identities=[None, dict(pid=222, start_ticks='456', state='R')])
        history = list((self.root / 'tmp').glob('previous_current_run_*.json'))
        self.assertEqual(len(history), 1)
        self.assertEqual(json.loads(history[0].read_text(encoding='utf-8')), prior)

    def test_immediate_process_failure_is_exposed(self):
        with self.assertRaisesRegex(RuntimeError, '未成功启动'):
            self.run_mock_launch(exit_code=1)
        self.assertFalse((self.root / '当前运行.json').exists())
        failures = list((self.root / 'tmp').glob('*_launch_failed.json'))
        self.assertEqual(len(failures), 1)


if __name__ == '__main__':
    unittest.main()
