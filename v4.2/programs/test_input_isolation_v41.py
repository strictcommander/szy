"""验证v4.2识别进程拒绝历史结果，并保护本测试生成的原图。"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class InputIsolationTests(unittest.TestCase):
    def execute(self, operation):
        with tempfile.TemporaryDirectory(prefix='v42_isolation_') as name:
            root = Path(name)
            source = root / 'frame_000001.bmp'
            source.write_bytes(b'own-test-original')
            script = """
import json,sys
from pathlib import Path
from input_isolation import install_input_isolation
root=Path(sys.argv[1])
audit=install_input_isolation(root, root/'audit.json')
try:
    exec(sys.argv[2])
    outcome='allowed'
except PermissionError:
    outcome='denied'
print(json.dumps({'outcome':outcome, 'audit':audit.snapshot()}))
"""
            result = subprocess.run([sys.executable, '-B', '-c', script, str(root), operation],
                                    cwd=Path(__file__).parent, capture_output=True, text=True, check=True)
            self.assertEqual(source.read_bytes(), b'own-test-original')
            return json.loads(result.stdout)

    def test_v4_results_are_not_readable(self):
        result = self.execute("list(Path('/home/em/szy/v4/tmp').iterdir())")
        self.assertEqual(result['outcome'], 'denied')
        self.assertEqual(len(result['audit']['denied']), 1)

    def test_v41_results_are_not_readable(self):
        result = self.execute("list(Path('/home/em/szy/v4.1/tmp').iterdir())")
        self.assertEqual(result['outcome'], 'denied')
        self.assertEqual(len(result['audit']['denied']), 1)

    def test_source_is_read_only(self):
        result = self.execute("(root/'frame_000001.bmp').write_bytes(b'not-allowed')")
        self.assertEqual(result['outcome'], 'denied')

    def test_source_reads_are_recorded(self):
        result = self.execute("assert (root/'frame_000001.bmp').read_bytes()==b'own-test-original'")
        self.assertEqual(result['outcome'], 'allowed')
        self.assertEqual(result['audit']['source_read_events'], 1)
        self.assertEqual(len(result['audit']['source_read_paths']), 1)
        self.assertEqual(result['audit']['denied'], [])


if __name__ == '__main__':
    unittest.main()
