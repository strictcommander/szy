"""在锁定环境中运行本版本测试，保存通过和失败记录。"""
import runtime_environment

import argparse
import json
from pathlib import Path
import sys
import time
import unittest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    report = args.report.resolve()
    if not report.is_relative_to(project / 'tests') or report.exists():
        raise ValueError('测试报告必须是当前版本 tests 下的新文件')
    started = time.perf_counter()
    suite = unittest.defaultTestLoader.discover(str(project / 'programs'), pattern='test_*.py')
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=1).run(suite)
    failed = len(result.failures) + len(result.errors) + len(result.unexpectedSuccesses)
    skipped = len(result.skipped)
    summary = dict(status='complete' if result.wasSuccessful() and not skipped else 'failed',
        passed=result.testsRun-failed-skipped-len(result.expectedFailures), failed=failed,
        skipped=skipped, tests=result.testsRun, seconds=time.perf_counter()-started,
        failures=[dict(test=str(test), traceback=trace) for test, trace in result.failures+result.errors],
        environment=runtime_environment.VERSIONS)
    with report.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    if summary['status'] != 'complete':
        raise RuntimeError('测试没有全部通过：' + str(report))
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
