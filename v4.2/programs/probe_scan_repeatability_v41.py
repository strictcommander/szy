"""独立诊断并行调度与OpenCV随机状态，不改变正式识别程序。"""
import concurrent.futures
import importlib
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys

_SCAN = None
_SEED = None


def initialize(programs, seed, record):
    global _SCAN, _SEED
    sys.path.insert(0, programs)
    _SCAN = importlib.import_module('scan_v4')
    _SCAN._initialize('/home/em/szy/input', record)
    _SEED = seed


def analyze(job):
    if _SEED is not None:
        import cv2
        cv2.setRNGSeed(_SEED)
    return _SCAN.analyze_one(job)


def worker(args):
    programs, seed, workers, jobs_file, record = args
    seed = None if seed == 'none' else int(seed)
    jobs = json.loads(Path(jobs_file).read_text())
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(workers),
            mp_context=multiprocessing.get_context('spawn'), initializer=initialize,
            initargs=(programs, seed, str(Path(record).parent))) as pool:
        rows = list(pool.map(analyze, jobs))
    with Path(record).open('x', encoding='utf-8') as stream:
        json.dump(rows, stream, ensure_ascii=False, allow_nan=False)


def main():
    root = Path(__file__).resolve().parents[1]
    record = root / 'tests/frame_000135-frame_000870_repeatability_probe_20261123'
    record.mkdir()
    jobs = root / 'tests/frame_000135-frame_000870_scan_benchmark_20261123/sample_jobs.json'
    trials = [('old_8_default', '/home/em/szy/v4/programs', 'none', 8),
              ('old_8_seed0', '/home/em/szy/v4/programs', '0', 8),
              ('new_8_seed0', str(root/'programs'), '0', 8),
              ('new_4_seed0', str(root/'programs'), '0', 4)]
    results = {}
    for name, programs, seed, workers in trials:
        path = record/(name+'.json')
        print(json.dumps(dict(event='probe_start', name=name)), flush=True)
        subprocess.run([sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--worker',
                        programs, seed, str(workers), str(jobs), str(path)], check=True)
        results[name] = json.loads(path.read_text())
        print(json.dumps(dict(event='probe_complete', name=name)), flush=True)
    from benchmark_scan_v41 import semantics
    from compare_v41 import first_difference
    original = json.loads((jobs.parent/'reference_v4.json').read_text())['rows']
    pairs = [('original_4_vs_8', original, results['old_8_default']),
             ('seeded_old_vs_new_8', results['old_8_seed0'], results['new_8_seed0']),
             ('seeded_new_8_vs_4', results['new_8_seed0'], results['new_4_seed0']),
             ('original_vs_seeded_new', original, results['new_8_seed0'])]
    report = []
    for name, previous, current in pairs:
        differences = []
        for old, new in zip(previous, current):
            difference = first_difference(semantics(old), semantics(new))
            if difference:
                differences.append(dict(camera=old['camera'], frame=old['frame'], **difference))
        report.append(dict(comparison=name, images=len(current), differences=differences))
    with (record/'probe_complete.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        worker(sys.argv[2:])
    else:
        main()
