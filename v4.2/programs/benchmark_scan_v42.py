"""从原图均匀抽样，验证扫描结果一致并实测四、八进程；不选择目标点。"""
import argparse
import concurrent.futures
import importlib
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
import time

_SCAN = None
SEMANTIC_FIELDS = ('camera', 'frame', 'source', 'markers', 'identity',
                   'detector_diagnostics', 'independent_identity_marker_count', 'input_audit')


def save_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)


def initialize(programs, input_root, record):
    global _SCAN
    sys.path.insert(0, programs)
    _SCAN = importlib.import_module('scan_v4')
    _SCAN._initialize(input_root, record)


def analyze(job):
    # 新旧代码在同一逐图随机状态下比较；不从旧结果恢复随机状态。
    import cv2
    cv2.setRNGSeed(0)
    return _SCAN.analyze_one(job)


def worker(args):
    jobs = json.loads(args.jobs.read_text(encoding='utf-8'))
    started = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,
            mp_context=multiprocessing.get_context('spawn'), initializer=initialize,
            initargs=(str(args.programs), str(args.input_root), str(args.record.parent))) as pool:
        rows = list(pool.map(analyze, jobs))
    for row in rows:
        if row['input_audit']['denied']:
            raise RuntimeError('抽样扫描访问了禁止的数据')
    save_new(args.record, dict(workers=args.workers, programs=str(args.programs), opencv_rng_seed_per_image=0,
                              wall_seconds=time.perf_counter()-started, rows=rows))


def semantics(row):
    return {key: row[key] for key in SEMANTIC_FIELDS}


def main(args):
    root = args.input_root.resolve(strict=True)
    cameras = sorted(p.name for p in root.iterdir() if p.is_dir() and any(p.glob('frame_*.bmp')))
    if len(cameras) != 4:
        raise ValueError('需要四路原图')
    indices = [[int(p.stem[6:]) for p in sorted((root / camera).glob('frame_*.bmp'))] for camera in cameras]
    if not indices[0] or any(values != indices[0] for values in indices):
        raise ValueError('四路原图编号不一致')
    frames = indices[0]
    # 固定均匀采样规则仅用于性能试验，正式识别仍处理全部原图。
    positions = sorted({round(i*(len(frames)-1)/7) for i in range(8)})
    jobs = [(camera, frames[index], str(root / camera / f'frame_{frames[index]:06d}.bmp'))
            for index in positions for camera in cameras]
    record = args.record.resolve()
    record.mkdir(exist_ok=False)
    jobs_file = record / 'sample_jobs.json'
    save_new(jobs_file, jobs)
    before = {job[2]: [Path(job[2]).stat().st_size, Path(job[2]).stat().st_mtime_ns] for job in jobs}
    trials = [('new_w4_r1', args.programs, 4), ('new_w8_r1', args.programs, 8),
              ('reference_v41', args.baseline_programs, 8)]
    reports = {}
    for name, programs, count in trials:
        destination = record / (name + '.json')
        command = [sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--worker',
                   '--input-root', str(root), '--programs', str(programs), '--workers', str(count),
                   '--jobs', str(jobs_file), '--record', str(destination)]
        print(json.dumps(dict(event='benchmark_start', name=name, workers=count, images=len(jobs))), flush=True)
        subprocess.run(command, check=True)
        reports[name] = json.loads(destination.read_text(encoding='utf-8'))
        print(json.dumps(dict(event='benchmark_complete', name=name,
                              wall_seconds=reports[name]['wall_seconds'])), flush=True)
    # 所有新输出生成后再比较原v4.1代码重新计算的输出；旧版本结果不参与采样或计算。
    reference = [semantics(row) for row in reports['reference_v41']['rows']]
    checks = []
    for name, result in reports.items():
        if name == 'reference_v41':
            continue
        differences = [(row['camera'], row['frame']) for row, expected in zip(result['rows'], reference)
                       if semantics(row) != expected]
        checks.append(dict(trial=name, compared=len(reference), differences=differences))
    save_new(record / 'equivalence.json', checks)
    if any(check['differences'] for check in checks):
        raise RuntimeError('抽样扫描输出与v4.1不一致，停止启动正式任务')
    after = {job[2]: [Path(job[2]).stat().st_size, Path(job[2]).stat().st_mtime_ns] for job in jobs}
    if before != after:
        raise RuntimeError('性能试验期间原图发生变化')
    medians = {count: reports[f'new_w{count}_r1']['wall_seconds'] for count in (4, 8)}
    selected = min(medians, key=lambda count: (medians[count], count))
    summary = dict(status='complete', images=len(jobs), passed=len(reference)*(len(trials)-1), failed=0,
                   selected_workers=selected, wall_seconds_by_workers=medians,
                   repeats_per_parallel_setting=1, opencv_rng_seed_per_image=0,
                   fresh_v41_reference_seconds=reports['reference_v41']['wall_seconds'],
                   sampling='仅原图帧号均匀抽样，不使用旧结果', input_unchanged=True,
                   no_hash_check=True)
    save_new(record / 'benchmark_complete.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--programs', type=Path, required=True)
    parser.add_argument('--baseline-programs', type=Path)
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('--jobs', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    (worker if args.worker else main)(args)
