"""v5 从原图生成唯一白点测量表；独立黑框与四点几何只提供身份凭据。"""
import concurrent.futures
import json
import multiprocessing
import os
import time
from pathlib import Path

import runtime_environment

import cv2
import numpy as np

import detector_v4
import identity_geometry
from input_isolation import install_input_isolation

_AUDIT = None
FRAME_RANDOM_SEED = 0


def dump(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)


def discover(input_root):
    root = Path(input_root).resolve(strict=True)
    cameras = sorted(p.name for p in root.iterdir() if p.is_dir() and any(p.glob('frame_*.bmp')))
    if len(cameras) != 4:
        raise ValueError('输入必须包含四个相机图片目录')
    indices = {}
    for camera in cameras:
        paths = sorted((root / camera).glob('frame_*.bmp'))
        values = [int(p.stem.removeprefix('frame_')) for p in paths]
        if any(p.name != f'frame_{i:06d}.bmp' for p, i in zip(paths, values)):
            raise ValueError('图片名不符合frame_六位编号.bmp格式')
        indices[camera] = values
    frames = indices[cameras[0]]
    if not frames or any(v != frames for v in indices.values()):
        raise ValueError('四台相机的图片编号不一致')
    if len(set(frames)) != len(frames):
        raise ValueError('图片编号重复')
    return cameras, frames


def inventory(input_root, cameras, frames):
    result = {}
    for camera in cameras:
        for frame in frames:
            p = Path(input_root) / camera / f'frame_{frame:06d}.bmp'
            st = p.stat()
            result[f'{camera}/{p.name}'] = [st.st_size, st.st_mtime_ns]
    return result


def _initialize(input_root, run_dir):
    global _AUDIT
    cv2.setNumThreads(1)
    _AUDIT = install_input_isolation(input_root, Path(run_dir) / 'scan_input_audit.json')


def analyze_one(job):
    camera, frame, path = job
    started = time.perf_counter()
    # Python打开文件可被审计；不把文件路径交给C扩展绕过审计。
    with open(path, 'rb') as stream:
        gray = cv2.imdecode(np.frombuffer(stream.read(), np.uint8), cv2.IMREAD_UNCHANGED)
    if gray is None or gray.shape != (3000, 4096) or gray.dtype != np.uint8:
        raise ValueError('原图格式或尺寸不符：' + path)
    # AMS内部会消耗随机状态；每图独立初始化，消除前序图片及进程调度的影响。
    cv2.setRNGSeed(FRAME_RANDOM_SEED)
    performance = {}
    detector_started = time.perf_counter()
    markers, diagnostics = detector_v4.detect_with_diagnostics(gray, performance=performance)
    detector_seconds = time.perf_counter() - detector_started
    black_frame_started = time.perf_counter()
    strict_markers = identity_geometry.detect_markers(gray)
    black_frame_seconds = time.perf_counter() - black_frame_started
    geometry_started = time.perf_counter()
    identity = identity_geometry.identify_aircraft(strict_markers, gray)
    geometry_seconds = time.perf_counter() - geometry_started
    performance['stage_seconds'].update(white_detector_total=detector_seconds,
                                       black_frame_identity_evidence=black_frame_seconds,
                                       four_point_geometry=geometry_seconds)
    identity['role'] = '仅从当前原图独立初始化；不作为普通帧白点检测条件'
    return dict(camera=camera, frame=frame, source=str(Path(path).resolve()), markers=markers,
                identity=identity, detector_diagnostics=diagnostics,
                independent_identity_marker_count=len(strict_markers),
                seconds=time.perf_counter() - started, optimization=performance,
                input_audit=dict(source_opened=True, denied=[] if _AUDIT is None else _AUDIT.denied))


def scan(input_root, run_dir, workers=4, selected_frames=None):
    root, run = Path(input_root).resolve(strict=True), Path(run_dir).resolve()
    if not 1 <= workers <= 16:
        raise ValueError('扫描进程数必须为1至16')
    cameras, available_frames = discover(root)
    frames = available_frames if selected_frames is None else list(selected_frames)
    if not frames or len(set(frames)) != len(frames) or frames != sorted(frames) or not set(frames) <= set(available_frames):
        raise ValueError("指定帧范围不属于当前四相机原图")
    run.mkdir(parents=True, exist_ok=True)
    # 允许后台监控先创建日志目录；扫描文件和结果必须全新。
    detection_dir = run / 'detections'
    detection_dir.mkdir()
    config = dict(version='v5', environment=runtime_environment.VERSIONS, input_root=str(root), cameras=cameras, frames=frames,
                  program_sources={p.name: p.read_text(encoding='utf-8') for p in Path(__file__).resolve().parent.glob('*.py')},
                  input_inventory=inventory(root, cameras, frames),
                  detector=detector_v4.CONFIG, detector_source=Path(detector_v4.__file__).read_text(encoding='utf-8'),
                  identity=identity_geometry.CONFIG, identity_source=Path(identity_geometry.__file__).read_text(encoding='utf-8'),
                  identity_assumptions=identity_geometry.ASSUMPTIONS,
                  scan_source=Path(__file__).read_text(encoding='utf-8'), workers=workers,
                  manual_seed=None, prior_result_input=False,
                  opencv_rng_seed_per_image=FRAME_RANDOM_SEED,
                  optimizations=dict(exact_local_patch_cache=True, per_image_patch_cache_limit_mib=32,
                                     fused_black_threshold=True, separate_stage_timing=True,
                                     white_measurement_rules_from='v4.2', identity_output='four_physical_labels'),
                  coordinate_definition='原图白斑影像椭圆中心；未进行物理圆心透视偏差校正')
    dump(run / 'configuration.json', config)
    jobs = [(c, f, str(root / c / f'frame_{f:06d}.bmp')) for f in frames for c in cameras]
    start = time.perf_counter()
    counts = {c: 0 for c in cameras}
    candidates = 0
    cache_totals = dict(hits=0, misses=0, evictions=0, oversized=0, peak_array_bytes=0)
    stage_totals = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'), initializer=_initialize,
            initargs=(str(root), str(run))) as pool:
        futures = [pool.submit(analyze_one, job) for job in jobs]
        try:
            for number, future in enumerate(concurrent.futures.as_completed(futures), 1):
                row = future.result()
                if row['input_audit']['denied']:
                    raise RuntimeError('扫描发生禁止的数据访问')
                counts[row['camera']] += int(row['identity']['ok'])
                candidates += len(row['markers'])
                cache = row['optimization']['patch_cache']
                for key in ('hits', 'misses', 'evictions', 'oversized'):
                    cache_totals[key] += cache[key]
                cache_totals['peak_array_bytes'] = max(cache_totals['peak_array_bytes'], cache['peak_array_bytes'])
                for stage, seconds in row['optimization']['stage_seconds'].items():
                    stage_totals[stage] = stage_totals.get(stage, 0.0) + seconds
                dump(detection_dir / f"{row['camera']}_{row['frame']:06d}.json", row)
                if number % 8 == 0 or number == len(jobs):
                    print(json.dumps(dict(event='scan', completed=number, total=len(jobs),
                        identity_seeds=counts, candidates=candidates, seconds=time.perf_counter()-start), ensure_ascii=False), flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    if inventory(root, cameras, frames) != config['input_inventory']:
        raise RuntimeError('扫描期间原图文件信息变化')
    if {p.name: p.read_text(encoding='utf-8') for p in Path(__file__).resolve().parent.glob('*.py')} != config['program_sources']:
        raise RuntimeError('扫描期间程序源码发生变化')
    result = dict(status='complete', images=len(jobs), identity_seeds=counts, candidates=candidates,
                  wall_seconds=time.perf_counter()-start, denied_access_count=0, patch_cache=cache_totals,
                  summed_stage_seconds=stage_totals,
                  stage_timing_interpretation='各进程累计秒数；white_detector_total 包含其细分项，不能重复相加或当作墙钟耗时')
    dump(run / 'scan_complete.json', result)
    return config, result
