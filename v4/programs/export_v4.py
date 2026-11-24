"""v4独立导出：正式坐标来自原图测量，MoSE3原始预测单独留存。"""
import runtime_environment
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import csv
import json
import math
import shutil
import time
import argparse

import cv2
import numpy as np

TASK = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 4096, 3000
DETAIL_HEADER = ['图片名', '相机', '识别状态', '圆心确定度', 'x_像素', 'y_像素',
    '原始模型x_像素', '原始模型y_像素', '轮廓中心x_像素', '轮廓中心y_像素',
    '中心差_像素', '轮廓长轴_像素', '轮廓短轴_像素', '轮廓残差', '模型可见性分数',
    '相对时间_秒', '原始时间戳', '图像可见性', '原因', '参考图片名', '片段编号',
    '坐标来源', '中心测量不确定度_像素', '中心测量方法', '关联候选编号']
TIMING_HEADER = ['记录类型', '统计范围', '用途', '相机', '片段编号', '图片编号', '图像数量',
    '加载_秒', '特征提取_秒', '联合处理_秒', '输出头_秒', '模型前向合计_秒',
    '读图_秒', 'CPU到GPU传输_秒', '处理历时_秒', '上传_秒', '图片导出累计进程_秒', '核验_秒', '说明']


def _dump_new(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def _write_csv(path, header, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _finite(value):
    return value is not None and math.isfinite(float(value))


def _optional_number(value):
    if value is None:
        return ''
    if not _finite(value):
        raise ValueError('输出记录含非有限数值')
    return float(value)


def _lower_y(value):
    return HEIGHT - 1 - float(value) if value is not None else ''


def _cameras(input_root):
    cameras = tuple(sorted(p.name for p in input_root.iterdir() if p.is_dir() and any(p.glob('frame_*.bmp'))))
    if len(cameras) != 4:
        raise ValueError('输入必须包含四个相机图片目录')
    return cameras


def _timestamps(input_root, frames, cameras=None):
    """时间戳是可选导出信息，不参与识别；不存在则保持空值。"""
    cameras = cameras if cameras is not None else _cameras(input_root)
    tables = {}
    for camera in cameras:
        source = input_root / camera / 'frames.csv'
        if not source.exists():
            tables[camera] = None
            continue
        image_frames = sorted(int(p.stem.removeprefix('frame_')) for p in (input_root/camera).glob('frame_*.bmp'))
        if not image_frames:
            raise ValueError('相机目录没有原始图片')
        sequence_start = image_frames[0]
        table = {}
        with source.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ['index', 'timestamp', 'file']:
                raise ValueError('时间戳表字段不符：' + str(source))
            previous = None
            for row in reader:
                index, tick = int(row['index']), int(row['timestamp'])
                if index in table or row['file'] != f'frame_{index:06d}.bmp':
                    raise ValueError('时间戳索引重复或文件名不符')
                if previous is not None and tick <= previous:
                    raise ValueError('时间戳没有严格递增')
                table[index] = tick
                previous = tick
        if sequence_start not in table or any(frame not in table for frame in frames):
            raise ValueError('已提供的时间戳表缺少所需帧')
        tables[camera] = dict(ticks=table, sequence_start=sequence_start)
    return tables


def _validate_observations(observations, input_root, cameras=None):
    if not observations:
        raise ValueError('没有观测记录')
    cameras = cameras if cameras is not None else _cameras(input_root)
    mapped = {}
    for original in observations:
        row = dict(original)
        camera, frame = row['camera'], int(row['frame'])
        if camera not in cameras or frame < 0:
            raise ValueError('相机不在输入目录内或帧号为负数')
        key = (frame, camera)
        if key in mapped:
            raise ValueError('重复观测：' + str(key))
        source = input_root / camera / f'frame_{frame:06d}.bmp'
        if Path(row['source']).resolve(strict=True) != source.resolve(strict=True):
            raise ValueError('观测原图路径不一致')
        if type(row['identified']) is not bool:
            raise TypeError('identified 必须为布尔值')
        status = row['identified']
        confidence = row['center_confidence']
        if status:
            if confidence not in ('可确认', '不确定'):
                raise ValueError('有效观测的圆心确定度错误')
            x, y = row['x_top'], row['y_top']
            if not (_finite(x) and _finite(y) and 0 <= x <= WIDTH-1 and 0 <= y <= HEIGHT-1):
                raise ValueError('有效坐标越界或非有限')
            # v4明确输出图像测量中心，不能在导出阶段再改动坐标。
            center = row.get('ellipse_center_top')
            if center is None or len(center) != 2 or [x, y] != list(center):
                raise ValueError('v4有效坐标必须等于识别阶段独立测得的影像中心')
            if row.get('raw_x_top') is None or row.get('raw_y_top') is None:
                raise ValueError('有效关联必须留存MoSE3原始预测')
        elif row.get('x_top') is not None or row.get('y_top') is not None or confidence != '无法判断':
            raise ValueError('缺失观测必须无有效坐标且确定度为无法判断')
        for name in ['raw_x_top', 'raw_y_top', 'visibility_logit', 'ellipse_residual', 'verification_distance_px', 'center_uncertainty_px']:
            if row.get(name) is not None and not _finite(row[name]):
                raise ValueError('非有限字段：' + name)
        if (row.get('raw_x_top') is None) != (row.get('raw_y_top') is None):
            raise ValueError('原始坐标必须成对出现')
        for name in ['ellipse_center_top', 'ellipse_axes_px']:
            value = row.get(name)
            if value is not None and (len(value) != 2 or not all(_finite(x) for x in value)):
                raise ValueError('轮廓字段格式错误：' + name)
        row.update(camera=camera, frame=frame, source=str(source))
        mapped[key] = row
    frames = sorted({key[0] for key in mapped})
    if frames != list(range(frames[0], frames[-1] + 1)):
        raise ValueError('同轮导出的帧号必须连续')
    if set(mapped) != {(frame, camera) for frame in frames for camera in cameras}:
        raise ValueError('四相机记录不完整')
    return frames, mapped


def _same_bytes(left, right):
    with left.open('rb') as a, right.open('rb') as b:
        while True:
            x, y = a.read(8*1024*1024), b.read(8*1024*1024)
            if x != y:
                raise ValueError('未识别输出与原始BMP内容不同')
            if not x:
                return


def _save_png_new(path, image):
    ok, encoded = cv2.imencode('.png', image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError('PNG编码失败')
    with path.open('xb') as stream:
        stream.write(encoded.tobytes())


def _panel(gray, row):
    # 缺少有效预测时展示完整原图，不在图中虚构目标位置。
    if row['identified']:
        point = (float(row['x_top']), float(row['y_top']))
    else:
        point = None
    canvas = np.full((640, 640, 3), 245, dtype=np.uint8)
    state = ('accepted; center confirmed' if row['center_confidence'] == '可确认' else 'accepted; center uncertain') if row['identified'] else 'missing; full image'
    label = f"{row['camera']}  frame_{row['frame']:06d}  {state}"
    cv2.putText(canvas, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)
    if point is None:
        resized = cv2.resize(gray, (640, round(HEIGHT*640/WIDTH)), interpolation=cv2.INTER_AREA)
        color = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        top = 34 + (606 - color.shape[0])//2
        canvas[top:top+color.shape[0], :] = color
    else:
        left = max(0, min(WIDTH-640, round(point[0])-320))
        top = max(0, min(HEIGHT-640, round(point[1])-320))
        color = cv2.cvtColor(gray[top:top+640, left:left+640], cv2.COLOR_GRAY2BGR)
        if row['identified']:
            cv2.circle(color, (round(point[0])-left, round(point[1])-top), 6, (0, 0, 255), -1, cv2.LINE_8)
        color = cv2.resize(color, (606, 606), interpolation=cv2.INTER_AREA)
        canvas[34:, 17:623] = color
    return canvas


def _export_frame(frame, frame_rows, run_dir):
    started = time.perf_counter()
    verify_seconds = 0.0
    panels = []
    for row in frame_rows:
        source = Path(row['source'])
        before = source.stat()
        gray = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
        if gray is None or gray.shape != (HEIGHT, WIDTH) or gray.dtype != np.uint8:
            raise ValueError('原图读取失败或尺寸不符：' + str(source))
        stem = f'frame_{frame:06d}'
        directory = run_dir / '原图标记' / row['camera']
        if row['identified']:
            destination = directory / (stem + '.png')
            expected = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            cv2.circle(expected, (round(row['x_top']), round(row['y_top'])), 6, (0, 0, 255), -1, cv2.LINE_8)
            _save_png_new(destination, expected)
            tick = time.perf_counter()
            actual = cv2.imread(str(destination), cv2.IMREAD_COLOR)
            if actual is None or not np.array_equal(actual, expected):
                raise ValueError('识别图未严格保留原图像素和规定红点')
        else:
            destination = directory / (stem + '.bmp')
            # 目录由本轮独占新建，且每张文件名唯一，绝不覆盖已有结果。
            if destination.exists():
                raise FileExistsError(str(destination))
            shutil.copy2(source, destination)
            tick = time.perf_counter()
            _same_bytes(source, destination)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError('导出期间原图发生变化')
        verify_seconds += time.perf_counter() - tick
        panels.append(_panel(gray, row))
    composite = np.concatenate([np.concatenate(panels[:2], axis=1), np.concatenate(panels[2:], axis=1)], axis=0)
    destination = run_dir / '四视角图' / f'frame_{frame:06d}_四视角.png'
    _save_png_new(destination, composite)
    tick = time.perf_counter()
    actual = cv2.imread(str(destination), cv2.IMREAD_COLOR)
    if actual is None or not np.array_equal(actual, composite):
        raise ValueError('四视角图写入核验失败')
    verify_seconds += time.perf_counter() - tick
    return dict(frame=frame, images=5, wall_seconds=time.perf_counter()-started, verify_seconds=verify_seconds)


def _detail_row(row, ticks):
    camera, frame = row['camera'], row['frame']
    center, axes = row.get('ellipse_center_top'), row.get('ellipse_axes_px')
    reference = row.get('reference_frame')
    timestamp = ticks[camera]
    raw_tick = '' if timestamp is None else timestamp['ticks'][frame]
    relative_time = '' if timestamp is None else (raw_tick-timestamp['ticks'][timestamp['sequence_start']])/1e9
    return [f'frame_{frame:06d}.bmp', camera, int(row['identified']), row['center_confidence'],
        _optional_number(row.get('x_top')), _lower_y(row.get('y_top')),
        _optional_number(row.get('raw_x_top')), _lower_y(row.get('raw_y_top')),
        _optional_number(center[0]) if center is not None else '', _lower_y(center[1]) if center is not None else '',
        _optional_number(row.get('verification_distance_px')),
        _optional_number(axes[0]) if axes is not None else '', _optional_number(axes[1]) if axes is not None else '',
        _optional_number(row.get('ellipse_residual')), _optional_number(row.get('visibility_logit')),
        relative_time, raw_tick,
        row.get('image_visibility', 'program_verified' if row['identified'] else 'unresolved'), row.get('reason', ''),
        f'frame_{int(reference):06d}.bmp' if reference is not None else '', row.get('clip_id', ''),
        '原图白斑影像中心' if row['identified'] else '',
        _optional_number(row.get('center_uncertainty_px')),
        row.get('measurement_method', ''), row.get('candidate_id', '')]


def _timing_row(record, scope):
    frames = record.get('frames', [])
    if isinstance(frames, int):
        frames = [frames]
    if not isinstance(frames, (list, tuple)):
        raise TypeError('计时记录的 frames 必须是帧号列表')
    return ['作业', scope, record.get('purpose', ''), record.get('camera', ''),
        record.get('clip_id', record.get('job', '')), ','.join(str(x) for x in frames), len(frames), '',
        _optional_number(record.get('feature_seconds')), _optional_number(record.get('joint_seconds')),
        _optional_number(record.get('head_seconds')), _optional_number(record.get('total_seconds')),
        _optional_number(record.get('read_seconds')), _optional_number(record.get('transfer_seconds')),
        _optional_number(record.get('wall_seconds')), '', '', '', record.get('note', '')]


def _stage_timing_rows(metadata, scope):
    """分别列出扫描、累计进程和主控总计，避免包含关系被误当相加项。"""
    rows = []
    scan = metadata.get('scan')
    if scan is not None:
        note = '自动检测的实际墙钟时间。'
        if metadata.get('scan_reused', False):
            note += '本次复用已完成扫描，此行来自已保存的扫描记录。'
        else:
            note += '已包含在主控处理总计内，不能再次相加。'
        row = ['']*len(TIMING_HEADER)
        row[0], row[1], row[2] = '自动检测', scope, '全图候选检测和机体身份初始化'
        row[6], row[14], row[18] = scan.get('images', ''), _optional_number(scan['wall_seconds']), note
        rows.append(row)
    if metadata.get('detection_process_seconds') is not None:
        row = ['']*len(TIMING_HEADER)
        row[0], row[1], row[2] = '检测累计进程时间', scope, '各图片检测耗时之和'
        row[14] = _optional_number(metadata['detection_process_seconds'])
        row[18] = '多进程累计时间，不能当作扫描墙钟时间，也不能与主控总计相加。'
        rows.append(row)
    if metadata.get('processing_wall_seconds') is not None:
        reused = bool(metadata.get('scan_reused', False))
        row = ['']*len(TIMING_HEADER)
        row[0], row[1], row[2] = '主控处理总计', scope, '导出前主控墙钟时间'
        row[14] = _optional_number(metadata['processing_wall_seconds'])
        row[18] = ('scan_reused=' + str(reused).lower() + '；' +
            ('不含此前扫描；' if reused else '包含本次扫描；') +
            '包含模型加载、数据整理和推理，不能与模型三阶段或加载时间重复相加。')
        rows.append(row)
    return rows


def _verify_csv(path, header, expected):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        actual = list(csv.reader(stream))
    wanted = [header] + [[str(value) if value is not None else '' for value in row] for row in expected]
    if actual != wanted:
        raise ValueError('CSV回读内容不符：' + str(path))


def export_run(run_dir, observations, timings, metadata, input_root, record_dir=None):
    """新建run_dir，导出3份CSV及图像，返回已核验文件数量与实际耗时。"""
    started = time.perf_counter()
    run_dir, input_root = Path(run_dir).resolve(), Path(input_root).resolve(strict=True)
    record_dir = Path(record_dir).resolve(strict=True) if record_dir is not None else TASK / 'tmp' / run_dir.name
    if run_dir == input_root or run_dir.is_relative_to(input_root) or input_root.is_relative_to(run_dir):
        raise ValueError('导出目录不得与原图目录重叠')
    if run_dir.exists():
        raise FileExistsError(str(run_dir))
    cameras = _cameras(input_root)
    frames, mapped = _validate_observations(observations, input_root, cameras)
    stem = f'frame_{frames[0]:06d}' if len(frames)==1 else f'frame_{frames[0]:06d}-frame_{frames[-1]:06d}'
    if stem not in run_dir.name:
        raise ValueError('结果目录名必须包含实际输入帧范围：' + stem)
    ticks = _timestamps(input_root, frames, cameras)
    loading = _optional_number(metadata.get('load_seconds'))
    log_path = record_dir / 'export_complete.json'
    if log_path.exists():
        raise FileExistsError(str(log_path))
    run_dir.mkdir()
    (run_dir / '四视角图').mkdir()
    (run_dir / '原图标记').mkdir()
    for camera in cameras:
        (run_dir / '原图标记' / camera).mkdir()
    records = []
    tick = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_export_frame, frame, [mapped[(frame, camera)] for camera in cameras], run_dir) for frame in frames]
        try:
            for future in as_completed(futures):
                records.append(future.result())
                if len(records) % 16 == 0 or len(records) == len(frames):
                    print(json.dumps(dict(event='export', completed=len(records), total=len(frames)), ensure_ascii=False), flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    records.sort(key=lambda item: item['frame'])
    image_wall = time.perf_counter() - tick
    recognition_header = ['图片名']
    for camera in cameras:
        recognition_header += [camera + '_识别状态', camera + '_圆心确定度']
    recognition_rows = []
    for frame in frames:
        row = [f'frame_{frame:06d}.bmp']
        for camera in cameras:
            item = mapped[(frame, camera)]
            row += [int(item['identified']), item['center_confidence']]
        recognition_rows.append(row)
    detail_rows = [_detail_row(mapped[(frame, camera)], ticks) for frame in frames for camera in cameras]
    timing_rows = [_timing_row(record, stem) for record in timings]
    loading_row = ['模型加载', stem, '全程序', '', '', '', '', loading] + ['']*11
    timing_rows.insert(0, loading_row)
    timing_rows.extend(_stage_timing_rows(metadata, stem))
    export_row = ['导出统计', stem, '全程序', '', '', '', 5*len(frames), '', '', '', '', '', '', '',
        image_wall, 0, sum(x['wall_seconds'] for x in records), sum(x['verify_seconds'] for x in records),
        '图像导出累计时间含逐字节/像素核验；并行累计时间不能当墙钟时间。输入已在服务器，上传为0。']
    timing_rows.append(export_row)
    outputs = [
        (run_dir / (stem+'_识别结果.csv'), recognition_header, recognition_rows),
        (run_dir / (stem+'_坐标明细.csv'), DETAIL_HEADER, detail_rows),
        (run_dir / (stem+'_运行时间.csv'), TIMING_HEADER, timing_rows)]
    verify_start = time.perf_counter()
    for path, header, rows in outputs:
        if any(len(row) != len(header) for row in rows):
            raise ValueError('CSV列数错误：' + str(path))
        _write_csv(path, header, rows)
        _verify_csv(path, header, rows)
    expected = {path.relative_to(run_dir).as_posix() for path, _, _ in outputs}
    for frame in frames:
        expected.add(f'四视角图/frame_{frame:06d}_四视角.png')
        for camera in cameras:
            ext = 'png' if mapped[(frame, camera)]['identified'] else 'bmp'
            expected.add(f'原图标记/{camera}/frame_{frame:06d}.{ext}')
    actual = {path.relative_to(run_dir).as_posix() for path in run_dir.rglob('*') if path.is_file()}
    if actual != expected:
        raise ValueError('最终结果文件清单不符')
    result = dict(status='complete', run_dir=str(run_dir), input_root=str(input_root), frames=frames,
        cameras=list(cameras), timestamp_available={camera: ticks[camera] is not None for camera in cameras},
        observations=len(mapped), identified=sum(x['identified'] for x in mapped.values()),
        passed=len(expected), failed=0, image_files=5*len(frames), csv_files=3,
        image_export_wall_seconds=image_wall, image_process_seconds=sum(x['wall_seconds'] for x in records),
        image_verification_process_seconds=sum(x['verify_seconds'] for x in records),
        csv_inventory_verification_seconds=time.perf_counter()-verify_start,
        export_total_seconds=time.perf_counter()-started, coordinate_origin='左下角像素中心',
        no_hash_check=True, timing_records=records,
        coordinate_definition='原图白斑影像中心；并非已标定的实体圆心透视投影',
        accuracy_verified=False)
    _dump_new(log_path, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--input-root', type=Path, required=True)
    args = parser.parse_args()
    record = args.run_dir.resolve(strict=True)
    completed = json.loads((record/'recognition_complete.json').read_text(encoding='utf-8'))
    if completed.get('status') != 'complete':
        raise RuntimeError('识别没有成功完成，拒绝导出')
    observations = json.loads((record/'observations.json').read_text(encoding='utf-8'))
    if completed.get('observations') != len(observations):
        raise ValueError('识别完成记录与观测数量不符')
    timings = json.loads((record/'timings.json').read_text(encoding='utf-8'))
    metadata = json.loads((record/'metadata.json').read_text(encoding='utf-8'))
    result = export_run(args.output_dir, observations, timings, metadata, args.input_root, record)
    print(json.dumps(dict(event='export_complete', observations=result['observations'], passed=result['passed'], failed=0), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
