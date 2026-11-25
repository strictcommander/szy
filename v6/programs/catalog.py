"""按文件名对应采集时间戳；不把文件修改时间冒充采集时间。"""
import csv
from pathlib import Path
import re
import statistics
from common import Frame


def catalog(input_root):
    root = Path(input_root).resolve(strict=True)
    result = {}
    for camera in sorted(p for p in root.iterdir() if p.is_dir()):
        records, names = {}, set()
        with (camera/'frames.csv').open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ['index', 'timestamp', 'file']:
                raise ValueError(f'{camera.name}: 时间戳CSV字段不符合要求')
            for row in reader:
                if not row.get('index'):
                    continue
                index, timestamp = int(row['index']), int(row['timestamp'])
                filename = row['file']
                if filename != f'frame_{index:06d}.bmp' or timestamp < 0:
                    raise ValueError('时间戳索引或文件名错误')
                if index in records or filename in names:
                    raise ValueError('时间戳索引或文件名重复')
                records[index] = (timestamp, filename)
                names.add(filename)
        images = sorted(camera.glob('frame_*.bmp'))
        available = []
        for image in images:
            if re.fullmatch(r'frame_\d{6}\.bmp', image.name) is None:
                raise ValueError('不支持的图片名')
            index = int(image.stem[6:])
            if index not in records:
                raise ValueError(f'原图没有时间戳：{image}')
            timestamp, filename = records[index]
            available.append(Frame(camera.name, index, timestamp, image.resolve(strict=True)))
        if not available:
            raise ValueError(f'相机没有原图：{camera}')
        if any(b.timestamp <= a.timestamp for a,b in zip(available, available[1:])):
            raise ValueError(f'{camera.name}: 时间戳未严格递增')
        result[camera.name] = available
    if len(result) != 4:
        raise ValueError('当前v6要求四个相机目录')
    return result


def timing_report(cameras, seconds_per_tick, unit_verified):
    if seconds_per_tick <= 0:
        raise ValueError('时间戳计数单位必须为正')
    result = {}
    for camera, frames in cameras.items():
        intervals = [b.timestamp-a.timestamp for a,b in zip(frames, frames[1:])]
        if not intervals:
            raise ValueError('至少需要两张图计算帧间隔')
        period = statistics.median(intervals)*seconds_per_tick
        result[camera] = dict(images=len(frames), first=frames[0].index, last=frames[-1].index,
            first_timestamp=frames[0].timestamp, last_timestamp=frames[-1].timestamp,
            median_interval_ticks=statistics.median(intervals), median_interval_ms=period*1000,
            fps=1/period, interval_min_ms=min(intervals)*seconds_per_tick*1000,
            interval_max_ms=max(intervals)*seconds_per_tick*1000,
            index_gaps=[(a.index,b.index) for a,b in zip(frames,frames[1:]) if b.index != a.index+1])
    return dict(cameras=result, timestamp_seconds_per_tick=seconds_per_tick,
                timestamp_unit_verified=unit_verified, cross_camera_clock_alignment_verified=False,
                aggregate_fps=sum(x['fps'] for x in result.values()),
                note='原始时钟起点保留；不把同编号图片当作已经验证的同步时刻')
