"""v4.2交付完整性核验：检查记录、原图及输出像素，不判断识别真值。"""
import runtime_environment
import argparse
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from export_v4 import HEIGHT, WIDTH, DETAIL_HEADER, TIMING_HEADER, _panel, _validate_observations, _cameras, _dump_new


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def number_equals(text, value):
    return text == '' if value is None else math.isfinite(float(text)) and float(text) == float(value)


def verify_run(run_dir, output_dir, input_root):
    started = time.perf_counter()
    run_dir, output_dir, input_root = map(lambda x: Path(x).resolve(strict=True), (run_dir, output_dir, input_root))
    report_path = run_dir/'verification_complete.json'
    if report_path.exists():
        raise FileExistsError(str(report_path))
    completion = json.loads((run_dir/'export_complete.json').read_text(encoding='utf-8'))
    if completion.get('status') != 'complete' or completion.get('failed') != 0:
        raise RuntimeError('导出没有成功完成，拒绝最终核验')
    if Path(completion['run_dir']).resolve() != output_dir:
        raise ValueError('导出记录对应其他结果目录')
    observations = json.loads((run_dir/'observations.json').read_text(encoding='utf-8'))
    cameras = _cameras(input_root)
    frames, mapped = _validate_observations(observations, input_root, cameras)
    for camera in cameras:
        actual_frames = sorted(int(p.stem[6:]) for p in (input_root/camera).glob('frame_*.bmp'))
        if actual_frames != frames:
            raise ValueError('最终观测没有覆盖该输入目录全部原图')
    if completion['observations'] != len(mapped) or completion['frames'] != frames:
        raise ValueError('完成记录的范围或数量不符')
    stem = f'frame_{frames[0]:06d}' if len(frames) == 1 else f'frame_{frames[0]:06d}-frame_{frames[-1]:06d}'
    detail_path = output_dir/(stem+'_坐标明细.csv')
    detail_header, details = read_csv(detail_path)
    if detail_header != DETAIL_HEADER or len(details) != len(mapped):
        raise ValueError('坐标CSV字段或行数不符')
    detail_map = {}
    for item in details:
        key = (int(item['图片名'][6:12]), item['相机'])
        if key in detail_map or key not in mapped:
            raise ValueError('坐标CSV重复或出现未知观测')
        detail_map[key] = item
        row = mapped[key]
        if item['图片名'] != f"frame_{row['frame']:06d}.bmp" or item['识别状态'] != str(int(row['identified'])) or item['圆心确定度'] != row['center_confidence']:
            raise ValueError('坐标CSV状态与识别记录不一致')
        # 独立按坐标定义检查；不调用导出层的行转换函数。
        for field, source, invert in [('x_像素', 'x_top', False), ('y_像素', 'y_top', True),
                                      ('原始模型x_像素', 'raw_x_top', False), ('原始模型y_像素', 'raw_y_top', True)]:
            value = row.get(source)
            value = HEIGHT-1-float(value) if value is not None and invert else value
            if not number_equals(item[field], value):
                raise ValueError('CSV坐标或上下原点换算错误：'+field)
        if row['identified'] and item['坐标来源'] != '原图白斑影像中心':
            raise ValueError('正式坐标来源标签错误')
    recognition_path = output_dir/(stem+'_识别结果.csv')
    recognition_header, recognition = read_csv(recognition_path)
    expected_header = ['图片名'] + [name for c in cameras for name in (c+'_识别状态', c+'_圆心确定度')]
    if recognition_header != expected_header or len(recognition) != len(frames):
        raise ValueError('识别CSV字段或数量不符')
    for frame, item in zip(frames, recognition):
        if item['图片名'] != f'frame_{frame:06d}.bmp':
            raise ValueError('识别CSV帧序错误')
        for camera in cameras:
            row = mapped[frame, camera]
            if item[camera+'_识别状态'] != str(int(row['identified'])) or item[camera+'_圆心确定度'] != row['center_confidence']:
                raise ValueError('两份CSV状态不一致')
    timing_path = output_dir/(stem+'_运行时间.csv')
    timing_header, timing_rows = read_csv(timing_path)
    if timing_header != TIMING_HEADER or not timing_rows:
        raise ValueError('计时CSV字段或数量不符')
    expected_files = {p.relative_to(output_dir).as_posix() for p in (detail_path, recognition_path, timing_path)}
    for frame in frames:
        panels = []
        for camera in cameras:
            row = mapped[frame, camera]
            source = Path(row['source'])
            gray = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
            if gray is None or gray.shape != (HEIGHT, WIDTH) or gray.dtype != np.uint8:
                raise ValueError('核验原图格式错误')
            ext = '.png' if row['identified'] else '.bmp'
            relative = f'原图标记/{camera}/frame_{frame:06d}{ext}'
            expected_files.add(relative)
            if not row['identified']:
                link = output_dir / relative
                if not link.is_symlink() or link.resolve(strict=True) != source.resolve(strict=True):
                    raise ValueError('未标记原图没有链接到对应input原图')
            actual = cv2.imread(str(output_dir/relative), cv2.IMREAD_UNCHANGED)
            if row['identified']:
                if actual is None or actual.shape != (HEIGHT, WIDTH, 3):
                    raise ValueError('有效结果图片尺寸或通道错误')
                # 用独立圆盘掩膜验证红点；核验代码不调用导出层的画点函数。
                x, y = round(row['x_top']), round(row['y_top'])
                yy, xx = np.ogrid[:HEIGHT, :WIDTH]
                mask = (xx-x)**2 + (yy-y)**2 <= 36
                if not np.all(actual[mask] == np.array([0, 0, 255], np.uint8)):
                    raise ValueError('红点位置或颜色不符')
                for channel in range(3):
                    if not np.array_equal(actual[:, :, channel][~mask], gray[~mask]):
                        raise ValueError('红点之外的原图像素被改变')
            elif actual is None or not np.array_equal(actual, gray):
                raise ValueError('缺失结果没有完整保留原始灰度图像')
            panels.append(_panel(gray, row))
        wanted = np.concatenate([np.concatenate(panels[:2], axis=1), np.concatenate(panels[2:], axis=1)], axis=0)
        relative = f'四视角图/frame_{frame:06d}_四视角.png'
        expected_files.add(relative)
        actual = cv2.imread(str(output_dir/relative), cv2.IMREAD_COLOR)
        if actual is None or not np.array_equal(actual, wanted):
            raise ValueError('四视角图与观测记录不一致')
        if (frames.index(frame)+1) % 16 == 0 or frame == frames[-1]:
            print(json.dumps(dict(event='verification', completed=frames.index(frame)+1, total=len(frames)), ensure_ascii=False), flush=True)
    actual_files = {p.relative_to(output_dir).as_posix() for p in output_dir.rglob('*') if p.is_file()}
    if actual_files != expected_files:
        raise ValueError('正式交付文件清单不符')
    configuration = json.loads((run_dir/'configuration.json').read_text(encoding='utf-8'))
    original_inventory = configuration['input_inventory']
    current_inventory = {}
    for camera in cameras:
        for frame in frames:
            path = input_root/camera/f'frame_{frame:06d}.bmp'
            stat = path.stat()
            current_inventory[f'{camera}/{path.name}'] = [stat.st_size, stat.st_mtime_ns]
    if original_inventory != current_inventory:
        raise RuntimeError('识别或导出期间原图清单或属性发生变化')
    report = dict(status='complete', passed=len(expected_files), failed=0, observations=len(mapped),
                  identified=sum(r['identified'] for r in mapped.values()), frame_groups=len(frames),
                  result_dir=str(output_dir), input_root=str(input_root), no_hash_check=True,
                  original_inventory_unchanged=True, wall_seconds=time.perf_counter()-started,
                  scope='记录与文件完整性、坐标换算、红点位置、缺失原图及四视图像素一致性',
                  accuracy_verified=False, accuracy_note='没有独立真值，核验通过不代表识别率或实体圆心精度已验证')
    _dump_new(report_path, report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--input-root', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify_run(args.run_dir, args.output_dir, args.input_root), ensure_ascii=False), flush=True)
