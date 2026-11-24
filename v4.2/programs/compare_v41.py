"""只在新结果完整核验以后，独立比较v4.2与旧版输出；不参与识别。"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time


DETECTION_FIELDS = ('camera', 'frame', 'markers', 'identity', 'independent_identity_marker_count')
DIAGNOSTIC_FIELDS = ('method', 'mser_regions', 'measured_before_dedup', 'candidates',
                     'rejected_by_reason', 'reliable_centers')
CONFIG_FIELDS = ('cameras', 'frames', 'input_inventory', 'detector', 'identity',
                 'manual_seed', 'prior_result_input', 'coordinate_definition')

# 仅供新结果完成后的差异索引；识别进程不导入本模块或使用这些帧号。
REVIEW_INTERVALS = {
    'BC-PC01-C0': ((189, 214), (476, 498)),
    'BC-PC01-C1': ((189, 214), (502, 524)),
    'BC-PC08-C0': ((347, 366), (787, 806)),
    'BC-PC08-C1': ((364, 410), (603, 610), (810, 817)),
}
HISTORICAL_REGRESSIONS = {
    'BC-PC01-C1': (526,),
    'BC-PC08-C1': (414, *range(422, 427), *range(428, 432), 435, 438, 439, 602),
}


def review_groups():
    return {
        'user_requested_intervals_201': {
            (camera, frame) for camera, intervals in REVIEW_INTERVALS.items()
            for first, last in intervals for frame in range(first, last + 1)},
        'historical_v3_to_v31_regressions_15': {
            (camera, frame) for camera, frames in HISTORICAL_REGRESSIONS.items() for frame in frames},
    }


def focused_review(previous, current, detections, baseline_output, current_output):
    """逐项记录指定区间的状态和拒绝证据，不把旧版接受当作识别真值。"""
    groups = {}
    for name, keys in review_groups().items():
        rows = []
        for camera, frame in sorted(keys & current.keys()):
            key = camera, frame
            old, new = previous[key], current[key]
            change = ('added' if new['identified'] else 'still_missing') if not old['identified'] else (
                'retained' if new['identified'] else 'regressed')
            rows.append(dict(camera=camera, frame=frame, acceptance_change=change,
                             baseline_observation=normalized_source(old), current_observation=normalized_source(new),
                             formal_coordinate_change=coordinate_change(old, new),
                             raw_model_coordinate_change=coordinate_change(old, new, 'raw_'),
                             detection_evidence=detections[key],
                             review_images=review_images(old, new, baseline_output, current_output)))
        counts = Counter(row['acceptance_change'] for row in rows)
        groups[name] = dict(requested_count=len(keys), compared_count=len(rows),
                            outside_input_range=[dict(camera=camera, frame=frame) for camera, frame in sorted(keys-current.keys())],
                            acceptance_counts=dict(counts), rows=rows)
    return dict(groups=groups, accuracy_verified=False,
                scope='指定区间逐项差异和程序拒绝证据；复查图片索引不代表人工或真值核验。15帧来自v3到v3.1的历史退步，与本次退步数量分别记录。')


def read_json(path):
    def invalid_constant(value):
        raise ValueError('比较数据含有非有限数字：' + value)
    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            invalid_constant(value)
        return number
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('JSON记录字段重复：' + key)
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=invalid_constant,
                      parse_float=finite_float, object_pairs_hook=unique_object)


def save_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def require_completed(run):
    """必须先检查新运行完成标记，再允许触碰基线目录。"""
    records = {}
    for stage in ('recognition', 'export', 'verification'):
        record = read_json(run / (stage + '_complete.json'))
        if record.get('status') != 'complete' or record.get('failed', 0) != 0:
            raise ValueError('运行尚未通过完整核验：' + str(run / (stage + '_complete.json')))
        records[stage] = record
    if len({record['observations'] for record in records.values()}) != 1:
        raise ValueError('完成标记中的观测数量不一致：' + str(run))
    return records


def field_differences(left, right, path='$'):
    """保留全部不同字段及增删项，不做哈希或数值容差放宽。"""
    if type(left) is not type(right):
        yield dict(field=path, baseline=left, current=right)
    elif isinstance(left, dict):
        for key in sorted(left.keys() | right.keys()):
            if key not in left or key not in right:
                yield dict(field=path + '.' + key, baseline_present=key in left,
                           current_present=key in right, baseline=left.get(key), current=right.get(key))
            else:
                yield from field_differences(left[key], right[key], path + '.' + key)
    elif isinstance(left, list):
        if len(left) != len(right):
            yield dict(field=path + '.length', baseline=len(left), current=len(right))
        for index, (old, new) in enumerate(zip(left, right)):
            yield from field_differences(old, new, f'{path}[{index}]')
        for index in range(min(len(left), len(right)), max(len(left), len(right))):
            yield dict(field=f'{path}[{index}]', baseline_present=index < len(left),
                       current_present=index < len(right), baseline=left[index] if index < len(left) else None,
                       current=right[index] if index < len(right) else None)
    elif left != right:
        yield dict(field=path, baseline=left, current=right)


def first_difference(left, right, path='$'):
    """保留重复性探针使用的首差接口；正式报告始终遍历全部差异。"""
    return next(field_differences(left, right, path), None)


def keyed_observations(rows):
    result = {}
    for row in rows:
        if not {'camera', 'frame', 'source', 'identified', 'x_top', 'y_top', 'raw_x_top', 'raw_y_top'} <= row.keys():
            raise ValueError('观测记录缺少必要字段')
        if type(row['camera']) is not str or type(row['frame']) is not int or type(row['identified']) is not bool:
            raise ValueError('观测相机、帧编号或识别状态格式不符')
        for axes in (('x_top', 'y_top'), ('raw_x_top', 'raw_y_top')):
            values = [row.get(axis) for axis in axes]
            if any(value is None for value in values) and not all(value is None for value in values):
                raise ValueError('坐标分量缺失不一致')
            if any(value is not None and (type(value) not in (int, float) or not math.isfinite(value)) for value in values):
                raise ValueError('坐标必须为有限数字或空值')
        if row['identified'] != (row['x_top'] is not None and row['y_top'] is not None):
            raise ValueError('正式坐标与识别状态不一致')
        key = (row['camera'], row['frame'])
        if key in result:
            raise ValueError('观测记录重复：' + str(key))
        result[key] = row
    return result


def normalized_source(row, field='source'):
    row = dict(row)
    path = Path(row.pop(field))
    if path.name != f"frame_{row['frame']:06d}.bmp" or path.parent.name != row['camera']:
        raise ValueError('原图路径与相机帧编号不符：' + str(path))
    # 输入根目录可迁移，文件所属相机和帧已核对；不把运行路径当作识别差异。
    return row


def detection_semantics(row):
    result = {key: row[key] for key in DETECTION_FIELDS}
    result['detector_diagnostics'] = {key: row['detector_diagnostics'][key] for key in DIAGNOSTIC_FIELDS}
    normalized_source(row)
    return result


def job_semantics(row):
    result = {key: value for key, value in row.items() if key != 'timing'}
    result['entries'] = [normalized_source(entry, 'path') for entry in row['entries']]
    return result


def timing_summary(run, complete):
    timing = read_json(run / 'timings.json')
    scan = read_json(run / 'scan_complete.json')
    return dict(scan_seconds=scan['wall_seconds'],
                recognition_including_scan_seconds=complete['recognition']['wall_seconds'],
                model_forward_seconds=sum(row['total_seconds'] for row in timing),
                image_preparation_seconds=sum(row['read_seconds'] for row in timing),
                export_seconds=complete['export']['export_total_seconds'],
                verification_seconds=complete['verification']['wall_seconds'])


def coordinate_change(previous, actual, prefix=''):
    axes = (prefix+'x_top', prefix+'y_top')
    if any(row.get(axis) is None for row in (previous, actual) for axis in axes):
        return None
    dx, dy = (actual[axis] - previous[axis] for axis in axes)
    return dict(baseline=[previous[axis] for axis in axes], current=[actual[axis] for axis in axes],
                dx_px=dx, dy_px=dy, distance_px=math.hypot(dx, dy))


def distance_summary(changes):
    values = sorted(change['distance_px'] for change in changes)
    if not values:
        return dict(count=0, changed_count=0, mean_px=None, rms_px=None, median_px=None, p95_px=None, max_px=None)
    def percentile(fraction):
        position = (len(values)-1)*fraction
        low, high = math.floor(position), math.ceil(position)
        return values[low] + (values[high]-values[low])*(position-low)
    return dict(count=len(values), changed_count=sum(value != 0 for value in values),
                mean_px=sum(values)/len(values), rms_px=math.sqrt(sum(value*value for value in values)/len(values)),
                median_px=percentile(.5), p95_px=percentile(.95), max_px=values[-1])


def review_images(previous, actual, baseline_output, current_output):
    """根据已完成的导出记录构造复查索引，不读取图片或参与选点。"""
    result = {}
    for label, row, output in (('baseline', previous, baseline_output), ('current', actual, current_output)):
        extension = '.png' if row['identified'] else '.bmp'
        result[label] = dict(
            marked_image=str(output/'原图标记'/row['camera']/f"frame_{row['frame']:06d}{extension}"),
            four_view_image=str(output/'四视角图'/f"frame_{row['frame']:06d}_四视角.png"))
    return result


def model_jobs(run, expected_count):
    result, numbers = {}, set()
    for path in sorted((run/'jobs').iterdir()):
        if not path.is_file() or path.suffix != '.json':
            raise ValueError('模型作业目录含有非预期文件：' + str(path))
        row = job_semantics(read_json(path))
        number = row['job_number']
        if type(number) is not int or number in numbers:
            raise ValueError('模型作业编号重复或格式错误')
        if path.name != f"{number:05d}_{row['purpose']}.json":
            raise ValueError('模型作业文件名与记录不符')
        numbers.add(number)
        result[path.name] = row
    if numbers != set(range(expected_count)):
        raise ValueError('模型作业清单缺失或与完成记录数量不一致')
    return result


def compare_runs(run_dir, baseline_run, comparison_mode='strict'):
    if comparison_mode not in ('strict', 'report'):
        raise ValueError('比较模式必须是strict或report')
    start = time.perf_counter()
    run = Path(run_dir).resolve(strict=True)
    completion = require_completed(run)
    if (run / 'comparison_report.json').exists() or (run / 'comparison_complete.json').exists():
        raise FileExistsError('比较报告已存在，拒绝覆盖')
    # 这是本进程首次读取旧版本路径，发生在新结果三项完成检查之后。
    baseline = Path(baseline_run).resolve(strict=True)
    if run == baseline or run.is_relative_to(baseline) or baseline.is_relative_to(run):
        raise ValueError('新旧运行目录必须分离')
    baseline_completion = require_completed(baseline)
    current_output = Path(completion['export']['run_dir'])
    baseline_output = Path(baseline_completion['export']['run_dir'])
    if not current_output.is_absolute() or not baseline_output.is_absolute():
        raise ValueError('导出完成记录中的结果根目录必须为绝对路径')
    config, old_config = read_json(run / 'configuration.json'), read_json(baseline / 'configuration.json')
    differences, checked, changed = [], Counter(), Counter()

    def check(category, key, old, new):
        checked[category] += 1
        fields = list(field_differences(old, new))
        if fields:
            changed[category] += 1
            differences.extend(dict(category=category, key=key, **difference) for difference in fields)

    check('configuration', 'semantic_configuration',
          {key: old_config[key] for key in CONFIG_FIELDS}, {key: config[key] for key in CONFIG_FIELDS})
    seed_field = 'opencv_rng_seed_per_image'
    random_state_policy = dict(
        baseline=dict(recorded=seed_field in old_config, per_image_seed=old_config.get(seed_field)),
        current=dict(recorded=seed_field in config, per_image_seed=config.get(seed_field)),
        note='旧版未记录逐图种子时，其随机状态可跨帧延续；当前配置记录每张图检测前的固定种子，差异不用于反向修补识别')
    check('configuration', seed_field, random_state_policy['baseline'], random_state_policy['current'])
    cameras, frames = config['cameras'], config['frames']
    if len(cameras) != len(set(cameras)) or len(frames) != len(set(frames)):
        raise ValueError('配置中的相机或帧编号重复')
    if old_config['cameras'] != cameras or old_config['frames'] != frames:
        raise ValueError('新旧输入的相机或帧范围不一致，不能作为同批比较')
    if old_config['input_inventory'] != config['input_inventory']:
        raise ValueError('新旧输入的文件清单或属性不一致')
    expected = {(camera, frame) for camera in cameras for frame in frames}
    if set(config['input_inventory']) != {f'{camera}/frame_{frame:06d}.bmp' for camera, frame in expected}:
        raise ValueError('输入文件清单与相机帧范围不一致')
    current = keyed_observations(read_json(run / 'observations.json'))
    old = keyed_observations(read_json(baseline / 'observations.json'))
    if set(current) != expected or len(current) != completion['recognition']['observations']:
        raise ValueError('新观测清单与输入范围或完成记录不符')
    if set(old) != expected or len(old) != baseline_completion['recognition']['observations']:
        raise ValueError('旧观测清单与完成记录不符')
    check('observation_keys', 'camera_frame_keys', sorted(old), sorted(current))
    added, regressed, common_coordinates, available_raw_changes = [], [], [], []
    center_shift = raw_shift = 0.0
    for key in sorted(expected & set(old)):
        previous, actual = old[key], current[key]
        check('observations', list(key), normalized_source(previous), normalized_source(actual))
        if actual['identified'] and not previous['identified']:
            added.append(dict(camera=key[0], frame=key[1],
                              review_images=review_images(previous, actual, baseline_output, current_output)))
        if previous['identified'] and not actual['identified']:
            regressed.append(dict(camera=key[0], frame=key[1],
                                  review_images=review_images(previous, actual, baseline_output, current_output)))
        if previous['identified'] and actual['identified']:
            formal = coordinate_change(previous, actual)
            coordinate_record = dict(camera=key[0], frame=key[1], formal=formal,
                                     raw_model=coordinate_change(previous, actual, 'raw_'))
            if formal['distance_px'] != 0:
                coordinate_record['review_images'] = review_images(previous, actual, baseline_output, current_output)
            common_coordinates.append(coordinate_record)
            center_shift = max(center_shift, formal['distance_px'])
        raw = coordinate_change(previous, actual, 'raw_')
        if raw is not None:
            available_raw_changes.append(dict(camera=key[0], frame=key[1], **raw))
            raw_shift = max(raw_shift, raw['distance_px'])
    detection_names = {f'{camera}_{frame:06d}.json' for camera, frame in expected}
    for folder in (run / 'detections', baseline / 'detections'):
        if {path.name for path in folder.iterdir() if path.is_file()} != detection_names:
            raise ValueError('扫描文件清单与比较范围不符：' + str(folder))
    detection_changes, review_detections = [], {}
    requested_review_keys = set().union(*review_groups().values())
    for number, name in enumerate(sorted(detection_names), 1):
        previous = detection_semantics(read_json(baseline / 'detections' / name))
        actual = detection_semantics(read_json(run / 'detections' / name))
        for row in (previous, actual):
            if name != f"{row['camera']}_{row['frame']:06d}.json":
                raise ValueError('扫描文件中的相机帧编号与文件名不符')
        check('detections', name, previous, actual)
        key = actual['camera'], actual['frame']
        if key in requested_review_keys:
            review_detections[key] = {
                label: dict(candidate_count=len(row['markers']), identity=row['identity'],
                            independent_identity_marker_count=row['independent_identity_marker_count'],
                            detector_diagnostics=row['detector_diagnostics'])
                for label, row in (('baseline', previous), ('current', actual))}
        if previous != actual:
            detection_changes.append(dict(camera=actual['camera'], frame=actual['frame'],
                baseline_candidate_count=len(previous['markers']), current_candidate_count=len(actual['markers']),
                candidates_changed=previous['markers'] != actual['markers'],
                identity_changed=previous['identity'] != actual['identity'],
                diagnostics_changed=previous['detector_diagnostics'] != actual['detector_diagnostics']))
        if number % 64 == 0 or number == len(detection_names):
            print(json.dumps(dict(event='comparison', stage='detections', completed=number,
                                 total=len(detection_names), differences=len(differences))), flush=True)
    for name in ('automatic_seeds.json', 'tracking_configuration.json'):
        check('initialization_and_rules', name, read_json(baseline / name), read_json(run / name))
    current_jobs = model_jobs(run, completion['recognition']['jobs'])
    old_jobs = model_jobs(baseline, baseline_completion['recognition']['jobs'])
    check('job_keys', 'jobs', sorted(old_jobs), sorted(current_jobs))
    job_names = sorted(current_jobs.keys() | old_jobs.keys())
    for number, name in enumerate(job_names, 1):
        check('jobs', name, old_jobs.get(name), current_jobs.get(name))
        if number % 64 == 0 or number == len(job_names):
            print(json.dumps(dict(event='comparison', stage='jobs', completed=number,
                                 total=len(job_names), differences=len(differences))), flush=True)
    review = focused_review(old, current, review_detections, baseline_output, current_output)
    failed = sum(changed.values()) if comparison_mode == 'strict' else 0
    report = dict(status='complete' if not failed else 'failed', comparison_mode=comparison_mode,
                  current_version=config['version'], baseline_version=old_config['version'],
                  comparison_completed=True, equivalence_verified=not differences,
                  passed=sum(checked.values()) - failed, failed=failed, checks_by_category=dict(checked),
                  difference_count=len(differences), changed_records=sum(changed.values()),
                  changed_records_by_category=dict(changed), unchanged_records=sum(checked.values())-sum(changed.values()),
                  random_state_policy=random_state_policy,
                  observations=len(current), identified=sum(row['identified'] for row in current.values()),
                  baseline_identified=sum(row['identified'] for row in old.values()),
                  changed_acceptance=len(added)+len(regressed), added_acceptances=added, regressed_acceptances=regressed,
                  added_count=len(added), regressed_count=len(regressed), common_accepted=len(common_coordinates),
                  requested_frame_review=review,
                  acceptance_note='新增和退步仅指程序接受状态变化；旧结果不作为识别真值',
                  coordinate_change_system='本JSON按内部x_top/y_top比较：左上角原点、y向下；CSV正式坐标仍为左下角原点。欧氏距离不受原点换算影响。',
                  common_accepted_coordinate_changes=common_coordinates,
                  common_accepted_formal_shift=distance_summary([row['formal'] for row in common_coordinates]),
                  common_accepted_raw_model_shift=distance_summary([row['raw_model'] for row in common_coordinates if row['raw_model'] is not None]),
                  common_accepted_raw_missing=sum(row['raw_model'] is None for row in common_coordinates),
                  all_available_raw_model_shift=distance_summary(available_raw_changes),
                  all_available_raw_model_changes=available_raw_changes, detection_changes=detection_changes,
                  maximum_formal_center_shift_px=center_shift if common_coordinates else None,
                  maximum_raw_model_shift_px=raw_shift if available_raw_changes else None,
                  current_jobs=len(current_jobs), baseline_jobs=len(old_jobs), coordinate_tolerance_px=0,
                  added_job_names=sorted(current_jobs.keys()-old_jobs.keys()),
                  removed_job_names=sorted(old_jobs.keys()-current_jobs.keys()),
                  current_timing=timing_summary(run, completion), baseline_timing=timing_summary(baseline, baseline_completion),
                  differences=differences, run_dir=str(run), baseline_run=str(baseline),
                  current_output_dir=str(current_output), baseline_output_dir=str(baseline_output),
                  comparison_after_verification=True, prior_results_used_for_recognition=False,
                  no_hash_check=True, accuracy_verified=False,
                  scope='逐值比较候选、几何身份、观测、正式及模型坐标、自动参考与模型作业；旧结果不是准确率真值',
                  wall_seconds=time.perf_counter() - start)
    save_new(run / 'comparison_report.json', report)
    if failed:
        raise ValueError(f'v4.2等价比较失败，共{len(differences)}个字段差异；详见{run / "comparison_report.json"}')
    large_fields = {'differences', 'common_accepted_coordinate_changes', 'all_available_raw_model_changes', 'requested_frame_review',
                    'detection_changes', 'added_acceptances', 'regressed_acceptances', 'added_job_names', 'removed_job_names'}
    summary = {key: value for key, value in report.items() if key not in large_fields}
    summary['requested_frame_review_summary'] = {
        name: {key: value for key, value in group.items() if key not in ('rows', 'outside_input_range')}
        for name, group in review['groups'].items()}
    summary['report_path'] = str(run / 'comparison_report.json')
    save_new(run / 'comparison_complete.json', summary)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--baseline-run', type=Path, required=True)
    parser.add_argument('--comparison-mode', choices=('strict', 'report'), default='strict')
    args = parser.parse_args()
    report = compare_runs(args.run_dir, args.baseline_run, args.comparison_mode)
    # 全部差异保存在报告中，日志只输出摘要，避免单行过大影响后台监控。
    print(json.dumps({key: report[key] for key in ('status', 'comparison_mode', 'observations',
          'equivalence_verified', 'difference_count', 'added_count', 'regressed_count', 'failed',
          'maximum_formal_center_shift_px', 'maximum_raw_model_shift_px')} |
          {'report_path': str(Path(args.run_dir).resolve() / 'comparison_report.json')}, ensure_ascii=False), flush=True)
