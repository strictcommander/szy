"""比较已完成的各版记录，不修改识别程序，不产生新识别结果。"""
from pathlib import Path
from collections import Counter
import csv
import json
import math
import re
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--old-analysis', type=Path)
    args = parser.parse_args()
    base = args.base
    old = args.old_analysis or base.parent / 'frame_000135-frame_000870_右翼白点对比_20261120' / 'results'
    sources, out = base / 'sources', base / 'results'
    out.mkdir(exist_ok=True)
    versions = ['v1', 'v3', 'v3.1', 'v4']
    names = {'v1': 'v1', 'v3': 'v3', 'v3.1': 'v31', 'v4': 'v4'}
    cameras = ['BC-PC01-C0', 'BC-PC01-C1', 'BC-PC08-C0', 'BC-PC08-C1']
    expected = {(c, f) for c in cameras for f in range(135, 871)}
    checks = []

    def check(name, condition):
        checks.append({'name': name, 'passed': bool(condition)})
        if not condition:
            raise ValueError(name)

    def load_csv(path):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    def number(value):
        if value == '' or value is None:
            return None
        x = float(value)
        if not math.isfinite(x):
            raise ValueError('发现非有限数值')
        return x

    def key(row):
        if re.fullmatch(r'frame_\d{6}\.bmp', row['图片名']) is None:
            raise ValueError('图片名格式异常')
        return row['相机'], int(row['图片名'][6:12])

    def dump(name, data):
        with (out / name).open('x', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)

    def write_csv(name, rows):
        if not rows:
            raise ValueError('导出空表需显式列名')
        with (out / name).open('x', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        actual = load_csv(out / name)
        check(name + '导出行数', len(actual) == len(rows))

    tables = {}
    for version in versions:
        rows = load_csv(sources / (names[version] + '_detail.csv'))
        table = {key(row): row for row in rows}
        check(version + '唯一完整键', len(rows) == len(table) == 2944 and set(table) == expected)
        for k, row in table.items():
            accepted = row['识别状态']
            if accepted not in ('0', '1'):
                raise ValueError('状态不是0或1')
            x, y = number(row['x_像素']), number(row['y_像素'])
            if accepted == '1':
                if x is None or y is None or not (0 <= x <= 4095 and 0 <= y <= 2999):
                    raise ValueError('有效坐标缺失或越界')
                if row['圆心确定度'] not in ('可确认', '不确定'):
                    raise ValueError('已识别点确定度异常')
                if version != 'v4' and (x, y) != (number(row['原始模型x_像素']), number(row['原始模型y_像素'])):
                    raise ValueError('旧版正式坐标不等于模型坐标')
                if version == 'v4' and (x, y) != (number(row['轮廓中心x_像素']), number(row['轮廓中心y_像素'])):
                    raise ValueError('新版正式坐标不等于记录测量中心')
            elif x is not None or y is not None or row['圆心确定度'] != '无法判断':
                raise ValueError('缺失点记录了正式坐标或异常确定度')
        check(version + '状态与坐标约束', True)
        wide = load_csv(sources / (names[version] + '_recognized.csv'))
        frames = [int(row['图片名'][6:12]) for row in wide]
        check(version + '宽表唯一完整帧', len(wide) == len(set(frames)) == 736 and set(frames) == set(range(135, 871)))
        for row, frame in zip(wide, frames):
            for camera in cameras:
                record = table[camera, frame]
                if row[camera + '_识别状态'] != record['识别状态'] or row[camera + '_圆心确定度'] != record['圆心确定度']:
                    raise ValueError('两张导出表状态不一致')
        check(version + '导出双表一致', True)
        tables[version] = table

    observations = json.loads((sources / 'v4_observations.json').read_text(encoding='utf-8'))
    obs = {(r['camera'], int(r['frame'])): r for r in observations}
    check('v4过程记录唯一完整键', len(obs) == len(observations) == 2944 and set(obs) == expected)
    for k, r in obs.items():
        d = tables['v4'][k]
        if bool(r['identified']) != (d['识别状态'] == '1') or r['center_confidence'] != d['圆心确定度']:
            raise ValueError('v4过程记录与CSV状态不一致')
        for source, target, flip in [('x_top', 'x_像素', False), ('y_top', 'y_像素', True),
                                     ('raw_x_top', '原始模型x_像素', False), ('raw_y_top', '原始模型y_像素', True)]:
            a, b = r.get(source), number(d[target])
            if (a is None) != (b is None):
                raise ValueError('v4过程记录与CSV空值不一致')
            if a is not None and abs((2999 - a if flip else a) - b) > 1e-8:
                raise ValueError('v4过程记录与CSV坐标不一致')
    check('v4过程记录与CSV状态坐标一致', True)

    old_all = load_csv(old / 'stats_all_observations.csv')
    old_keys = {(r['camera'], int(r['frame'])) for r in old_all}
    check('旧分析唯一完整键', len(old_all) == len(old_keys) == 2944 and old_keys == expected)
    for r in old_all:
        k = r['camera'], int(r['frame'])
        for version in versions[:-1]:
            d = tables[version][k]
            if r[version + '_accepted'] != d['识别状态']:
                raise ValueError('旧分析状态与本轮读取结果不一致')
            for old_field, new_field in [('x', 'x_像素'), ('y', 'y_像素')]:
                if number(r[version + '_' + old_field]) != number(d[new_field]):
                    raise ValueError('旧分析坐标与本轮读取结果不一致')
    check('旧分析与当前旧版结果一致', True)

    accepted = {v: {k for k, r in t.items() if r['识别状态'] == '1'} for v, t in tables.items()}
    focus_ranges = {'BC-PC01-C0': [(189, 214), (476, 498)],
                    'BC-PC01-C1': [(189, 214), (502, 524)],
                    'BC-PC08-C0': [(347, 366), (787, 806)],
                    'BC-PC08-C1': [(364, 410), (603, 610), (810, 817)]}
    focus = {(c, f) for c, ranges in focus_ranges.items() for a, b in ranges for f in range(a, b + 1)}
    regressions15 = {('BC-PC01-C1', 526)} | {('BC-PC08-C1', f) for f in [414, 422, 423, 424, 425, 426, 428, 429, 430, 431, 435, 438, 439, 602]}
    check('重点集合数量', len(focus) == 201 and len(regressions15) == 15)
    check('重点集合与前分析一致', focus == {(r['camera'], int(r['frame'])) for r in old_all if r['focus_201'] == '1'} and regressions15 == {(r['camera'], int(r['frame'])) for r in old_all if r['claimed_15_regression'] == '1'})
    check('此前15退步集合完整', accepted['v3'] - accepted['v3.1'] == regressions15)

    candidate_rows = load_csv(old / 'detector_filter_cases.csv')
    candidate95 = {(r['camera'], int(r['frame'])) for r in candidate_rows}
    original_losses = accepted['v1'] - accepted['v3']
    reverse44 = {k for k in original_losses if tables['v3'][k]['原因'] in ['反向关联未回到同一来源白孔', '正向与反向关联未落在同一白孔']}
    localization83 = original_losses - candidate95 - reverse44
    check('原始失败组互斥完整', len(candidate_rows) == len(candidate95) == 95 and len(reverse44) == 44 and len(localization83) == 83 and not candidate95 & reverse44 and candidate95 | reverse44 | localization83 == original_losses)
    groups = {'candidate_filter_95': candidate95, 'localization_83': localization83, 'reverse_check_44': reverse44}

    def pair(a, b, keys):
        sa, sb = accepted[a] & keys, accepted[b] & keys
        return dict(baseline=a, candidate=b, total=len(keys), both_accepted=len(sa & sb),
                    recovered_or_added=len(sb - sa), lost=len(sa - sb), both_missing=len(keys - sa - sb),
                    net_change=len(sb) - len(sa))

    def reasons(keys):
        return dict(Counter(tables['v4'][k]['原因'] for k in sorted(keys - accepted['v4'])))

    version_summary = []
    for version in versions:
        for camera in ['全部', *cameras]:
            keys = expected if camera == '全部' else {k for k in expected if k[0] == camera}
            passed = accepted[version] & keys
            labels = Counter(tables[version][k]['圆心确定度'] for k in passed)
            version_summary.append(dict(version=version, camera=camera, total=len(keys), accepted=len(passed),
                                        missing=len(keys - passed), accepted_fraction=len(passed) / len(keys),
                                        confirmed_label=labels['可确认'], uncertain_label=labels['不确定']))

    pair_summary = []
    for version in versions[:-1]:
        for camera in ['全部', *cameras]:
            keys = expected if camera == '全部' else {k for k in expected if k[0] == camera}
            pair_summary.append(dict(camera=camera, **pair(version, 'v4', keys)))

    rows = []
    for k in sorted(expected):
        c, f = k
        record = dict(camera=c, frame=f, focus_201=int(k in focus), old_regression_15=int(k in regressions15),
                      original_failure_group=next((name for name, keys in groups.items() if k in keys), ''))
        for version in versions:
            r = tables[version][k]
            record.update({version + '_accepted': int(k in accepted[version]), version + '_reason': r['原因'],
                           version + '_confidence': r['圆心确定度'], version + '_x_bottom': number(r['x_像素']),
                           version + '_y_bottom': number(r['y_像素'])})
        for version in versions[:-1]:
            a, b = k in accepted[version], k in accepted['v4']
            record['v4_vs_' + version] = {(True, True): 'both_accepted', (True, False): 'lost', (False, True): 'added', (False, False): 'both_missing'}[a, b]
        record['v4_identity_method'] = obs[k].get('identity_method')
        record['v4_reference_kind'] = obs[k].get('reference_kind')
        record['v4_reference_frame'] = obs[k].get('reference_frame')
        rows.append(record)

    focus_summary = []
    for camera, ranges in focus_ranges.items():
        for a, b in ranges:
            keys = {(camera, f) for f in range(a, b + 1)}
            entry = dict(camera=camera, first_frame=a, last_frame=b, total=len(keys))
            entry.update({version + '_accepted': len(accepted[version] & keys) for version in versions})
            entry.update({k: value for k, value in pair('v3.1', 'v4', keys).items() if k not in ['total', 'baseline', 'candidate']})
            focus_summary.append(entry)

    group_summary = []
    for name, keys in groups.items():
        row = dict(group=name, total=len(keys))
        for version in versions:
            row[version + '_accepted'] = len(keys & accepted[version])
        row['v4_remaining_missing'] = len(keys - accepted['v4'])
        row['v4_recovered_vs_v31'] = len(keys & (accepted['v4'] - accepted['v3.1']))
        row['v4_lost_vs_v31'] = len(keys & (accepted['v3.1'] - accepted['v4']))
        group_summary.append(row)

    summary = dict(scope={'frames': [135, 870], 'cameras': cameras, 'observations': len(expected),
                          'unit': '一台相机的一帧图像', 'accepted_is_not_accuracy': True,
                          'total_missing_is_not_true_missed_detection': True,
                          'center_confidence_standards_differ': True},
                   versions=version_summary, pairs=pair_summary, focus_ranges=focus_summary,
                   focus_201=dict(total=len(focus), accepted={v: len(focus & accepted[v]) for v in versions},
                                  vs_v31=pair('v3.1', 'v4', focus), vs_v1=pair('v1', 'v4', focus),
                                  v4_missing_reasons=reasons(focus)),
                   original_failure_groups=group_summary,
                   original_failure_group_v4_remaining_reasons={name: reasons(keys) for name, keys in groups.items()},
                   old_regression_15=dict(total=15, recovered=len(regressions15 & accepted['v4']),
                                          still_missing=len(regressions15 - accepted['v4']),
                                          recovered_keys=sorted(regressions15 & accepted['v4']),
                                          still_missing_keys=sorted(regressions15 - accepted['v4'])),
                   v4_missing_reasons=reasons(expected),
                   v4_vs_v1_remaining_reasons=reasons(accepted['v1']),
                   v4_new_vs_all_previous=len(accepted['v4'] - accepted['v1'] - accepted['v3'] - accepted['v3.1']),
                   v4_identity_methods=dict(Counter(obs[k].get('identity_method') for k in accepted['v4'])),
                   v4_reference_kinds=dict(Counter(obs[k].get('reference_kind') for k in accepted['v4'])))

    write_csv('count_all_observations.csv', rows)
    write_csv('count_versions.csv', version_summary)
    write_csv('count_pairs.csv', pair_summary)
    write_csv('count_focus_ranges.csv', focus_summary)
    write_csv('count_focus_201.csv', [r for r in rows if r['focus_201']])
    write_csv('count_old_regression_15.csv', [r for r in rows if r['old_regression_15']])
    write_csv('count_original_failure_groups.csv', group_summary)
    for version in versions[:-1]:
        for relation in ['added', 'lost']:
            chosen = [r for r in rows if r['v4_vs_' + version] == relation]
            write_csv('count_v4_vs_' + names[version] + '_' + relation + '.csv', chosen)
    status = json.loads((sources / 'v4_status.json').read_text(encoding='utf-8'))
    check('v4运行统计与结果一致', status['status'] == 'complete' and status['result']['identified'] == len(accepted['v4']) and status['result']['observations'] == len(expected))
    for p in pair_summary:
        check(p['camera'] + p['baseline'] + '集合分解', p['both_accepted'] + p['recovered_or_added'] + p['lost'] + p['both_missing'] == p['total'] and p['recovered_or_added'] - p['lost'] == p['net_change'])
    summary['validation'] = dict(passed=sum(c['passed'] for c in checks), failed=sum(not c['passed'] for c in checks), checks=checks)
    dump('count_summary.json', summary)
    print(json.dumps({k: summary[k] for k in ['versions', 'pairs', 'focus_201', 'original_failure_groups', 'old_regression_15', 'v4_vs_v1_remaining_reasons', 'v4_new_vs_all_previous']}, ensure_ascii=False, indent=2))
    print('VALIDATION', summary['validation']['passed'], summary['validation']['failed'])


if __name__ == '__main__':
    main()
