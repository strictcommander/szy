"""只读核对新增退步的参考帧距离，距离相关不代表失败因果。"""
from pathlib import Path
import csv
import json
import re
import statistics


def main():
    base = Path(__file__).resolve().parent.parent
    with (base / 'sources/v31_detail.csv').open(encoding='utf-8-sig', newline='') as stream:
        source_rows = list(csv.DictReader(stream))
    old = {(r['相机'], int(r['图片名'][6:12])): r for r in source_rows}
    source_observations = json.loads((base / 'sources/v4_observations.json').read_text(encoding='utf-8'))
    new = {(r['camera'], r['frame']): r for r in source_observations}
    if len(old) != len(source_rows) or len(new) != len(source_observations) or set(old) != set(new):
        raise ValueError('输入记录键不唯一或不一致')
    records = []
    for key in sorted(old):
        a, b = old[key], new[key]
        if a['识别状态'] != '1' or b['identified']:
            continue
        match = re.fullmatch(r'frame_(\d{6})\.bmp', a['参考图片名'])
        if match is None:
            raise ValueError('旧参考图片名格式异常')
        old_reference, new_reference = int(match.group(1)), b['reference_frame']
        if not isinstance(new_reference, int):
            raise ValueError('新版参考帧不是整数')
        old_gap, new_gap = abs(key[1] - old_reference), abs(key[1] - new_reference)
        records.append(dict(camera=key[0], frame=key[1], old_reference=old_reference,
                            new_reference=new_reference, old_gap=old_gap, new_gap=new_gap,
                            gap_change=new_gap - old_gap, v4_reason=b['reason']))
    if len(records) != 21:
        raise ValueError('相对v3.1新增退步数量不是21')

    def describe(values):
        return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values), maximum=max(values))

    summary = dict(cohort='v3.1已接受而v4缺失的21个相机画面', unit='帧号差的绝对值',
                   old_reference_gap=describe([r['old_gap'] for r in records]),
                   new_reference_gap=describe([r['new_gap'] for r in records]),
                   farther=sum(r['gap_change'] > 0 for r in records),
                   nearer=sum(r['gap_change'] < 0 for r in records),
                   equal=sum(r['gap_change'] == 0 for r in records),
                   note='只描述同一批失败画面的参考距离变化，不能据此认定参考变远导致失败；未覆盖其他画面。',
                   records=records)
    with (base / 'results/reference_gap_summary.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in summary.items() if k != 'records'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
