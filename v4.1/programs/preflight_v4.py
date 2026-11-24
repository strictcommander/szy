"""从原图自动挑选小窗口，验证真实GPU、导出及核验接口。"""
import runtime_environment
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from association_v4 import seed_marker, reliable_for_reference
from scan_v4 import discover, analyze_one
from run_v4 import crop, query_fits
from input_isolation import install_input_isolation


def main():
    project = Path(__file__).resolve().parents[1]
    root = Path('/home/em/szy/input')
    test = project / 'tests' / ('real_preflight_' + str(time.time_ns()))
    test.mkdir()
    audit = install_input_isolation(root, test / 'input_audit.json')
    cameras, frames = discover(root)
    chosen = None
    records = []
    for frame in frames:
        for camera in cameras:
            source = root / camera / f'frame_{frame:06d}.bmp'
            print(json.dumps(dict(event='probe_start', camera=camera, frame=frame)), flush=True)
            started = time.perf_counter()
            # 使用与正式扫描相同的检测顺序和逐图随机状态，不另造初始化路径。
            detection = analyze_one((camera, frame, str(source)))
            identity = detection['identity']
            print(json.dumps(dict(event='probe_identity_candidates', count=detection['independent_identity_marker_count'], seconds=time.perf_counter()-started)), flush=True)
            if not identity['ok']:
                records.append(dict(camera=camera, frame=frame, identity=False))
                continue
            # 这里只挑预检窗口；正式扫描仍然对每帧独立检测全部白点。
            markers, diagnostic = detection['markers'], detection['detector_diagnostics']
            print(json.dumps(dict(event='probe_candidates', camera=camera, frame=frame,
                candidates=len(markers), seconds=time.perf_counter()-started, diagnostic=diagnostic)), flush=True)
            marker = seed_marker(dict(identity=identity, markers=markers))
            record = dict(camera=camera, frame=frame, candidates=len(markers), identity=identity['ok'],
                          reliable=bool(marker is not None and reliable_for_reference(marker)
                              and query_fits(marker, [0, 0, 4096, 3000])
                              and query_fits(marker, crop(marker['center_top']))), seconds=time.perf_counter()-started)
            records.append(record)
            print(json.dumps(dict(event='probe_finished', **record)), flush=True)
            if record['reliable']:
                chosen = frame
                break
        if chosen is not None:
            break
    if chosen is None:
        raise RuntimeError('通用预检帧中没有可靠的自动身份，不能开始GPU预检')
    start, end = max(frames[0], chosen-1), min(frames[-1], chosen+1)
    name = f'frame_{start:06d}-frame_{end:06d}_gpu_preflight_v4.1'
    inputs = test / 'inputs'
    inputs.mkdir()
    for camera in cameras:
        (inputs/camera).mkdir()
        for frame in range(start, end+1):
            (inputs/camera/f'frame_{frame:06d}.bmp').symlink_to(root/camera/f'frame_{frame:06d}.bmp')
    (test/'results').mkdir()
    run, output = test/name, test/'results'/name
    record = dict(test_root=str(test), input_root=str(inputs), run_dir=str(run), output_dir=str(output),
                  selection_method='按原图文件顺序自动寻找首个可靠身份，不用旧结果或人工点', selection=records)
    (test/'selection.json').write_text(json.dumps(record, ensure_ascii=False, indent=2))
    (test/'input_audit.json').write_text(json.dumps(audit.snapshot(), ensure_ascii=False, indent=2))
    command = [sys.executable, '-u', '-B', str(project/'programs/supervisor_v4.py'),
               '--input-root', str(inputs), '--run-dir', str(run), '--output-dir', str(output),
               '--workers', '2', '--poll-seconds', '2']
    print(json.dumps(dict(event='gpu_preflight_start', **record)), flush=True)
    subprocess.run(command, check=True)
    status = json.loads((run/'background/complete.json').read_text())
    observations = json.loads((run/'observations.json').read_text())
    if not any(row['identified'] and row['raw_x_top'] is not None for row in observations):
        raise RuntimeError('真实GPU预检没有任何已关联观测，不可当作功能通过')
    record.update(status='complete', observations=len(observations),
                  identified=sum(o['identified'] for o in observations), verification=status['result'])
    (test/'preflight_complete.json').write_text(json.dumps(record, ensure_ascii=False, indent=2))
    print(json.dumps(dict(event='real_preflight_complete', **record), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
