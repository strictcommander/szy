"""同一片段分别从原图运行两种精度，结束后比较，保留完整证据。"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo


def save(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def main(args):
    root = Path('/home/em/szy/v5_speed_validation_20261124')
    stamp = datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%d_%H%M%S')
    comparison = root/'results'/('frame_000529-frame_000534_end_to_end_'+stamp)
    comparison.mkdir(exist_ok=False)
    results = {}
    for precision in ('bf16', 'fp32'):
        run = root/'results'/('frame_000529-frame_000534_'+precision+'_'+stamp)
        run.mkdir(exist_ok=False)
        stages = []
        for stage, command in [
            ('recognition', [str(root/'programs/run_v5.py'), '--input-root', '/home/em/szy/input',
                             '--run-dir', str(run), '--first-frame', '529', '--last-frame', '534',
                             '--workers', '8', '--precision', precision]),
            ('export', [str(root/'programs/export_v5.py'), '--run-dir', str(run)]),
            ('verification', [str(root/'programs/verify_v5.py'), '--run-dir', str(run)])]:
            with (run/(stage+'.log')).open('xb') as stream:
                outcome = subprocess.run([sys.executable, '-u', '-B'] + command, stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT, cwd=root/'programs', env=os.environ.copy())
            stages.append(dict(stage=stage, exit_code=outcome.returncode))
            print(json.dumps(dict(precision=precision, stage=stage, exit_code=outcome.returncode,
                                  run_dir=str(run))), flush=True)
            if outcome.returncode != 0:
                save(comparison/'validation_failed.json', dict(precision=precision, stages=stages, run_dir=str(run)))
                return 1
        rows = json.loads((run/'observations.json').read_text())
        timings = json.loads((run/'timings.json').read_text())
        results[precision] = dict(run_dir=str(run), rows=rows, model_seconds=sum(t['total_seconds'] for t in timings),
                                  verification=json.loads((run/'verification_complete.json').read_text()))
    old = {(o['camera'], o['frame'], o['identity_id']): o for o in results['fp32']['rows']}
    new = {(o['camera'], o['frame'], o['identity_id']): o for o in results['bf16']['rows']}
    if old.keys() != new.keys():
        raise RuntimeError('两种精度的观测索引不同')
    counts = dict(records=len(old), original_accepted=0, bf16_accepted=0, retained_same_measurement=0,
                  lost_acceptance=0, new_acceptance=0, changed_accepted_measurement=0, both_missing=0)
    differences = []
    for key, a in old.items():
        b = new[key]
        counts['original_accepted'] += a['identified']
        counts['bf16_accepted'] += b['identified']
        if a['identified'] and b['identified']:
            same = (a['candidate_id'], a['x_top'], a['y_top']) == (b['candidate_id'], b['x_top'], b['y_top'])
            counts['retained_same_measurement' if same else 'changed_accepted_measurement'] += 1
        elif a['identified']:
            counts['lost_acceptance'] += 1
        elif b['identified']:
            counts['new_acceptance'] += 1
        else:
            counts['both_missing'] += 1
        if (a['candidate_id'], a['identified']) != (b['candidate_id'], b['identified']):
            differences.append(dict(key=key, fp32_candidate=a['candidate_id'], bf16_candidate=b['candidate_id']))
    summary = dict(status='complete', counts=counts, differences=differences,
        speedup=results['fp32']['model_seconds']/results['bf16']['model_seconds'],
        runs={p: {k: v for k, v in result.items() if k != 'rows'} for p, result in results.items()},
        passed=sum(v['verification']['passed'] for v in results.values()),
        failed=sum(v['verification']['failed'] for v in results.values()),
        accuracy_verified=False, note='两个运行各自从原图重新扫描；只在两者完成后比较，原v5任务继续运行')
    save(comparison/'comparison_complete.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    raise SystemExit(main(parser.parse_args()))
