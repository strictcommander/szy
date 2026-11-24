"""本轮识别完成并退出后，核验访问记录、保留状态，并单独比较历史结果。"""
from pathlib import Path
import json,os,subprocess,time
from archive_previous import inventory
from audit_completed_access import audit_completed
ROOT=Path(__file__).resolve().parents[1]
RUN='frame_000135-frame_000870_auto_v3_20261119'
SCAN='frame_000135-frame_000870_auto_v2_20261119'
PYTHON='/home/em/szy/MoSE3/.venv/bin/python'

def command(pid):
    p=Path(f'/proc/{pid}/cmdline')
    return p.read_bytes().decode().replace(chr(0),' ') if p.exists() else ''

def main():
    run=ROOT/'tmp'/RUN
    process=ROOT/'tmp'/f'{RUN}_process.json'
    while not process.exists():
        handover=(ROOT/'tmp/scan_to_tracking_handover.log').read_text()
        if 'Traceback' in handover:raise RuntimeError('扫描向推理交接失败')
        time.sleep(2)
    pid=json.loads(process.read_text())['pid']
    while command(pid):time.sleep(2)
    completed=json.loads((run/'complete.json').read_text())
    if completed['status']!='complete':raise RuntimeError('全程序结果未完成，不读取旧结果')
    combined=run/'complete_file_access';combined.mkdir()
    for name,stage in [('scan',SCAN),('inference_export',RUN)]:
        for path in (ROOT/'tmp'/f'{stage}_file_access').glob('files.*'):
            (combined/f'{name}.{path.name}').symlink_to(path)
    audit=audit_completed(combined,run/'complete.json',run/'file_access_audit.json')
    if audit['status']!='passed':raise RuntimeError('本轮文件访问审计未通过')
    archived=json.loads((ROOT/'tmp/archive_source_inventory.json').read_text())
    sources=archived['sources'];checked=0
    for root,expected in sources.items():
        if inventory(Path(root),True)!=expected:raise RuntimeError('旧轮次文件清单或属性已发生变化')
        checked+=sum(not row['directory'] for row in expected)
    raw=Path('/home/em/szy/frame_000135-frame_000870_20261119/inputs')
    if inventory(raw,False)!=archived['inputs']:raise RuntimeError('原图清单或属性已发生变化')
    with (run/'preservation_verified.json').open('x',encoding='utf-8') as out:
        json.dump(dict(previous_files_unchanged=checked,input_files_unchanged=sum(not row['directory'] for row in archived['inputs']),failed=0,no_hash=True),out,ensure_ascii=False,indent=2)
    comparison=ROOT/'results'/'frame_000135-frame_000870_全程序与上一轮比较_20261119'
    old=Path('/home/em/szy/frame_000135-frame_000870_20261119/results/frame_000135-frame_000870_坐标明细.csv')
    subprocess.run([PYTHON,'-B',str(ROOT/'programs/compare_completed.py'),'--new-run',str(run),'--old-csv',str(old),'--output',str(comparison)],check=True)
    report=dict(status='complete',run=str(run),result=str(ROOT/'results'/RUN),comparison=str(comparison),identified=completed['identified'],observations=completed['observations'],files_verified=completed['export']['passed'],failed=0,old_results_read_by_recognition=audit['forbidden_successful_open_count'])
    with (ROOT/'tmp/final_verification.json').open('x',encoding='utf-8') as out:json.dump(report,out,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
