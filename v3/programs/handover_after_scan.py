"""保留已完成的本轮原图扫描，将后续推理交给经复查的驱动程序。"""
from pathlib import Path
import json,os,signal,subprocess,time,shutil
ROOT=Path(__file__).resolve().parents[1]
OLD='frame_000135-frame_000870_auto_v2_20261119'
NEW='frame_000135-frame_000870_auto_v3_20261119'
PYTHON='/home/em/szy/MoSE3/.venv/bin/python'

def process_command(pid):
    p=Path(f'/proc/{pid}/cmdline')
    if not p.exists():return ''
    return p.read_bytes().decode().replace(chr(0),' ')

def main():
    original=json.loads((ROOT/'tmp'/f'{OLD}_process.json').read_text())
    pid=original['pid'];complete=ROOT/'tmp'/OLD/'scan_complete.json'
    while not complete.exists():
        command=process_command(pid)
        if OLD not in command or 'run_auto.py' not in command:raise RuntimeError('原图扫描进程已停止，不能继续推理')
        time.sleep(2)
    status=json.loads(complete.read_text())
    if status['status']!='complete' or status['images']!=2944:raise RuntimeError('扫描未完整完成')
    command=process_command(pid)
    if OLD not in command or 'run_auto.py' not in command or os.getpgid(pid)!=pid:raise RuntimeError('原驱动进程身份不符')
    os.killpg(pid,signal.SIGTERM)
    deadline=time.monotonic()+60
    while process_command(pid):
        if time.monotonic()>deadline:raise RuntimeError('旧驱动没有按期停止')
        time.sleep(.2)
    with (ROOT/'tmp'/OLD/'driver_handover.json').open('x',encoding='utf-8') as out:
        json.dump(dict(reason='完整自动原图扫描保留，后续使用已复查的候选筛选驱动减少无效GPU调用',next_run=NEW,scan_complete=status),out,ensure_ascii=False,indent=2)
    snapshot=ROOT/'programs/snapshots'/NEW;snapshot.mkdir(parents=True)
    for f in (ROOT/'programs').glob('*.py'):shutil.copy2(f,snapshot/f.name)
    trace=ROOT/'tmp'/f'{NEW}_file_access';trace.mkdir()
    command=['/home/em/szy/MoSE3/tools/strace/usr/bin/strace','-ff','-s','4096','-e','trace=openat,openat2','-o',str(trace/'files'),PYTHON,'-u','-B',str(ROOT/'programs/run_auto.py'),'--input-root','/home/em/szy/frame_000135-frame_000870_20261119/inputs','--name',NEW,'--scan-dir',str(ROOT/'tmp'/OLD),'--workers','4']
    with (ROOT/'tmp'/f'{NEW}.log').open('x') as log:
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=ROOT/'programs')
    with (ROOT/'tmp'/f'{NEW}_process.json').open('x') as out:json.dump(dict(pid=child.pid,command=command,started=time.time()),out)
    print(json.dumps(dict(event='tracking_started',pid=child.pid,name=NEW)),flush=True)
    code=child.wait()
    print(json.dumps(dict(event='tracking_process_finished',exit_code=code,name=NEW)),flush=True)
    if code:raise RuntimeError('全程序推理进程退出异常')

if __name__=='__main__':main()
