"""本任务后台监控：核对进程启动时间，持续记录阶段、资源和退出。"""
import runtime
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from common import atomic_status,now


def process_identity(pid):
    path=Path(f'/proc/{pid}/stat')
    try:raw=path.read_text()
    except FileNotFoundError:return None
    fields=raw[raw.rfind(')')+2:].split()
    if fields[0]=='Z':return None
    return fields[19]


def monitor(pid,work):
    started=process_identity(pid)
    if started is None:raise ValueError('被监控进程不存在')
    folder=work/'background';folder.mkdir(exist_ok=True)
    with (folder/'monitor.jsonl').open('x',encoding='utf-8') as stream:
        while True:
            alive=process_identity(pid)==started
            current=work/'background/status.json'
            status=json.loads(current.read_text(encoding='utf-8')) if current.exists() else {}
            gpu=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
            record=dict(time=now(),pid=pid,start_ticks=started,process_alive=alive,stage=status.get('phase'),
                completed_images=status.get('completed_images'),gpu=gpu.stdout.strip(),gpu_query_error=gpu.stderr.strip() if gpu.returncode else None)
            record['exported_images']=status.get('exported_images')
            stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
            atomic_status(folder/'monitor_status.json',record)
            if not alive:break
            time.sleep(5)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--work',type=Path,required=True)
    a=p.parse_args();monitor(a.pid,a.work)
