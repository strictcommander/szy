"""新建v5识别及独立后台监控；正式启动须通过发布检查。"""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time
from zoneinfo import ZoneInfo
from common_v5 import dump_new,read_json
from supervisor_v5 import process_identity


def inspect(root, probe=False, first=None, last=None):
    for name in ("programs","results","tests","tmp","dependencies","runtime_dependencies"):
        if not (root/name).is_dir():
            raise FileNotFoundError("v5目录缺失："+name)
    inputs=root.parent/"input"
    cameras=sorted(p.name for p in inputs.iterdir() if p.is_dir() and any(p.glob("frame_*.bmp")))
    if len(cameras)!=4:
        raise ValueError("必须有四路相机原图")
    common=None
    for camera in cameras:
        paths=sorted((inputs/camera).glob("frame_*.bmp"))
        if any(re.fullmatch(r"frame_\d{6}\.bmp",p.name) is None for p in paths):
            raise ValueError("原图文件名不符合约定")
        frames=[int(p.stem[6:]) for p in paths]
        if not frames or frames!=list(range(frames[0],frames[-1]+1)) or common is not None and common!=frames:
            raise ValueError("四路相机帧号不一致或不连续")
        common=frames
    if probe:
        if first is None or last is None or not common[0]<=first<=last<=common[-1]:
            raise ValueError("实图验证必须明确指定原图范围")
        frames=list(range(first,last+1))
    else:
        if first is not None or last is not None:
            raise ValueError("正式识别固定处理全部输入，不接受局部帧范围")
        frames=common
        release=read_json(root/"tests/release_ready.json")
        sources={p.name:p.read_text(encoding="utf-8") for p in (root/"programs").glob("*.py")}
        if release["status"]!="ready" or release["version"]!="v5" or release["program_sources"]!=sources:
            raise ValueError("当前程序未通过发布验证或验证后发生修改")
        if release["unit_tests"]["failed"]!=0 or release["gpu_probe"]["failed"]!=0 or release["smoke_verification"]["failed"]!=0:
            raise ValueError("存在未通过的发布测试")
    # 每份启动记录都保留；只检查本版本记录，不触碰其他实验进程。
    for record_path in (root/"tmp").glob("launch_*.json"):
        record=read_json(record_path)
        live=process_identity(record["monitor_pid"])
        if live and live["start_ticks"]==record["monitor_identity"]["start_ticks"] and live["state"] not in ("Z","X"):
            raise RuntimeError("已有v5监控运行，拒绝重复启动")
    return dict(version="v5",project=str(root),input_root=str(inputs),cameras=cameras,
                first_frame=frames[0],last_frame=frames[-1],images=len(frames)*4,observations=len(frames)*16,
                fresh_start=True,old_results_used=False,probe=probe)


def launch(args):
    root=Path(__file__).resolve().parents[1]
    if args.check:
        return inspect(root,args.probe,args.first_frame,args.last_frame)
    with (root/"tmp/launch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        checked=inspect(root,args.probe,args.first_frame,args.last_frame)
        stamp=datetime.now(ZoneInfo("Asia/Singapore")).strftime("%Y%m%d_%H%M%S_%f")
        kind="实图验证" if args.probe else "正式识别"
        name=f"frame_{checked['first_frame']:06d}-frame_{checked['last_frame']:06d}_v5_{kind}_{stamp}"
        run=root/"results"/name
        run.mkdir(exist_ok=False)
        runtime_tmp=root/"tmp"/("runtime_"+stamp)
        runtime_tmp.mkdir(exist_ok=False)
        python=root.parent/"MoSE3/.venv/bin/python"
        command=[str(python),"-u","-B",str(root/"programs/supervisor_v5.py"),"--input-root",checked["input_root"],
                 "--run-dir",str(run),"--first-frame",str(checked["first_frame"]),"--last-frame",str(checked["last_frame"]),"--workers","8"]
        if args.probe:
            command.append("--gpu-probe")
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",CUDA_MODULE_LOADING="LAZY",TMPDIR=str(runtime_tmp),
                 PYTHONPATH=os.pathsep.join(str(root/p) for p in ("runtime_dependencies","dependencies","programs")))
        log_path=run/"monitor.log"
        with log_path.open("xb") as log:
            process=subprocess.Popen(command,cwd=root/"programs",env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        identity=process_identity(process.pid)
        if identity is None or process.poll() is not None:
            raise RuntimeError("后台监控未成功启动")
        record=dict(checked,name=name,status="started",monitor_pid=process.pid,monitor_identity=identity,
                    run_dir=str(run),status_file=str(run/"background/status.json"),log_file=str(log_path),
                    command=command,started=datetime.now(ZoneInfo("Asia/Singapore")).isoformat())
        dump_new(root/"tmp"/("launch_"+stamp+".json"),record)
        pointer=root/("当前实图验证.json" if args.probe else "当前运行.json")
        temporary=root/"tmp"/("pointer_"+stamp+".json")
        dump_new(temporary,record)
        os.replace(temporary,pointer)
        return record


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("--first-frame",type=int)
    parser.add_argument("--last-frame",type=int)
    print(json.dumps(launch(parser.parse_args()),ensure_ascii=False,indent=2),flush=True)
