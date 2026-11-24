#!/usr/bin/env python3
"""在新的服务器目录复跑同一135—200数据段；不覆盖已有结果。"""
import argparse,json,os,shutil,subprocess,sys,time,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--destination",type=Path,required=True)
    ap.add_argument("--source-root",type=Path,default=HERE.parent)
    args=ap.parse_args();dest=args.destination.resolve();source=args.source_root.resolve()
    if dest.exists():raise FileExistsError("输出目录已存在，拒绝覆盖："+str(dest))
    if not dest.is_relative_to(Path("/home/em/szy")):raise ValueError("输出只能放在服务器/home/em/szy内")
    manifest=json.loads((source/"programs"/"input_manifest.json").read_text())
    # 本程序的目标身份和不可见面审核对应这批输入，换数据必须重新初始化和核验。
    for f in manifest["files"]:
        p=source/"inputs"/f["camera"]/f["filename"]
        with p.open("rb") as incoming:actual=hashlib.file_digest(incoming,"sha256").hexdigest()
        if actual!=f["sha256"]:raise RuntimeError("输入已变化："+str(p))
    for name in ["programs","results","tmp","tmp/jobs"]:(dest/name).mkdir(parents=True,exist_ok=True)
    (dest/"inputs").symlink_to(source/"inputs",target_is_directory=True)
    for p in HERE.glob("*.py"):shutil.copy2(p,dest/"programs"/p.name)
    shutil.copy2(source/"programs"/"input_manifest.json",dest/"programs"/"input_manifest.json")
    for k,(cam,pt) in enumerate([("BC-PC01-C0",[2437.234085083008,566.033889770508]),("BC-PC01-C1",[3083.881290435791,459.790397644043])]):
        l=round(pt[0])-500;t=max(0,round(pt[1])-500);b=[l,t,l+1000,t+1000]
        job={"clip_id":cam+"_short_135-141","camera":cam,"anchor_top":pt,
             "entries":[{"camera":cam,"frame":f,"crop":b} for f in range(135,142)]}
        (dest/"tmp"/"jobs"/f"{k:04d}.json").write_text(json.dumps(job))
    env=dict(os.environ,MOSE3_TASK_ROOT=str(dest),PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",TMPDIR=str(dest/"tmp"))
    for name in ["XDG_CACHE_HOME","TORCH_HOME","HF_HOME","CUDA_CACHE_PATH","TRITON_CACHE_DIR","PYTORCH_KERNEL_CACHE_PATH"]:
        p=dest/"tmp"/"cache"/name.lower();p.mkdir(parents=True,exist_ok=True);env[name]=str(p)
    log=(dest/"tmp"/"worker.log").open("x")
    worker=subprocess.Popen([sys.executable,"-u",str(dest/"programs"/"gpu_worker.py")],env=env,stdout=log,stderr=subprocess.STDOUT)
    env["MOSE3_WORKER_PID"]=str(worker.pid)
    try:
        subprocess.run([sys.executable,"-u",str(dest/"programs"/"run_short_sequence.py")],env=env,check=True)
        worker.wait(timeout=30)
        if worker.returncode:raise RuntimeError("GPU作业器异常退出")
        subprocess.run([sys.executable,str(dest/"programs"/"assemble_measurements.py")],env=env,check=True)
        subprocess.run([sys.executable,str(dest/"programs"/"render_report.py")],env=env,check=True)
        subprocess.run([sys.executable,str(dest/"programs"/"verify_results.py"),"--record"],env=env,check=True)
        print("结果目录："+str(dest/"results"))
    finally:
        if worker.poll() is None:worker.terminate();worker.wait(timeout=30)
        log.close()
if __name__=="__main__":main()
