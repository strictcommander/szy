"""独立后台监控：识别、导出、核验；异常立即停止本任务，保留日志。"""
import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from common_v5 import dump_new, read_json, now


def process_identity(pid):
    try:
        data = (Path("/proc")/str(pid)/"stat").read_text()
    except FileNotFoundError:
        return None
    fields = data[data.rfind(")")+2:].split()
    return dict(pid=pid, state=fields[0], start_ticks=fields[19])


def gpu_snapshot():
    result = {}
    for name, fields in (("gpu", "--query-gpu=name,memory.used,memory.total,utilization.gpu"),
                         ("compute", "--query-compute-apps=pid,process_name,used_gpu_memory")):
        proc = subprocess.run(["nvidia-smi", fields, "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
        result[name] = dict(exit_code=proc.returncode, stdout=proc.stdout.strip(), stderr=proc.stderr.strip())
    return result


class Controller:
    def __init__(self, args):
        self.args = args
        self.run = args.run_dir.resolve(strict=True)
        self.background = self.run/"background"
        self.background.mkdir(exist_ok=False)
        self.started = time.perf_counter()
        self.child = None
        self.child_identity = None
        self.state = dict(version="v5", status="starting", stage=None, started=now(),
                          monitor_pid=os.getpid(), monitor_identity=process_identity(os.getpid()),
                          run_dir=str(self.run), input_root=str(args.input_root), fresh_start=True,
                          progress=None, stages=[], notification_sent=False)

    def save(self):
        self.state["heartbeat"] = now()
        self.state["elapsed_seconds"] = time.perf_counter()-self.started
        writing = self.background/"status.writing.json"
        with writing.open("w",encoding="utf-8") as stream:
            json.dump(self.state,stream,ensure_ascii=False,indent=2,allow_nan=False)
        os.replace(writing,self.background/"status.json")

    def event(self, name, **fields):
        value = dict(event=name, at=now(), **fields)
        with (self.background/"events.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+"\n")

    def stop_owned_child(self):
        if self.child is None or self.child.poll() is not None:
            return
        live = process_identity(self.child.pid)
        if live is None or live["start_ticks"] != self.child_identity["start_ticks"]:
            raise RuntimeError("子进程身份改变，拒绝向不明进程发送信号")
        os.killpg(self.child.pid,signal.SIGTERM)
        try:
            self.child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            # 只清理本监控新建且身份匹配的进程组。
            os.killpg(self.child.pid,signal.SIGKILL)
            self.child.wait(timeout=15)

    def command(self, stage, command):
        path = self.background/(stage+".log")
        start = time.perf_counter()
        begin = now()
        self.state.update(status="running",stage=stage,progress=None)
        with path.open("xb") as log:
            self.child = subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                          cwd=Path(__file__).resolve().parent,start_new_session=True,env=os.environ.copy())
            self.child_identity = process_identity(self.child.pid)
            if self.child_identity is None:
                raise RuntimeError("任务子进程启动失败")
            self.state.update(child_pid=self.child.pid,child_identity=self.child_identity,log=str(path))
            self.event("stage_started",stage=stage,command=command,child=self.child_identity)
            self.save()
            size, last_progress, offset, buffer = 0, start, 0, b""
            while True:
                current = path.stat().st_size
                if current != size:
                    size, last_progress = current, time.perf_counter()
                    with path.open("rb") as source:
                        source.seek(offset)
                        buffer += source.read()
                        offset = source.tell()
                    lines = buffer.split(b"\n")
                    buffer = lines.pop()
                    for line in lines:
                        if line.startswith(b"{"):
                            value = json.loads(line.decode("utf-8"))
                            if "event" in value:
                                self.state["progress"] = value
                    self.state["last_progress_at"] = now()
                code = self.child.poll()
                self.state["stage_elapsed_seconds"] = time.perf_counter()-start
                self.save()
                if code is not None:
                    break
                if time.perf_counter()-last_progress > self.args.idle_timeout:
                    raise TimeoutError("后台任务长时间没有进度输出："+stage)
                if time.perf_counter()-start > self.args.stage_timeout:
                    raise TimeoutError("后台任务超过阶段时间上限："+stage)
                time.sleep(self.args.poll_seconds)
        stage_result = dict(stage=stage,started=begin,finished=now(),exit_code=code,
                            wall_seconds=time.perf_counter()-start,log=str(path))
        self.state["stages"].append(stage_result)
        self.event("stage_finished",**stage_result)
        self.child = None
        self.state["child_pid"] = None
        if code != 0:
            raise RuntimeError(f"{stage}异常退出，退出码{code}")

    def execute(self):
        def interrupted(signum, frame):
            raise InterruptedError("后台监控收到停止信号")
        signal.signal(signal.SIGTERM,interrupted)
        signal.signal(signal.SIGINT,interrupted)
        try:
            python = sys.executable
            programs = Path(__file__).resolve().parent
            command = [python,"-u","-B",str(programs/"run_v5.py"),"--input-root",str(self.args.input_root),
                       "--run-dir",str(self.run),"--workers",str(self.args.workers),
                       "--first-frame",str(self.args.first_frame),"--last-frame",str(self.args.last_frame)]
            self.command("recognition",command)
            recognition = read_json(self.run/"recognition_complete.json")
            expected = (self.args.last_frame-self.args.first_frame+1)*16
            if recognition["status"] != "complete" or recognition["observations"] != expected:
                raise RuntimeError("识别完成记录的四点数量或状态错误")
            self.state["recognition"] = recognition
            self.state["gpu_after_recognition"] = gpu_snapshot()
            self.save()
            if self.args.gpu_probe:
                self.command("gpu_probe",[python,"-u","-B",str(programs/"probe_gpu_v5.py"),"--run-dir",str(self.run)])
                self.state["gpu_probe"] = read_json(self.run/"gpu_probe.json")
                if self.state["gpu_probe"]["failed"] != 0:
                    raise RuntimeError("四点模型查询验证失败")
            self.command("export",[python,"-u","-B",str(programs/"export_v5.py"),"--run-dir",str(self.run)])
            export = read_json(self.run/"export_complete.json")
            if export["status"] != "complete" or export["observations"] != expected:
                raise RuntimeError("导出完成记录错误")
            self.command("verification",[python,"-u","-B",str(programs/"verify_v5.py"),"--run-dir",str(self.run)])
            verified = read_json(self.run/"verification_complete.json")
            if verified["status"] != "complete" or verified["failed"] != 0 or verified["observations"] != expected:
                raise RuntimeError("核验完成记录错误")
            self.state.update(status="complete",stage="complete",finished=now(),verification=verified,
                              gpu_final=gpu_snapshot(),accuracy_verified=False)
            with (self.background/"阶段耗时.csv").open("x",encoding="utf-8-sig",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=["stage","started","finished","exit_code","wall_seconds","log"])
                writer.writeheader()
                writer.writerows(self.state["stages"])
            self.save()
            dump_new(self.run/"pipeline_complete.json",self.state)
            self.event("pipeline_complete",observations=expected,identified=recognition["identified"])
            return 0
        except BaseException as error:
            self.stop_owned_child()
            self.state.update(status="failed",finished=now(),error=repr(error),traceback=traceback.format_exc(),child_pid=None)
            self.save()
            self.event("pipeline_failed",error=repr(error))
            dump_new(self.run/"pipeline_failed.json",self.state)
            return 1


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--input-root",type=Path,required=True)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--first-frame",type=int,required=True)
    parser.add_argument("--last-frame",type=int,required=True)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--gpu-probe",action="store_true")
    parser.add_argument("--poll-seconds",type=float,default=10)
    parser.add_argument("--idle-timeout",type=float,default=3600)
    parser.add_argument("--stage-timeout",type=float,default=172800)
    raise SystemExit(Controller(parser.parse_args()).execute())
