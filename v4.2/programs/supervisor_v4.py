"""v4.2后台总控：识别、导出、核验完成后才独立读取旧结果作比较。"""
import runtime_environment
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(ZoneInfo('Asia/Singapore')).isoformat()


def save_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def proc_identity(pid):
    folder = Path('/proc')/str(pid)
    try:
        value = (folder/'stat').read_text()
        fields = value[value.rfind(')')+2:].split()
        return dict(pid=pid, start_ticks=fields[19], state=fields[0],
                    command=(folder/'cmdline').read_bytes().replace(b'\0', b' ').decode())
    except FileNotFoundError:
        return None


class Controller:
    def __init__(self, run_dir, output_dir, input_root, workers=4, poll_seconds=10, idle_timeout=3600, stage_timeout=86400, baseline_run=None, comparison_mode='strict'):
        self.run_dir = Path(run_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.input_root = Path(input_root).resolve(strict=True)
        self.workers = workers
        self.poll_seconds = poll_seconds
        self.idle_timeout = idle_timeout
        self.stage_timeout = stage_timeout
        # 此处只保存文字路径；识别、导出和核验进程均不会收到旧结果路径。
        self.baseline_run = Path(baseline_run).absolute() if baseline_run is not None else None
        if comparison_mode not in ('strict', 'report'):
            raise ValueError('比较模式必须是strict或report')
        self.comparison_mode = comparison_mode
        if self.run_dir.exists() or self.output_dir.exists():
            raise FileExistsError('本次运行或输出目录已存在，拒绝覆盖')
        if self.run_dir == self.output_dir or self.run_dir.is_relative_to(self.output_dir) or self.output_dir.is_relative_to(self.run_dir):
            raise ValueError('运行记录和正式输出目录必须分离')
        if any(p == self.input_root or p.is_relative_to(self.input_root) or self.input_root.is_relative_to(p) for p in (self.run_dir, self.output_dir)):
            raise ValueError('运行目录不得与原图目录重叠')
        if min(poll_seconds, idle_timeout, stage_timeout) <= 0:
            raise ValueError('监控时间参数必须为正数')
        self.run_dir.mkdir()
        self.control = self.run_dir/'background'
        self.control.mkdir()
        self.child = None
        self.stage = 'starting'
        self.state = dict(version='v4.2', status='running', stage=self.stage, started=now(),
                          supervisor=proc_identity(os.getpid()), run_dir=str(self.run_dir),
                          output_dir=str(self.output_dir), input_root=str(self.input_root),
                          comparison_requested=self.baseline_run is not None,
                          comparison_mode=self.comparison_mode,
                          notification=dict(available=False, sent=False,
                                            reason='未配置服务器主动通知渠道；本地状态文件和日志不是主动通知'))
        self.update()
        self.event('supervisor_started')

    def update(self, **values):
        self.state.update(values)
        self.state.update(stage=self.stage, updated=now())
        # 只更新本次独占运行目录内由监控程序创建的状态，不覆盖历史结果。
        temporary = self.control/'status.writing'
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(self.state, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.control/'status.json')

    def event(self, name, **values):
        with (self.control/'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(event=name, time=now(), stage=self.stage,
                                         notification_sent=False, **values), ensure_ascii=False, allow_nan=False)+'\n')

    def stop_owned_worker(self):
        """只终止本总控启动的失败阶段；不查找或触碰其他实验进程。"""
        if self.child is None:
            return
        # 主进程已失败退出时，进程组中仍可能留有扫描子进程，不能直接返回。
        try:
            os.killpg(self.child.pid, signal.SIGTERM)
        except ProcessLookupError:
            self.child.wait(timeout=15)
            return
        try:
            self.child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.child.wait(timeout=15)
        finally:
            # 主进程退出后，确保同一独占进程组中的残留子进程也终止。
            try:
                os.killpg(self.child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def record_failure(self, error):
        detail = dict(error_type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
        try:
            self.stop_owned_worker()
        except BaseException as stopping_error:
            detail['worker_stop_error'] = repr(stopping_error)
        if self.stage == 'recognition' and not (self.control/'gpu_after_recognition.json').exists():
            self.capture_gpu_after_recognition()
        self.update(status='failed', failure=detail, finished=now(),
                    worker_exit_code=self.child.returncode if self.child is not None else self.state.get('worker_exit_code'))
        self.event('failed', failure=detail)
        save_new(self.control/'failure.json', dict(self.state))

    def capture_gpu_after_recognition(self):
        """只查询设备现状；查询失败如实留存，不把日志当作显存释放证明。"""
        command = ['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu',
                   '--format=csv,noheader,nounits']
        record = dict(time=now(), command=command, status='failed',
                      scope='识别进程退出后的设备整体显存与利用率快照',
                      recognition_exit_code=self.state.get('worker_exit_code'))
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
            record.update(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)
            if result.returncode == 0:
                devices = []
                for row in csv.reader(result.stdout.splitlines()):
                    if len(row) != 5:
                        raise ValueError('nvidia-smi输出列数不符')
                    index, name, used, total, utilization = [value.strip() for value in row]
                    devices.append(dict(index=int(index), name=name, memory_used_mib=float(used),
                                        memory_total_mib=float(total), utilization_percent=float(utilization)))
                if not devices:
                    raise ValueError('nvidia-smi没有返回设备')
                record.update(status='complete', devices=devices)
        except (OSError, subprocess.TimeoutExpired, ValueError) as error:
            record['error'] = repr(error)
        save_new(self.control/'gpu_after_recognition.json', record)
        self.update(gpu_after_recognition=record)
        self.event('gpu_snapshot_recorded', query_status=record['status'])
        return record

    def run_command(self, stage, command):
        self.stage = stage
        log_path = self.control/(stage+'.log')
        self.update(progress=None, worker=None, worker_exit_code=None, command=command, log=str(log_path))
        self.event('stage_started', command=command)
        with log_path.open('x', encoding='utf-8') as log:
            self.child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL, start_new_session=True,
                                          cwd=Path(__file__).resolve().parent)
        identity = proc_identity(self.child.pid)
        save_new(self.control/(stage+'_process.json'), dict(pid=self.child.pid, identity=identity, command=command, log=str(log_path), started=now()))
        self.update(worker=dict(pid=self.child.pid, identity=identity))
        started = last_output = time.monotonic()
        offset, pending = 0, b''
        while True:
            with log_path.open('rb') as stream:
                stream.seek(offset)
                chunk = stream.read(4*1024*1024)
            if chunk:
                offset += len(chunk)
                last_output = time.monotonic()
                pending += chunk
                lines = pending.split(b'\n')
                pending = lines.pop()
                if len(pending) > 4*1024*1024:
                    raise RuntimeError('工作进程输出单行过大，停止该阶段')
                for line in lines:
                    text = line.decode('utf-8', errors='replace').strip()
                    if text.startswith('{'):
                        try:
                            record = json.loads(text)
                        except json.JSONDecodeError:
                            continue
                        self.state['progress'] = record
                    elif text:
                        self.state['last_log_line'] = text[-2000:]
            code = self.child.poll()
            self.update(elapsed_seconds=time.monotonic()-started,
                        seconds_since_output=time.monotonic()-last_output,
                        log_bytes=offset, worker_exit_code=code)
            if code is not None:
                # 进程可能一次写出超过读取上限的日志；先读完尾部再记录退出。
                if log_path.stat().st_size > offset:
                    continue
                if pending.strip():
                    self.state['last_log_line'] = pending.decode('utf-8', errors='replace')[-2000:]
                self.event('process_exited', exit_code=code)
                if code != 0:
                    raise RuntimeError(f'{stage}退出失败，退出码{code}；日志：{log_path}')
                self.child = None
                return
            if time.monotonic()-last_output > self.idle_timeout:
                raise TimeoutError(f'{stage}超过{self.idle_timeout}秒没有新进度输出')
            if time.monotonic()-started > self.stage_timeout:
                raise TimeoutError(f'{stage}超过阶段时限{self.stage_timeout}秒')
            time.sleep(self.poll_seconds)

    def checked_completion(self, name):
        value = json.loads((self.run_dir/name).read_text(encoding='utf-8'))
        if value.get('status') != 'complete' or value.get('failed', 0) != 0:
            raise RuntimeError('阶段完成记录未通过：'+name)
        return value

    def execute(self):
        base = [sys.executable, '-u', '-B']
        programs = Path(__file__).resolve().parent
        common = ['--input-root', str(self.input_root), '--run-dir', str(self.run_dir)]
        self.run_command('recognition', base+[str(programs/'run_v4.py')]+common+['--workers', str(self.workers)])
        self.capture_gpu_after_recognition()
        recognized = self.checked_completion('recognition_complete.json')
        self.run_command('export', base+[str(programs/'export_v4.py')]+common+['--output-dir', str(self.output_dir)])
        exported = self.checked_completion('export_complete.json')
        if recognized['observations'] != exported['observations']:
            raise RuntimeError('识别与导出观测数量不一致')
        self.run_command('verification', base+[str(programs/'verify_v4.py')]+common+['--output-dir', str(self.output_dir)])
        verified = self.checked_completion('verification_complete.json')
        if verified['observations'] != recognized['observations']:
            raise RuntimeError('最终核验观测数量不一致')
        compared = None
        if self.baseline_run is not None:
            self.run_command('comparison', base+[str(programs/'compare_v41.py'),
                '--run-dir', str(self.run_dir), '--baseline-run', str(self.baseline_run),
                '--comparison-mode', self.comparison_mode])
            compared = self.checked_completion('comparison_complete.json')
            if compared.get('comparison_mode') != self.comparison_mode or compared['observations'] != recognized['observations']:
                raise RuntimeError('v4.2事后比较记录与本次配置不符')
            if self.comparison_mode == 'strict' and not compared.get('equivalence_verified'):
                raise RuntimeError('v4.2事后等价比较未通过')
        self.stage = 'complete'
        self.update(status='complete', finished=now(), worker=None, result=verified,
                    recognition=recognized, comparison=compared,
                    comparison_has_differences=bool(compared and compared.get('difference_count', 0)), notification_sent=False)
        self.event('completed', result=verified)
        save_new(self.control/'complete.json', dict(self.state))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--poll-seconds', type=float, default=10)
    parser.add_argument('--idle-timeout', type=float, default=3600)
    parser.add_argument('--stage-timeout', type=float, default=86400)
    parser.add_argument('--baseline-run', type=Path,
                        help='只在新结果完成导出和核验后，由独立比较进程读取的旧运行目录')
    parser.add_argument('--comparison-mode', choices=('strict', 'report'), default='strict',
                        help='strict要求逐值一致；report完整报告差异，差异不作为程序故障')
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        raise ValueError('工作进程数超出范围')
    controller = None
    def interrupted(signum, frame):
        raise RuntimeError(f'后台总控收到终止信号{signum}')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        controller = Controller(**vars(args))
        controller.execute()
    except BaseException as error:
        if controller is not None:
            controller.record_failure(error)
        raise


if __name__ == '__main__':
    main()
