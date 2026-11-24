"""用户手动启动 v4.2；--check 只读检查，不创建进程或运行文件。"""
import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
from zoneinfo import ZoneInfo


BASELINE_NAME = 'frame_000135-frame_000870_v4.1_20261123_190223'


def proc_identity(pid):
    try:
        raw = (Path('/proc') / str(pid) / 'stat').read_text()
    except FileNotFoundError:
        return None
    fields = raw[raw.rfind(')') + 2:].split()
    return dict(pid=pid, start_ticks=fields[19], state=fields[0])


def discover_input(root):
    """仅列出原图文件，不读取旧版本结果，也不计算图片哈希。"""
    cameras = sorted(path.name for path in root.iterdir()
                     if path.is_dir() and any(path.glob('frame_*.bmp')))
    if len(cameras) != 4:
        raise ValueError('输入必须包含四个相机图片目录')
    common = None
    for camera in cameras:
        paths = sorted((root / camera).glob('frame_*.bmp'))
        if not paths or any(re.fullmatch(r'frame_\d{6}\.bmp', path.name) is None for path in paths):
            raise ValueError('原图目录为空或文件名不符：' + camera)
        frames = [int(path.stem[6:]) for path in paths]
        if frames != list(range(frames[0], frames[-1] + 1)):
            raise ValueError('原图帧范围不连续：' + camera)
        if common is not None and frames != common:
            raise ValueError('四相机原图帧范围不一致')
        common = frames
    return cameras, common


def check_release(root):
    root = Path(root).resolve(strict=True)
    for name in ('programs', 'tests', 'tmp', 'results', 'dependencies', 'runtime_dependencies'):
        if not (root / name).is_dir():
            raise FileNotFoundError('发布目录不完整：' + str(root / name))
    release_path = root / 'tests/release_ready.json'
    release = json.loads(release_path.read_text(encoding='utf-8'))
    if release.get('status') != 'ready' or release.get('version') != 'v4.2':
        raise ValueError('v4.2 尚未验证就绪，禁止启动')
    sources = release['program_sources']
    actual = {path.name: path.read_text(encoding='utf-8') for path in (root / 'programs').glob('*.py')}
    if not isinstance(sources, dict) or not sources or sources != actual:
        raise ValueError('当前程序与通过验证的发布记录不同，禁止启动')
    if not {'launch_v42.py', 'supervisor_v4.py'} <= actual.keys():
        raise ValueError('缺少启动器或后台监控程序')
    inputs = root.parent / 'input'
    cameras, frames = discover_input(inputs)
    python = root.parent / 'MoSE3/.venv/bin/python'
    if not python.is_file():
        raise FileNotFoundError('模型 Python 环境不存在：' + str(python))
    pointer = root / '当前运行.json'
    if pointer.exists():
        prior = json.loads(pointer.read_text(encoding='utf-8'))
        pid, ticks = prior['supervisor_pid'], prior['supervisor_start_ticks']
        if type(pid) is not int or pid <= 0 or not isinstance(ticks, str):
            raise ValueError('当前运行记录中的进程身份格式错误')
        live = proc_identity(pid)
        if live is not None and live['start_ticks'] == ticks and live['state'] not in ('Z', 'X'):
            raise RuntimeError('v4.2 已有后台任务运行，拒绝重复启动')
    return dict(status='ready', version='v4.2', project=str(root), input_root=str(inputs),
                cameras=cameras, first_frame=frames[0], last_frame=frames[-1], total_images=len(frames) * len(cameras),
                python=str(python), release_validation=str(release_path),
                baseline_run=str(root.parent / 'v4.1/tmp' / BASELINE_NAME),
                no_hash_check=True, notification_available=False)


@contextmanager
def launch_lock(path):
    """仅启动时持有 Linux 文件锁，避免两条启动命令同时通过检查。"""
    import fcntl
    with Path(path).open('a', encoding='utf-8') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('另一条 v4.2 启动命令正在执行') from error
        yield


def save_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def launch(root):
    root = Path(root).resolve(strict=True)
    with launch_lock(root / 'tmp/launch.lock'):
        checked = check_release(root)
        moment = datetime.now(ZoneInfo('Asia/Singapore'))
        stamp = moment.strftime('%Y%m%d_%H%M%S_%f')
        name = f"frame_{checked['first_frame']:06d}-frame_{checked['last_frame']:06d}_v4.2_{stamp}"
        run, output = root / 'tmp' / name, root / 'results' / name
        if run.exists() or output.exists():
            raise FileExistsError('独立运行目录已经存在，拒绝覆盖')
        runtime_temp = root / 'tmp' / ('runtime_temp_' + stamp)
        runtime_temp.mkdir()
        log_path = root / 'tmp' / (name + '_supervisor.log')
        command = [checked['python'], '-u', '-B', str(root / 'programs/supervisor_v4.py'),
                   '--input-root', checked['input_root'], '--run-dir', str(run), '--output-dir', str(output),
                   '--workers', '8', '--comparison-mode', 'report', '--baseline-run', checked['baseline_run'],
                   '--poll-seconds', '10', '--idle-timeout', '900', '--stage-timeout', '21600']
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', CUDA_MODULE_LOADING='LAZY',
                   PYTHONPATH=os.pathsep.join(str(root / part) for part in ('runtime_dependencies', 'dependencies', 'programs')),
                   TMPDIR=str(runtime_temp))
        pointer = root / '当前运行.json'
        if pointer.exists():
            previous = root / 'tmp' / ('previous_current_run_' + stamp + '.json')
            with previous.open('x', encoding='utf-8') as stream:
                stream.write(pointer.read_text(encoding='utf-8'))
        with log_path.open('x', encoding='utf-8') as log:
            process = subprocess.Popen(command, cwd=root / 'programs', env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        identity = proc_identity(process.pid)
        code = process.poll()
        if code is not None or identity is None or identity['state'] in ('Z', 'X'):
            save_new(root / 'tmp' / (name + '_launch_failed.json'),
                     dict(status='failed', supervisor_pid=process.pid, exit_code=code, supervisor_log=str(log_path)))
            raise RuntimeError('后台监控未成功启动，请检查：' + str(log_path))
        record = dict(checked, status='started', name=name, started=moment.isoformat(),
                      supervisor_pid=process.pid, supervisor_start_ticks=identity['start_ticks'],
                      run_dir=str(run), output_dir=str(output), status_file=str(run / 'background/status.json'),
                      supervisor_log=str(log_path), command=command, workers=8, comparison_mode='report',
                      runtime_temp=str(runtime_temp), notification_sent=False)
        save_new(root / 'tmp' / (name + '_launch.json'), record)
        writing = root / 'tmp' / (name + '_current.writing.json')
        save_new(writing, record)
        os.replace(writing, pointer)
        return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='只读验证发布和输入，不启动正式任务')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = check_release(root) if args.check else launch(root)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
