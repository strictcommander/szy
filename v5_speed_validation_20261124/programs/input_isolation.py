"""记录原图读取，并禁止识别进程读取旧版本数据或改写原图。"""
import os
import stat
import sys
from pathlib import Path

_INSTALLED = False


class InputAuditState:
    def __init__(self, inputs, log_path):
        self.inputs = inputs
        self.log_path = log_path
        self.read_paths = set()
        self.read_events = 0
        self.denied = []

    def snapshot(self):
        return dict(scope="Python文件审计；原图通过Python打开后解码；不宣称覆盖全部原生系统调用",
                    input_root=str(self.inputs), source_read_paths=sorted(self.read_paths),
                    source_read_events=self.read_events, denied=self.denied)


def install_input_isolation(input_root, log_path):
    global _INSTALLED
    if _INSTALLED:
        raise RuntimeError("同一进程不能重复安装文件审计")
    inputs = Path(input_root).resolve(strict=True)
    base = Path('/home/em/szy')
    originals = (base / 'input').resolve()
    old_roots = tuple((base / n).resolve() for n in ('v1', 'v2', 'v2.1', 'v3', 'v3.1', 'v4', 'v4.1', 'v4.2'))
    task = Path(__file__).resolve().parents[1]
    # 独立提速试验同样不能把原v5识别结果作为输入。
    if task != (base / 'v5').resolve():
        old_roots += ((base / 'v5').resolve(),)
    active_run = Path(log_path).resolve().parent
    dependencies = tuple((task / name).resolve(strict=True)
                         for name in ('dependencies', 'runtime_dependencies'))
    model = (base / 'MoSE3').resolve()
    state = InputAuditState(inputs, Path(log_path))

    def resolve(value, dir_fd=None):
        if isinstance(value, int):
            info = os.fstat(value)
            if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
                return None
            return Path('/proc/self/fd/' + str(value)).resolve(strict=True)
        p = Path(os.getcwd() if value is None else os.fsdecode(value))
        if not p.is_absolute() and dir_fd not in (None, -1):
            p = resolve(dir_fd) / p
        return p.resolve()

    def check(event, value, write=False, dir_fd=None):
        path = resolve(value, dir_fd)
        if path is None:
            return
        is_input = path.is_relative_to(inputs) or path.is_relative_to(originals)
        is_old = any(path.is_relative_to(p) for p in old_roots)
        is_other_v5_run = path.is_relative_to(task / 'results') and not path.is_relative_to(active_run) and path not in active_run.parents
        reason = None
        if is_other_v5_run:
            reason = '禁止读取或改写本轮以外的v5试验与结果'
        if is_old and not any(path.is_relative_to(root) for root in dependencies):
            reason = '禁止读取旧版本数据；所需程序已复制到v5'
        if write and (is_old or is_input or path.is_relative_to(model)):
            reason = '禁止改写原图、历史版本、共用环境或模型'
        if reason:
            state.denied.append(dict(event=event, path=str(path), reason=reason))
            raise PermissionError(reason + '：' + str(path))
        if event == 'open' and not write and is_input:
            state.read_paths.add(str(path))
            state.read_events += 1

    mutations = {
        'os.remove': [(0, 1)], 'os.rmdir': [(0, 1)], 'os.mkdir': [(0, 2)],
        'os.chmod': [(0, 2)], 'os.chown': [(0, 3)], 'os.utime': [(0, 3)],
        'os.truncate': [(0, None)], 'os.rename': [(0, 2), (1, 3)],
        'os.link': [(0, 2), (1, 3)], 'os.symlink': [(1, 2)],
    }
    flags_write = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def audit(event, args):
        if event == 'open':
            path, mode, flags = args
            write = bool((flags or 0) & flags_write) or any(c in (mode or '') for c in 'wax+')
            check(event, path, write)
        elif event in ('os.listdir', 'os.scandir', 'os.chdir'):
            check(event, args[0])
        elif event in mutations:
            for index, fd_index in mutations[event]:
                check(event, args[index], True, args[fd_index] if fd_index is not None and len(args) > fd_index else None)

    sys.addaudithook(audit)
    _INSTALLED = True
    return state
