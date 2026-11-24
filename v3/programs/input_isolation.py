"""Python文件访问审计；C扩展直接访问需另外用系统调用记录核验。"""
import os
import stat
import sys
from pathlib import Path

_INSTALLED = False


def _absolute_path(value, dir_fd=None):
    """解析相对路径、字节路径和已打开的普通文件描述符。"""
    if isinstance(value, int):
        info = os.fstat(value)
        if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
            return None
        return Path(f"/proc/self/fd/{value}").resolve(strict=True)
    value = os.getcwd() if value is None else os.fsdecode(value)
    path = Path(value)
    if not path.is_absolute() and dir_fd not in (None, -1):
        directory = _absolute_path(dir_fd)
        if directory is None:
            raise PermissionError("无法确认目录文件描述符的真实路径")
        path = directory / path
    return path.resolve()


class InputAuditState:
    def __init__(self, input_root, log_path):
        self.input_root = input_root
        self.log_path = log_path
        self.read_paths = set()
        self.read_events = 0
        self.denied = []

    def snapshot(self):
        """只返回内存状态；主控负责将其写入新任务日志，避免递归写日志。"""
        return dict(scope="Python审计事件；不覆盖C扩展直接调用及安装前打开的句柄",
                    input_root=str(self.input_root), log_path=str(self.log_path),
                    source_read_events=self.read_events,
                    source_read_paths=sorted(self.read_paths),
                    denied=list(self.denied))


def install_input_isolation(input_root, log_path):
    """安装后不能撤销；只在独立的识别进程中调用一次。"""
    global _INSTALLED
    if _INSTALLED:
        raise RuntimeError("输入审计已安装，拒绝重复安装")
    inputs = Path(input_root).resolve(strict=True)
    if not inputs.is_dir():
        raise ValueError("必须指定实际原图目录")
    old_root = Path("/home/em/szy/v1").resolve()
    old_inputs = (old_root / "inputs").resolve()
    protected_inputs = (inputs, old_inputs)
    forbidden_roots = [old_root / "tests/accuracy_frame_000135-frame_000200_20261119",
                       old_root.parent / "删除"]
    forbidden_roots = [p.resolve() for p in forbidden_roots]
    log = Path(log_path).resolve()
    state = InputAuditState(inputs, log)

    def blocked_old(path):
        return ((path.is_relative_to(old_root) and not path.is_relative_to(old_inputs))
                or any(path.is_relative_to(root) for root in forbidden_roots))

    if blocked_old(log) or any(log.is_relative_to(root) for root in protected_inputs):
        raise ValueError("审计日志必须位于新任务目录，不能写进旧数据或原图")

    def check(event, value, write=False, dir_fd=None):
        path = _absolute_path(value, dir_fd)
        if path is None:
            return
        reason = "禁止访问旧轮次资料" if blocked_old(path) else None
        if write and any(path.is_relative_to(root) for root in protected_inputs):
            reason = "禁止修改原图目录"
        if reason:
            state.denied.append(dict(event=event, path=str(path), reason=reason))
            raise PermissionError(reason + "：" + str(path))
        if event == "open" and not write and path.is_relative_to(inputs):
            state.read_events += 1
            state.read_paths.add(str(path))

    # 各事件的路径参数及相应dir_fd参数；这些操作都可能修改文件或目录。
    mutations = {
        "os.remove": [(0, 1)], "os.rmdir": [(0, 1)],
        "os.mkdir": [(0, 2)], "os.chmod": [(0, 2)],
        "os.chown": [(0, 3)], "os.utime": [(0, 3)],
        "os.truncate": [(0, None)],
        "os.rename": [(0, 2), (1, 3)],
        "os.link": [(0, 2), (1, 3)],
        "os.symlink": [(1, 2)],
    }
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def audit(event, args):
        if event == "open":
            path, mode, flags = args
            write = bool((flags or 0) & write_flags) or any(c in (mode or "") for c in "wax+")
            check(event, path, write)
        elif event in ("os.listdir", "os.scandir", "os.chdir"):
            check(event, args[0])
        elif event in mutations:
            for path_index, fd_index in mutations[event]:
                descriptor = args[fd_index] if fd_index is not None and len(args) > fd_index else None
                check(event, args[path_index], True, descriptor)

    sys.addaudithook(audit)
    _INSTALLED = True
    return state
