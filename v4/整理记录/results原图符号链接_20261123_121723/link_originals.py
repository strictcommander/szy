#!/usr/bin/env python3
"""仅将与共享原图逐字节相同的结果副本替换为相对符号链接。"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import stat
import sys
import time
import traceback
import uuid


ATTRS = ('st_dev', 'st_ino', 'st_mode', 'st_size', 'st_mtime_ns',
         'st_ctime_ns', 'st_nlink', 'st_blocks')


def fingerprint(path):
    info = os.lstat(path)
    data = {key: getattr(info, key) for key in ATTRS}
    if stat.S_ISLNK(info.st_mode):
        data['link'] = os.readlink(path)
    return data


def check_file(path, expected):
    if fingerprint(path) != expected:
        raise RuntimeError('文件在核对后发生变化: ' + str(path))


def real_path(path, base):
    path = Path(path)
    path.relative_to(base)
    if path.resolve(strict=True) != path:
        raise RuntimeError('路径中存在符号链接: ' + str(path))


def inventory(root):
    """只记录实际目录，不进入目录链接；不读取图片内容。"""
    files, directories = {}, {}
    for here, dirs, names in os.walk(root, followlinks=False):
        here = Path(here)
        info = here.stat()
        directories[str(here)] = [info.st_dev, info.st_ino, info.st_mode]
        for name in list(dirs):
            child = here / name
            if child.is_symlink():
                files[str(child)] = fingerprint(child)
                dirs.remove(name)
        for name in names:
            files[str(here / name)] = fingerprint(here / name)
    return files, directories


def save_json(path, value, exclusive=False):
    """只在本次新建记录目录内写入状态和清单。"""
    if exclusive:
        with path.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
        return
    temporary = path.with_name(path.name + '.writing')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def progress(audit, phase, **values):
    save_json(audit / 'progress.json', {'phase': phase, 'time_utc':
              time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **values})


def check_project_jobs(roots):
    """检查项目脚本是否仍在运行，不读取无关系统服务的文件描述符。"""
    active = []
    project_root = roots[0].parent
    for process in Path('/proc').iterdir():
        if not process.name.isdigit() or int(process.name) == os.getpid():
            continue
        try:
            if process.stat().st_uid != os.getuid():
                continue
            arguments = (process / 'cmdline').read_bytes().split(b'\0')
            for argument in arguments:
                text = os.fsdecode(argument)
                if not text.endswith(('.py', '.sh')) or '\n' in text:
                    continue
                path = Path(text)
                if not path.is_absolute():
                    path = Path(os.readlink(process / 'cwd')) / path
                if path.is_relative_to(project_root):
                    active.append({'pid': process.name, 'script': str(path)})
        except (FileNotFoundError, ProcessLookupError):
            pass
    if active:
        raise RuntimeError('发现仍在运行的项目脚本: ' + json.dumps(active, ensure_ascii=False))


def discover(base, audit):
    versions = sorted(p for p in base.iterdir() if re.fullmatch(r'v\d+(?:\.\d+)*', p.name)
                      and p.is_dir() and not p.is_symlink())
    markers = []
    result_roots = set()
    for version in versions:
        for here, dirs, _ in os.walk(version, followlinks=False):
            dirs[:] = [name for name in dirs if name not in ('.git', '__pycache__')
                       and not (Path(here) / name).is_symlink() and Path(here) / name != audit]
            here = Path(here)
            parts = here.relative_to(version).parts
            if here.name == '原图标记' and 'results' in parts:
                markers.append(here)
                result_roots.add(version.joinpath(*parts[:parts.index('results') + 1]))
                dirs[:] = []
    return sorted(markers), sorted(result_roots)


def compare_group(item):
    """同一原图只读一次，逐块与各版副本比较，不计算哈希。"""
    source, entries = item
    streams = []
    try:
        paths = [source] + [entry['target'] for entry in entries]
        before = [fingerprint(path) for path in paths]
        for path, snapshot in zip(paths, before):
            if not stat.S_ISREG(snapshot['st_mode']):
                raise RuntimeError('比较对象不是普通文件: ' + path)
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            stream = os.fdopen(fd, 'rb')
            streams.append(stream)
            if {key: getattr(os.fstat(fd), key) for key in ATTRS} != snapshot:
                raise RuntimeError('打开时文件发生变化: ' + path)
        equal = [True] * len(entries)
        while True:
            chunk = streams[0].read(2 * 1024 * 1024)
            for i, stream in enumerate(streams[1:]):
                if stream.read(2 * 1024 * 1024) != chunk:
                    equal[i] = False
            if not chunk:
                break
        for path, snapshot in zip(paths, before):
            check_file(path, snapshot)
        return [(entry, same, before[0], snapshot) for entry, same, snapshot
                in zip(entries, equal, before[1:])]
    finally:
        for stream in streams:
            stream.close()


def check_snapshot(plan, replaced=False):
    current, dirs = inventory(Path(plan['input']))
    if current != plan['input_files'] or dirs != plan['input_dirs']:
        raise RuntimeError('共享原图清单或属性发生变化')
    outputs, output_dirs = {}, {}
    for root in plan['result_roots']:
        files, directories = inventory(Path(root))
        outputs.update(files)
        output_dirs.update(directories)
    if outputs.keys() != plan['output_files'].keys() or output_dirs != plan['output_dirs']:
        raise RuntimeError('结果目录或文件名集合发生变化')
    targets = {entry['target'] for entry in plan['eligible']} if replaced else set()
    for path, snapshot in plan['output_files'].items():
        if path not in targets and outputs[path] != snapshot:
            raise RuntimeError('应保留的结果发生变化: ' + path)


def plan_run(base, audit):
    original = base / 'input'
    real_path(original, base)
    markers, result_roots = discover(base, audit)
    if not markers:
        raise RuntimeError('未发现待整理的原图标记目录')
    check_project_jobs([original, *result_roots])
    input_files, input_dirs = inventory(original)
    output_files, output_dirs = {}, {}
    for root in result_roots:
        real_path(root, base)
        files, directories = inventory(root)
        output_files.update(files)
        output_dirs.update(directories)
    groups, existing, skipped = {}, [], []
    for marker in markers:
        files, _ = inventory(marker)
        for name, snapshot in sorted(files.items()):
            target = Path(name)
            if target.suffix.lower() != '.bmp':
                continue
            if stat.S_ISLNK(snapshot['st_mode']):
                existing.append(name)
                continue
            relative = target.relative_to(marker)
            if (len(relative.parts) != 2 or not re.fullmatch(r'BC-PC\d+-C\d+', relative.parts[0])
                    or not re.fullmatch(r'frame_\d{6}\.bmp', relative.name)):
                raise RuntimeError('原图副本路径格式异常: ' + name)
            source = original / relative
            real_path(target, base)
            real_path(source, original)
            source_info = fingerprint(source)
            if not stat.S_ISREG(snapshot['st_mode']) or not stat.S_ISREG(source_info['st_mode']):
                raise RuntimeError('原图或副本不是普通文件: ' + name)
            entry = {'target': name, 'source': str(source), 'marker_root': str(marker)}
            if (snapshot['st_dev'], snapshot['st_ino']) == (source_info['st_dev'], source_info['st_ino']):
                skipped.append({**entry, 'reason': 'already_hardlinked_to_input'})
                continue
            if snapshot['st_nlink'] != 1:
                skipped.append({**entry, 'reason': 'multiple_hardlinks_preserved'})
                continue
            groups.setdefault(str(source), []).append(entry)
    eligible, compared = [], 0
    total = sum(len(items) for items in groups.values())
    start = time.monotonic()
    progress(audit, 'comparing', compared=0, total=total)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        tasks = [executor.submit(compare_group, item) for item in groups.items()]
        for task in concurrent.futures.as_completed(tasks):
            for entry, same, source_info, target_info in task.result():
                compared += 1
                if same:
                    eligible.append({**entry, 'source_stat': source_info, 'target_stat': target_info})
                else:
                    skipped.append({**entry, 'reason': 'different_bytes'})
            if compared % 25 < 5 or compared == total:
                progress(audit, 'comparing', compared=compared, total=total,
                         equal=len(eligible), skipped=len(skipped), elapsed_seconds=time.monotonic() - start)
    plan = {'base': str(base), 'input': str(original), 'marker_roots': list(map(str, markers)),
            'result_roots': list(map(str, result_roots)), 'input_files': input_files,
            'input_dirs': input_dirs, 'output_files': output_files, 'output_dirs': output_dirs,
            'eligible': sorted(eligible, key=lambda entry: entry['target']), 'skipped': skipped,
            'existing_links': existing, 'comparison_seconds': time.monotonic() - start,
            'free_bytes_before': os.statvfs(base).f_bavail * os.statvfs(base).f_frsize}
    check_snapshot(plan)
    check_project_jobs([original, *result_roots])
    save_json(audit / 'plan.json', plan, exclusive=True)
    progress(audit, 'planned', compared=compared, eligible=len(eligible), skipped=len(skipped),
             existing_links=len(existing), comparison_seconds=plan['comparison_seconds'])
    print(json.dumps({'eligible': len(eligible), 'skipped': len(skipped)}, ensure_ascii=False), flush=True)


def check_link(entry):
    path, source = Path(entry['target']), Path(entry['source'])
    if not path.is_symlink() or path.resolve(strict=True) != source:
        raise RuntimeError('链接目标不正确: ' + str(path))
    with path.open('rb') as stream:
        opened = os.fstat(stream.fileno())
        if (opened.st_dev, opened.st_ino, opened.st_size) != tuple(
                entry['source_stat'][key] for key in ('st_dev', 'st_ino', 'st_size')):
            raise RuntimeError('链接不能打开指定原图: ' + str(path))
        if not stream.read(1):
            raise RuntimeError('原图为空文件: ' + str(path))


def apply_run(base, audit):
    plan = json.loads((audit / 'plan.json').read_text(encoding='utf-8'))
    if plan['base'] != str(base):
        raise RuntimeError('计划根目录不一致')
    check_project_jobs([Path(plan['input']), *map(Path, plan['result_roots'])])
    check_snapshot(plan)
    applied = 0
    saved = 0
    by_root = {}
    with (audit / 'events.jsonl').open('x', encoding='utf-8', buffering=1) as events:
        for entry in plan['eligible']:
            target, source = Path(entry['target']), Path(entry['source'])
            marker = Path(entry['marker_root'])
            if str(marker) not in plan['marker_roots']:
                raise RuntimeError('计划目录越界')
            target.relative_to(marker)
            source.relative_to(Path(plan['input']))
            real_path(target, base)
            real_path(source, Path(plan['input']))
            check_file(source, entry['source_stat'])
            check_file(target, entry['target_stat'])
            parent_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                parent_info = os.fstat(parent_fd)
                if [parent_info.st_dev, parent_info.st_ino, parent_info.st_mode] != plan['output_dirs'][str(target.parent)]:
                    raise RuntimeError('目标父目录发生变化')
                temporary = '.original-link-' + uuid.uuid4().hex
                relative_link = os.path.relpath(source, target.parent)
                events.write(json.dumps({'event': 'prepare', 'target': str(target), 'source': str(source),
                                         'temporary': str(target.parent / temporary)}, ensure_ascii=False) + '\n')
                events.flush()
                os.fsync(events.fileno())
                os.symlink(relative_link, temporary, dir_fd=parent_fd)
                if (target.parent / temporary).resolve(strict=True) != source:
                    raise RuntimeError('临时链接解析错误')
                check_file(source, entry['source_stat'])
                check_file(target, entry['target_stat'])
                bound_target = os.stat(target.name, dir_fd=parent_fd, follow_symlinks=False)
                if {key: getattr(bound_target, key) for key in ATTRS} != entry['target_stat']:
                    raise RuntimeError('目录描述符中的目标发生变化: ' + str(target))
                os.replace(temporary, target.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                os.fsync(parent_fd)
                check_link(entry)
                applied += 1
                # 多硬链接文件不计入释放量，避免夸大节省的空间。
                delta = entry['target_stat']['st_blocks'] * 512 if entry['target_stat']['st_nlink'] == 1 else 0
                delta -= target.lstat().st_blocks * 512
                saved += delta
                row = by_root.setdefault(str(marker), {'converted': 0, 'saved_bytes': 0})
                row['converted'] += 1
                row['saved_bytes'] += delta
                events.write(json.dumps({'event': 'applied', 'target': str(target), 'saved_bytes': delta},
                                        ensure_ascii=False) + '\n')
                if applied % 50 == 0 or applied == len(plan['eligible']):
                    progress(audit, 'replacing', applied=applied, total=len(plan['eligible']), saved_bytes=saved)
            finally:
                os.close(parent_fd)
    progress(audit, 'verifying', applied=applied, total=len(plan['eligible']))
    check_snapshot(plan, replaced=True)
    for entry in plan['eligible']:
        check_link(entry)
    result = {'status': 'complete', 'converted': applied, 'saved_allocated_bytes': saved,
              'saved_GB': saved / 1e9, 'saved_GiB': saved / (1024 ** 3), 'by_root': by_root,
              'skipped': plan['skipped'], 'existing_links': len(plan['existing_links']),
              'source_files_unchanged': len(plan['input_files']),
              'protected_result_files_unchanged': len(plan['output_files']) - applied,
              'result_names_unchanged': len(plan['output_files']), 'broken_new_links': 0,
              'hashes_used': False, 'comparison_seconds': plan['comparison_seconds'],
              'free_bytes_after': os.statvfs(base).f_bavail * os.statvfs(base).f_frsize,
              'free_bytes_before': plan['free_bytes_before'],
              'note': '未标记结果图片依赖共享 input。所有新链接已逐项打开验证。'}
    save_json(audit / 'verification.json', result, exclusive=True)
    progress(audit, 'complete', **result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['plan', 'apply'])
    parser.add_argument('--base', default='/home/em/szy')
    parser.add_argument('--audit', required=True)
    args = parser.parse_args()
    base, audit = Path(args.base).absolute(), Path(args.audit).absolute()
    real_path(base, base)
    real_path(audit, base)
    try:
        (plan_run if args.phase == 'plan' else apply_run)(base, audit)
    except BaseException as error:
        progress(audit, 'failed', requested_phase=args.phase, error=repr(error))
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
