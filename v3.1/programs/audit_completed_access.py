"""在运行完成后核对strace文件访问记录；不读取旧结果或原图内容。"""
import argparse
import json
import posixpath
import re
from pathlib import Path, PurePosixPath

OLD = PurePosixPath('/home/em/szy/frame_000135-frame_000870_20261119')
FORBIDDEN = [OLD / name for name in ('results', 'programs', 'tmp')] + [
    PurePosixPath('/home/em/szy/accuracy_frame_000135-frame_000200_20261119'),
    PurePosixPath('/home/em/szy/上一轮完整留存_20261119'),
]
CALL = re.compile(r'\b(openat2?)\(')
RETURN = re.compile(r'\)\s+=\s+(-?\d+)(?:<[^>]*>)?(?:\s|$)')
FIRST_ARGUMENT = re.compile(r'^(?:AT_FDCWD|-?\d+)(?:<[^>]*>)?\s*,\s*')
RESUMED = re.compile(r'<\.\.\. (openat2?) resumed>')


def decode_c_path(text):
    """解码strace的C字符串，包括UTF-8字节的八进制转义；不执行输入文本。"""
    if not text.startswith('"'):
        raise ValueError('路径不是C字符串')
    data = bytearray()
    escapes = {'a': 7, 'b': 8, 't': 9, 'n': 10, 'v': 11, 'f': 12,
               'r': 13, '\\': 92, '"': 34, "'": 39, '?': 63}
    i = 1
    while i < len(text):
        character = text[i]
        if character == '"':
            return data.decode('utf-8'), i + 1
        if character != '\\':
            data.extend(character.encode('utf-8'))
            i += 1
            continue
        i += 1
        if i >= len(text):
            raise ValueError('转义被截断')
        character = text[i]
        if character in '01234567':
            end = i + 1
            while end < min(i + 3, len(text)) and text[end] in '01234567':
                end += 1
            value = int(text[i:end], 8)
            if value > 255:
                raise ValueError('八进制转义超出字节范围')
            data.append(value)
            i = end
        elif character == 'x':
            value = text[i + 1:i + 3]
            if len(value) != 2 or any(c not in '0123456789abcdefABCDEF' for c in value):
                raise ValueError('十六进制转义无效')
            data.append(int(value, 16))
            i += 3
        elif character in escapes:
            data.append(escapes[character])
            i += 1
        else:
            raise ValueError('不支持的C字符串转义')
    raise ValueError('C字符串缺少结束引号')


def parse_completed_call(text, evidence, filename, line_numbers):
    match = CALL.search(text)
    returned = RETURN.search(text)
    record = dict(trace_file=str(filename), line_numbers=line_numbers, evidence=evidence)
    if match is None or returned is None:
        return dict(record, kind='parse_issue', reason='未找到完整调用及返回值')
    descriptor = int(returned.group(1))
    record.update(kind='open', syscall=match.group(1), descriptor=descriptor,
                  success=descriptor >= 0)
    # 失败的打开不读取数据，不需要把无效地址或NULL当作文件路径解析。
    if descriptor < 0:
        return record
    arguments = text[match.end():]
    first = FIRST_ARGUMENT.match(arguments)
    if first is None:
        return dict(record, path_issue='无法解析目录参数')
    path_text = arguments[first.end():]
    try:
        path, end = decode_c_path(path_text)
    except (ValueError, UnicodeError) as error:
        return dict(record, path_issue=str(error))
    if path_text[end:].lstrip().startswith('...'):
        return dict(record, path=path, path_issue='成功调用的路径被strace截断')
    record['path'] = posixpath.normpath(path)
    record['absolute'] = path.startswith('/')
    return record


def iter_opens(lines, filename):
    """只在同一线程日志内拼接unfinished和resumed，保留原始证据行。"""
    pending = []
    for number, raw in enumerate(lines, 1):
        line = raw.rstrip('\n')
        resumed = RESUMED.search(line)
        if resumed:
            matching = [i for i, item in enumerate(pending) if item['syscall'] == resumed.group(1)]
            if not matching:
                yield dict(kind='parse_issue', trace_file=str(filename), line_numbers=[number],
                           evidence=line, reason='resumed没有对应unfinished')
                continue
            previous = pending.pop(matching[-1])
            combined = previous['prefix'] + line[resumed.end():]
            yield parse_completed_call(combined, previous['raw'] + '\n' + line,
                                       filename, [previous['number'], number])
            continue
        match = CALL.search(line)
        if match is None:
            continue
        if '<unfinished ...>' in line:
            pending.append(dict(syscall=match.group(1), prefix=line.split('<unfinished ...>')[0],
                                raw=line, number=number))
            continue
        yield parse_completed_call(line, line, filename, [number])
    for item in pending:
        yield dict(kind='parse_issue', trace_file=str(filename), line_numbers=[item['number']],
                   evidence=item['raw'], reason='unfinished没有完成记录')


def trace_files(source):
    source = Path(source)
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.is_file() and re.search(r'\.\d+$', p.name))
    elif source.is_file():
        files = [source]
    else:
        files = sorted(p for p in source.parent.glob(source.name + '.*')
                       if p.is_file() and p.name[len(source.name) + 1:].isdigit())
    if not files:
        raise FileNotFoundError('找不到strace线程文件：' + str(source))
    return files


def summarize_traces(source, input_root):
    inputs = PurePosixPath(posixpath.normpath(str(input_root)))
    summary = dict(total_open_calls=0, successful_open_calls=0, failed_open_calls=0,
                   forbidden_successful_opens=[], parse_issues=[], relative_successful_paths=[],
                   changed_trace_files=[])
    image_paths = set()
    relative = set()
    files = trace_files(source)
    for filename in files:
        before = filename.stat()
        with filename.open('r', encoding='utf-8') as stream:
            for row in iter_opens(stream, filename):
                if row['kind'] == 'parse_issue':
                    summary['parse_issues'].append(row)
                    continue
                summary['total_open_calls'] += 1
                if not row['success']:
                    summary['failed_open_calls'] += 1
                    continue
                summary['successful_open_calls'] += 1
                if row.get('path_issue'):
                    summary['parse_issues'].append(row)
                    continue
                if not row['absolute']:
                    if row['path'] not in relative:
                        relative.add(row['path'])
                        summary['relative_successful_paths'].append(row)
                    continue
                path = PurePosixPath(row['path'])
                if any(path.is_relative_to(root) for root in FORBIDDEN):
                    summary['forbidden_successful_opens'].append(row)
                if path.is_relative_to(inputs) and path.suffix.lower() == '.bmp':
                    image_paths.add(str(path))
        after = filename.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            summary['changed_trace_files'].append(str(filename))
    summary.update(trace_files=len(files), distinct_input_bmp_count=len(image_paths),
                   input_bmp_paths=sorted(image_paths),
                   forbidden_successful_open_count=len(summary['forbidden_successful_opens']),
                   relative_successful_path_count=len(relative))
    return summary


def audit_completed(trace_source, complete_path, report_path, input_root=None, expected_images=2944):
    complete_path = Path(complete_path).resolve()
    task_tmp = Path(__file__).resolve().parents[1] / 'tmp'
    if not complete_path.is_relative_to(task_tmp):
        raise ValueError('完成记录必须来自本任务的新tmp目录')
    if not complete_path.is_file():
        raise RuntimeError('运行尚未完成，不能生成最终文件访问审计结论')
    complete = json.loads(complete_path.read_text(encoding='utf-8'))
    if complete.get('status') != 'complete':
        raise RuntimeError('完成记录未确认complete，不能给出最终结论')
    if input_root is None:
        configuration = json.loads((complete_path.parent / 'configuration.json').read_text(encoding='utf-8'))
        input_root = configuration['input_root']
    if not PurePosixPath(str(input_root)).is_absolute():
        raise ValueError('原图目录必须是绝对路径')
    summary = summarize_traces(trace_source, input_root)
    passed = (summary['forbidden_successful_open_count'] == 0
              and summary['distinct_input_bmp_count'] == expected_images
              and not summary['parse_issues'] and not summary['changed_trace_files'])
    summary.update(status='passed' if passed else 'failed', final=True,
                   expected_input_bmp_count=expected_images, input_root=str(input_root),
                   complete_record=str(complete_path),
                   scope='记录中的成功文件打开；相对路径另列，不作系统安全沙箱保证。')
    report_path = Path(report_path)
    if not report_path.resolve().is_relative_to(complete_path.parent.resolve()):
        raise ValueError('报告必须保存在本次新运行目录内')
    with report_path.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--complete', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--input-root', type=Path)
    parser.add_argument('--expected-images', type=int, default=2944)
    args = parser.parse_args()
    report = audit_completed(args.trace, args.complete, args.report, args.input_root, args.expected_images)
    print(json.dumps({key: report[key] for key in ('status', 'final', 'distinct_input_bmp_count',
          'forbidden_successful_open_count', 'total_open_calls', 'successful_open_calls',
          'failed_open_calls', 'relative_successful_path_count')}, ensure_ascii=False))
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
