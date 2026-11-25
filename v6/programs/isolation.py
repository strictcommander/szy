"""识别阶段拒绝读取其他版本数据；比较程序单独运行，不安装本审计器。"""
import os
from pathlib import Path
import re
import sys


def install(root, inputs, active_run, allowed_model=None):
    root, inputs, active_run = (Path(p).resolve(strict=True) for p in (root, inputs, active_run))
    model = Path(allowed_model).resolve(strict=True) if allowed_model else root/'models'
    records = dict(raw_image_reads=0, denied=[], note='记录Python文件访问；原图由Python读取后交给OpenCV解码')
    def audit(event, args):
        if event not in ('open','os.listdir','os.scandir'):
            return
        value = args[0]
        if isinstance(value, int) or value is None:
            return
        path = Path(os.fsdecode(value)).resolve()
        write = False
        if event == 'open':
            mode, flags = args[1:3]
            write = any(c in (mode or '') for c in 'wax+') or bool((flags or 0) & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        prohibited = False
        # 服务端的版本目录及本机历史运行目录均不能成为识别输入。
        for ancestor in (path, *path.parents):
            if ancestor.parent == root.parent and re.match(r'^v\d+(?:\.|_|$)',ancestor.name) and ancestor != root:
                prohibited = True
            if ancestor.name.startswith('frame_') and '_v' in ancestor.name and not path.is_relative_to(root):
                prohibited = True
        if path.is_relative_to(root/'models') and not path.is_relative_to(model) and path not in model.parents:
            prohibited = True
        for name in ('results','tests','comparisons','training','datasets','tmp'):
            scope = root/name
            if path.is_relative_to(scope) and not path.is_relative_to(active_run) and path not in active_run.parents:
                # 本次运行的临时库配置与缓存有固定独立位置。
                if not path.is_relative_to(root/'tmp'/'ultralytics_config') and not path.is_relative_to(root/'tmp'/'runtime_cache'):
                    prohibited = True
        if write and (path.is_relative_to(inputs) or path.is_relative_to(model)):
            prohibited = True
        if prohibited:
            records['denied'].append(dict(event=event,path=str(path),write=write))
            raise PermissionError('v6识别禁止访问历史结果或改写输入：'+str(path))
        if event == 'open' and not write and path.is_relative_to(inputs) and path.suffix.lower()=='.bmp':
            records['raw_image_reads'] += 1
    sys.addaudithook(audit)
    return records
