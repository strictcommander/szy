"""按用户指定的版本整理目录；只移动和新建，不删除文件、不计算哈希。"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import ast,json,os,stat,sys,time
B=Path('/home/em/szy')
OLD=B/'frame_000135-frame_000870_20261119'
AUTO=B/'full_auto_right_wing_frame_000135-frame_000870_20261119'
ACC=B/'accuracy_frame_000135-frame_000200_20261119'
ARCH=B/'上一轮完整留存_20261119'
TRASH=B/'删除'
RECORD=B/'v3.1/整理记录'
TAG='frame_000135-frame_000870'
V1=TAG+'_auto_v1_20261119';V2=TAG+'_auto_v2_20261119';V3=TAG+'_auto_v3_20261119';V4=TAG+'_auto_propagation_v4_20261119'
PREF='frame_000135-frame_000146_propagation_gpu_preflight_v4'
VERSIONS={'v1':'上一轮半程序半AI版；含135—200帧精度测试','v2':'原auto_v1，自动检测开发版，扫描中止','v2.1':'原auto_v2，检测修复版，完整扫描','v3':'原auto_v3，第一版完整全程序识别','v3.1':'原auto_propagation_v4，改进参考点传递和重试'}
plan=[];moves=[];new_links=[];rewrites=[]

def add(source,destination):plan.append((Path(source),Path(destination)))

def guard(path,follow_final=False):
    path=Path(os.path.abspath(path))
    if path==B or not path.is_relative_to(B):raise RuntimeError('路径不在允许整理的目录内：'+str(path))
    resolved=path.resolve() if follow_final else path.parent.resolve()/path.name
    if not resolved.is_relative_to(B):raise RuntimeError('路径越过szy边界：'+str(path))
    if any(resolved==B/n or resolved.is_relative_to(B/n) for n in ['004','MoSE3']):raise RuntimeError('禁止修改004或MoSE3：'+str(path))
    return path

def exists(path):return os.path.lexists(path)

def inventory(root):
    rows=[]
    for directory,dirs,files in os.walk(root,followlinks=False):
        for name in dirs+files:
            p=Path(directory)/name;st=p.lstat()
            if stat.S_ISLNK(st.st_mode):kind='link'
            elif stat.S_ISREG(st.st_mode):kind='file'
            elif stat.S_ISDIR(st.st_mode):continue
            else:raise RuntimeError('遇到未支持文件类型：'+str(p))
            row=dict(path=str(p),kind=kind,device=st.st_dev,inode=st.st_ino,size=st.st_size,mtime_ns=st.st_mtime_ns,mode=st.st_mode)
            if kind=='link':row['target']=os.readlink(p)
            rows.append(row)
    return rows

def translate(path,operations=None):
    p=Path(os.path.abspath(path))
    for a,b in operations if operations is not None else moves:
        a=Path(a);b=Path(b)
        if p==a:p=b
        elif p.is_relative_to(a):p=b/p.relative_to(a)
    return p

def save_new(path,data):
    path=guard(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:json.dump(data,stream,ensure_ascii=False,indent=2)

def write_new(path,text):
    path=guard(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:stream.write(text)

def move(source,destination):
    source=guard(source);destination=guard(destination)
    if not exists(source):raise RuntimeError('待移动路径不存在：'+str(source))
    if exists(destination):raise RuntimeError('目标已存在，拒绝覆盖：'+str(destination))
    destination.parent.mkdir(parents=True,exist_ok=True)
    if source.lstat().st_dev!=destination.parent.stat().st_dev:raise RuntimeError('拒绝跨文件系统移动')
    with (RECORD/'移动记录.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(dict(stage='before',source=str(source),destination=str(destination)),ensure_ascii=False)+'\n')
    os.rename(source,destination);moves.append((str(source),str(destination)))
    with (RECORD/'移动记录.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(dict(stage='after',source=str(source),destination=str(destination)),ensure_ascii=False)+'\n')

def link(path,target):
    path=guard(path)
    if exists(path):raise RuntimeError('拒绝覆盖已有链接或文件：'+str(path))
    if not Path(target).exists():raise RuntimeError('链接目标不存在：'+str(target))
    path.parent.mkdir(parents=True,exist_ok=True);path.symlink_to(target);new_links.append(dict(path=str(path),target=str(target)))

add(OLD/'inputs',B/'input')
add(OLD,B/'v1')
add(ACC,B/'v1/tests/accuracy_frame_000135-frame_000200_20261119')
add(ARCH,TRASH/'上一轮完整留存_20261119')
add(AUTO/'programs/detector_v1_before_solver_review_1795102421622768405',B/'v2/programs')
for name,new in [(V2,'v2.1'),(V3,'v3'),(V4,'v3.1')]:add(AUTO/'programs/snapshots'/name,B/new/'programs')
for name in ['test_auto_propagation.py','test_background_supervisor.py','test_background_wait.py']:add(AUTO/'programs'/name,B/'v3.1/programs'/name)
add(AUTO/'programs',TRASH/'公共程序_整理前')
add(AUTO/'dependencies',B/'v3.1/dependencies')
for p in sorted((AUTO/'results').iterdir()):
    if p.name==V3:destination=B/'v3/results'/p.name
    elif p.name==V4:destination=B/'v3.1/results'/p.name
    elif p.name==PREF:destination=B/'v3.1/tests/预检/results'/p.name
    elif p.name==TAG+'_全程序与上一轮比较_20261119':destination=B/'v3/comparisons/与v1比较'
    elif p.name==TAG+'_v4_vs_previous':destination=B/'v3.1/comparisons/与v1比较'
    elif p.name==TAG+'_v4_vs_program_baseline':destination=B/'v3.1/comparisons/与v3比较'
    else:raise RuntimeError('存在未归类结果目录：'+str(p))
    add(p,destination)
for p in sorted((AUTO/'tmp').iterdir()):
    n=p.name
    if n.startswith(V1):destination=B/'v2/tmp'/n
    elif n.startswith(V2):destination=B/'v2.1/tmp'/n
    elif n.startswith(V3):destination=B/'v3/tmp'/n
    elif n.startswith(V4):destination=B/'v3.1/tmp'/n
    elif n.startswith(PREF):destination=B/'v3.1/tests/预检/tmp'/n
    elif n.startswith('archive'):destination=B/'v1/留存核验'/n
    elif n in ['final_verification.json','final_verification.log','scan_to_tracking_handover.log']:destination=B/'v3/tmp'/n
    elif n.startswith('background_') or n=='final_verification_v4.json' or n.startswith('propagation_'):destination=B/'v3.1/tmp'/n
    elif n.startswith('marker_detector_selfcheck_'):
        version='v2' if int(n.removeprefix('marker_detector_selfcheck_').removesuffix('.json'))<1795102421622768405 else 'v2.1'
        destination=B/version/'tests'/n
    elif n.startswith('frame_000477_detector_development'):destination=B/'v2/tests'/n
    elif n.startswith('frame_000477_detector_v2'):destination=B/'v2.1/tests'/n
    elif n.startswith(('query_boundary_','input_isolation_','access_audit_tests_','preflight_cleanup_')):destination=B/'v3/tests'/n
    else:raise RuntimeError('存在未归类过程文件：'+str(p))
    add(p,destination)
add(AUTO/'运行说明.md',B/'v3.1/历史运行说明.md')
add(AUTO,TRASH/'旧自动任务目录外壳')

# 执行前检查所有源路径、目标位置和完成记录。
for name in ['input','v1','v2','v2.1','v3','v3.1','删除','目录说明.md','版本路径映射.json']:
    if exists(B/name):raise RuntimeError('目标名称已经存在，停止整理：'+name)
for a,b in plan:
    guard(a);guard(b)
    if not exists(a):raise RuntimeError('计划源路径缺失：'+str(a))
    if exists(b):raise RuntimeError('计划目标路径已存在：'+str(b))
for name in ['final_verification.json','final_verification_v4.json']:
    d=json.loads((AUTO/'tmp'/name).read_text())
    if d.get('status')!='complete' or d.get('failed')!=0:raise RuntimeError('识别或核验尚未完成')
for process in Path('/proc').iterdir():
    if not process.name.isdigit() or int(process.name)==os.getpid():continue
    try:command=(process/'cmdline').read_bytes().decode(errors='replace').split(chr(0))
    except (FileNotFoundError,PermissionError):continue
    if any(str(AUTO) in arg for arg in command) and any(arg.endswith(('.py','strace')) for arg in command):raise RuntimeError('还有任务在使用旧自动目录：'+str(process))
print(json.dumps(dict(stage='plan_checked',moves=len(plan),version_map=VERSIONS,original_input=str(OLD/'inputs'),new_input=str(B/'input'),trash=str(TRASH)),ensure_ascii=False),flush=True)
if '--apply' not in sys.argv:
    print(json.dumps([dict(source=str(a),destination=str(b)) for a,b in plan],ensure_ascii=False,indent=2));raise SystemExit(0)

original=[]
for root in [OLD,ACC,AUTO,ARCH]:original.extend(inventory(root))
protected={n:dict(inode=(B/n).stat().st_ino,mtime_ns=(B/n).stat().st_mtime_ns,mode=(B/n).stat().st_mode) for n in ['004','MoSE3']}
RECORD.mkdir(parents=True)
save_new(RECORD/'整理前文件清单.json',original)
save_new(RECORD/'计划.json',[dict(source=str(a),destination=str(b)) for a,b in plan])
for a,b in plan:move(a,b)
# 原始符号链接保留到删除目录，活动链接改指向搬迁后的同一数据。
link_moves=list(moves)
for index,row in enumerate(r for r in original if r['kind']=='link'):
    old_path=Path(row['path']);current=translate(old_path,link_moves)
    target=Path(row['target']) if os.path.isabs(row['target']) else old_path.parent/row['target']
    target=translate(target,link_moves)
    if not target.exists():raise RuntimeError('搬迁后的链接目标不存在：'+str(target))
    move(current,TRASH/'原路径链接'/f'{index:04d}'/current.name)
    link(current,target)
for version in VERSIONS:
    p=B/version/'inputs'
    if not exists(p):link(p,B/'input')
for version in ['v2','v2.1','v3']:link(B/version/'dependencies',B/'v3.1/dependencies')

# 只更改程序里的存储路径，原脚本完整移动到删除目录。
replacement=[(str(OLD/'inputs'),str(B/'input')),(str(ACC),str(B/'v1/tests/accuracy_frame_000135-frame_000200_20261119')),(str(ARCH),str(TRASH/'上一轮完整留存_20261119')),(str(OLD),str(B/'v1'))]
for version in VERSIONS:
    folders=[B/version/'programs']
    if version=='v1':folders.append(B/'v1/tests/accuracy_frame_000135-frame_000200_20261119/programs')
    for folder in folders:
        for p in sorted(folder.glob('*.py')):
            # 这些脚本用于解释历史访问日志和一次性任务交接，保留当时路径。
            if p.name in ['archive_previous.py','audit_completed_access.py','background_supervisor.py','finalize_completed_run.py','handover_after_scan.py','test_background_wait.py','test_background_supervisor.py']:continue
            before=p.read_text();after=before
            for a,b in replacement:after=after.replace(a,b)
            if p.name=='input_isolation.py':
                after=after.replace('old_root.parent / "accuracy_frame_000135-frame_000200_20261119"','old_root / "tests/accuracy_frame_000135-frame_000200_20261119"')
                after=after.replace('old_root.parent / "上一轮完整留存_20261119"','old_root.parent / "删除"')
            if after==before:continue
            ast.parse(after)
            backup=TRASH/'整理前路径版本'/p.relative_to(B)
            move(p,backup);write_new(p,after)
            rewrites.append(dict(path=str(p),original=str(backup),change='仅更新搬迁后的路径；保留原脚本'))

# 核对每一个原文件仍然存在且保持同一inode、长度、时间和权限。
verified=0;filemap=[]
for row in original:
    destination=translate(row['path']);st=destination.lstat()
    for key,actual in [('device',st.st_dev),('inode',st.st_ino),('size',st.st_size),('mtime_ns',st.st_mtime_ns),('mode',st.st_mode)]:
        if row[key]!=actual:raise RuntimeError('原文件属性不一致：'+row['path']+' -> '+str(destination)+' '+key)
    if row['kind']=='link' and os.readlink(destination)!=row['target']:raise RuntimeError('原始链接未完整保留')
    verified+=1;filemap.append(dict(old=row['path'],new=str(destination),kind=row['kind']))
for name,expected in protected.items():
    st=(B/name).stat()
    if dict(inode=st.st_ino,mtime_ns=st.st_mtime_ns,mode=st.st_mode)!=expected:raise RuntimeError('受保护目录属性变化：'+name)
active_link_count=0
for version in VERSIONS:
    for directory,dirs,files in os.walk(B/version,followlinks=False):
        for n in dirs+files:
            p=Path(directory)/n
            if p.is_symlink():
                if not p.exists():raise RuntimeError('活动目录存在断开的链接：'+str(p))
                active_link_count+=1
counts={c.name:len(list(c.glob('frame_*.bmp'))) for c in (B/'input').iterdir() if c.is_dir()}
if len(counts)!=4 or set(counts.values())!={736}:raise RuntimeError('原图数量不符')
results={v:sum(p.is_file() for p in (B/v/'results').rglob('*')) for v in ['v1','v3','v3.1']}
if set(results.values())!={3683}:raise RuntimeError('正式结果文件数不符：'+str(results))
save_new(RECORD/'原文件位置对照.json',filemap)
save_new(RECORD/'程序路径调整.json',rewrites)
save_new(B/'版本路径映射.json',dict(versions=VERSIONS,moves=[dict(old=a,new=b) for a,b in moves],active_links=new_links,original_file_map=str(RECORD/'原文件位置对照.json')))
report=dict(status='complete',finished=datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),passed=verified+len(protected)+active_link_count+len(counts)+len(results),failed=0,original_entries_preserved=verified,original_regular_files=sum(r['kind']=='file' for r in original),original_links_preserved=sum(r['kind']=='link' for r in original),active_links_verified=active_link_count,input_images=counts,result_files=results,source_paths_adjusted=len(rewrites),deleted_files=0,no_hash_used=True,protected_directories=list(protected))
save_new(RECORD/'整理核验.json',report)
print(json.dumps(report,ensure_ascii=False),flush=True)
