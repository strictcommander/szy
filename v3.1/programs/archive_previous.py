"""完整复制上一轮，逐字节检查，不修改原目录、不计算哈希。"""
from pathlib import Path
import json, os, shutil, stat, time
BASE=Path('/home/em/szy')
TASK=BASE/'full_auto_right_wing_frame_000135-frame_000870_20261119'
DEST=BASE/'上一轮完整留存_20261119'
SOURCES=[BASE/'frame_000135-frame_000870_20261119',BASE/'accuracy_frame_000135-frame_000200_20261119']
def dump(p,v):
 with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def inventory(root,exclude_inputs):
 rows=[]
 for current,dirs,files in os.walk(root,followlinks=False):
  here=Path(current)
  if here==root and exclude_inputs:dirs[:]=[n for n in dirs if n!='inputs']
  for n in sorted(dirs+files):
   p=here/n;s=p.lstat()
   if not(stat.S_ISREG(s.st_mode) or stat.S_ISDIR(s.st_mode)):raise RuntimeError('非普通文件或目录：'+str(p))
   rows.append(dict(path=str(p.relative_to(root)),size=s.st_size if p.is_file() else None,mtime_ns=s.st_mtime_ns,mode=stat.S_IMODE(s.st_mode),directory=p.is_dir()))
 return sorted(rows,key=lambda x:x['path'])
def same_bytes(a,b):
 with a.open('rb') as x,b.open('rb') as y:
  while True:
   left=x.read(8*1024*1024);right=y.read(8*1024*1024)
   if left!=right:raise RuntimeError('内容不同：'+str(a))
   if not left:return

def main():
 start=time.perf_counter()
 if DEST.exists():raise FileExistsError(str(DEST))
 before={str(p):inventory(p,True) for p in SOURCES}
 inputs=SOURCES[0]/'inputs';original=inventory(inputs,False)
 dump(TASK/'tmp/archive_source_inventory.json',dict(sources=before,inputs=original))
 DEST.mkdir();copied=0
 for root in SOURCES:
  target=DEST/root.name;target.mkdir()
  for p in sorted(root.iterdir()):
   if p.name=='inputs':continue
   out=target/p.name
   if p.is_dir():shutil.copytree(p,out,copy_function=shutil.copy2)
   else:shutil.copy2(p,out)
  if inventory(target,False)!=before[str(root)]:raise RuntimeError('副本清单不同：'+str(root))
  for row in before[str(root)]:
   if not row['directory']:
    same_bytes(root/row['path'],target/row['path']);copied+=1
    if copied%400==0:print(json.dumps(dict(event='verified',files=copied)),flush=True)
 for p in SOURCES:
  if inventory(p,True)!=before[str(p)]:raise RuntimeError('源目录发生变化：'+str(p))
 if inventory(inputs,False)!=original:raise RuntimeError('原图清单发生变化')
 result=dict(status='complete',copied_files=copied,failed=0,content_check='逐字节比较，不使用哈希',archive=str(DEST),sources=[str(p) for p in SOURCES],inputs_kept_in_place=str(inputs),seconds=time.perf_counter()-start)
 dump(DEST/'留存记录.json',result);dump(TASK/'tmp/archive_complete.json',result)
 print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
