from pathlib import Path
import importlib.util,json,os,sys,traceback
root=Path(sys.argv[1])
spec=importlib.util.spec_from_file_location('link_originals',root/'link_originals.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
def fixture(name):
 base=root/'selftests_round2'/name
 audit=base/'audit'
 audit.mkdir(parents=True,exist_ok=False)
 src=base/'input'/'BC-PC01-C0'/'frame_000135.bmp'
 dst=base/'v1'/'results'/'原图标记'/'BC-PC01-C0'/'frame_000135.bmp'
 src.parent.mkdir(parents=True)
 dst.parent.mkdir(parents=True)
 src.write_bytes(b'original-image-135')
 dst.write_bytes(src.read_bytes())
 return base,audit,src,dst
passed=0
failed=[]
def test(name,func):
 global passed
 try:
  func(*fixture(name))
  passed+=1
 except Exception:
  failed.append({'name':name,'error':traceback.format_exc()})
def success(base,audit,src,dst):
 marked=dst.with_name('frame_000136.png')
 marked.write_bytes(b'marked-image-kept')
 src2=src.with_name('frame_000137.bmp')
 src2.write_bytes(b'original-image-137')
 dst2=dst.with_name('frame_000137.bmp')
 dst2.write_bytes(b'modified-image-137')
 before=m.fingerprint(src)
 m.plan_run(base,audit)
 m.apply_run(base,audit)
 assert dst.is_symlink() and dst.read_bytes()==src.read_bytes()
 assert not os.path.isabs(os.readlink(dst))
 assert m.fingerprint(src)==before
 assert marked.read_bytes()==b'marked-image-kept'
 assert not dst2.is_symlink() and dst2.read_bytes()==b'modified-image-137'
 result=json.loads((audit/'verification.json').read_text())
 assert result['converted']==1 and len(result['skipped'])==1
 assert result['broken_new_links']==0
def expected_failure(func):
 try: func()
 except RuntimeError: return
 raise AssertionError('应停止但未停止')
def changed_target(base,audit,src,dst):
 m.plan_run(base,audit)
 dst.write_bytes(b'changed')
 expected_failure(lambda:m.apply_run(base,audit))
 assert not dst.is_symlink() and dst.read_bytes()==b'changed'
def changed_source(base,audit,src,dst):
 m.plan_run(base,audit)
 src.write_bytes(b'changed-source')
 expected_failure(lambda:m.apply_run(base,audit))
 assert not dst.is_symlink()
def source_symlink(base,audit,src,dst):
 real=src.with_name('real.bmp')
 src.rename(real)
 src.symlink_to(real.name)
 expected_failure(lambda:m.plan_run(base,audit))
 assert not dst.is_symlink()
def bad_path(base,audit,src,dst):
 dst.rename(dst.with_name('unknown.bmp'))
 expected_failure(lambda:m.plan_run(base,audit))
def same_inode(base,audit,src,dst):
 dst.rename(dst.with_name('saved-test-data.bin'))
 os.link(src,dst)
 before=m.fingerprint(src)
 m.plan_run(base,audit)
 plan=json.loads((audit/'plan.json').read_text())
 assert not plan['eligible'] and plan['skipped'][0]['reason']=='already_hardlinked_to_input'
 m.apply_run(base,audit)
 assert not dst.is_symlink() and m.fingerprint(src)==before
for name,func in [('success_and_preservation',success),('changed_target',changed_target),('changed_source',changed_source),('source_symlink',source_symlink),('unexpected_name',bad_path),('same_inode',same_inode)]:
 test(name,func)
result={'passed':passed,'failed':len(failed),'errors':failed}
(root/'selftest_round2_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
assert not failed
