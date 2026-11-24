"""模拟依赖PID复用、完成文件半写和失败退出；不接触实际运行进程。"""
from pathlib import Path
import json,time
import background_supervisor as m

REAL_ROOT=m.ROOT
BASE=REAL_ROOT/'tmp'/f'background_wait_selfcheck_{time.time_ns()}'
BASE.mkdir()
passed=0

def setup(name):
    global passed
    m.ROOT=BASE/name;(m.ROOT/'tmp').mkdir(parents=True)
    m.CONTROL=m.ROOT/'control'
    identity=dict(pid=11,start_ticks='1',state='S',command=f'{m.ROOT}/programs/run_auto.py --name {m.BASELINE}')
    verifier=dict(pid=12,start_ticks='2',state='S',command='finalize_completed_run.py')
    m.proc_identity=lambda pid: identity if pid==11 else dict(pid=pid,start_ticks='5',state='S',command='test_controller')
    controller=m.Controller()
    m.save_new(m.ROOT/'tmp'/f'{m.BASELINE}_process.json',dict(pid=11))
    m.save_new(m.CONTROL/'dependency_processes.json',dict(baseline_verifier=verifier))
    return controller,identity,verifier

def finished():return dict(status='complete',run=str(m.ROOT/'tmp'/m.BASELINE),failed=0)

c,b,v=setup('partial_publication')
state={'step':0}
m.same_process=lambda identity: state['step']<1 if identity['pid']==11 else state['step']<2
def advance(_):
    state['step']+=1
    p=m.ROOT/'tmp/final_verification.json'
    p.write_text('{' if state['step']==1 else json.dumps(finished()))
m.time.sleep=advance
c.wait_for_baseline()
assert state['step']==2;passed+=1
assert c.state['baseline_verification'].endswith('final_verification.json');passed+=1

c,b,v=setup('reused_pid')
m.proc_identity=lambda pid:dict(pid=pid,start_ticks='999',state='S',command='unrelated_process')
m.same_process=lambda identity: (_ for _ in ()).throw(AssertionError('不应等待无关PID'))
m.time.sleep=lambda _: (_ for _ in ()).throw(AssertionError('无关PID导致阻塞'))
(m.CONTROL/'dependency_processes.json').write_text(json.dumps(dict(baseline_verifier=None)))
(m.ROOT/'tmp/final_verification.json').write_text(json.dumps(finished()))
c.wait_for_baseline();passed+=1

c,b,v=setup('writer_failed')
m.same_process=lambda identity:False
try:c.wait_for_baseline()
except RuntimeError:passed+=1
else:raise AssertionError('缺少完成记录却继续')

c,b,v=setup('failed_verification')
m.same_process=lambda identity:False
record=finished();record['failed']=1
(m.ROOT/'tmp/final_verification.json').write_text(json.dumps(record))
try:c.wait_for_baseline()
except RuntimeError:passed+=1
else:raise AssertionError('核验失败却继续')

report=dict(passed=passed,failed=0,scope='仅合成依赖状态，无GPU、无实际识别进程操作')
with (BASE/'selfcheck.json').open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
print(json.dumps(dict(**report,report=str(BASE/'selfcheck.json')),ensure_ascii=False))
