"""后台总控的状态和失败停止检查；不启动识别模型，不接触旧数据。"""
from pathlib import Path
import json,os,time
import background_supervisor as module

def main():
    base=module.ROOT/'tmp'/f'background_supervisor_selfcheck_{time.time_ns()}'
    module.CONTROL=base
    controller=module.Controller();passed=0
    assert json.loads((base/'status.json').read_text())['status']=='running';passed+=1
    identity=module.proc_identity(os.getpid());assert module.same_process(identity);passed+=1
    wrong=dict(identity,start_ticks=str(int(identity['start_ticks'])+1));assert not module.same_process(wrong);passed+=1
    controller.run_command('success_test',[module.PYTHON,'-c','print(\'{"event":"test","processed":1}\')'],base/'success.log')
    state=json.loads((base/'status.json').read_text());assert state['worker_exit_code']==0;passed+=1
    assert state['progress']==dict(event='test',processed=1);passed+=1
    try:
        controller.run_command('failure_test',[module.PYTHON,'-c','raise SystemExit(7)'],base/'failure.log')
    except RuntimeError as error:controller.record_failure(error)
    else:raise AssertionError('非零退出没有中断流程')
    state=json.loads((base/'status.json').read_text());assert state['status']=='failed' and state['worker_exit_code']==7;passed+=1
    assert state['failure']['active_worker_preserved'] is None;passed+=1
    events=[json.loads(s) for s in (base/'events.jsonl').read_text().splitlines()]
    assert any(e['event']=='failed' for e in events);passed+=1
    assert not any(e['notification_sent'] for e in events);passed+=1
    assert state['notification']['active_notification'] is False;passed+=1
    module.save_new(base/'selfcheck.json',dict(passed=passed,failed=0,scope='只有合成短命子进程；无GPU、无用户图片或旧结果读取'))
    print(json.dumps(dict(passed=passed,failed=0,report=str(base/'selfcheck.json')),ensure_ascii=False))

if __name__=='__main__':main()
