"""普通Python后台总控：等待现有任务，预检修正版，再完整识别、核验和比较；不调用GPT。"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,os,signal,subprocess,time,traceback,shutil,sys
from archive_previous import inventory
from audit_completed_access import audit_completed

ROOT=Path(__file__).resolve().parents[1]
PYTHON='/home/em/szy/MoSE3/.venv/bin/python'
INPUT=Path('/home/em/szy/frame_000135-frame_000870_20261119/inputs')
BASELINE='frame_000135-frame_000870_auto_v3_20261119'
SCAN='frame_000135-frame_000870_auto_v2_20261119'
FINAL='frame_000135-frame_000870_auto_propagation_v4_20261119'
CONTROL=ROOT/'tmp/background_control_v4'
STRACE='/home/em/szy/MoSE3/tools/strace/usr/bin/strace'


def now():return datetime.now(ZoneInfo('Asia/Singapore')).isoformat()

def save_new(path,data):
    with path.open('x',encoding='utf-8') as stream:json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)

def proc_identity(pid):
    p=Path(f'/proc/{pid}')
    if not p.exists():return None
    try:
        status=(p/'stat').read_text();fields=status[status.rfind(')')+2:].split()
        command=(p/'cmdline').read_bytes().decode().replace(chr(0),' ')
    except FileNotFoundError:return None
    return dict(pid=pid,start_ticks=fields[19],state=fields[0],command=command)

def same_process(expected):
    actual=proc_identity(expected['pid'])
    return actual is not None and actual['start_ticks']==expected['start_ticks'] and actual['state']!='Z'

class Controller:
    def __init__(self):
        CONTROL.mkdir()
        self.stage='starting';self.child=None
        self.state=dict(status='running',stage=self.stage,started=now(),supervisor=proc_identity(os.getpid()),
                        baseline=BASELINE,final_run=FINAL,notification=dict(configured=False,active_notification=False,
                        reason='未配置可直接从服务器后台推送到用户设备的通知渠道；状态文件不是主动通知'))
        self.update()
        self.event('supervisor_started')
    def update(self,**fields):
        self.state.update(fields);self.state['updated']=now();self.state['stage']=self.stage
        tmp=CONTROL/'status.writing'
        with tmp.open('w',encoding='utf-8') as stream:json.dump(self.state,stream,ensure_ascii=False,indent=2,allow_nan=False)
        os.replace(tmp,CONTROL/'status.json')
    def event(self,name,**data):
        row=dict(event=name,time=now(),stage=self.stage,notification_sent=False,**data)
        with (CONTROL/'events.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    def set_stage(self,stage,**data):
        self.stage=stage;self.update(progress=None,worker=None,worker_exit_code=None,**data);self.event('stage_started',**data)
    def record_failure(self,error):
        detail=dict(error_type=type(error).__name__,message=str(error),traceback=traceback.format_exc(),active_worker_preserved=self.child.pid if self.child else None)
        self.update(status='failed',failure=detail,finished=now());self.event('failed',failure=detail)
    def wait_for_baseline(self):
        self.set_stage('waiting_for_existing_run')
        record=json.loads((ROOT/'tmp'/f'{BASELINE}_process.json').read_text())
        expected=proc_identity(record['pid'])
        if expected is not None and (BASELINE not in expected['command'].split() or str(ROOT/'programs/run_auto.py') not in expected['command'].split()):
            expected=None
        verified=ROOT/'tmp/final_verification.json'
        verifier=json.loads((CONTROL/'dependency_processes.json').read_text())['baseline_verifier']
        # 完成文件的现有写入器不是原子发布；必须等相关进程退出后再读，避免读取半份JSON。
        while True:
            baseline_alive=expected is not None and same_process(expected)
            verifier_alive=verifier is not None and same_process(verifier)
            if not baseline_alive and not verifier_alive:
                if not verified.exists():raise RuntimeError('现有识别或核验进程已结束，但没有完整通过记录')
                result=json.loads(verified.read_text())
                if result['status']!='complete' or result['run']!=str(ROOT/'tmp'/BASELINE) or result['failed']!=0:raise RuntimeError('现有完整运行的核验记录不符')
                self.update(baseline_verification=str(verified));self.event('baseline_verified');return
            self.update(worker=expected if baseline_alive else verifier,waiting_for='baseline_recognition' if baseline_alive else 'baseline_verification')
            time.sleep(10)
    def run_command(self,stage,command,log_path):
        self.set_stage(stage,command=command,log=str(log_path))
        with log_path.open('x') as log:
            self.child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=ROOT/'programs')
        identity=proc_identity(self.child.pid)
        save_new(CONTROL/f'{stage}_process.json',dict(identity=identity,command=command,log=str(log_path)))
        self.update(worker=identity)
        offset=0;pending=b''
        while True:
            with log_path.open('rb') as stream:stream.seek(offset);chunk=stream.read();offset+=len(chunk)
            pending+=chunk
            lines=pending.split(b'\n');pending=lines.pop()
            for raw in lines:
                line=raw.decode('utf-8',errors='replace').strip()
                if not line.startswith('{'):continue
                try:record=json.loads(line)
                except json.JSONDecodeError:continue
                self.update(progress=record)
            code=self.child.poll()
            if code is not None:
                self.update(worker_exit_code=code)
                self.event('process_exited',exit_code=code)
                self.child=None
                if code:raise RuntimeError(f'{stage}退出失败，退出码{code}；见{log_path}')
                return
            self.update()
            time.sleep(10)
    def prepare_preflight(self):
        config=json.loads((ROOT/'tmp'/SCAN/'configuration.json').read_text())
        choices=[]
        for path in (ROOT/'tmp'/SCAN/'detections').glob('*.json'):
            item=json.loads(path.read_text());identity=item['identity']
            if identity['ok']:
                m=identity['marker']
                if min(m['ellipse_axes_px'])>=8 and m['ellipse_residual']<=.05:choices.append(item['frame'])
        if not choices:raise RuntimeError('原图自动扫描没有清晰初始化帧，停止预检')
        frames=config['frames'];center=min(choices);left=max(frames[0],min(center-5,frames[-1]-11));right=min(frames[-1],left+11)
        selected=list(range(left,right+1));base=CONTROL/'preflight_inputs';base.mkdir()
        for camera in config['cameras']:
            folder=base/camera;folder.mkdir()
            for frame in selected:(folder/f'frame_{frame:06d}.bmp').symlink_to(INPUT/camera/f'frame_{frame:06d}.bmp')
        name=f'frame_{left:06d}-frame_{right:06d}_propagation_gpu_preflight_v4'
        save_new(CONTROL/'preflight_selection.json',dict(frames=selected,cameras=config['cameras'],input_root=str(base),selection='由本轮原图自动检测的最早清晰帧确定测试范围；不传入点坐标'))
        return base,name,len(selected)*4
    def verify_completion(self,name,expected):
        run=ROOT/'tmp'/name
        data=json.loads((run/'complete.json').read_text())
        exported=data['export']
        if data['status']!='complete' or data['observations']!=expected or exported['status']!='complete' or exported['failed']!=0:
            raise RuntimeError('识别或导出完整性核验未通过：'+name)
        if data['identified']<=0:raise RuntimeError('没有任何有效识别，不能声明识别通过')
        return data
    def execute(self):
        self.wait_for_baseline()
        snapshot=ROOT/'programs/snapshots'/FINAL;snapshot.mkdir(parents=True)
        core_files=['run_auto_propagation.py','run_auto.py','marker_detector.py','mose3_runtime.py','scan_sequence.py','input_isolation.py','export_auto.py','compare_completed.py','audit_completed_access.py','archive_previous.py','background_supervisor.py']
        for filename in core_files:shutil.copy2(ROOT/'programs'/filename,snapshot/filename)
        self.update(program_snapshot=str(snapshot))
        preflight,name,count=self.prepare_preflight()
        self.run_command('gpu_preflight',[PYTHON,'-u','-B',str(ROOT/'programs/run_auto_propagation.py'),'--input-root',str(preflight),'--name',name,'--workers','2'],CONTROL/'gpu_preflight.log')
        self.verify_completion(name,count);self.event('gpu_preflight_verified',observations=count)
        for filename in core_files:
            if (ROOT/'programs'/filename).read_bytes()!=(snapshot/filename).read_bytes():raise RuntimeError('预检后程序发生变化，停止全量运行：'+filename)
        trace=ROOT/'tmp'/f'{FINAL}_file_access';trace.mkdir()
        command=[STRACE,'-ff','-s','4096','-e','trace=openat,openat2','-o',str(trace/'files'),PYTHON,'-u','-B',str(ROOT/'programs/run_auto_propagation.py'),'--input-root',str(INPUT),'--name',FINAL,'--scan-dir',str(ROOT/'tmp'/SCAN),'--workers','4']
        self.run_command('full_recognition_export',command,CONTROL/'full_recognition_export.log')
        completed=self.verify_completion(FINAL,2944);run=ROOT/'tmp'/FINAL
        self.set_stage('final_verification')
        audit=audit_completed(trace,run/'complete.json',run/'file_access_audit.json')
        if audit['status']!='passed':raise RuntimeError('最终文件访问核验未通过')
        saved=json.loads((ROOT/'tmp/archive_source_inventory.json').read_text())
        for root,expected in saved['sources'].items():
            if inventory(Path(root),True)!=expected:raise RuntimeError('旧轮次文件清单或属性发生变化')
        if inventory(INPUT,False)!=saved['inputs']:raise RuntimeError('原图清单或属性发生变化')
        save_new(run/'preservation_verified.json',dict(previous_and_input_unchanged=True,failed=0,no_hash=True))
        old=Path('/home/em/szy/frame_000135-frame_000870_20261119/results/frame_000135-frame_000870_坐标明细.csv')
        comparisons=[]
        for label,path in [('previous',old),('program_baseline',ROOT/'results'/BASELINE/'frame_000135-frame_000870_坐标明细.csv')]:
            output=ROOT/'results'/f'frame_000135-frame_000870_v4_vs_{label}'
            self.run_command('compare_'+label,[PYTHON,'-B',str(ROOT/'programs/compare_completed.py'),'--new-run',str(run),'--old-csv',str(path),'--output',str(output)],CONTROL/f'compare_{label}.log')
            comparisons.append(str(output))
        report=dict(status='complete',run=str(run),results=str(ROOT/'results'/FINAL),comparisons=comparisons,
                    observations=completed['observations'],identified=completed['identified'],files_verified=completed['export']['passed'],failed=0,
                    old_results_read_by_recognition=audit['forbidden_successful_open_count'],preprocessing_audit=str(ROOT/'tmp'/BASELINE/'file_access_audit.json'),notification_sent=False)
        save_new(ROOT/'tmp/final_verification_v4.json',report)
        self.stage='complete';self.update(status='complete',result=report,worker=None,finished=now());self.event('completed',result=report)

if __name__=='__main__':
    controller=None
    try:
        controller=Controller()
        # 只记录已在运行的依赖进程，不接管或停止它们。
        verifier=proc_identity(26221)
        if verifier is not None and 'finalize_completed_run.py' not in verifier['command']:verifier=None
        save_new(CONTROL/'dependency_processes.json',dict(baseline_verifier=verifier))
        controller.execute()
    except BaseException as error:
        if controller is not None:
            controller.record_failure(error)
        raise
