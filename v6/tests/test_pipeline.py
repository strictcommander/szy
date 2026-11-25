"""合成四机整链测试；替身网络只存在于测试进程，不参与正式识别。"""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'programs'))
import runtime
import cv2
import numpy as np
root=runtime.ROOT
work=root/'tests'/('pipeline_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()))
work.mkdir();fake=work/'v6';fake.mkdir()
for name in ('tmp','configs','programs','results','models','inputs'):(fake/name).mkdir()
model=fake/'models/test_only';model.mkdir();(model/'model.json').write_text('{}')
config=json.loads((root/'configs/default.json').read_text());config['input_size']=[500,400]
(fake/'configs/default.json').write_text(json.dumps(config))
for camera in range(4):
    folder=fake/'inputs'/f'camera_{camera}';folder.mkdir();lines=['index,timestamp,file']
    for index in range(3):
        gray=np.full((400,500),180,np.uint8);gray[0,0]=index
        for point,(x,y) in enumerate([(100,100),(400,100),(150,300),(350,300)]):
            if index==1 and point==0:continue
            x+=index;cv2.rectangle(gray,(x-25,y-25),(x+25,y+25),15,-1)
            cv2.ellipse(gray,(x,y),(10,12),0,0,360,245,-1,cv2.LINE_AA)
        image=folder/f'frame_{index:06d}.bmp';image.write_bytes(cv2.imencode('.bmp',gray)[1].tobytes())
        lines.append(f'{index},{index*40000000},{image.name}')
    (folder/'frames.csv').write_text('\n'.join(lines)+'\n')
script='''from pathlib import Path
import sys
import runtime
runtime.ROOT=Path(sys.argv[1])
import replay
from common import IDENTITIES
class TestOnlyModel:
 def __init__(self,*args):self.calls=0;self.batch_calls=0
 def predict_many(self,grays,boxes):
  self.calls+=len(grays);self.batch_calls+=1
  return [dict(ok=True,bbox=[50,50,450,350],network_ms=0,points={n:dict(center_top=[x+int(g[0,0]),y],score=.99) for n,(x,y) in zip(IDENTITIES,[(100,100),(400,100),(150,300),(350,300)])}) for g in grays]
replay.PoseModel=TestOnlyModel
replay.replay(runtime.ROOT/'inputs',runtime.ROOT/'models/test_only','synthetic',0,2,'cpu')
'''
env={**os.environ,'PYTHONPATH':str(root/'programs')}
result=subprocess.run([sys.executable,'-B','-c',script,str(fake)],env=env,capture_output=True,text=True)
if result.returncode:raise RuntimeError(result.stderr)
records=[json.loads(line) for line in (fake/'tmp/synthetic/observations.jsonl').read_text().splitlines()]
assert len(records)==12
for record in records:
    assert sum(r['identified'] for r in record['rows'])==(3 if record['frame']==1 else 4)
    if record['frame']==1:assert record['rows'][0]['x_top'] is None
script="from pathlib import Path;import sys,runtime;runtime.ROOT=Path(sys.argv[1]);from export_results import export;print(export('synthetic'))"
result=subprocess.run([sys.executable,'-B','-c',script,str(fake)],env=env,capture_output=True,text=True)
if result.returncode:raise RuntimeError(result.stderr)
output=fake/'results/synthetic'
assert len(list(output.iterdir()))==5
assert len(list(output.glob('*.csv')))==3
assert len(list((output/'原图标记').glob('*/*.png')))==12
assert len(list((output/'四视角图').glob('*.jpg')))==3
report=dict(passed=3,failed=0,synthetic_images=12,identity_rows=48,measured_rows=44,
            note='替身网络只验证程序连接与原图测量；不是飞机模型验证')
(work/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False))
