"""使用独立合成图验证坐标、遮挡、逐帧状态和结果隔离。"""
import json
from pathlib import Path
import subprocess
import sys
import time
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'programs'))
import runtime
import cv2
import numpy as np
from common import Frame,IDENTITIES,fixed_matching
from catalog import catalog,timing_report
from measurement import measure_rois
from tracker import Tracker
from annotations import validate_label
from pose import PoseModel
from frames import decode_gray_bmp

CONFIG=json.loads((runtime.ROOT/'configs/default.json').read_text(encoding='utf-8'))
CENTERS=[(100,100),(400,100),(150,300),(350,300)]
WORK=runtime.ROOT/'tests'/('unit_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(__import__('os').getpid()))
WORK.mkdir()


def synthetic(shift=0,missing=()):
    image=np.full((400,500),180,np.uint8)
    for i,(x,y) in enumerate(CENTERS):
        if i in missing:continue
        x+=shift;cv2.rectangle(image,(x-25,y-25),(x+25,y+25),15,-1)
        cv2.ellipse(image,(x,y),(10,12),0,0,360,245,-1,cv2.LINE_AA)
    return image


class KnownPose:
    """仅用于合成图测试，坐标来自造图参数；生产入口无法加载此类。"""
    def __init__(self):self.shift=0;self.calls=0;self.boxes=[]
    def predict(self,image,box):
        self.calls+=1;self.boxes.append(box)
        return dict(ok=True,bbox=[50,50,450,350],network_ms=0,
            points={name:dict(center_top=[x+self.shift,y],score=.99) for name,(x,y) in zip(IDENTITIES,CENTERS)})


class Core(unittest.TestCase):
    def test_bmp_matches_standard_decoder(self):
        image=np.arange(107*103,dtype=np.uint8).reshape(107,103)
        encoded=cv2.imencode('.bmp',image)[1].tobytes()
        self.assertTrue(np.array_equal(decode_gray_bmp(encoded),image))
    def test_bmp_truncation_rejected(self):
        encoded=cv2.imencode('.bmp',synthetic())[1].tobytes()
        with self.assertRaises(ValueError):decode_gray_bmp(encoded[:-1])
    def test_bmp_color_palette_rejected(self):
        encoded=bytearray(cv2.imencode('.bmp',synthetic())[1].tobytes());encoded[54]=1
        with self.assertRaises(ValueError):decode_gray_bmp(encoded)
    def test_unique_matching(self):
        self.assertEqual(fixed_matching(dict(zip(IDENTITIES,[[0],[1],[2],[3]])))['fixed'],dict(zip(IDENTITIES,range(4))))
    def test_ambiguous_matching(self):
        result=fixed_matching(dict(main_left=[0,1],main_right=[0,1],tail_left=[2]))
        self.assertEqual(result['fixed'],{'tail_left':2})
    def test_collision_is_not_nearest(self):
        self.assertEqual(fixed_matching(dict(main_left=[0],main_right=[0]))['fixed'],{})
    def test_missing_does_not_reject_others(self):
        self.assertEqual(len(fixed_matching(dict(main_left=[],main_right=[1],tail_left=[2],tail_right=[3]))['fixed']),3)
    def test_original_pixel_centers(self):
        points,reasons=measure_rois(synthetic(),{n:(*p,50) for n,p in zip(IDENTITIES,CENTERS)},CONFIG)
        self.assertEqual(len(points),4,msg=str(reasons))
        self.assertLess(max(min(np.linalg.norm(np.array(m['center_top'])-p) for m in points) for p in CENTERS),.5)
    def test_roi_size_invariance(self):
        values=[]
        for half in (40,80,100):
            markers,_=measure_rois(synthetic(),{'main_left':(100,100,half)},CONFIG)
            self.assertEqual(len(markers),1);values.append(markers[0]['center_top'])
        self.assertLess(np.max(np.ptp(values,axis=0)),.05)
    def test_duplicate_rois_one_measurement(self):
        markers,_=measure_rois(synthetic(),{'main_left':(100,100,60),'main_right':(101,100,60)},CONFIG)
        self.assertEqual(len(markers),1);self.assertEqual(set(markers[0]['proposal_identities']),{'main_left','main_right'})
    def test_budget_counts_unique_regions(self):
        markers,reasons=measure_rois(synthetic(),{'main_left':(100,100,60),'main_right':(101,100,60)},
            {**CONFIG,'maximum_candidates_per_roi':1,'maximum_candidates_per_frame':1})
        self.assertEqual(len(markers),1,msg=str(reasons))
    def test_no_predicted_measurement(self):
        model=KnownPose();tracker=Tracker(model,{**CONFIG,'input_size':[500,400]})
        out=tracker.process(Frame('camera',0,0,Path('synthetic')),synthetic(missing=(0,)))
        self.assertFalse(out['rows'][0]['identified']);self.assertIsNone(out['rows'][0]['x_top'])
        self.assertEqual(sum(r['identified'] for r in out['rows']),3)
    def test_current_run_tracking(self):
        model=KnownPose();tracker=Tracker(model,{**CONFIG,'input_size':[500,400]})
        tracker.process(Frame('camera',0,0,Path('synthetic')),synthetic())
        model.shift=2;out=tracker.process(Frame('camera',1,40000000,Path('synthetic')),synthetic(2))
        self.assertEqual(model.calls,2);self.assertEqual(sum(r['identified'] for r in out['rows']),4)
        self.assertLess(abs(out['rows'][0]['x_top']-102),.5)
    def test_time_gap_resets_crop(self):
        model=KnownPose();tracker=Tracker(model,{**CONFIG,'input_size':[500,400]})
        tracker.process(Frame('camera',0,0,Path('synthetic')),synthetic())
        out=tracker.process(Frame('camera',1,200000000,Path('synthetic')),synthetic())
        self.assertTrue(out['discontinuity']);self.assertEqual(model.boxes[-1],(0,0,500,400))
    def test_out_of_order_crashes(self):
        model=KnownPose();tracker=Tracker(model,{**CONFIG,'input_size':[500,400]})
        tracker.process(Frame('camera',1,1,Path('synthetic')),synthetic())
        with self.assertRaises(ValueError):tracker.process(Frame('camera',0,2,Path('synthetic')),synthetic())
    def test_missing_model_crashes(self):
        with self.assertRaises(FileNotFoundError):PoseModel(WORK/'absent',CONFIG)
    def test_unvalidated_model_rejected(self):
        root=WORK/'unvalidated';root.mkdir();(root/'model.json').write_text(json.dumps(dict(identity_order=list(IDENTITIES),status='draft',label_source='independent_reviewed_originals')))
        with self.assertRaises(ValueError):PoseModel(root,CONFIG)
    def test_trial_not_accepted_as_production(self):
        root=WORK/'trial';root.mkdir();(root/'model.json').write_text(json.dumps(dict(identity_order=list(IDENTITIES),status='pilot_evaluated',label_source='independent_reviewed_originals')))
        with self.assertRaises(ValueError):PoseModel(root,CONFIG)
    def test_trial_requires_evaluation_record(self):
        root=WORK/'trial_missing_report';root.mkdir();(root/'model.json').write_text(json.dumps(dict(identity_order=list(IDENTITIES),status='pilot_evaluated',label_source='independent_reviewed_originals')))
        with self.assertRaises(ValueError):PoseModel(root,CONFIG,trial=True)
    def test_old_label_source_rejected(self):
        with self.assertRaises(ValueError):validate_label(dict(source='v5',reviewed=True,reviewer='test'))
    def test_unreviewed_label_rejected(self):
        with self.assertRaises(ValueError):validate_label(dict(source='independent_reviewed_original',reviewed=False,reviewer='test'))
    def test_unknown_identity_rejected(self):
        label=dict(source='independent_reviewed_original',reviewed=True,reviewer='synthetic_test',aircraft_present=True,bbox=[0,0,500,400],points={n:dict(state='identity_unknown',xy=None) for n in IDENTITIES})
        with self.assertRaises(ValueError):validate_label(label)
    def test_negative_image_label(self):
        label=dict(source='independent_reviewed_original',reviewed=True,reviewer='synthetic_test',aircraft_present=False,bbox=None,points={n:dict(state='not_measurable',xy=None) for n in IDENTITIES})
        self.assertEqual(validate_label(label),label)
    def make_catalog(self,name,duplicate=False,reversed_time=False,missing_row=False):
        root=WORK/name;root.mkdir()
        for i in range(4):
            camera=root/f'cam{i}';camera.mkdir()
            content='index,timestamp,file\n0,0,frame_000000.bmp\n1,40000000,frame_000001.bmp\n2,80000000,frame_000002.bmp\n'
            if duplicate:content+='1,40000000,frame_000001.bmp\n'
            if reversed_time:content=content.replace('2,80000000','2,20000000')
            if missing_row:content=content.replace('2,80000000,frame_000002.bmp\n','')
            (camera/'frames.csv').write_text(content)
            for n in (1,2):(camera/f'frame_{n:06d}.bmp').write_bytes(b'selected_subset_test')
        return root
    def test_subset_not_dropped_frames(self):
        report=timing_report(catalog(self.make_catalog('subset')),1e-9,False)
        self.assertEqual(report['aggregate_fps'],100);self.assertFalse(report['timestamp_unit_verified'])
    def test_duplicate_timestamp_index(self):
        with self.assertRaises(ValueError):catalog(self.make_catalog('duplicate',duplicate=True))
    def test_timestamp_order(self):
        with self.assertRaises(ValueError):catalog(self.make_catalog('reversed',reversed_time=True))
    def test_missing_timestamp(self):
        with self.assertRaises(ValueError):catalog(self.make_catalog('missing',missing_row=True))
    def test_isolation(self):
        script='''from pathlib import Path
import sys
from isolation import install
root=Path(sys.argv[1]);base=root/'isolation';base.mkdir();v6=base/'v6';v6.mkdir();inputs=base/'input';inputs.mkdir();work=v6/'tmp/run';work.mkdir(parents=True)
old=base/'v5/results';old.mkdir(parents=True);(old/'fake.json').write_text('{}')
(inputs/'frame_000001.bmp').write_bytes(b'test');(work/'current.json').write_text('{}')
audit=install(v6,inputs,work)
assert (work/'current.json').read_text()=='{}'
assert (inputs/'frame_000001.bmp').read_bytes()==b'test'
for path,mode in [(old/'fake.json','r'),(inputs/'frame_000001.bmp','w')]:
 try:path.open(mode)
 except PermissionError:pass
 else:raise AssertionError('isolation failed')
assert len(audit['denied'])==2 and audit['raw_image_reads']==1
'''
        env={**__import__('os').environ,'PYTHONPATH':str(runtime.ROOT/'programs')}
        result=subprocess.run([sys.executable,'-B','-c',script,str(WORK)],capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,0,msg=result.stderr)


if __name__=='__main__':
    cv2.setNumThreads(1)
    result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(Core))
    summary=dict(total=result.testsRun,passed=result.testsRun-len(result.failures)-len(result.errors),failures=len(result.failures),errors=len(result.errors),opencv=cv2.__version__)
    (WORK/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary));sys.exit(not result.wasSuccessful())
