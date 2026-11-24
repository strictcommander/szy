"""只用合成检测与确定性模拟推理验证调度和验收，不读取实拍图片、不调用GPU。"""
import copy
import json
from pathlib import Path
import sys
import time
import numpy as np
import run_auto_propagation as p


def detection(frame, geometry=False, short_axis=20, empty=False, extra=False):
    center=np.array([1200.+frame*4,1200.])
    angles=np.linspace(0,2*np.pi,64,endpoint=False)
    def marker(identifier,where):
        return dict(id=identifier,center_top=where.tolist(),white_contour_top=(where+10*np.stack([np.cos(angles),np.sin(angles)],axis=1)).tolist(),
            ellipse_axes_px=[20,short_axis],ellipse_residual=.01)
    markers=[] if empty else [marker(0,center)]
    if extra:markers.append(marker(1,center+[150,0]))
    return dict(camera='synthetic',frame=frame,source=f'/synthetic_inputs/synthetic/frame_{frame:06d}.bmp',
        markers=markers,identity=dict(ok=geometry,right_point_top=center.tolist()) if geometry else dict(ok=False),seconds=0.)


class FakeInfer:
    def __init__(self, detections, fail_fine=None, fail_reverse=False, wrong_geometry=False):
        self.detections=detections;self.fail_fine=fail_fine;self.fail_reverse=fail_reverse
        self.wrong_geometry=wrong_geometry;self.calls=[]
    def __call__(self, entries,query,index,purpose,camera,frames):
        self.calls.append((purpose,copy.deepcopy(entries),index))
        rows=[]
        for i,e in enumerate(entries):
            d=self.detections[e['camera'],e['frame']]
            marker=d['markers'][1] if purpose=='fine' and self.wrong_geometry and len(d['markers'])>1 else d['markers'][0]
            point=np.asarray(marker['center_top'],float)+[.6,.2]
            if purpose=='fine' and self.fail_fine and self.fail_fine(entries[0]['frame'],e['frame']):point+=100
            if purpose=='reverse' and self.fail_reverse and i==0:point+=100
            rows.append(dict(camera=e['camera'],frame=e['frame'],x_top=float(point[0]),y_top=float(point[1]),visibility_logit=4.))
        return dict(entries=entries,rows=rows,query_top=query,query_frame_idx=index,job_number=len(self.calls)-1)


def make_registry(frames, seeds):
    detections={('synthetic',frame):detection(frame,geometry=frame in seeds) for frame in frames}
    return detections,p.ReferenceRegistry(detections)


def simulate(registry,fake):
    history=[]
    for step in range(200):
        selection=registry.select_batch()
        if selection is None:return history
        reference,targets=selection;claims=registry.reserve(reference,targets)
        outputs=p.process_batch(reference,targets,registry.detections,fake,f'synthetic_{step}')
        for out,marker in outputs:
            out.update(claims[p.key(out)])
            registry.commit(out,marker,reference,str(len(history)))
            history.append(dict(out))
    raise RuntimeError('合成调度没有有限终止')


def main():
    checks=[]
    def check(name,condition):checks.append(dict(name=name,passed=bool(condition)))
    detections,registry=make_registry(range(21),{10})
    reference,targets=registry.select_batch();fs=[d['frame'] for d in targets]
    check('first_window_grows_in_both_directions',len(fs)==6 and min(fs)<10<max(fs))
    fake=FakeInfer(detections);history=simulate(registry,fake)
    check('all_synthetic_frames_finish',len(registry.observations)==21 and all(o['identified'] for o in registry.observations.values()))
    check('successful_growth_uses_short_edges',all(abs(registry.anchors[(a['camera'],a['frame'])]['frame']-registry.anchors[('synthetic',int(a['parent_anchor_id'].rsplit('_',1)[1]))]['frame'])<=6 for a in registry.anchors.values() if a['parent_anchor_id']))
    check('parent_registration_order_is_acyclic',all(a['registration_order']>registry.anchors[('synthetic',int(a['parent_anchor_id'].rsplit('_',1)[1]))]['registration_order'] for a in registry.anchors.values() if a['parent_anchor_id']))
    check('source_images_are_unique_in_every_job',all(len({(e['camera'],e['frame']) for e in entries})==len(entries) and len(entries)<=7 for _,entries,_ in fake.calls))
    check('formal_coordinates_are_unmodified_model_points',all(o['x_top']==o['raw_x_top'] and o['y_top']==o['raw_y_top'] and o['x_top']!=o['ellipse_center_top'][0] for o in registry.observations.values()))
    check('new_queries_are_independently_measured_centers',all(a['query_top']==detections[a['camera'],a['frame']]['markers'][0]['center_top'] for a in registry.anchors.values()))
    detections,registry=make_registry(range(4),{0,3})
    fake=FakeInfer(detections,fail_fine=lambda source,target:source==0 and target==3)
    history=simulate(registry,fake);attempts=[o for o in history if o['frame']==3]
    check('existing_closer_anchor_can_retry_failed_batch_member',len(attempts)==2 and attempts[0]['reference_gap_frames']==3 and attempts[1]['reference_gap_frames']==0 and attempts[1]['identified'])
    detections,registry=make_registry(range(2),{0})
    history=simulate(registry,FakeInfer(detections,fail_fine=lambda source,target:target==1))
    check('same_distance_failure_is_not_retried',registry.attempt_counts['synthetic',1]==1 and not registry.observations['synthetic',1]['identified'])
    detections,registry=make_registry(range(3),{0,1})
    reference=registry.anchors['synthetic',0]
    outputs=p.process_batch(reference,[detections['synthetic',1],detections['synthetic',2]],detections,FakeInfer(detections,fail_reverse=True),'reverse_failure')
    status={out['frame']:out['identified'] for out,_ in outputs}
    check('independent_geometry_survives_shared_reverse_failure',status=={1:True,2:False})
    for out,marker in outputs:registry.commit(out,marker,reference,'reverse_failure')
    check('failed_target_never_becomes_anchor',('synthetic',2) not in registry.anchors)
    detections={('synthetic',0):detection(0,geometry=True),('synthetic',1):detection(1,geometry=True,short_axis=6)}
    registry=p.ReferenceRegistry(detections);reference=registry.anchors['synthetic',0]
    outputs=p.process_batch(reference,[detections['synthetic',1]],detections,FakeInfer(detections),'uncertain')
    out,marker=outputs[0];registry.commit(out,marker,reference,'uncertain')
    check('uncertain_geometry_is_observation_but_not_reference',out['identified'] and out['center_confidence']=='不确定' and ('synthetic',1) not in registry.anchors)
    detections={('synthetic',0):detection(0,geometry=True),('synthetic',1):detection(1,geometry=True,extra=True)}
    registry=p.ReferenceRegistry(detections);reference=registry.anchors['synthetic',0]
    outputs=p.process_batch(reference,[detections['synthetic',1]],detections,FakeInfer(detections,wrong_geometry=True),'wrong_identity')
    check('independent_geometry_rejects_wrong_white_hole',not outputs[0][0]['identified'] and '冲突' in outputs[0][0]['reason'])
    detections,registry=make_registry(range(2),{0});simulate(registry,FakeInfer(detections))
    previous=registry.observations['synthetic',1];conflict=dict(previous,matched_marker_id=99)
    raised=False
    try:registry.commit(conflict,detections['synthetic',1]['markers'][0],registry.anchors['synthetic',0],'conflict')
    except RuntimeError:raised=True
    check('conflicting_accepted_identity_raises',raised and registry.observations['synthetic',1]==previous)
    detections={('synthetic',0):detection(0,geometry=True),('synthetic',1):detection(1,empty=True)}
    registry=p.ReferenceRegistry(detections);simulate(registry,FakeInfer(detections))
    check('no_candidate_produces_single_missing_record',len(registry.observations)==2 and not registry.observations['synthetic',1]['identified'] and ('synthetic',1) not in registry.attempt_counts)
    raised=False
    try:p.ReferenceRegistry({('synthetic',0):detection(0,geometry=True,short_axis=6)})
    except RuntimeError:raised=True
    check('no_clear_seed_stops_initialization',raised)
    # 跨相机零时差失败后，新同相机邻帧证据应能重新进入，且仍严格有限。
    detections={}
    for camera,frame,geometry in [('a',0,True),('b',0,False),('b',1,False)]:
        d=detection(frame,geometry=geometry);d['camera']=camera;d['source']=f'/synthetic_inputs/{camera}/frame_{frame:06d}.bmp';detections[camera,frame]=d
    class CrossViewFailure(FakeInfer):
        def __call__(self,entries,query,index,purpose,camera,frames):
            result=super().__call__(entries,query,index,purpose,camera,frames)
            if purpose=='fine':
                for entry,row in zip(entries,result['rows']):
                    if entry['camera']!=entries[0]['camera'] and entry['frame']==0:row['x_top']+=100
            return result
    registry=p.ReferenceRegistry(detections);history=simulate(registry,CrossViewFailure(detections))
    attempts=[o for o in history if o['camera']=='b' and o['frame']==0]
    check('new_same_view_evidence_reopens_zero_gap_cross_view_failure',len(attempts)==2 and attempts[0]['reference_proximity']==[1,0] and attempts[1]['reference_proximity']==[0,1] and attempts[1]['identified'])
    check('gpu_runtime_was_never_imported','mose3_runtime' not in sys.modules)
    report=dict(passed=sum(c['passed'] for c in checks),failed=sum(not c['passed'] for c in checks),checks=checks,gpu_used=False,real_images_read=False)
    target=Path(__file__).resolve().parents[1]/'tmp'/f'propagation_selfcheck_{time.time_ns()}.json'
    with target.open('x') as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
    print(json.dumps(dict(report,path=str(target)),ensure_ascii=False),flush=True)
    if report['failed']:raise SystemExit(1)


if __name__=='__main__':main()
