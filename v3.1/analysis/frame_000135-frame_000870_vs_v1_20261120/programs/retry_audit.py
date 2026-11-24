"""只读完成后的JSON/CSV，审计参考传播和重试，不读取图片、不运行模型。"""
from collections import Counter, defaultdict
from bisect import bisect_left, insort
import ast
import csv
import json
import math
from pathlib import Path
import time
import cv2
import numpy as np

BASE=Path('/home/em/szy')
RUN31=BASE/'v3.1/tmp/frame_000135-frame_000870_auto_propagation_v4_20261119'
RUN3=BASE/'v3/tmp/frame_000135-frame_000870_auto_v3_20261119'
SCAN=BASE/'v2.1/tmp/frame_000135-frame_000870_auto_v2_20261119/detections'
DEST=Path(__file__).resolve().parents[1]/'results'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def key(row):
    return row['camera'],int(row['frame'])


def point(row):
    return None if row is None or row.get('x_top') is None else [float(row['x_top']),float(row['y_top'])]


def rawpoint(row):
    return None if row.get('raw_x_top') is None else [float(row['raw_x_top']),float(row['raw_y_top'])]


def distance(a,b):
    return math.dist(a,b) if a is not None and b is not None else None


def margin(marker,p):
    if marker is None or p is None:return None
    return float(cv2.pointPolygonTest(np.asarray(marker['white_contour_top'],np.float32).reshape(-1,1,2),tuple(map(float,p)),True))


def containing(detection,p):
    return [] if p is None else [m['id'] for m in detection['markers'] if margin(m,p)>=0]


def unique_marker(detection,p):
    ids=containing(detection,p)
    return next(m for m in detection['markers'] if m['id']==ids[0]) if len(ids)==1 else None


def proximity(anchor,observation):
    return int(anchor['camera']!=observation['camera']),abs(anchor['frame']-observation['frame'])


def nearest_pool(anchors,observation):
    same=[a for a in anchors if a['camera']==observation['camera']]
    return same or anchors


def quality(marker):
    if marker is None:return None
    return dict(marker_id=marker['id'],center_top=marker['center_top'],
        short_axis_px=min(marker['ellipse_axes_px']),long_axis_px=max(marker['ellipse_axes_px']),
        ellipse_residual=marker['ellipse_residual'],threshold_spread_px=marker.get('center_threshold_spread_px'))


def target_row(job,target):
    indices=[i for i,e in enumerate(job['entries']) if key(e)==target]
    if not indices:return None,None
    # v3会重复输入参考自身；正式目标是后面的目标项，不能误用前面的参考输出。
    index=indices[-1]
    return job['rows'][index],job['entries'][index]


def stage_evidence(job,target,detections,expected_marker):
    row,entry=target_row(job,target)
    if row is None:return None
    source=job['entries'][0];source_detection=detections[key(source)]
    source_marker=unique_marker(source_detection,job['query_top']) if job['purpose']!='reverse' else None
    target_point=point(row)
    return dict(job_number=job['job_number'],purpose=job['purpose'],query_frame_idx=job['query_frame_idx'],
        query_camera=job['entries'][job['query_frame_idx']]['camera'],query_frame=job['entries'][job['query_frame_idx']]['frame'],
        query_top=job['query_top'],raw_target_point_top=target_point,visibility_logit=row['visibility_logit'],
        target_crop=entry['crop'],containing_candidate_ids=containing(detections[target],target_point),
        signed_margin_to_v3_candidate_px=margin(expected_marker,target_point),
        distance_to_v3_candidate_center_px=distance(expected_marker['center_top'],target_point) if expected_marker else None)


def jobs_for_v3(observation,jobs):
    start,end=map(int,observation['clip_id'].rsplit('_',2)[-2:])
    target=key(observation)
    found=[]
    for job in jobs.values():
        source=job['entries'][0]
        if source['camera']!=observation['reference_camera'] or source['frame']!=observation['reference_frame']:continue
        if not all(start<=e['frame']<=end for e in job['entries'][1:]):continue
        if any(key(e)==target for e in job['entries'][1:]):found.append(job)
    return sorted(found,key=lambda j:j['job_number'])


def dump(name,data):
    path=DEST/name
    with path.open('x',encoding='utf-8') as stream:json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)
    return str(path)


def table(name,rows):
    path=DEST/name
    headers=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=headers);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()})
    return str(path)


def replay_scheduler(plans, anchors, initial, birth, detections):
    """独立按已保存证据回放选择顺序，不推理图片，也不改变任何已有观测。"""
    active={a['id']:a for a in initial}
    frame_lists=defaultdict(list)
    keyed={}
    for anchor in initial:
        insort(frame_lists[anchor['camera']],anchor['frame']);keyed[key(anchor)]=anchor
    pending={identifier for identifier,d in detections.items() if d['markers']}
    last={};checks=[];violations=[];rows=[]
    def verify(condition,label,batch):
        checks.append(bool(condition))
        if not condition:violations.append(dict(batch=batch,condition=label))
    def best_reference(identifier):
        camera,frame=identifier
        source_cameras=[camera] if frame_lists[camera] else sorted(frame_lists)
        candidates=[]
        for source_camera in source_cameras:
            sequence=frame_lists[source_camera];position=bisect_left(sequence,frame)
            for index in [position-1,position]:
                if 0<=index<len(sequence):candidates.append(keyed[source_camera,sequence[index]])
        return min(candidates,key=lambda a:(abs(a['frame']-frame),a['depth'],a['camera'],a['frame']))
    for batch,plan in sorted(plans.items()):
        choices=[]
        for identifier in pending:
            anchor=best_reference(identifier);p=proximity(anchor,detections[identifier])
            if p<last.get(identifier,(2,math.inf)):choices.append((p,identifier,anchor))
        verify(bool(choices),'有合法未处理或严格改进目标',batch)
        if not choices:break
        selected=min(choices,key=lambda row:(row[0],row[1]))
        best_proximity,(camera,primary),reference=selected
        verify(reference['id']==plan['reference']['id'],'参考排序与全局最近合法目标一致',batch)
        wanted=[]
        for identifier in pending:
            if identifier[0]!=camera:continue
            frame=identifier[1];gap=abs(frame-reference['frame'])
            if proximity(reference,detections[identifier])>=last.get(identifier,(2,math.inf)):continue
            if best_proximity[1]<=6:within=gap<=6
            elif primary>=reference['frame']:within=primary<=frame<primary+6
            else:within=primary-6<frame<=primary
            if within:wanted.append((gap,frame,identifier))
        wanted=sorted(item[2] for item in sorted(wanted)[:6])
        actual=[key(target) for target in plan['targets']]
        verify(wanted==actual,'目标窗口选择与合法距离限制一致',batch)
        verify(len(actual)<=6 and len(actual)==len(set(actual)),'目标数量与唯一性',batch)
        verify(birth[reference['id']]<batch,'参考创建早于本批推理',batch)
        for target in plan['targets']:
            identifier=key(target);p=proximity(reference,detections[identifier])
            verify(p<last.get(identifier,(2,math.inf)),'重试距离严格改善',batch)
            verify(tuple(target['reference_proximity'])==p,'记录的参考距离正确',batch)
            last[identifier]=p
        outcomes=load(RUN31/'batches'/f'{batch:05d}_observations.json')
        verify([key(o) for o in outcomes]==actual,'每个已调度目标有且仅有一份本批输出',batch)
        for out in outcomes:
            if out['identified']:pending.remove(key(out))
        new_in_batch=[a for a in anchors if birth[a['id']]==batch]
        for anchor in new_in_batch:
            source=next(o for o in outcomes if o['attempt_id']==anchor['created_from_attempt'])
            verify(source['identified'] and source['center_confidence']=='可确认','新参考来自本批合格圆心',batch)
            verify(anchor['parent_anchor_id']==reference['id'] and anchor['depth']==reference['depth']+1 and anchor['root_seed_id']==reference['root_seed_id'],'父参考、深度、根种子一致',batch)
            verify(anchor['id'] not in active,'每帧参考只登记一次',batch)
            active[anchor['id']]=anchor;keyed[key(anchor)]=anchor;insort(frame_lists[anchor['camera']],anchor['frame'])
        rows.append(dict(batch=batch,reference=reference['id'],primary_target_frame=primary,
            primary_proximity=list(best_proximity),target_frames=[o['frame'] for o in outcomes],
            accepted=sum(o['identified'] for o in outcomes),new_anchors=len(new_in_batch),remaining_candidates=len(pending)))
    leftover=[]
    for identifier in pending:
        anchor=best_reference(identifier)
        if proximity(anchor,detections[identifier])<last.get(identifier,(2,math.inf)):leftover.append(identifier)
    verify(not leftover,'终止时不存在遗漏的严格更近证据',len(plans))
    return dict(batches=len(plans),passed=sum(checks),failed=len(checks)-sum(checks),violations=violations,
        eligible_targets_left=leftover,unresolved_candidates=len(pending),batch_rows=rows)


def main():
    mapping=load(BASE/'版本路径映射.json')
    datasets={name:load(run/'observations.json') for name,run in [('v3',RUN3),('v3.1',RUN31)]}
    obs3={key(o):o for o in datasets['v3']['observations']}
    obs31={key(o):o for o in datasets['v3.1']['observations']}
    assert set(obs3)==set(obs31)
    detections={}
    for path in sorted(SCAN.glob('*.json')):
        d=load(path);detections[key(d)]=d
    attempts=[load(path) for path in sorted((RUN31/'attempts').glob('*.json'))]
    attempt_by_id={a['observation']['attempt_id']:a for a in attempts}
    by_target=defaultdict(list)
    for attempt in attempts:by_target[key(attempt['observation'])].append(attempt)
    anchors=load(RUN31/'anchors.json');anchor_by_id={a['id']:a for a in anchors}
    initial=load(RUN31/'automatic_seeds.json')
    new=[a for a in anchors if a['created_from_attempt'] is not None]
    plans={int(p.name.split('_')[0]):load(p) for p in sorted((RUN31/'batches').glob('*_plan.json'))}
    jobs31={j['job_number']:j for j in map(load,sorted((RUN31/'jobs').glob('*.json')))}
    jobs3={j['job_number']:j for j in map(load,sorted((RUN3/'jobs').glob('*.json')))}
    batch_of=lambda o:int(o['clip_id'].rsplit('_',1)[-1])
    birth={a['id']:(-1 if a['created_from_attempt'] is None else batch_of(attempt_by_id[a['created_from_attempt']]['observation'])) for a in anchors}
    usage=Counter(a['reference']['id'] for a in attempts)
    batches_usage=Counter(p['reference']['id'] for p in plans.values())
    failures=[a for a in attempts if not a['observation']['identified']]
    frontier=[]
    for attempt in failures:
        o=attempt['observation'];batch=batch_of(o);used=tuple(o['reference_proximity']);assert used==proximity(attempt['reference'],o)
        available=[a for a in anchors if birth[a['id']]<batch]
        future=[a for a in anchors if birth[a['id']]>=batch]
        all_pool=nearest_pool(anchors,o)
        closer=[a for a in all_pool if proximity(a,o)<used]
        same_distance=[a for a in all_pool if proximity(a,o)==used and a['id']!=attempt['reference']['id']]
        available_better=[a for a in nearest_pool(available,o) if proximity(a,o)<used]
        later_better=[a for a in future if proximity(a,o)<used]
        nearest=sorted(all_pool,key=lambda a:(proximity(a,o),a['depth'],a['camera'],a['frame']))[:4]
        frontier.append(dict(camera=o['camera'],frame=o['frame'],attempt_id=o['attempt_id'],batch=batch,
            reason=o['reason'],reference_id=attempt['reference']['id'],reference_proximity=list(used),
            reference_depth=attempt['reference']['depth'],root_seed=attempt['reference']['root_seed_id'],
            closer_at_attempt_count=len(available_better),later_closer_count=len(later_better),
            final_closer_count=len(closer),final_equal_alternative_count=len(same_distance),
            nearest_final_anchors=[dict(id=a['id'],proximity=proximity(a,o),depth=a['depth'],birth_batch=birth[a['id']],short_axis_px=a['evidence']['short_axis_px']) for a in nearest]))
    anchor_usage=[]
    for anchor in anchors:
        uses=[a for a in attempts if a['reference']['id']==anchor['id']]
        anchor_usage.append(dict(anchor_id=anchor['id'],camera=anchor['camera'],frame=anchor['frame'],
            is_initial=anchor['created_from_attempt'] is None,root_seed_id=anchor['root_seed_id'],
            parent_anchor_id=anchor['parent_anchor_id'],depth=anchor['depth'],birth_batch=birth[anchor['id']],
            observation_attempts=len(uses),batch_uses=batches_usage[anchor['id']],
            accepted_from_reference=sum(a['observation']['identified'] for a in uses),
            failed_from_reference=sum(not a['observation']['identified'] for a in uses),
            retry_attempts_from_reference=sum(a['observation']['attempt_number']>1 for a in uses)))
    new_ids={a['id'] for a in new}
    new_reference_attempts=[]
    for attempt in attempts:
        out=attempt['observation'];ref=attempt['reference']
        if ref['id'] not in new_ids:continue
        new_reference_attempts.append(dict(camera=out['camera'],frame=out['frame'],attempt_id=out['attempt_id'],
            attempt_number=out['attempt_number'],batch=batch_of(out),reference_id=ref['id'],
            reference_frame=ref['frame'],reference_depth=ref['depth'],root_seed_id=ref['root_seed_id'],
            reference_gap_frames=out['reference_gap_frames'],identified=out['identified'],reason=out['reason']))
    # v1只作完成后的参考对照，绝不将其坐标输入任何识别或调度过程。
    old_path=BASE/'v1/results/frame_000135-frame_000870_坐标明细.csv'
    with old_path.open(encoding='utf-8-sig',newline='') as stream:v1_rows=list(csv.DictReader(stream))
    old={}
    for row in v1_rows:
        identifier=row['相机'],int(Path(row['图片名']).stem.removeprefix('frame_'))
        identified=row['识别状态']=='1'
        old[identifier]=dict(identified=identified,point_top=[float(row['x_像素']),2999-float(row['y_像素'])] if identified else None,
            center_confidence=row['圆心确定度'],reason=row['原因'])
    regressions=sorted(identifier for identifier,o in obs31.items() if obs3[identifier]['identified'] and not o['identified'])
    expected={('BC-PC01-C1',526),*[('BC-PC08-C1',frame) for frame in [414,422,423,424,425,426,428,429,430,431,435,438,439,602]]}
    assert set(regressions)==expected,regressions
    cases=[];flat=[]
    for identifier in regressions:
        o3,o31=obs3[identifier],obs31[identifier]
        target_detection=detections[identifier]
        expected_marker=unique_marker(target_detection,rawpoint(o3))
        case=dict(camera=identifier[0],frame=identifier[1],v1=old[identifier],
            target_geometry_ok=target_detection['identity']['ok'],candidate_count=len(target_detection['markers']),
            v3_candidate=quality(expected_marker),v1_candidate_ids=containing(target_detection,old[identifier]['point_top']),
            v3_observation=o3,v31_observation=o31,attempts=[])
        old_jobs=jobs_for_v3(o3,jobs3)
        old_fine=[j for j in old_jobs if j['purpose']=='fine']
        assert len(old_fine)==1,(identifier,[j['job_number'] for j in old_fine])
        old_fine=old_fine[0];old_source=old_fine['entries'][0]
        old_source_marker=unique_marker(detections[key(old_source)],old_fine['query_top'])
        case['v3_reference']=dict(camera=old_source['camera'],frame=old_source['frame'],
            gap_frames=abs(old_source['frame']-identifier[1]),marker_quality=quality(old_source_marker),query_top=old_fine['query_top'])
        case['v3_stages']=[e for j in old_jobs if (e:=stage_evidence(j,identifier,detections,expected_marker)) is not None]
        for attempt in by_target[identifier]:
            out=attempt['observation'];ref=attempt['reference'];source_marker=unique_marker(detections[key(ref)],ref['query_top'])
            details=dict(reference=ref,reference_quality=quality(source_marker),observation=out,stages=[])
            for number in out['model_job_numbers']:
                job=jobs31[number];evidence=stage_evidence(job,identifier,detections,expected_marker)
                if evidence is not None:details['stages'].append(evidence)
                if job['purpose']=='reverse':
                    back=job['rows'][0]
                    details['reverse_source']=dict(raw_point_top=point(back),visibility_logit=back['visibility_logit'],
                        signed_margin_px=margin(source_marker,point(back)),query_distance_px=distance(ref['query_top'],point(back)))
            case['attempts'].append(details)
        final=case['attempts'][-1];out=final['observation'];reference=final['reference'];new_quality=final['reference_quality'];old_quality=case['v3_reference']['marker_quality']
        stage={s['purpose']:s for s in final['stages']}
        old_stage={s['purpose']:s for s in case['v3_stages']}
        case['reference_frontier']=next(f for f in frontier if (f['camera'],f['frame'])==identifier)
        case['v31_used_closer_reference']=out['reference_gap_frames']<case['v3_reference']['gap_frames']
        case['v31_raw_distance_to_v1_px']=distance(rawpoint(o31),old[identifier]['point_top'])
        case['v3_raw_distance_to_v1_px']=distance(rawpoint(o3),old[identifier]['point_top'])
        cases.append(case)
        flat.append(dict(camera=identifier[0],frame=identifier[1],v1_identified=old[identifier]['identified'],
            v3_reference_camera=old_source['camera'],v3_reference_frame=old_source['frame'],v3_gap_frames=case['v3_reference']['gap_frames'],
            v31_reference_camera=reference['camera'],v31_reference_frame=reference['frame'],v31_gap_frames=out['reference_gap_frames'],
            v31_closer=case['v31_used_closer_reference'],v31_reference_depth=reference['depth'],v31_root_seed=reference['root_seed_id'],
            v3_reference_short_axis_px=old_quality['short_axis_px'] if old_quality else None,
            v31_reference_short_axis_px=new_quality['short_axis_px'] if new_quality else None,
            v3_reference_ellipse_residual=old_quality['ellipse_residual'] if old_quality else None,
            v31_reference_ellipse_residual=new_quality['ellipse_residual'] if new_quality else None,
            v31_reference_parent_center_distance_px=reference['evidence'].get('center_distance_px'),
            target_short_axis_px=expected_marker and min(expected_marker['ellipse_axes_px']),
            target_ellipse_residual=expected_marker and expected_marker['ellipse_residual'],
            v31_reason=out['reason'],v31_reverse_source_ok=out['reverse_source_ok'],v31_reverse_target_ok=out['reverse_target_ok'],
            v31_reverse_anchor_frame=out['reverse_anchor_frame'],v31_reverse_source_margin_px=final.get('reverse_source',{}).get('signed_margin_px'),
            v3_raw_point_top=rawpoint(o3),v31_raw_point_top=rawpoint(o31),
            v31_coarse_point_top=stage.get('coarse',{}).get('raw_target_point_top'),
            v31_fine_point_top=stage.get('fine',{}).get('raw_target_point_top'),
            v31_reverse_point_top=stage.get('reverse',{}).get('raw_target_point_top'),
            v31_fine_signed_margin_to_v3_candidate_px=stage.get('fine',{}).get('signed_margin_to_v3_candidate_px'),
            v31_reverse_signed_margin_to_v3_candidate_px=stage.get('reverse',{}).get('signed_margin_to_v3_candidate_px'),
            v31_fine_visibility=stage.get('fine',{}).get('visibility_logit'),
            v31_reverse_visibility=stage.get('reverse',{}).get('visibility_logit'),
            v3_distance_to_v1_px=case['v3_raw_distance_to_v1_px'],v31_distance_to_v1_px=case['v31_raw_distance_to_v1_px'],
            attempt_count=len(case['attempts']),final_closer_count=case['reference_frontier']['final_closer_count']))
    source_order_failures=[]
    for attempt in attempts:
        out=attempt['observation'];ref=attempt['reference'];batch=batch_of(out)
        if birth[ref['id']]>=batch:source_order_failures.append(out['attempt_id'])
    summary=dict(sources=dict(mapping=str(BASE/'版本路径映射.json'),v3=str(RUN3),v31=str(RUN31),detections=str(SCAN),v1=str(old_path)),
        schema=dict(attempt=list(attempts[0]),observation=list(attempts[0]['observation']),anchor=list(anchors[0]),job=list(next(iter(jobs31.values())))),
        input_images=len(obs31),candidate_images=sum(bool(d['markers']) for d in detections.values()),
        attempts=len(attempts),unique_attempted_images=len(by_target),actual_retries=sum(len(a)-1 for a in by_target.values()),
        attempt_number_counts=dict(Counter(a['observation']['attempt_number'] for a in attempts)),
        initial_anchors=len(initial),registered_anchors=len(anchors),new_anchors=len(new),
        new_anchors_actually_used=sum(usage[a['id']]>0 for a in new),new_anchors_never_used=sum(usage[a['id']]==0 for a in new),
        attempts_from_new_anchors=sum(usage[a['id']] for a in new),batches_from_new_anchors=sum(batches_usage[a['id']] for a in new),
        anchor_depth_counts=dict(Counter(a['depth'] for a in anchors)),source_order_failures=source_order_failures,
        v3_identified=sum(o['identified'] for o in obs3.values()),v31_identified=sum(o['identified'] for o in obs31.values()),
        failure_attempts=len(failures),failure_reasons=dict(Counter(a['observation']['reason'] for a in failures)),
        failed_images_with_final_strictly_closer_anchor=sum(f['final_closer_count']>0 for f in frontier),
        failed_images_with_equal_alternative_anchor=sum(f['final_equal_alternative_count']>0 for f in frontier),
        failed_images_with_closer_anchor_already_available=sum(f['closer_at_attempt_count']>0 for f in frontier),
        failed_images_with_later_closer_anchor=sum(f['later_closer_count']>0 for f in frontier),
        regressions=len(cases),regressions_using_closer_reference=sum(c['v31_used_closer_reference'] for c in cases),
        regression_reasons=dict(Counter(c['v31_observation']['reason'] for c in cases)),
        limitations=['v1半AI结果不是独立人工真值；这里只比较完成后的结果差异。','参考帧、窗口上下文、查询点及裁图同时变化，不能只凭相关性断言唯一原因。','未读取图片、未人工选择目标、未运行GPU、未修改识别程序。'])
    replay=replay_scheduler(plans,anchors,initial,birth,detections)
    summary['scheduler_replay']={k:v for k,v in replay.items() if k!='batch_rows'}
    current_tree=ast.parse((BASE/'v3.1/programs/run_auto_propagation.py').read_text())
    stored_tree=ast.parse(load(RUN31/'driver_configuration.json')['driver_source'])
    get_registry=lambda tree:next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ReferenceRegistry')
    summary['registry_ast_matches_run_snapshot']=ast.dump(get_registry(current_tree))==ast.dump(get_registry(stored_tree))
    summary['regression_v1_accepted']=sum(c['v1']['identified'] for c in cases)
    summary['regression_v1_and_v3_same_candidate']=sum(c['v3_candidate'] is not None and c['v1_candidate_ids']==[c['v3_candidate']['marker_id']] for c in cases)
    summary['forward_failed_but_reverse_inside_v3_candidate']=sum(r['v31_reason']=='模型点不在唯一合格黑底白孔内' and r['v31_reverse_signed_margin_to_v3_candidate_px'] is not None and r['v31_reverse_signed_margin_to_v3_candidate_px']>=0 for r in flat)
    summary['regressions_v3_reference_equals_new_root']=sum(c['attempts'][-1]['reference']['root_seed_id']==f"{c['v3_reference']['camera']}_{c['v3_reference']['frame']:06d}" for c in cases)
    summary['regression_raw_distance_to_v1_increased']=sum(r['v31_distance_to_v1_px']>r['v3_distance_to_v1_px'] for r in flat)
    summary['regression_raw_distance_to_v1_decreased']=sum(r['v31_distance_to_v1_px']<r['v3_distance_to_v1_px'] for r in flat)
    summary['regression_target_geometry_ok']=sum(c['target_geometry_ok'] for c in cases)
    summary['regression_fine_reverse_visibility_positive']=sum(r['v31_fine_visibility']>0 and r['v31_reverse_visibility']>0 for r in flat)
    summary['failed_images_with_different_root_reference']=sum(a['reference']['id']!=a['reference']['root_seed_id'] for a in failures)
    summary['definitions']={'signed_margin_px':'正数表示点在白孔轮廓内，负数表示在外；绝对值是距轮廓的像素距离。',
        'v3_candidate':'当前全程序候选中包含v3已接受原始点的唯一白孔，仅用于完成后比较，不是人工真值。',
        'v31_distance_to_v1_px':'失败观测保留的原始模型点与v1点的距离，不是已发布有效坐标。'}
    stamp=str(time.time_ns())
    paths={}
    paths['scheduler_replay']=dump('retry_scheduler_replay_'+stamp+'.json',replay)
    paths['anchor_usage']=table('retry_anchor_usage_'+stamp+'.csv',anchor_usage)
    paths['used_new_anchors']=table('retry_used_new_anchors_'+stamp+'.csv',[r for r in anchor_usage if not r['is_initial'] and r['observation_attempts']>0])
    paths['new_reference_attempts']=table('retry_new_reference_attempts_'+stamp+'.csv',new_reference_attempts)
    paths['failure_frontier']=table('retry_failure_frontier_'+stamp+'.csv',frontier)
    paths['regressions']=table('retry_regressions_'+stamp+'.csv',flat)
    paths['details']=dump('retry_case_details_'+stamp+'.json',cases)
    paths['summary']=dump('retry_summary_'+stamp+'.json',dict(summary,artifacts=paths))
    print(json.dumps(dict(summary_file=paths['summary'],scheduler_replay=summary['scheduler_replay'],rows_used_new_anchors=len([r for r in anchor_usage if not r['is_initial'] and r['observation_attempts']>0]),rows_new_reference_attempts=len(new_reference_attempts)),ensure_ascii=False))


if __name__=='__main__':main()
