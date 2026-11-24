"""仅从原始序列自动初始化，以可确认参考作双向短窗传播；不使用历史坐标。"""
import argparse
from bisect import bisect_left, insort
from datetime import datetime
import math
from pathlib import Path
import json
import time
from zoneinfo import ZoneInfo
from marker_detector import CONFIG
from scan_sequence import scan, discover, inventory
from input_isolation import install_input_isolation
from run_auto import (dump, inside, candidate_at, crop, entry, xy, observation,
                      can_query, crop_can_contain_marker, identify_match)

WINDOW = 6


def key(detection):
    return detection['camera'], int(detection['frame'])


def proximity(reference, detection):
    # 与同相机优先选择一致：视图条件先改善，同一视图类别内再缩短帧距。
    return int(reference['camera'] != detection['camera']), abs(reference['frame']-detection['frame'])


def clear_marker(marker):
    return min(marker['ellipse_axes_px']) >= 8 and marker['ellipse_residual'] <= .05


class ReferenceRegistry:
    """只增参考，按创建顺序构造无环来源链；失败重试距离必须严格下降。"""
    def __init__(self, detections):
        self.detections = detections
        self.anchors = {}
        self.frames_by_camera = {}
        self.observations = {}
        self.pending = set()
        self.last_distance = {}
        self.attempt_counts = {}
        self.initial_ids = []
        for identifier, d in sorted(detections.items()):
            if not d['markers']:
                self.observations[identifier] = observation(d, None, None, None, 'no_candidate',
                    '本帧没有完整合格的黑底白孔候选', False)
                continue
            self.pending.add(identifier)
            if not d['identity']['ok']:
                continue
            marker = candidate_at(d, d['identity']['right_point_top'])
            if marker is None:
                raise RuntimeError('独立几何身份没有对应唯一白孔')
            if clear_marker(marker):
                anchor = self._register(d, marker, None, None, {'type':'independent_geometry',
                    'ellipse_residual':marker['ellipse_residual'], 'short_axis_px':min(marker['ellipse_axes_px'])})
                self.initial_ids.append(anchor['id'])
        if not self.anchors:
            raise RuntimeError('全序列没有通过独立几何和清晰度条件的初始化帧')

    def _register(self, detection, marker, parent, attempt_id, evidence):
        identifier = key(detection)
        existing = self.anchors.get(identifier)
        if existing is not None:
            if existing['marker_id'] != marker['id']:
                raise RuntimeError('同一帧参考身份冲突，禁止替换原参考')
            return None
        anchor_id = f'{identifier[0]}_{identifier[1]:06d}'
        anchor = dict(id=anchor_id, camera=identifier[0], frame=identifier[1],
            source=detection['source'], query_top=list(marker['center_top']), marker_id=marker['id'],
            root_seed_id=parent['root_seed_id'] if parent else anchor_id,
            parent_anchor_id=parent['id'] if parent else None,
            depth=parent['depth']+1 if parent else 0, registration_order=len(self.anchors),
            created_from_attempt=attempt_id, evidence=evidence)
        if parent is not None and parent['registration_order'] >= anchor['registration_order']:
            raise RuntimeError('来源链不是严格创建顺序，可能成环')
        self.anchors[identifier] = anchor
        insort(self.frames_by_camera.setdefault(identifier[0], []), identifier[1])
        return anchor

    def nearest(self, detection):
        camera, frame = key(detection)
        cameras = [camera] if self.frames_by_camera.get(camera) else sorted(self.frames_by_camera)
        candidates = []
        for source_camera in cameras:
            frames = self.frames_by_camera[source_camera]
            position = bisect_left(frames, frame)
            for index in [position-1, position]:
                if 0 <= index < len(frames):
                    anchor = self.anchors[source_camera, frames[index]]
                    candidates.append(anchor)
        return min(candidates, key=lambda a:(abs(a['frame']-frame), a['depth'], a['camera'], a['frame']))

    def select_batch(self):
        choices = []
        for identifier in self.pending:
            d = self.detections[identifier]
            anchor = self.nearest(d)
            distance = proximity(anchor, d)
            if distance < self.last_distance.get(identifier, (2, math.inf)):
                choices.append((distance, d['camera'], d['frame'], anchor))
        if not choices:
            return None
        distance, camera, frame, reference = min(choices, key=lambda x:x[:3])
        selected = []
        for identifier in self.pending:
            if identifier[0] != camera:
                continue
            d = self.detections[identifier]
            gap = abs(d['frame']-reference['frame'])
            if proximity(reference, d) >= self.last_distance.get(identifier, (2, math.inf)):
                continue
            # 有近邻时形成真正短窗；没有近邻时才尝试距离最近的远处窗口。
            if distance[1] <= WINDOW:
                within = gap <= WINDOW
            elif frame >= reference['frame']:
                within = frame <= d['frame'] < frame+WINDOW
            else:
                within = frame-WINDOW < d['frame'] <= frame
            if within:
                selected.append((gap, d['frame'], d))
        selected.sort(key=lambda item:item[:2])
        targets = [item[2] for item in selected[:WINDOW]]
        if not targets:
            raise RuntimeError('调度器没有包含已选中的合法目标')
        return reference, sorted(targets, key=lambda d:d['frame'])

    def reserve(self, reference, targets):
        claims = {}
        for d in targets:
            identifier = key(d)
            distance = proximity(reference, d)
            previous = self.last_distance.get(identifier)
            if previous is not None and distance >= previous:
                raise RuntimeError('失败重试没有严格更近的参考证据')
            self.last_distance[identifier] = distance
            self.attempt_counts[identifier] = self.attempt_counts.get(identifier, 0)+1
            claims[identifier] = dict(attempt_number=self.attempt_counts[identifier],
                reference_proximity=list(distance), previous_proximity=list(previous) if previous is not None else None,
                reference_gap_frames=distance[1], previous_gap_frames=previous[1] if previous is not None else None)
        return claims

    def commit(self, out, marker, reference, attempt_id):
        identifier = key(out)
        previous = self.observations.get(identifier)
        if previous and previous['identified']:
            if out['identified'] and previous['matched_marker_id'] != out['matched_marker_id']:
                raise RuntimeError('另一条证据产生冲突身份，禁止选择最近白孔')
            return None
        self.observations[identifier] = out
        if not out['identified']:
            return None
        self.pending.discard(identifier)
        if marker is None:
            raise RuntimeError('有效观测缺少当前图像白孔')
        if out['center_confidence'] != '可确认':
            return None
        evidence = dict(type='accepted_clear_observation', attempt_id=attempt_id,
            identity_method=out['identity_method'], center_distance_px=out['verification_distance_px'],
            ellipse_residual=marker['ellipse_residual'], short_axis_px=min(marker['ellipse_axes_px']),
            reverse_source_ok=out['reverse_source_ok'], reverse_target_ok=out['reverse_target_ok'])
        return self._register(self.detections[identifier], marker, reference, attempt_id, evidence)


def process_batch(reference, targets, detections, infer, clip):
    """推理和当前图像核验；轮廓中心只用于参考，正式观测始终为原始模型点。"""
    source = detections[reference['camera'], reference['frame']]
    query = reference['query_top']
    source_marker = candidate_at(source, query)
    if source_marker is None or source_marker['id'] != reference['marker_id']:
        raise RuntimeError('已登记参考不在其原图的唯一白孔内')
    camera = targets[0]['camera']; frames = [d['frame'] for d in targets]
    boxes = {}; coarse_rows = {}; rejected = {}; jobs = []
    unknown = [d for d in targets if not d['identity']['ok']]
    for d in targets:
        if d['identity']['ok']:
            boxes[key(d)] = crop(d['identity']['right_point_top'])
    if unknown:
        coarse = infer([entry(source,[0,0,4096,3000])]+[entry(d,[0,0,4096,3000]) for d in unknown],
                       query, 0, 'coarse', camera, frames)
        jobs.append(coarse['job_number'])
        for d,row in zip(unknown,coarse['rows'][1:]):
            identifier=key(d);coarse_rows[identifier]=row;p=xy(row)
            if not (0<=p[0]<4096 and 0<=p[1]<3000):
                rejected[identifier]='全图模型定位在原图外'
                continue
            box=crop(p)
            if not any(crop_can_contain_marker(m,box) for m in d['markers']):
                rejected[identifier]='全图定位裁图中没有合格白孔候选'
            else:
                boxes[identifier]=box
    fine_entries=[entry(source,crop(query))]; indices={}
    for d in targets:
        identifier=key(d)
        if identifier not in boxes:
            continue
        if identifier==key(source):
            # 参考原图只输入一次，自查询观测单独标记，不冒充跨帧跟踪。
            indices[identifier]=0
        else:
            indices[identifier]=len(fine_entries)
            fine_entries.append(entry(d,boxes[identifier]))
    fine=None; evaluations={}; reverse=None; reverse_source_ok=None; anchor=None
    if indices:
        fine=infer(fine_entries,query,0,'fine',camera,frames);jobs.append(fine['job_number'])
        for d in targets:
            identifier=key(d)
            if identifier not in indices:
                continue
            index=indices[identifier];row=fine['rows'][index]
            marker,reason=identify_match(d,row,fine_entries[index]['crop'])
            evaluations[identifier]=(row,marker,reason,index)
        # 无独立身份的目标必须通过真正从目标图返回参考图的关联检查。
        reversible=[(d,*evaluations[key(d)]) for d in targets
                    if key(d) in evaluations and evaluations[key(d)][1] is not None and not d['identity']['ok']]
        if reversible:
            anchor=min(reversible,key=lambda v:(v[2]['ellipse_residual'],-min(v[2]['ellipse_axes_px']),v[0]['frame']))
            reverse=infer(fine_entries,xy(anchor[1]),anchor[4],'reverse',camera,frames)
            jobs.append(reverse['job_number']);back=reverse['rows'][0]
            reverse_source_ok=back['visibility_logit']>0 and inside(source_marker,xy(back))
    outcomes=[]
    for d in targets:
        identifier=key(d);reverse_target_ok=None
        if identifier in rejected:
            row=coarse_rows[identifier];marker=None;reason=rejected[identifier];good=False
        else:
            row,marker,reason,index=evaluations[identifier];good=marker is not None
            if reverse is not None and marker is not None:
                back=reverse['rows'][index]
                reverse_target_ok=back['visibility_logit']>0 and inside(marker,xy(back))
            if good and d['identity']['ok']:
                reason='当前图像独立机体身份与MoSE3原始点一致'
            elif good:
                if not reverse_source_ok:
                    good=False;reason='反向关联未回到同一来源白孔'
                elif not reverse_target_ok:
                    good=False;reason='正向与反向关联未落在同一白孔'
                else:
                    reason='自动参考传播；MoSE3正反关联与当前白孔一致'
        out=observation(d,row,marker,source,clip,reason,good)
        out.update(identity_method='direct_geometry' if d['identity']['ok'] else 'mose3_from_automatic_anchor',
            matched_marker_id=marker['id'] if marker else None, reference_camera=source['camera'],
            reference_anchor_id=reference['id'], root_seed_id=reference['root_seed_id'],
            reference_depth=reference['depth'], reverse_source_ok=reverse_source_ok,
            reverse_target_ok=reverse_target_ok, reverse_anchor_frame=anchor[0]['frame'] if anchor else None,
            cycle_source_distance_px=math.dist(xy(reverse['rows'][0]),query) if reverse else None,
            self_reference=identifier==key(source), model_job_numbers=list(jobs),
            model_stage='coarse' if identifier in rejected else 'fine')
        outcomes.append((out,marker))
    return outcomes


def main(args):
    started=time.perf_counter();task=Path(__file__).resolve().parents[1]
    input_root=args.input_root.resolve();cameras,frames=discover(input_root)
    if args.name is None:
        args.name=f'frame_{frames[0]:06d}-frame_{frames[-1]:06d}_propagation_'+datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%d_%H%M%S_%f')
    if not args.name.startswith(f'frame_{frames[0]:06d}-frame_{frames[-1]:06d}') or Path(args.name).name!=args.name:
        raise ValueError('运行名称必须是含完整输入帧范围的单层目录名')
    run=task/'tmp'/args.name
    if run.exists():raise FileExistsError(str(run))
    scan_dir=args.scan_dir.resolve() if args.scan_dir else run
    isolation=install_input_isolation(input_root,run/'input_audit.json')
    reused=args.scan_dir is not None
    if reused:
        config=json.loads((scan_dir/'configuration.json').read_text())
        scan_info=json.loads((scan_dir/'scan_complete.json').read_text())
        if scan_info.get('status')!='complete' or scan_info.get('images')!=len(cameras)*len(frames):
            raise ValueError('内部扫描尚未完整结束')
        if (config['input_root']!=str(input_root) or config['frames']!=frames or config['cameras']!=cameras
                or config['detector']!=CONFIG or config['detector_source']!=Path(__file__).with_name('marker_detector.py').read_text()
                or config['input_inventory']!=inventory(input_root,cameras,frames)):
            raise ValueError('内部扫描与当前原图、源码或配置不符')
        run.mkdir();dump(run/'configuration.json',config)
        dump(run/'scan_complete.json',dict(scan_info,reused_from=str(scan_dir)))
    else:
        config,scan_info=scan(input_root,run,args.workers)
    for name in ['jobs','attempts','anchors','batches']:(run/name).mkdir()
    detections={}
    for camera in cameras:
        for frame in frames:
            d=json.loads((scan_dir/'detections'/f'{camera}_{frame:06d}.json').read_text())
            if (d['camera'],d['frame'],d['source'])!=(camera,frame,str(input_root/camera/f'frame_{frame:06d}.bmp')):
                raise ValueError('检测记录不是对应原始输入图片')
            detections[camera,frame]=d
    registry=ReferenceRegistry(detections)
    initial=list(registry.anchors.values())
    dump(run/'automatic_seeds.json',initial)
    for anchor in initial:dump(run/'anchors'/(anchor['id']+'.json'),anchor)
    dump(run/'driver_configuration.json',dict(method='bidirectional_short_window_propagation',window=WINDOW,
        external_input=str(input_root),old_results_used=False,manual_seed=None,
        driver_source=Path(__file__).read_text(),
        shared_sources={name:Path(__file__).with_name(name).read_text() for name in
            ['run_auto.py','mose3_runtime.py','marker_detector.py','scan_sequence.py','input_isolation.py','export_auto.py']},
        initial_clear_anchors=len(initial),
        retry_rule='仅当(是否跨相机,帧间隔)字典序严格下降时重试；同相机证据优先',
        coordinate_rule='正式观测保留MoSE3原始点；白孔中心仅用于下一次参考查询'))
    from mose3_runtime import ModelRunner
    from export_auto import export_run
    runner=ModelRunner();timings=[];job_number=0;batch_number=0;attempt_number=0
    def infer(entries,query,index,purpose,camera,fs):
        nonlocal job_number
        result=runner.infer(entries,query,index)
        result.update(purpose=purpose,job_number=job_number)
        dump(run/'jobs'/f'{job_number:05d}_{purpose}.json',result)
        timings.append(dict(result['timing'],purpose=purpose,camera=camera,
            frames=[e['frame'] for e in result['entries']],image_count=len(entries),clip_id=f'{job_number:05d}_{purpose}'))
        job_number+=1
        return result
    while True:
        selection=registry.select_batch()
        if selection is None:break
        reference,targets=selection;claims=registry.reserve(reference,targets)
        clip=f"{targets[0]['camera']}_{targets[0]['frame']:06d}_{targets[-1]['frame']:06d}_attempt_{batch_number:05d}"
        dump(run/'batches'/f'{batch_number:05d}_plan.json',dict(reference=reference,
            targets=[dict(camera=d['camera'],frame=d['frame'],**claims[key(d)]) for d in targets]))
        outcomes=process_batch(reference,targets,detections,infer,clip)
        block=[]
        for out,marker in outcomes:
            attempt_id=f'{attempt_number:06d}'
            out.update(attempt_id=attempt_id,**claims[key(out)])
            try:
                anchor=registry.commit(out,marker,reference,attempt_id)
            except RuntimeError as error:
                dump(run/'attempts'/f'{attempt_id}_{out["camera"]}_{out["frame"]:06d}.json',
                    dict(reference=dict(reference),observation=dict(out),terminal_error=str(error)))
                raise
            out['generated_anchor_id']=anchor['id'] if anchor else None
            if anchor:dump(run/'anchors'/(anchor['id']+'.json'),anchor)
            dump(run/'attempts'/f'{attempt_id}_{out["camera"]}_{out["frame"]:06d}.json',
                dict(reference=dict(reference),observation=dict(out)))
            attempt_number+=1;block.append(out)
        dump(run/'batches'/f'{batch_number:05d}_observations.json',block)
        print(json.dumps(dict(event='propagation',batch=batch_number,camera=targets[0]['camera'],
            frames=[d['frame'] for d in targets],reference=reference['id'],
            accepted=sum(o['identified'] for o in block),anchors=len(registry.anchors),
            attempted_observations=len(registry.observations),total=len(detections),jobs=job_number),ensure_ascii=False),flush=True)
        batch_number+=1
    if set(registry.observations)!=set(detections):raise RuntimeError('调度结束但仍有未记录的输入图片')
    observations=sorted(registry.observations.values(),key=lambda row:(row['frame'],row['camera']))
    if inventory(input_root,cameras,frames)!=config['input_inventory']:raise RuntimeError('运行期间原图清单变化')
    metadata=dict(input_root=str(input_root),frames=frames,cameras=cameras,load_seconds=runner.load_seconds,gpu=runner.gpu_name,
        scan=scan_info,scan_root=str(scan_dir),scan_reused=reused,
        detection_process_seconds=sum(d['seconds'] for d in detections.values()),
        processing_wall_seconds=time.perf_counter()-started,automatic_seed_count=len(initial),
        registered_anchor_count=len(registry.anchors),attempt_count=attempt_number,manual_seed=None,old_results_used=False,
        self_reference_observations=sum(o.get('self_reference',False) for o in observations),
        self_reference_identified=sum(o.get('self_reference',False) and o['identified'] for o in observations),
        same_camera_cross_frame_identified=sum(o['identified'] and not o.get('self_reference',False) and o.get('reference_camera')==o['camera'] for o in observations),
        self_reference_note='参考帧自身为自动初始化观测，不计作独立跨帧跟踪证据',
        coordinate_system='原图左下角像素中心；x向右；y向上',
        method='原图几何初始化；多源双向短窗传播；仅圆心可确认观测生成新参考；更近证据重试；不插值不平滑')
    dump(run/'anchors.json',list(registry.anchors.values()))
    dump(run/'observations.json',dict(metadata=metadata,observations=observations,timings=timings))
    result=export_run(task/'results'/args.name,observations,timings,metadata,input_root)
    dump(run/'input_audit.json',isolation.snapshot())
    dump(run/'complete.json',dict(status='complete',observations=len(observations),identified=sum(o['identified'] for o in observations),
        jobs=job_number,attempts=attempt_number,anchors=len(registry.anchors),wall_seconds=time.perf_counter()-started,export=result))
    print(json.dumps(dict(event='complete',observations=len(observations),identified=sum(o['identified'] for o in observations)),ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-root',type=Path,required=True)
    parser.add_argument('--name')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--scan-dir',type=Path,help='本轮由原图生成且源码、配置和文件清单一致的内部扫描缓存')
    arguments=parser.parse_args()
    if not 1<=arguments.workers<=16:raise ValueError('工作进程数必须在1至16之间')
    main(arguments)
