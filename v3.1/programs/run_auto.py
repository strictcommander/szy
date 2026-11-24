"""从四路原始图片独立初始化右翼标记，再运行MoSE3并保存可追溯结果。"""
import argparse, json, math, time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import cv2
import numpy as np
from scan_sequence import scan, discover, inventory
from marker_detector import CONFIG
from input_isolation import install_input_isolation


def dump(path,data):
    with path.open('x',encoding='utf-8') as stream:json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)

def inside(marker,point):
    if point is None or not all(math.isfinite(float(v)) for v in point):return False
    return cv2.pointPolygonTest(np.asarray(marker['white_contour_top'],np.float32).reshape(-1,1,2),tuple(map(float,point)),False)>=0

def candidate_at(detection,point):
    items=[m for m in detection['markers'] if inside(m,point)]
    return items[0] if len(items)==1 else None

def crop(point):
    left=max(0,min(3096,int(round(point[0]))-500))
    top=max(0,min(2000,int(round(point[1]))-500))
    return [left,top,left+1000,top+1000]

def entry(detection,box):
    return dict(camera=detection['camera'],frame=detection['frame'],path=detection['source'],crop=box)

def xy(row):return [row['x_top'],row['y_top']]

def observation(detection,row,marker,reference,clip,reason,accepted):
    point=xy(row) if row is not None else None
    center=marker['center_top'] if marker else None
    axes=sorted(marker['ellipse_axes_px'],reverse=True) if marker else None
    distance=math.dist(point,center) if point is not None and center is not None else None
    confident=accepted and distance<=2 and marker['ellipse_residual']<=.05 and axes[1]>=8
    return dict(camera=detection['camera'],frame=detection['frame'],source=detection['source'],identified=bool(accepted),
                x_top=point[0] if accepted else None,y_top=point[1] if accepted else None,
                raw_x_top=point[0] if point else None,raw_y_top=point[1] if point else None,
                visibility_logit=row['visibility_logit'] if row else None,
                ellipse_center_top=center,ellipse_axes_px=axes,ellipse_residual=marker['ellipse_residual'] if marker else None,
                verification_distance_px=distance,center_confidence=('可确认' if confident else '不确定') if accepted else '无法判断',
                reason=reason,reference_frame=reference['frame'] if reference else None,clip_id=clip)

def can_query(point,box):
    qx=(point[0]-box[0]+.5)*518/(box[2]-box[0])-.5
    qy=(point[1]-box[1]+.5)*518/(box[3]-box[1])-.5
    return 0<=qx<=517 and 0<=qy<=517

def crop_can_contain_marker(marker,box):
    pts=np.asarray(marker['white_contour_top'],dtype=float)
    low=np.array([box[0]+.5*(box[2]-box[0])/518-.5,box[1]+.5*(box[3]-box[1])/518-.5])
    high=np.array([box[0]+517.5*(box[2]-box[0])/518-.5,box[1]+517.5*(box[3]-box[1])/518-.5])
    return bool(np.all(pts.max(axis=0)>=low) and np.all(pts.min(axis=0)<=high))

def identify_match(detection,row,box):
    if row['visibility_logit']<=0:return None,'模型判不可见'
    p=xy(row)
    if not can_query(p,box):return None,'模型点超出当前裁图有效查询范围'
    if not(0<=p[0]<4096 and 0<=p[1]<3000):return None,'模型点位于原图外'
    marker=candidate_at(detection,p)
    if marker is None:return None,'模型点不在唯一合格黑底白孔内'
    if detection['identity']['ok']:
        right=candidate_at(detection,detection['identity']['right_point_top'])
        if right is None:raise RuntimeError('几何身份点没有对应唯一白孔')
        if marker['id']!=right['id']:return None,'模型关联与独立机体几何身份冲突'
    return marker,None

def main(args):
    input_root=args.input_root.resolve();task=Path(__file__).resolve().parents[1]
    cameras,frames=discover(input_root)
    if args.name is None:
        args.name=f'frame_{frames[0]:06d}-frame_{frames[-1]:06d}_auto_'+datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%d_%H%M%S_%f')
    if not args.name.startswith(f'frame_{frames[0]:06d}-frame_{frames[-1]:06d}'):
        raise ValueError('运行名称必须包含实际完整输入帧范围')
    run=task/'tmp'/args.name
    scan_dir=args.scan_dir.resolve() if args.scan_dir else run
    isolation=install_input_isolation(input_root,run/'input_audit.json')
    start=time.perf_counter();scan_reused=scan_dir.exists()
    if not scan_dir.exists():
        if scan_dir!=run:raise ValueError('指定的内部扫描记录不存在')
        config,scan_info=scan(input_root,scan_dir,args.workers)
    else:
        config=json.loads((scan_dir/'configuration.json').read_text())
        scan_info=json.loads((scan_dir/'scan_complete.json').read_text())
        if config['input_root']!=str(input_root) or config['frames']!=frames or config['cameras']!=cameras or config['detector']!=CONFIG or config['detector_source']!=Path(__file__).with_name('marker_detector.py').read_text() or config['input_inventory']!=inventory(input_root,cameras,frames):
            raise ValueError('扫描记录与当前输入不符')
    if scan_dir!=run:
        run.mkdir()
        dump(run/'configuration.json',config)
        dump(run/'scan_complete.json',dict(scan_info,reused_from=str(scan_dir)))
    (run/'jobs').mkdir()
    detections={}
    for c in cameras:
        for f in frames:
            p=scan_dir/'detections'/f'{c}_{f:06d}.json'
            d=json.loads(p.read_text())
            if (d['camera'],d['frame'],d['source'])!=(c,f,str(input_root/c/f'frame_{f:06d}.bmp')):raise ValueError('检测记录来源不符')
            detections[c,f]=d
    seeds=[d for d in detections.values() if d['identity']['ok']]
    if not seeds:raise RuntimeError('全序列没有唯一通过机体几何身份核验的初始化帧；停止识别，不生成伪结果')
    seed_record=[dict(camera=d['camera'],frame=d['frame'],point=d['identity']['right_point_top'],identity=d['identity']) for d in seeds]
    dump(run/'automatic_seeds.json',seed_record)
    from mose3_runtime import ModelRunner
    from export_auto import export_run
    runner=ModelRunner();timings=[];observations=[];job_number=0
    def infer(entries,query,index,kind,camera,fs):
        nonlocal job_number
        result=runner.infer(entries,query,index)
        result['purpose']=kind;result['job_number']=job_number
        dump(run/'jobs'/f'{job_number:05d}_{kind}.json',result)
        timings.append(dict(result['timing'],purpose=kind,camera=camera,frames=[e['frame'] for e in result['entries']],image_count=len(result['entries']),clip_id=f'{job_number:05d}_{kind}'))
        job_number+=1
        return result
    for camera in cameras:
        own=[d for d in seeds if d['camera']==camera]
        pool=own if own else seeds
        for offset in range(0,len(frames),6):
            fs=frames[offset:offset+6];middle=(fs[0]+fs[-1])/2
            reference=min(pool,key=lambda d:(abs(d['frame']-middle),d['camera'],d['frame']))
            query=reference['identity']['right_point_top']
            source_marker=candidate_at(reference,query)
            if source_marker is None:raise RuntimeError('自动参考点不在唯一白孔中')
            targets=[detections[camera,f] for f in fs]
            clip=f'{camera}_{fs[0]:06d}_{fs[-1]:06d}'
            eligible=[];ineligible={};unknown=[]
            for i,d in enumerate(targets):
                if not d['markers']:
                    ineligible[i]=observation(d,None,None,reference,clip,'本帧没有完整合格的黑底白孔候选',False)
                elif d['identity']['ok']:
                    eligible.append((i,d,crop(d['identity']['right_point_top'])))
                else:unknown.append((i,d))
            if unknown:
                coarse_entries=[entry(reference,[0,0,4096,3000])]+[entry(d,[0,0,4096,3000]) for _,d in unknown]
                coarse=infer(coarse_entries,query,0,'coarse',camera,fs)
                for (i,d),row in zip(unknown,coarse['rows'][1:]):
                    p=xy(row)
                    if not(0<=p[0]<4096 and 0<=p[1]<3000):
                        ineligible[i]=observation(d,row,None,reference,clip,'全图模型定位在原图外',False)
                    else:
                        box=crop(p)
                        # 精匹配只能输出当前裁图内的白孔；没有候选时无需调用模型。
                        if any(crop_can_contain_marker(m,box) for m in d['markers']):eligible.append((i,d,box))
                        else:ineligible[i]=observation(d,row,None,reference,clip,'全图定位裁图中没有合格白孔候选',False)
            eligible.sort(key=lambda item:item[0])
            if not eligible:
                block=[ineligible[i] for i in range(len(targets))]
                observations.extend(block)
                dump(run/f'block_{camera}_{fs[0]:06d}_{fs[-1]:06d}.json',block)
                print(json.dumps(dict(event='tracking',camera=camera,through=fs[-1],accepted=0,processed=len(observations),total=len(detections),jobs=job_number),ensure_ascii=False),flush=True)
                continue
            fine_entries=[entry(reference,crop(query))]+[entry(d,box) for _,d,box in eligible]
            fine=infer(fine_entries,query,0,'fine',camera,fs)
            accepted=[];evaluations={}
            for fine_index,(original_index,d,_) in enumerate(eligible,1):
                row=fine['rows'][fine_index];marker,reason=identify_match(d,row,fine_entries[fine_index]['crop'])
                evaluations[original_index]=(d,row,marker,reason,fine_index)
                if marker is not None:accepted.append((original_index,d,row,marker,fine_index))
            reverse=None;reverse_valid=False;anchor=None
            if accepted:
                # 按图像几何质量自动选择反向参考；使用正向原始预测，不能改成轮廓中心。
                anchor=min(accepted,key=lambda v:(not v[1]['identity']['ok'],v[3]['ellipse_residual'],-min(v[3]['ellipse_axes_px']),v[0]))
                reverse=infer(fine_entries,xy(anchor[2]),anchor[4],'reverse',camera,fs)
                back=reverse['rows'][0]
                reverse_valid=back['visibility_logit']>0 and inside(source_marker,xy(back))
            block=[]
            for i,d in enumerate(targets):
                if i in ineligible:block.append(ineligible[i]);continue
                _,row,marker,reason,fi=evaluations[i]
                good=marker is not None
                if good and not reverse_valid:good=False;reason='反向关联未回到同一来源白孔'
                if good:
                    back=reverse['rows'][fi]
                    if back['visibility_logit']<=0 or not inside(marker,xy(back)):
                        good=False;reason='正向与反向关联未落在同一白孔'
                if good:reason='自动机体身份初始化；MoSE3正反关联与当前白孔一致'
                out=observation(d,row,marker,reference,clip,reason,good)
                out['identity_method']='direct_geometry' if d['identity']['ok'] else 'mose3_from_geometry_seed'
                out['reference_camera']=reference['camera']
                out['reverse_anchor_frame']=anchor[1]['frame'] if anchor else None
                out['cycle_source_distance_px']=math.dist(xy(reverse['rows'][0]),query) if reverse else None
                block.append(out)
            observations.extend(block)
            dump(run/f'block_{camera}_{fs[0]:06d}_{fs[-1]:06d}.json',block)
            print(json.dumps(dict(event='tracking',camera=camera,through=fs[-1],accepted=sum(x['identified'] for x in block),processed=len(observations),total=len(detections),jobs=job_number),ensure_ascii=False),flush=True)
    observations.sort(key=lambda row:(row['frame'],row['camera']))
    if len(observations)!=len(detections):raise RuntimeError('输出观测数量不完整')
    metadata=dict(input_root=str(input_root),frames=frames,cameras=cameras,load_seconds=runner.load_seconds,gpu=runner.gpu_name,
                  scan=scan_info,scan_root=str(scan_dir),detection_process_seconds=sum(d['seconds'] for d in detections.values()),automatic_seed_count=len(seeds),processing_wall_seconds=time.perf_counter()-start,scan_reused=scan_reused,
                  manual_seed=None,old_results_used=False,coordinate_system='原图左下角像素中心；x向右；y向上',
                  method='全图黑方形白孔检测和机体几何初始化；全图定位、局部MoSE3及共享反向参考一致性核验；不插值、不平滑、不替换模型点')
    dump(run/'observations.json',dict(metadata=metadata,observations=observations,timings=timings))
    result=export_run(task/'results'/args.name,observations,timings,metadata,input_root)
    dump(run/'input_audit.json',isolation.snapshot())
    dump(run/'complete.json',dict(status='complete',observations=len(observations),identified=sum(o['identified'] for o in observations),jobs=job_number,wall_seconds=time.perf_counter()-start,export=result))
    print(json.dumps(dict(event='complete',observations=len(observations),identified=sum(o['identified'] for o in observations)),ensure_ascii=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-root',type=Path,required=True)
    parser.add_argument('--name',help='可选输出名称；省略时按输入帧范围和运行时间自动新建')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--scan-dir',type=Path,help='仅复用本轮由原图自动生成且源码和文件清单相符的内部扫描，不提供则从原图运行全部步骤')
    main(parser.parse_args())
