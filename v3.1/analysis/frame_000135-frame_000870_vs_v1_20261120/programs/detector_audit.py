"""离线诊断候选筛选。v1坐标仅用于对比区域索引，不生成新的识别或初始化点。"""
from pathlib import Path
import argparse
import collections
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np

BASE=Path('/home/em/szy')
ANALYSIS=BASE/'v3.1/analysis/frame_000135-frame_000870_vs_v1_20261120'
SCAN=BASE/'v2.1/tmp/frame_000135-frame_000870_auto_v2_20261119/detections'
sys.path.insert(0,str(BASE/'v3.1/programs'))
import marker_detector as detector


def write_json(path,value):
    with path.open('x',encoding='utf-8') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        result={(r['相机'],int(r['图片名'][6:12])):r for r in csv.DictReader(stream)}
    if len(result)!=2944:raise ValueError('版本CSV输入行数不符')
    return result


def contained(markers,point):
    return [m['id'] for m in markers if detector._contains(m['white_contour_top'],point)]


def inventory_comparison():
    v1=rows(BASE/'v1/results/frame_000135-frame_000870_坐标明细.csv')
    v3=rows(next((BASE/'v3/results').glob('*/frame_000135-frame_000870_坐标明细.csv')))
    v31=rows(next((BASE/'v3.1/results').glob('*/frame_000135-frame_000870_坐标明细.csv')))
    if set(v1)!=set(v3) or set(v1)!=set(v31):raise ValueError('版本图片索引不一致')
    comparison=[]
    for identifier,old in sorted(v1.items()):
        if old['识别状态']!='1' or v3[identifier]['识别状态']=='1':continue
        camera,frame=identifier
        point=[float(old['x_像素']),2999-float(old['y_像素'])]
        center=[float(old['轮廓中心x_像素']),2999-float(old['轮廓中心y_像素'])]
        detection=json.loads((SCAN/f'{camera}_{frame:06d}.json').read_text())
        ids=contained(detection['markers'],point)
        center_ids=contained(detection['markers'],center)
        reason=v3[identifier]['原因']
        category='候选筛选失败' if not ids else ('反向核验失败' if '反向' in reason or '正反' in reason else '定位偏移')
        comparison.append(dict(camera=camera,frame=frame,category=category,v1_point_top=point,
            v1_ellipse_center_top=center,v1_short_axis_px=float(old['轮廓短轴_像素']) if old['轮廓短轴_像素'] else None,
            v1_ellipse_residual=float(old['轮廓残差']) if old['轮廓残差'] else None,
            candidate_ids_at_v1_point=ids,candidate_ids_at_v1_center=center_ids,
            total_cached_candidates=len(detection['markers']),v3_reason=reason,
            v31_identified=v31[identifier]['识别状态']=='1',v31_reason=v31[identifier]['原因']))
    return comparison


def ancestry(tree,index):
    depth=0;parent=int(tree[index,3])
    while parent>=0:depth+=1;parent=int(tree[parent,3])
    return depth


def sibling_count(tree,parent):
    child=int(tree[parent,2]);count=0
    while child>=0:count+=1;child=int(tree[child,0])
    return count


def threshold_measurement(gray,point,threshold):
    binary=(gray<threshold).astype(np.uint8)*255
    contours,tree=cv2.findContours(binary,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
    result=dict(threshold=int(threshold),first_failure='no_enclosing_white_hole',stage=0,failures=[])
    if tree is None:return result
    tree=tree[0];enclosing=[]
    for index,contour in enumerate(contours):
        x,y,w,h=cv2.boundingRect(contour)
        if not (x<=point[0]<=x+w-1 and y<=point[1]<=y+h-1):continue
        if ancestry(tree,index)%2==1 and detector._contains(contour,point):
            enclosing.append((abs(cv2.contourArea(contour)),index))
    if not enclosing:return result
    # 固定用包围索引点的最内层白色区域；不会按附近距离另挑白点。
    _,white_index=min(enclosing)
    black_index=int(tree[white_index,3]);outer=contours[black_index];white=contours[white_index]
    area=abs(cv2.contourArea(outer));bx,by,bw,bh=cv2.boundingRect(outer)
    wx,wy,ww,wh=cv2.boundingRect(white)
    count=sibling_count(tree,black_index)
    square=detector._quad(outer) if area>0 else None
    ellipse=detector._ellipse(white)
    result.update(outer_area_px=area,outer_bbox=[bx,by,bw,bh],white_bbox=[wx,wy,ww,wh],
        black_region_touches_image_edge=(bx==0 or by==0 or bx+bw==gray.shape[1] or by+bh==gray.shape[0]),
        white_region_touches_image_edge=(wx==0 or wy==0 or wx+ww==gray.shape[1] or wy+wh==gray.shape[0]),
        white_contour_points=len(white),white_sibling_count=count,quad_available=square is not None)
    failures=[]
    def reject(stage,name,condition):
        if condition:failures.append((stage,name))
    reject(1,'outer_area_below_36',area<detector.CONFIG['minimum_outer_area'])
    reject(1,'outer_area_above_image_fraction',area>gray.size*detector.CONFIG['maximum_outer_area_fraction'])
    reject(2,'black_depth_not_even',ancestry(tree,black_index)%2!=0)
    reject(3,'black_region_has_multiple_white_holes',count!=1)
    reject(4,'no_accepted_convex_quad',square is None)
    reject(5,'white_ellipse_unavailable',ellipse is None)
    if ellipse is not None:
        center,axes,angle,residual=ellipse
        result.update(white_center_top=center.tolist(),white_axis_px=axes.tolist(),white_short_axis_px=float(min(axes)),white_ellipse_residual=residual)
        reject(6,'white_axis_below_3',min(axes)<detector.CONFIG['minimum_white_axis_px'])
        reject(7,'white_ellipse_residual_above_012',residual>detector.CONFIG['maximum_ellipse_residual'])
        if square is not None:
            quad,error=square
            result['quad_area_error']=error
            homography=cv2.getPerspectiveTransform(quad.astype(np.float32),np.array([[0,0],[1,0],[1,1],[0,1]],np.float32))
            rectified=detector._ellipse(detector._transform(detector._points(white),homography))
            reject(8,'rectified_ellipse_unavailable',rectified is None)
            if rectified is not None:
                rc,ra,_,rr=rectified;ratio=float(max(ra)/min(ra));offset=float(np.linalg.norm(rc-.5))
                result.update(rectified_axis_ratio=ratio,rectified_center_offset=offset,rectified_axes=ra.tolist(),rectified_residual=rr)
                reject(9,'rectified_circle_ratio_above_145',ratio>detector.CONFIG['maximum_rectified_circle_axis_ratio'])
                reject(10,'rectified_center_offset_above_024',offset>detector.CONFIG['maximum_circle_center_offset'])
                reject(11,'rectified_diameter_outside_012_095',min(ra)<.12 or max(ra)>.95)
                reject(12,'ellipse_center_outside_quad_or_white',not detector._contains(quad,center) or not detector._contains(white,center))
    failures.sort()
    result['failures']=[name for _,name in failures]
    result['stage']=failures[0][0] if failures else 13
    result['first_failure']=failures[0][1] if failures else 'single_threshold_pass'
    return result


def measure_case(case):
    cv2.setNumThreads(1)
    path=BASE/'input'/case['camera']/f"frame_{case['frame']:06d}.bmp"
    before=path.stat();gray=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape!=(3000,4096):raise ValueError('原图缺失或尺寸不符：'+str(path))
    point=case['v1_point_top'];x,y=map(lambda v:int(round(v)),point)
    readings=[threshold_measurement(gray,point,t) for t in detector.CONFIG['thresholds']]
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError('诊断期间原图变化')
    maximum=max(r['stage'] for r in readings)
    deepest=sorted(set(r['first_failure'] for r in readings if r['stage']==maximum))
    passed=[r['threshold'] for r in readings if not r['failures'] and r['stage']==13]
    # 全部阈值记录保留；最深阶段只是排查顺序，不能解释为唯一物理原因。
    output=dict(case,source=str(path),point_gray=int(gray[y,x]),distance_to_image_edge_px=min(point[0],point[1],4095-point[0],2999-point[1]),
        deepest_stage=maximum,deepest_failures=deepest,single_threshold_passes=passed,
        threshold_records=readings,meaning='v1点仅为离线诊断索引；不形成新识别或坐标输出')
    return output


def main(workers):
    start=time.perf_counter();comparison=inventory_comparison()
    counts=collections.Counter(x['category'] for x in comparison)
    remaining=collections.Counter(x['category'] for x in comparison if not x['v31_identified'])
    agree=all(bool(x['candidate_ids_at_v1_point'])==bool(x['candidate_ids_at_v1_center']) for x in comparison)
    results=ANALYSIS/'results'
    write_json(results/'detector_comparison_groups.json',dict(total=len(comparison),groups=dict(counts),remaining_in_v31=dict(remaining),point_center_membership_agree=agree,rows=comparison))
    cases=[x for x in comparison if x['category']=='候选筛选失败']
    measured=[]
    with (results/'detector_threshold_measurements.jsonl').open('x',encoding='utf-8') as stream:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for index,item in enumerate(pool.map(measure_case,cases),1):
                measured.append(item);stream.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
                if index%10==0 or index==len(cases):print(json.dumps(dict(measured=index,total=len(cases))),flush=True)
    categories=collections.Counter('|'.join(x['deepest_failures']) for x in measured)
    old_small=sum(x['v1_short_axis_px'] is not None and x['v1_short_axis_px']<3 for x in measured)
    any_quad=sum(any(r.get('quad_available',False) for r in x['threshold_records']) for x in measured)
    any_good_ellipse=sum(any(r.get('white_short_axis_px',0)>=3 and r.get('white_ellipse_residual',math.inf)<=.12 for r in x['threshold_records']) for x in measured)
    edge_parent=sum(any(r.get('black_region_touches_image_edge',False) for r in x['threshold_records']) for x in measured)
    report=dict(groups=dict(counts),remaining_in_v31=dict(remaining),cases_measured=len(measured),
        deepest_stage_failure_counts=dict(categories),v1_short_axis_below_3=old_small,
        cases_with_any_quad=any_quad,cases_with_any_good_white_ellipse=any_good_ellipse,
        cases_with_any_black_parent_touching_image_edge=edge_parent,
        nearest_image_edge_px=dict(min=min(x['distance_to_image_edge_px'] for x in measured),median=float(np.median([x['distance_to_image_edge_px'] for x in measured])),max=max(x['distance_to_image_edge_px'] for x in measured)),
        detector_v3_v31_source_identical=(BASE/'v3/programs/marker_detector.py').read_text()==(BASE/'v3.1/programs/marker_detector.py').read_text(),
        threshold_config=detector.CONFIG,seconds=time.perf_counter()-start,
        limitation='v1是历史对照，不是独立真值。最深阶段计数不是唯一原因；各阈值可能同时违反多条限制。未改变或重跑正式识别、未调用GPU。')
    write_json(results/'detector_summary.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)

def dense_case(case):
    """仅诊断灰度采样是否漏掉支持区间，不修改阈值配置或任何识别结果。"""
    cv2.setNumThreads(1)
    path=BASE/'input'/case['camera']/f"frame_{case['frame']:06d}.bmp"
    before=path.stat();gray=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape!=(3000,4096):raise ValueError('原图尺寸不符')
    records=[threshold_measurement(gray,case['v1_point_top'],t) for t in range(1,256)]
    passed=[r['threshold'] for r in records if r['stage']==13]
    runs=[]
    for value in passed:
        if runs and value==runs[-1][-1]+1:runs[-1].append(value)
        else:runs.append([value])
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError('原图变化')
    return dict(camera=case['camera'],frame=case['frame'],original_grid_passes=case['single_threshold_passes'],
        passing_integer_thresholds=passed,continuous_intervals=[[r[0],r[-1]] for r in runs],
        maximum_interval_span=max((r[-1]-r[0] for r in runs),default=0),
        meaning='阈值量化离线测量；相邻阈值并非独立证据，不作为新识别结果')


def dense_audit(workers):
    result=ANALYSIS/'results'
    measured=[json.loads(line) for line in (result/'detector_threshold_measurements.jsonl').read_text().splitlines()]
    cases=[x for x in measured if len(x['single_threshold_passes'])==1]
    records=[];start=time.perf_counter()
    with (result/'detector_dense_threshold_support.jsonl').open('x',encoding='utf-8') as stream:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for item in pool.map(dense_case,cases):
                records.append(item);stream.write(json.dumps(item,ensure_ascii=False)+'\n');stream.flush()
    report=dict(cases=len(records),interval_span_at_least_16=sum(x['maximum_interval_span']>=16 for x in records),
        interval_span_below_16=sum(x['maximum_interval_span']<16 for x in records),seconds=time.perf_counter()-start,records=records,
        limitation='只检验阈值采样门槛，不证明放宽后无误检，不改变原程序配置或结果。')
    write_json(result/'detector_dense_threshold_summary.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--dense-support',action='store_true')
    args=parser.parse_args()
    if not 1<=args.workers<=8:raise ValueError('workers应为1至8')
    if args.dense_support:dense_audit(args.workers)
    else:main(args.workers)
