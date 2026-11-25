"""局部生成候选，合并重复区域后才进行原图精测。"""
import runtime
import cv2
import numpy as np
from common import crop_box
from image_measure import _fit_ellipse, _measure, _PatchCache


def same_region(a, b):
    return (cv2.pointPolygonTest(a['contour'].astype(np.float32),tuple(map(float,b['fit'][0])),False)>=0
            and cv2.pointPolygonTest(b['contour'].astype(np.float32),tuple(map(float,a['fit'][0])),False)>=0)


def measure_rois(gray, rois, config):
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError('精测要求uint8原始灰度图')
    height,width = gray.shape
    proposals, reasons = [], {}
    for name, (x,y,half) in rois.items():
        if not (0<=x<width and 0<=y<height):
            reasons[name]='network_point_outside_image';continue
        left,top,right,bottom=crop_box((x,y),half,width,height)
        patch=np.ascontiguousarray(gray[top:bottom,left:right])
        if min(patch.shape)<8:
            reasons[name]='roi_too_small';continue
        # 面积阈值使用原图像素，裁图大小不会改变候选定义。
        detector=cv2.MSER_create(3,config['minimum_white_area_px'],config['maximum_white_area_px'],.25,.2)
        regions,_=detector.detectRegions(patch)
        for region in regions:
            low,high=region.min(axis=0),region.max(axis=0)
            if np.any(low<=0) or np.any(high >= np.array([patch.shape[1]-1,patch.shape[0]-1])):
                continue
            mask=np.zeros((high[1]-low[1]+3,high[0]-low[0]+3),np.uint8)
            local=region-low+1;mask[local[:,1],local[:,0]]=255
            contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            if len(contours)!=1:continue
            contour=contours[0].reshape(-1,2).astype(np.float64)+low-1+[left,top]
            fit=_fit_ellipse(contour)
            if fit is None or min(fit[1])<2 or fit[3]>.20:continue
            if np.linalg.norm(fit[0]-[x,y])>config['network_point_gate_px']:continue
            proposals.append(dict(contour=contour,fit=fit,identities={name}))
    # 连通分量必须同时是团；不能用遍历顺序决定交叠候选属于哪个点。
    adjacency=[set() for _ in proposals]
    for i,a in enumerate(proposals):
        for j in range(i):
            if same_region(a,proposals[j]):adjacency[i].add(j);adjacency[j].add(i)
    groups=[];unseen=set(range(len(proposals)))
    while unseen:
        component=set();pending=[min(unseen)]
        while pending:
            i=pending.pop()
            if i in component:continue
            component.add(i);pending.extend(adjacency[i]-component)
        unseen-=component
        if any((component-{i})-adjacency[i] for i in component):
            for i in component:
                for name in proposals[i]['identities']:reasons[name]='overlapping_candidate_groups'
            continue
        groups.append(sorted((proposals[i] for i in component),key=lambda a:a['fit'][3]))
    # MSER的多个灰度阈值可能生成同一白点的重复区域；预算只统计合并后的物体。
    names_by_group=[set().union(*(p['identities'] for p in group)) for group in groups]
    over_budget={name for name in rois if sum(name in names for names in names_by_group)>config['maximum_candidates_per_roi']}
    if len(groups)>config['maximum_candidates_per_frame']:
        return [],{name:'frame_candidate_budget_exceeded' for name in rois}
    # 超预算只影响相应身份，不连带丢弃同一候选关联到的其他身份。
    groups=[group for group,names in zip(groups,names_by_group) if names-over_budget]
    for name in over_budget:reasons[name]='roi_candidate_budget_exceeded'
    if len(groups)>config['maximum_measurements_per_frame']:
        return [],{name:'measurement_budget_exceeded' for name in rois}
    cache=_PatchCache(gray)
    measured=[]
    for group in groups:
        names=set().union(*(p['identities'] for p in group))-over_budget
        marker,reason=_measure(gray,group[0]['fit'],cache)
        if marker is None:
            for name in names:reasons.setdefault(name,reason)
            continue
        quality=marker['measurement_quality']
        if (min(marker['ellipse_axes_px'])<config['minimum_measurement_axis_px']
            or quality['radial_residual']>config['maximum_radial_residual']
            or marker['center_uncertainty_px']>config['maximum_center_sensitivity_px']):
            for name in names:reasons.setdefault(name,'measurement_quality_rejected')
            continue
        marker.update(id=len(measured),proposal_identities=sorted(names))
        measured.append(marker)
    return measured,reasons
