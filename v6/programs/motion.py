"""对本轮上一帧的局部纹理做双向LK，仅用于关联和限制搜索范围。"""
import runtime
import cv2
import numpy as np
from common import crop_box


def track(previous_gray, gray, marker, config):
    center=np.asarray(marker['center_top'],np.float64)
    box=crop_box(center,config['lk_crop_half_size_px'],gray.shape[1],gray.shape[0])
    left,top,right,bottom=box
    first=np.ascontiguousarray(previous_gray[top:bottom,left:right])
    second=np.ascontiguousarray(gray[top:bottom,left:right])
    mask=np.zeros(first.shape,np.uint8)
    local_center=tuple(np.round(center-[left,top]).astype(int))
    radius=max(16,int(max(marker['ellipse_axes_px'])*2))
    cv2.circle(mask,local_center,radius,255,-1)
    points=cv2.goodFeaturesToTrack(first,maxCorners=16,qualityLevel=.02,minDistance=3,mask=mask,blockSize=5)
    if points is None or len(points)<config['lk_minimum_features']:
        return dict(ok=False,reason='insufficient_tracking_texture')
    kwargs=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.01))
    forward,status,_=cv2.calcOpticalFlowPyrLK(first,second,points,None,**kwargs)
    if forward is None or status is None:
        return dict(ok=False,reason='lk_forward_missing')
    valid=status.reshape(-1).astype(bool)&np.isfinite(forward.reshape(-1,2)).all(axis=1)
    valid &= (forward[:,0,0]>=0)&(forward[:,0,0]<first.shape[1])&(forward[:,0,1]>=0)&(forward[:,0,1]<first.shape[0])
    if np.count_nonzero(valid)<config['lk_minimum_features']:
        return dict(ok=False,reason='lk_forward_insufficient')
    original=points[valid];forward=forward[valid]
    backward,status,_=cv2.calcOpticalFlowPyrLK(second,first,forward,None,**kwargs)
    if backward is None or status is None:
        return dict(ok=False,reason='lk_backward_missing')
    residual=np.linalg.norm(backward[:,0]-original[:,0],axis=1)
    good=status.reshape(-1).astype(bool)&np.isfinite(residual)&(residual<=config['lk_max_forward_backward_error_px'])
    if np.count_nonzero(good)<config['lk_minimum_features']:
        return dict(ok=False,reason='lk_cycle_rejected')
    displacement=np.median(forward[good,0]-original[good,0],axis=0)
    return dict(ok=True,center_top=(center+displacement).tolist(),features=int(np.count_nonzero(good)),
                forward_backward_max_px=float(max(residual[good])),reason='lk_cycle_passed')
