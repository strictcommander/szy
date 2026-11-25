"""单相机有序逐帧处理；所有正式坐标来自当前原图测量。"""
import runtime
import time
import numpy as np
from common import IDENTITIES,fixed_matching
from measurement import measure_rois
from motion import track


class Tracker:
    def __init__(self,pose_model,config):
        self.pose_model,self.config=pose_model,config
        self.previous_frame=None;self.previous_gray=None;self.previous_markers={};self.plane_box=None

    def search_box(self,frame,gray):
        if gray.ndim!=2 or gray.dtype!=np.uint8:raise ValueError('需要原始uint8灰度图')
        if [gray.shape[1],gray.shape[0]]!=self.config['input_size']:raise ValueError('原图尺寸错误')
        continuous=False
        if self.previous_frame is not None:
            old=self.previous_frame
            if frame.camera!=old.camera or frame.index<=old.index or frame.timestamp<=old.timestamp:
                raise ValueError('相机、帧号或时间戳顺序错误')
            interval=(frame.timestamp-old.timestamp)*self.config['timestamp_seconds_per_tick']
            continuous=(frame.index==old.index+1 and interval<=self.config['maximum_tracking_interval_ms']/1000)
        if not continuous:self.previous_markers={};self.plane_box=None
        height,width=gray.shape;box=(0,0,width,height)
        if self.plane_box is not None:
            l,t,r,b=self.plane_box;margin=self.config['plane_crop_margin']
            dx,dy=(r-l)*margin,(b-t)*margin
            box=(max(0,int(l-dx)),max(0,int(t-dy)),min(width,int(r+dx)+1),min(height,int(b+dy)+1))
        return box,continuous

    def process(self,frame,gray,prediction=None):
        start=time.perf_counter()
        box,continuous=self.search_box(frame,gray)
        # 每帧只调用一次网络。失去整机时，下一帧从全图重新获取。
        network_external=prediction is not None
        if prediction is None:prediction=self.pose_model.predict(gray,box)
        self.plane_box=prediction.get('bbox') if prediction['ok'] else None
        motions={name:track(self.previous_gray,gray,marker,self.config)
                 for name,marker in self.previous_markers.items()} if continuous else {}
        rois={};base_reasons={}
        for name in IDENTITIES:
            point=prediction.get('points',{}).get(name)
            if point is None or point['score']<self.config['network_point_confidence']:
                base_reasons[name]='semantic_identity_unconfirmed';continue
            center=point['center_top'];half=self.config['roi_half_size_px']
            if name in self.previous_markers:
                move=motions[name]
                if not move['ok']:
                    base_reasons[name]=move['reason'];continue
                if np.linalg.norm(np.array(center)-move['center_top'])>self.config['network_point_gate_px']:
                    base_reasons[name]='semantic_tracking_conflict';continue
                center=move['center_top']
                # 搜索半径由标记半轴、关联容差和边缘采样带组成，不重复扫描大片机翼。
                half=int(np.ceil(max(self.previous_markers[name]['ellipse_axes_px'])/2
                    +self.config['lk_motion_gate_px']+11))
            if half>self.config['roi_max_half_size_px']:
                base_reasons[name]='roi_budget_exceeded';continue
            rois[name]=(*center,half)
        candidates,reasons=measure_rois(gray,rois,self.config)
        edges={name:[] for name in IDENTITIES}
        for name in rois:
            p=prediction['points'][name]['center_top']
            for marker in candidates:
                if name not in marker['proposal_identities']:continue
                if np.linalg.norm(np.array(marker['center_top'])-p)>self.config['network_point_gate_px']:continue
                if name in motions and motions[name]['ok']:
                    if np.linalg.norm(np.array(marker['center_top'])-motions[name]['center_top'])>self.config['lk_motion_gate_px']:continue
                edges[name].append(marker['id'])
        matching=fixed_matching(edges);new_markers={};rows=[]
        for number,name in enumerate(IDENTITIES,1):
            index=matching['fixed'].get(name)
            marker=candidates[index] if index is not None else None
            if marker is not None:
                reason='current_image_measurement_accepted';new_markers[name]=marker
            else:reason=base_reasons.get(name) or ('ambiguous_identity' if name in matching['ambiguous'] else reasons.get(name,'no_unique_current_measurement'))
            rows.append(dict(camera=frame.camera,frame=frame.index,timestamp=frame.timestamp,identity=name,
                point_number=number,identified=marker is not None,status='accepted' if marker else 'missing',reason=reason,
                candidate_id=index,x_top=marker['center_top'][0] if marker else None,
                y_top=marker['center_top'][1] if marker else None,measurement=marker,
                state='tracking' if marker else 'unconfirmed',coordinate_source='current_image_ellipse' if marker else None))
        self.previous_frame=frame;self.previous_gray=gray;self.previous_markers=new_markers
        elapsed=(time.perf_counter()-start)*1000+(prediction['network_ms'] if network_external else 0)
        return dict(rows=rows,network=prediction,motions=motions,candidates=candidates,
                    processing_ms=elapsed,network_ms=prediction['network_ms'],discontinuity=not continuous,
                    latency_target_ms=self.config['latency_target_ms'],processing_target_missed=elapsed>self.config['latency_target_ms'])
