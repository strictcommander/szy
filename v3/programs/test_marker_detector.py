"""合成真值检验：改变投影、光照及缺失条件，不使用实验旧坐标。"""
import json
from pathlib import Path
import time
import cv2
import numpy as np
import marker_detector as d

ROOT = Path(__file__).resolve().parents[1]

def scene(tail_span=100, missing=None):
    image = np.full((800,800), 25, np.uint8)
    cv2.rectangle(image,(386,200),(414,580),200,-1)
    cv2.rectangle(image,(250,330),(550,370),200,-1)
    cv2.rectangle(image,(400-tail_span//2-20,450),(400+tail_span//2+20,490),200,-1)
    positions=[(280,350),(520,350),(400-tail_span//2,470),(400+tail_span//2,470)]
    for index,(x,y) in enumerate(positions):
        if index == missing:
            continue
        cv2.rectangle(image,(x-18,y-18),(x+18,y+18),5,-1)
        cv2.circle(image,(x,y),10,245,-1)
    return image, np.array([520.,350.])

def inspect(image):
    markers=d.detect_markers(image)
    return d.identify_aircraft(markers,image),len(markers)

def main():
    checks=[]
    base,truth=scene()
    cases=[('identity',np.eye(3)),
           ('rotation90',np.array([[0.,-1.,800.],[1.,0.,0.],[0.,0.,1.]])),
           ('rotation180',np.array([[-1.,0.,800.],[0.,-1.,800.],[0.,0.,1.]])),
           ('perspective',np.array([[.82,.12,70.],[-.07,.86,80.],[.00012,-.0002,1.]]))]
    for name,h in cases:
        image=cv2.warpPerspective(base,h,(800,800),flags=cv2.INTER_LINEAR,borderValue=25)
        expected=d._transform([truth],h)[0]
        out,count=inspect(image)
        error=float(np.linalg.norm(np.asarray(out['right_point_top'])-expected)) if out['ok'] else None
        checks.append({'name':name,'passed':bool(out['ok'] and error<2.0),'markers':count,'error_px':error,'reason':out['reason']})
    image=np.clip(base.astype(np.float64)*.65+20,0,255).astype(np.uint8)
    out,count=inspect(image)
    checks.append({'name':'exposure_change','passed':bool(out['ok'] and np.linalg.norm(np.asarray(out['right_point_top'])-truth)<2),'markers':count})
    for name,image in [('missing_marker',scene(missing=0)[0]),('no_main_tail_difference',scene(tail_span=240)[0]),('blank',np.full_like(base,80))]:
        out,count=inspect(image);checks.append({'name':name,'passed':not out['ok'],'markers':count,'reason':out['reason']})
    # 两架同样完整飞机必须报告歧义，不能凭面积或位置替用户选择。
    small=cv2.resize(base,(400,400),interpolation=cv2.INTER_AREA)
    image=np.full((800,800),25,np.uint8);image[100:500,:400]=small;image[300:700,400:]=small
    out,count=inspect(image);checks.append({'name':'two_aircraft_ambiguous','passed':not out['ok'],'markers':count,'reason':out['reason']})
    # 镜像会反转定向；只检验上表面约定的正叉积，不宣称镜像仍保留同一物理左右标签。
    image=cv2.flip(base,1);out,count=inspect(image)
    selected=np.asarray(out['right_point_top']) if out['ok'] else np.array([np.nan,np.nan])
    checks.append({'name':'mirror_orientation_convention','passed':bool(out['ok'] and selected[0]>400),'markers':count})
    # 真正耗尽标准求解器预算，不能当成成功。
    perspective_h=np.array([[.82,.12,70.],[-.07,.86,80.],[.00012,-.0002,1.]])
    projected=cv2.warpPerspective(base,perspective_h,(800,800),borderValue=25)
    projected_markers=d.detect_markers(projected)
    solutions,solver_report=d._joint_rectification(projected_markers,max_nfev=1)
    checks.append({'name':'iteration_exhaustion_rejected','passed':bool(not solutions and len(solver_report['attempts'])==2 and all(a['status']==0 for a in solver_report['attempts']))})
    # 标准求解器可以成功退出秩亏问题，验收必须再拒绝。
    rank_deficient=d.least_squares(lambda x:np.array([x[0],x[1],x[2],0.,0.,0.,0.,0.]),np.ones(4),gtol=1e-10)
    certificate=d._certify_optimizer(rank_deficient)
    checks.append({'name':'converged_rank_deficiency_rejected','passed':bool(rank_deficient.success and not certificate['accepted'] and certificate.get('rank')==3)})
    out,count=inspect(base)
    initial_ids={hypothesis['joint_rectification']['initial_index'] for group in out['diagnostics']['groups'] for hypothesis in group['hypotheses']}
    checks.append({'name':'all_converged_starts_reach_identity_checks','passed':initial_ids=={0,1}})
    marker=d.detect_markers(base)[0]
    solutions,solver_report=d._joint_rectification([marker,marker,marker,marker])
    checks.append({'name':'coincident_geometry_rejected','passed':bool(not solutions and not solver_report['attempts'][0]['accepted'])})
    report={'passed':sum(c['passed'] for c in checks),'failed':sum(not c['passed'] for c in checks),'checks':checks}
    target=ROOT/'tmp'/('marker_detector_selfcheck_'+str(time.time_ns())+'.json')
    with target.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False),flush=True)
    if report['failed']:
        raise SystemExit(1)

if __name__=='__main__':main()
