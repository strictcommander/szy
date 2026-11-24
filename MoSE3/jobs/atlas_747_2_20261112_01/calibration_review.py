"""按放大原图复核尾翼端点，并保留邻域原始预测用于敏感性检查。"""
import json,os,sys
from pathlib import Path
import numpy as np
import cv2
root=Path("/home/em/szy/MoSE3")
job=root/"jobs/atlas_747_2_20261112_01"
out=job/"calibration_review_20261112_01"
assert root.resolve()==root and out.parent.resolve().is_relative_to(root)
assert os.statvfs("/").f_flag & os.ST_RDONLY
out.mkdir(exist_ok=False)
sys.path.insert(0,str(root/"repo"))
from visualize import project
q=36
# 像素只按查询图的实际轮廓选择；不参考三维结果，不对预测进行补偿。
names=["apu","fin_top","rudder_lower","hstab_left","hstab_right"]
xy=np.asarray([[154,249],[152,112],[152,233],[17,242],[290,240]])
regions=[("fin_top",(150,110,156,115)),("rudder_lower",(147,229,157,237)),
         ("hstab_left",(16,240,22,246)),("hstab_right",(287,238,293,243))]
grid_names=[]; grid_xy=[]
for name,(x0,y0,x1,y1) in regions:
    for y in range(y0,y1):
        for x in range(x0,x1):
            grid_names.append(name);grid_xy.append([x,y])
grid_xy=np.asarray(grid_xy,dtype=int)
with np.load(job/"outputs/predictions.npz",allow_pickle=False) as z:
    assert int(z["query_idx"])==q
    tracks=z["tracks"]
    points=tracks[:,xy[:,1],xy[:,0],:].astype(np.float64)
    grid_points=tracks[q,grid_xy[:,1],grid_xy[:,0],:].astype(np.float64)
    del tracks
    vis=z["visibility"]
    logits=vis[:,xy[:,1],xy[:,0]].astype(np.float64)
    del vis
    images=z["images"]
    poses=z["camera_poses"].astype(np.float64)
    K=z["intrinsics"].astype(np.float64)
uv,front=project(points,poses,K)
assert np.isfinite(points).all() and np.isfinite(uv).all() and front.all()
d_fin=np.linalg.norm(points[:,1]-points[:,2],axis=1)
d_hstab=np.linalg.norm(points[:,3]-points[:,4],axis=1)
np.savez_compressed(out/"calibration_landmarks_reviewed.npz",
 point_names=names,query_xy=xy,points_world=points,visibility_logits=logits,uv=uv,
 camera_poses=poses,intrinsics=K,source_frame_indices=np.arange(0,433,3),
 time_s=np.arange(145)/10,query_index=q,query_image=images[q],
 grid_names=grid_names,grid_xy=grid_xy,grid_points_world=grid_points)
geometry={"query_index":q,"source_frame":108,"query_xy":dict(zip(names,xy.tolist())),
 "selection_zh":"按放大查询图复核端点。原左平尾点[18,240]位于背景，原记录保留且不得用于正式比例验证。",
 "reference_errors_px":dict(zip(names,np.linalg.norm(uv[q]-xy,axis=1).tolist())),
 "fin_lengths_model":d_fin.tolist(),"hstab_spans_model":d_hstab.tolist(),
 "query_fin_model":float(d_fin[q]),"query_hstab_model":float(d_hstab[q])}
with (out/"calibration_geometry_reviewed.json").open("x",encoding="utf-8") as f:
    json.dump(geometry,f,ensure_ascii=False,indent=2)
colors=[(0,150,0),(220,80,0),(0,120,240),(180,0,180),(0,200,200)]
panels=[]
for i in [0,36,72,108,144]:
    canvas=cv2.cvtColor(images[i],cv2.COLOR_RGB2BGR)
    for j in range(5):
        u,v=np.rint(uv[i,j]).astype(int)
        if 0<=u<392 and 0<=v<518:
            cv2.circle(canvas,(u,v),4,colors[j],1,cv2.LINE_AA)
            cv2.putText(canvas,str(j),(u+5,v-3),cv2.FONT_HERSHEY_SIMPLEX,.4,colors[j],1,cv2.LINE_AA)
    canvas=cv2.copyMakeBorder(canvas,32,0,0,0,cv2.BORDER_CONSTANT,value=(255,255,255))
    cv2.putText(canvas,f"Frame {i*3} | {i/10:.1f}s",(7,21),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1,cv2.LINE_AA)
    panels.append(canvas)
assert cv2.imwrite(str(out/"calibration_tracking_review.png"),np.concatenate(panels,axis=1))
print(json.dumps({"query_xy":geometry["query_xy"],"errors":geometry["reference_errors_px"],
 "fin_model":float(d_fin[q]),"hstab_model":float(d_hstab[q]),
 "fin_range":[float(d_fin.min()),float(d_fin.max())],
 "hstab_range":[float(d_hstab.min()),float(d_hstab.max())],
 "query_points":points[q].tolist()}),flush=True)

