"""提取固定机尾查询点和校准候选点，保留原始预测，不修正坐标。"""
import csv,hashlib,json,os,sys
from pathlib import Path
import cv2
import numpy as np
root=Path("/home/em/szy/MoSE3")
job=Path("/home/em/szy/MoSE3/jobs/atlas_747_2_20261112_01")
out=Path("/home/em/szy/MoSE3/jobs/atlas_747_2_20261112_01/trajectory_20261112_01")
assert root.resolve()==root and out.parent.resolve().is_relative_to(root)
assert os.statvfs("/").f_flag & os.ST_RDONLY
out.mkdir(exist_ok=False)
sys.path.insert(0,str(root/"repo"))
from visualize import project
source=job/"outputs/predictions.npz"
before=source.stat()
with source.open("rb") as f:source_hash=hashlib.file_digest(f,"sha256").hexdigest()
print("source_hash_ready",flush=True)
cfg=json.loads((job/"outputs/config.json").read_text())
frames=np.asarray(cfg["frame_indices"],dtype=int)
assert np.array_equal(frames,np.arange(0,433,3)) and cfg["query_idx"]==36
q=36
# 这些是查询画面中的明确像素；尾翼点仅是校准可行性检查的候选。
names=["apu_center","fin_top_candidate","rudder_lower_candidate","hstab_left_candidate","hstab_right_candidate"]
xy=np.asarray([[154,249],[152,112],[149,232],[18,240],[291,239]],dtype=int)
with np.load(source,allow_pickle=False) as z:
    assert int(z["query_idx"])==q
    images=z["images"];assert images.shape==(145,518,392,3)
    all_tracks=z["tracks"]
    points=all_tracks[:,xy[:,1],xy[:,0],:].astype(np.float64)
    del all_tracks
    all_visibility=z["visibility"]
    logits=all_visibility[:,xy[:,1],xy[:,0]].astype(np.float64)
    del all_visibility
    poses=z["camera_poses"].astype(np.float64)
    K=z["intrinsics"].astype(np.float64)
assert np.isfinite(points).all() and np.isfinite(logits).all()
assert np.allclose(poses[0],np.eye(4),atol=1e-5,rtol=0)
uv,front=project(points,poses,K)
assert np.isfinite(uv).all() and front.all()
errors=np.linalg.norm(uv[q]-xy,axis=-1)
world=points[:,0,:]
delta=world-world[0]
visible=logits[:,0]>0
times=frames/30.0
columns=["frame_index","time_s","x_model","y_model","z_model","dx_model","dy_model","dz_model",
         "visibility_logit","model_visible","reprojected_u_px","reprojected_v_px"]
csv_path=out/"Atlas-747-2_relative_3D_trajectory.csv"
with csv_path.open("x",newline="",encoding="utf-8") as f:
    writer=csv.writer(f);writer.writerow(columns)
    for i in range(145):
        writer.writerow([int(frames[i]),format(times[i],".17g"),
             *[format(v,".17g") for v in world[i]],*[format(v,".17g") for v in delta[i]],
             format(logits[i,0],".17g"),int(visible[i]),*[format(v,".17g") for v in uv[i,0]]])
readback=np.genfromtxt(csv_path,delimiter=",",names=True)
assert len(readback)==145 and np.array_equal(readback["frame_index"],frames)
assert np.array_equal(np.column_stack([readback[c] for c in ["x_model","y_model","z_model"]]),world)
assert np.array_equal(np.column_stack([readback[c] for c in ["dx_model","dy_model","dz_model"]]),delta)
assert np.array_equal(delta[0],np.zeros(3))
np.savez_compressed(out/"calibration_landmarks.npz",point_names=np.asarray(names),query_xy=xy,
                    points_world=points,visibility_logits=logits,camera_poses=poses,intrinsics=K,
                    uv=uv,source_frame_indices=frames,time_s=times,query_index=np.int64(q),
                    query_image=images[q])
panels=[]
for i in [0,36,60,72,108,144]:
    canvas=cv2.cvtColor(images[i],cv2.COLOR_RGB2BGR)
    u,v=np.rint(uv[i,0]).astype(int)
    if 0<=u<392 and 0<=v<518:
        color=(0,150,0) if visible[i] else (0,80,230)
        cv2.circle(canvas,(u,v),7,(255,255,255),3,cv2.LINE_AA)
        cv2.circle(canvas,(u,v),5,color,2,cv2.LINE_AA)
        cv2.drawMarker(canvas,(u,v),color,cv2.MARKER_CROSS,11,1,cv2.LINE_AA)
    canvas=cv2.copyMakeBorder(canvas,32,0,0,0,cv2.BORDER_CONSTANT,value=(255,255,255))
    cv2.putText(canvas,f"Frame {frames[i]} | {times[i]:.1f}s | "+("model-visible" if visible[i] else "model-not-visible"),
                (7,21),cv2.FONT_HERSHEY_SIMPLEX,0.43,(30,30,30),1,cv2.LINE_AA)
    panels.append(canvas)
contact=np.concatenate([np.concatenate(panels[:3],axis=1),np.concatenate(panels[3:],axis=1)],axis=0)
assert cv2.imwrite(str(out/"Atlas-747-2_tracking_check.png"),contact)
after=source.stat()
assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
method={
 "source_file":str(source),"source_sha256":source_hash,"source_shape":[145,518,392,3],
 "frames":145,"fps":10,"source_fps":30,"source_frame_indices":frames.tolist(),
 "reference_frame":36,"reference_source_frame":108,"reference_pixel_xy":[154,249],
 "reference_definition_zh":"原片第108帧机尾APU出口中心的固定查询点；不是飞机质心。",
 "coordinate_system_zh":"沿首帧相机固定坐标轴：X向右、Y向下、Z向前（远近），Z不是离地高度。",
 "unit_zh":"MoSE3模型单位，未换算成米。",
 "transformation_zh":"直接读取tracks[:,249,154,:]；位移等于当前帧模型坐标减去源视频第0帧模型坐标。无平滑、插值、补点或剔除；未再次扣除相机运动。",
 "visibility_rule_zh":"原始visibility_logit>0为模型判断可见；不可见预测原样保留。",
 "reference_reprojection_error_px":float(errors[0]),
 "reference_reprojected_xy":uv[q,0].tolist(),
 "visible_frames":int(visible.sum()),"not_visible_frames":int((~visible).sum()),
 "not_visible_frame_indices":frames[~visible].tolist(),
 "last_timestamp_s":float(times[-1]),"first_frame_world_xyz":world[0].tolist(),
 "last_displacement_xyz":delta[-1].tolist(),
 "manual_initial_apu_approx_xy":[127,143],
 "initial_manual_projection_difference_px":float(np.linalg.norm(uv[0,0]-[127,143])),
 "calibration_candidates":{names[j]:{"query_xy":xy[j].tolist(),"reference_world_xyz":points[q,j].tolist(),
                                  "reference_reprojected_xy":uv[q,j].tolist(),
                                  "reference_reprojection_error_px":float(errors[j])} for j in range(len(names))}
}
with (out/"Atlas-747-2_trajectory_method.json").open("x",encoding="utf-8") as f:json.dump(method,f,ensure_ascii=False,indent=2)
geometry={"fin_candidate_length_model":float(np.linalg.norm(points[q,1]-points[q,2])),
          "hstab_candidate_span_model":float(np.linalg.norm(points[q,3]-points[q,4])),
          "reference_errors_px":dict(zip(names,errors.tolist())),
          "fin_lengths_all_frames_model":np.linalg.norm(points[:,1]-points[:,2],axis=1).tolist(),
          "hstab_spans_all_frames_model":np.linalg.norm(points[:,3]-points[:,4],axis=1).tolist()}
with (out/"calibration_candidate_geometry.json").open("x",encoding="utf-8") as f:json.dump(geometry,f,ensure_ascii=False,indent=2)
print(json.dumps({"frames":145,"query_error_px":float(errors[0]),"initial_manual_difference_px":method["initial_manual_projection_difference_px"],
                 "visible_frames":int(visible.sum()),"last_displacement":delta[-1].tolist(),
                 "fin_length_model":geometry["fin_candidate_length_model"],"hstab_span_model":geometry["hstab_candidate_span_model"],
                 "reference_errors_px":geometry["reference_errors_px"]}),flush=True)
