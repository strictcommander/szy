"""直接提取既有预测中的固定机鼻表面点，不平滑、不插值、不修补。"""
import csv
import hashlib
import json
import os
from pathlib import Path
import cv2
import numpy as np

root = Path("/home/em/szy/MoSE3")
dest = Path("/home/em/szy/MoSE3/jobs/atlas_747_20261105_01/trajectory_20261112_01")
source = dest.parent / "outputs/predictions.npz"
assert root.resolve() == root and dest.resolve().is_relative_to(root)
assert os.statvfs("/").f_flag & os.ST_RDONLY
assert not os.statvfs(dest).f_flag & os.ST_RDONLY
checks = ["readonly_filesystem_outside_project"]
before = source.stat()
with source.open("rb") as stream:
    source_digest = hashlib.file_digest(stream, "sha256").hexdigest()
print("source_hash_ready", flush=True)
cfg = json.loads((source.parent / "config.json").read_text())
meta = json.loads((dest.parent / "input_metadata.json").read_text())
assert cfg["fps"] == meta["fps"] == 30
assert cfg["frame_indices"] == list(range(149)) and cfg["query_idx"] == 0
checks.append("frame_timing_and_reference")
x, y = 150, 185
with np.load(source, allow_pickle=False) as z:
    assert int(z["query_idx"]) == 0
    images = z["images"]
    assert images.shape == (149,518,364,3)
    world = z["tracks"][:,y,x,:].astype(np.float64)
    logits = z["visibility"][:,y,x].astype(np.float64)
    poses = z["camera_poses"].astype(np.float64)
    K = z["intrinsics"].astype(np.float64)
assert world.shape == (149,3) and np.isfinite(world).all()
assert np.isfinite(logits).all() and np.isfinite(poses).all() and np.isfinite(K).all()
checks.append("finite_source_coordinates")
delta = world - world[0]
assert np.array_equal(delta[0], np.zeros(3))
assert np.allclose(poses[0], np.eye(4), atol=1e-5, rtol=0)
checks.append("first_frame_origin")
camera = np.einsum("ti,tij->tj", world - poses[:,:3,3], poses[:,:3,:3])
assert np.all(camera[:,2] > 0)
uv = np.column_stack((K[0,0]*camera[:,0]/camera[:,2]+K[0,2],
                      K[1,1]*camera[:,1]/camera[:,2]+K[1,2]))
assert np.isfinite(uv).all()
checks.append("camera_reprojection")
visible = logits > 0
times = np.asarray(cfg["frame_indices"], dtype=np.float64) / meta["fps"]
columns = ["frame_index","time_s","x_model","y_model","z_model",
           "dx_model","dy_model","dz_model","visibility_logit","model_visible",
           "reprojected_u_px","reprojected_v_px"]
csvpath = dest / "Atlas-747_relative_3D_trajectory.csv"
with csvpath.open("x",newline="",encoding="utf-8") as stream:
    writer=csv.writer(stream)
    writer.writerow(columns)
    for i in range(len(world)):
        writer.writerow([i,format(times[i],".17g"),*[format(v,".17g") for v in world[i]],
                         *[format(v,".17g") for v in delta[i]],format(logits[i],".17g"),
                         int(visible[i]),*[format(v,".17g") for v in uv[i]]])
roundtrip = np.genfromtxt(csvpath,delimiter=",",names=True)
assert len(roundtrip) == 149
assert np.array_equal(np.column_stack([roundtrip[n] for n in ["x_model","y_model","z_model"]]),world)
assert np.array_equal(np.column_stack([roundtrip[n] for n in ["dx_model","dy_model","dz_model"]]),delta)
assert np.array_equal(roundtrip["time_s"],times)
checks.append("lossless_csv_roundtrip")

# 在关键帧上回投同一三维点，供人工检查漂移，原始画面保留不变。
sample_frames = [0,30,60,90,120,148]
panels = []
for i in sample_frames:
    canvas = cv2.cvtColor(images[i], cv2.COLOR_RGB2BGR)
    u,v = np.rint(uv[i]).astype(int)
    assert 0 <= u < canvas.shape[1] and 0 <= v < canvas.shape[0], (i,u,v)
    color=(0,150,0) if visible[i] else (0,80,230)
    cv2.circle(canvas,(u,v),7,(255,255,255),3,cv2.LINE_AA)
    cv2.circle(canvas,(u,v),5,color,2,cv2.LINE_AA)
    cv2.drawMarker(canvas,(u,v),color,cv2.MARKER_CROSS,11,1,cv2.LINE_AA)
    canvas = cv2.copyMakeBorder(canvas,32,0,0,0,cv2.BORDER_CONSTANT,value=(255,255,255))
    label=f"Frame {i} | {times[i]:.2f}s | "+("model-visible" if visible[i] else "model-not-visible")
    cv2.putText(canvas,label,(7,21),cv2.FONT_HERSHEY_SIMPLEX,0.43,(30,30,30),1,cv2.LINE_AA)
    panels.append(canvas)
contact = np.concatenate([np.concatenate(panels[:3],axis=1),np.concatenate(panels[3:],axis=1)],axis=0)
assert cv2.imwrite(str(dest/"Atlas-747_tracking_check.png"),contact)
checks.append("reprojection_panels")

after = source.stat()
assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
checks.append("source_file_unchanged")
method = {
    "source_file":str(source),"source_sha256":source_digest,
    "source_shape":[149,518,364,3],"reference_frame":0,"reference_pixel_xy":[x,y],
    "reference_definition_zh":"首帧机鼻表面的固定查询点；不是飞机质心。",
    "coordinate_system_zh":"首帧相机的固定坐标轴：X向右，Y向下，Z向前（远近），Z不是离地高度。",
    "unit_zh":"MoSE3模型单位，未换算为米。",
    "transformation_zh":"逐帧直接读取tracks[:,185,150,:]；位移=该帧坐标-首帧坐标。无平滑、插值、补点或异常值剔除；未再次扣除相机运动。",
    "visibility_rule_zh":"visibility_logit>0为模型判断可见，否则为模型判断不可见；不是实测遮挡或正确性置信度。",
    "uncertainty_zh":"没有真实轨迹或误差标注；所有坐标均为模型估计，不提供虚构的误差区间。",
    "fps":30,"frames":149,"last_timestamp_s":float(times[-1]),
    "source_video_duration_s":149/30,
    "visible_frames":int(visible.sum()),"not_visible_frames":int((~visible).sum()),
    "not_visible_frame_indices":np.flatnonzero(~visible).tolist(),
    "first_frame_world_xyz":world[0].tolist(),"last_displacement_xyz":delta[-1].tolist(),
    "displacement_min_xyz":delta.min(0).tolist(),"displacement_max_xyz":delta.max(0).tolist(),
    "first_frame_reprojection_error_px":float(np.linalg.norm(uv[0]-[x,y])),
    "reprojection_sample_frames":sample_frames,
    "passed":len(checks),"failed":0,"checks":checks
}
with (dest/"Atlas-747_trajectory_method.json").open("x",encoding="utf-8") as stream:
    json.dump(method,stream,ensure_ascii=False,indent=2)
with (dest/"source_state.json").open("x",encoding="utf-8") as stream:
    json.dump({"source_bytes":before.st_size,"source_mtime_ns":before.st_mtime_ns,
               "source_sha256":source_digest},stream,indent=2)
print(json.dumps({k:method[k] for k in ["frames","visible_frames","not_visible_frames","first_frame_reprojection_error_px","last_displacement_xyz","displacement_min_xyz","displacement_max_xyz","passed","failed"]}),flush=True)
