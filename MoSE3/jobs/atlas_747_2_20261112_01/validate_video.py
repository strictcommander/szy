"""核验新视频的抽帧、预测和视频，并保留原音轨导出。"""
import hashlib,json,subprocess,sys
from pathlib import Path
import cv2
import numpy as np
import imageio_ffmpeg
root=Path("/home/em/szy/MoSE3")
job=Path("/home/em/szy/MoSE3/jobs/atlas_747_2_20261112_01")
clip=job/"outputs"
sys.path.insert(0,str(root/"repo"))
from mose3.utils.video_io import load_video_clip
checks=[]
source=job/"Atlas-747-2.mp4"
with source.open("rb") as f:
    assert hashlib.file_digest(f,"sha256").hexdigest()=="4a2811fb5b0b22daa8a862634d0faba7859fe7c2071a48ab5ba42c0abbef0d6d"
checks.append("unchanged_original")
cfg=json.loads((clip/"config.json").read_text())
indices=list(range(0,433,3))
assert len(indices)==145 and cfg["frame_indices"]==indices and cfg["fps"]==10 and cfg["query_idx"]==36
checks.append("approved_sampling_and_query")
with np.load(clip/"predictions.npz",allow_pickle=False) as data:
    images=data["images"]
    t,h,w,c=images.shape
    assert (t,h,w,c)==(145,518,392,3)
    expected_shapes={"tracks":(t,h,w,3),"visibility":(t,h,w),"rigidity_emb":(t,h,w,16),
                    "se3_quat":(t,h,w,4),"se3_trans":(t,h,w,3),"se3_valid":(t,h,w),
                    "camera_poses":(t,4,4),"intrinsics":(3,3)}
    for name,shape in expected_shapes.items(): assert data[name].shape==shape,name
    assert int(data["query_idx"])==36
    checks.append("prediction_shapes")
    for name in data.files:
        value=data[name]
        if np.issubdtype(value.dtype,np.floating):assert np.isfinite(value).all(),name
        del value
    checks.append("finite_predictions")
    vis=np.count_nonzero(data["visibility"]>0,axis=(1,2))
    valid=np.count_nonzero(data["se3_valid"],axis=(1,2))
    assert np.all(vis>0) and np.all(valid>0)
    tracks=data["tracks"]
    assert np.max(np.linalg.norm(tracks[-1]-tracks[0],axis=-1))>0
    checks.append("nonempty_motion_each_frame")
    sampled,actual,_=load_video_clip(str(source),num_frames=145,start_frame=0,frame_interval=3,
                                   frame_indices=indices,max_w=518,max_h=518,central_crop=False)
    assert np.array_equal(images,sampled) and list(actual)==indices
    checks.append("source_frame_correspondence")
    assert cv2.imwrite(str(job/"query_reference.png"),cv2.cvtColor(images[36],cv2.COLOR_RGB2BGR))
    del tracks,images,sampled

videos={}
previews=[]
for name in ("tracks.mp4","se3.mp4","rigidity.mp4"):
    path=clip/name
    cap=cv2.VideoCapture(str(path));assert cap.isOpened()
    fps=cap.get(cv2.CAP_PROP_FPS);n=0
    while True:
        ok,im=cap.read()
        if not ok:break
        assert im.shape==(h,2*w,3)
        if name=="tracks.mp4" and n in (0,36,60,84,108,144):previews.append(im)
        n+=1
    cap.release()
    assert n==145 and abs(fps-10)<1e-6
    with path.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
    videos[name]={"frames":n,"fps":fps,"bytes":path.stat().st_size,"sha256":digest}
    checks.append("decode_"+name)
assert len(previews)==6
preview=np.concatenate([np.concatenate(previews[:3],axis=1),np.concatenate(previews[3:],axis=1)],axis=0)
assert cv2.imwrite(str(job/"tracking_preview.jpg"),preview)
checks.append("preview_export")
print("video_checks_complete",flush=True)
ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
target=clip/"Atlas-747-2_tracks.mp4"
assert not target.exists()
subprocess.run([ffmpeg,"-hide_banner","-loglevel","error","-n","-i",str(clip/"tracks.mp4"),"-i",str(source),
                "-map","0:v:0","-map","1:a:0","-c","copy","-movflags","+faststart",str(target)],check=True)
def digest_packets(path,stream):
    return subprocess.check_output([ffmpeg,"-hide_banner","-loglevel","error","-i",str(path),
             "-map",stream,"-c","copy","-f","hash","-hash","sha256","-"],text=True).strip()
assert digest_packets(source,"0:a:0")==digest_packets(target,"0:a:0")
assert digest_packets(clip/"tracks.mp4","0:v:0")==digest_packets(target,"0:v:0")
checks.extend(["original_audio_packets","unchanged_video_packets"])
def audio_timeline(path):
    text=subprocess.check_output([ffmpeg,"-hide_banner","-loglevel","error","-i",str(path),
                                  "-map","0:a:0","-f","framemd5","-"],text=True)
    rows=[v for v in text.splitlines() if v.startswith("#tb") or (v and not v.startswith("#"))]
    assert len(rows)>1
    return rows
assert audio_timeline(source)==audio_timeline(target)
checks.append("audio_timeline")
cap=cv2.VideoCapture(str(target));assert cap.isOpened()
assert abs(cap.get(cv2.CAP_PROP_FPS)-10)<1e-6
n=0
while True:
    ok,im=cap.read()
    if not ok:break
    assert im.shape==(518,784,3)
    n+=1
cap.release();assert n==145
checks.append("decode_delivery")
with target.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
report={"passed":len(checks),"failed":0,"checks":checks,"file":target.name,"bytes":target.stat().st_size,
        "sha256":digest,"frames":145,"fps":10,"source_frames":433,"source_fps":30,
        "source_frame_indices":indices,"sample_timestamps_s":[i/30 for i in indices],
        "input_resolution":[720,944],"model_resolution":[392,518],"output_resolution":[784,518],
        "query_sample_index":36,"query_source_frame":108,"original_audio_preserved":True,
        "last_frame_time_s":14.4,"output_duration_seconds":14.5,"source_duration_seconds":433/30,
        "last_frame_hold_note_zh":"10fps导出中最后一帧持续0.1秒，比原片最后帧多保持约0.067秒；没有插值生成中间帧。",
        "visible_points_per_frame":vis.tolist(),"valid_se3_per_frame":valid.tolist(),
        "videos":videos}
with (job/"video_validation.json").open("x",encoding="utf-8") as f:json.dump(report,f,ensure_ascii=False,indent=2)
print(json.dumps({k:report[k] for k in ["passed","failed","file","bytes","sha256","frames","fps"]}),flush=True)
