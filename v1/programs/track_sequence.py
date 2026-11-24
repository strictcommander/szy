#!/usr/bin/env python3
"""固定参考像素的 MoSE3 时间窗口跟踪；只保存原始模型预测，禁止递推补点。"""
import os,sys,json,time,math,gc,hashlib
from pathlib import Path
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["CUDA_MODULE_LOADING"]="LAZY"
sys.path.insert(0,"/home/em/szy/MoSE3/repo")
import numpy as np
from PIL import Image
import torch
from mose3.models.mose3 import MoSE3

ROOT=Path(__file__).resolve().parents[1]
CAMS=["BC-PC01-C0","BC-PC01-C1","BC-PC08-C0","BC-PC08-C1"]
# 裁图在整段时间内固定，不能用每帧答案移动裁图。
CROPS={"BC-PC01-C0":[0,100,3300,1200],"BC-PC01-C1":[500,0,3800,1100],
       "BC-PC08-C0":[0,0,3300,1100],"BC-PC08-C1":[0,0,3300,1100]}
ANCHORS={"BC-PC01-C0":[2437.234085083008,566.033889770508],
         "BC-PC01-C1":[3083.881290435791,459.790397644043]}
W,H=1008,336
def sync(): torch.cuda.synchronize()
def read_image(camera,frame):
    im=Image.open(ROOT/"inputs"/camera/f"frame_{frame:06d}.bmp")
    if im.size!=(4096,3000): raise ValueError("原图尺寸不一致")
    im=im.crop(CROPS[camera]).resize((W,H),Image.Resampling.LANCZOS)
    a=np.asarray(im,dtype=np.float32)/255.0
    return torch.from_numpy(a).unsqueeze(0).expand(3,-1,-1).contiguous()
def save_json(path,data):
    with path.open("x",encoding="utf-8") as f:json.dump(data,f,ensure_ascii=False,indent=2)
def main():
    started=time.perf_counter()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available(): raise RuntimeError("必须在GPU运行")
    weight=Path("/home/em/szy/MoSE3/weights/model.safetensors")
    sha=hashlib.file_digest(weight.open("rb"),"sha256").hexdigest()
    if sha!="fcbd51ff01c2bc2f76ca9db3037e0a4055f6bc5ea202a5e1a9f57a91107d183c":
        raise RuntimeError("模型校验失败")
    config={"cameras":CAMS,"crops":CROPS,"anchors_top":ANCHORS,"input_width":W,"input_height":H,
            "checkpoint_sha256":sha,"dtype":"float32","tf32":False,"autocast":False,
            "window_target_count":6,"overlap_targets":1,"model_load_once":True,
            "sampling":"bilinear query-pixel interpolation; align_corners=True",
            "PC08_reference":"BC-PC01-C0 frame_000135 visible right-wing marker; cross-view identity query",
            "gpu":torch.cuda.get_device_name(0)}
    save_json(ROOT/"programs"/"run_config.json",config)
    t=time.perf_counter()
    model=MoSE3.from_pretrained("/home/em/szy/MoSE3/weights",strict=True).eval().cuda()
    sync();load_seconds=time.perf_counter()-t
    if next(model.parameters()).dtype!=torch.float32: raise RuntimeError("模型不是FP32")
    print(json.dumps({"event":"loaded","seconds":load_seconds,"gpu":config["gpu"]}),flush=True)
    marks={}
    def enc_hook(module,args,out): sync();marks["feature_end"]=time.perf_counter()
    handle=model.base.encoder.register_forward_hook(enc_hook)
    decode=model._decode
    def timed_decode(*args,**kwargs):
        out=decode(*args,**kwargs);sync();marks["joint_end"]=time.perf_counter();return out
    model._decode=timed_decode
    previous={}
    first=True
    records=[]
    timings=[]
    with torch.inference_mode():
        for camera in CAMS:
            anchor_cam=camera if camera in ANCHORS else CAMS[0]
            anchor=ANCHORS[anchor_cam]
            ac=CROPS[anchor_cam]
            qx=(anchor[0]-ac[0]+0.5)*W/(ac[2]-ac[0])-0.5
            qy=(anchor[1]-ac[1]+0.5)*H/(ac[3]-ac[1])-0.5
            grid=torch.tensor([[[[2*qx/(W-1)-1,2*qy/(H-1)-1]]]],device="cuda",dtype=torch.float32)
            for start in range(135,201,6):
                own=list(range(start,min(start+6,201)))
                entries=[(anchor_cam,135)]
                if start>135: entries.append((camera,start-1))
                for frame in own:
                    if (camera,frame) not in entries:entries.append((camera,frame))
                clip=f"{camera}_{start:06d}-{own[-1]:06d}"
                wall=time.perf_counter()
                cpu=torch.stack([read_image(c,f) for c,f in entries]).unsqueeze(0)
                read_seconds=time.perf_counter()-wall
                t=time.perf_counter();imgs=cpu.cuda();sync();transfer=time.perf_counter()-t
                torch.cuda.reset_peak_memory_stats();sync()
                t=time.perf_counter()
                out=model(imgs,query_frame_idx=0)
                sync();end=time.perf_counter()
                raw=out["tracks_pix_norm"][0].permute(0,3,1,2)
                uv=torch.nn.functional.grid_sample(raw,grid.expand(len(entries),-1,-1,-1),mode="bilinear",align_corners=True)[:,:,0,0]
                vis=torch.nn.functional.grid_sample(out["visibility_logits"][0].unsqueeze(1),grid.expand(len(entries),-1,-1,-1),mode="bilinear",align_corners=True)[:,0,0,0]
                uv=(uv*(0.5*math.hypot(W,H))+torch.tensor([(W-1)/2,(H-1)/2],device="cuda")).cpu().numpy()
                vis=vis.cpu().numpy()
                peak=torch.cuda.max_memory_allocated()/1024**3
                timing={"clip_id":clip,"camera":camera,"frames":[f for c,f in entries],
                        "load_seconds":load_seconds if first else 0.0,
                        "read_seconds":read_seconds,"transfer_seconds":transfer,
                        "feature_seconds":marks["feature_end"]-t,
                        "joint_seconds":marks["joint_end"]-marks["feature_end"],
                        "head_seconds":end-marks["joint_end"],"total_seconds":end-t,
                        "peak_gpu_gib":peak,"entries":[{"camera":c,"frame":f} for c,f in entries]}
                first=False;timings.append(timing)
                for j,(c,f) in enumerate(entries):
                    b=CROPS[c]
                    x=(float(uv[j,0])+0.5)*(b[2]-b[0])/W-0.5+b[0]
                    y=(float(uv[j,1])+0.5)*(b[3]-b[1])/H-0.5+b[1]
                    if not all(math.isfinite(v) for v in [x,y,float(vis[j])]): raise ValueError("模型输出非有限")
                    key=(c,f)
                    row={"camera":c,"frame":f,"x_top":x,"y_top":y,"visibility_logit":float(vis[j]),
                         "clip_id":clip,"reference_frame":135,"reference_camera":anchor_cam,
                         "role":"output" if c==camera and f in own else "audit",
                         "overlap_delta_px":math.hypot(x-previous[key][0],y-previous[key][1]) if key in previous else None}
                    records.append(row)
                    if row["role"]=="output":previous[key]=(x,y)
                del out,raw,uv,vis,imgs,cpu
                gc.collect()
                with (ROOT/"tmp"/"raw_predictions.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps({"timing":timing,"rows":records[-len(entries):]},ensure_ascii=False)+"\n")
                print(json.dumps({"event":"clip","clip":clip,"seconds":timing["total_seconds"],"peak_gpu_gib":peak}),flush=True)
    handle.remove()
    save_json(ROOT/"tmp"/"raw_complete.json",{"records":records,"timings":timings,
             "processing_wall_seconds":time.perf_counter()-started,"model_load_seconds":load_seconds})
    print(json.dumps({"event":"completed","windows":len(timings),"seconds":time.perf_counter()-started}),flush=True)
if __name__=="__main__":main()
