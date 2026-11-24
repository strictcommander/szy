#!/usr/bin/env python3
"""常驻GPU作业器：每个作业显式指定参考图、参考像素、固定裁图；不修改模型输出。"""
import os,sys,json,time,math,gc
from pathlib import Path
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["CUDA_MODULE_LOADING"]="LAZY"
sys.dont_write_bytecode=True
sys.path.insert(0,"/home/em/szy/MoSE3/repo")
import numpy as np
from PIL import Image
import torch
from mose3.models.mose3 import MoSE3
ROOT=Path(os.environ.get("MOSE3_TASK_ROOT",Path(__file__).resolve().parents[1]))
def save(p,data):
    tmp=p.with_suffix(p.suffix+".writing")
    with tmp.open("x",encoding="utf-8") as f:json.dump(data,f,ensure_ascii=False,indent=2)
    if p.exists():raise FileExistsError(str(p))
    tmp.rename(p)
def main():
    torch.set_num_threads(8);torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available(): raise RuntimeError("GPU不可用")
    t=time.perf_counter();model=MoSE3.from_pretrained("/home/em/szy/MoSE3/weights",strict=True).eval().cuda();torch.cuda.synchronize()
    loading=time.perf_counter()-t;marks={}
    save(ROOT/"tmp"/"extension_worker_loaded.json",{"load_seconds":loading,"gpu":torch.cuda.get_device_name(0)})
    def enc_hook(m,a,o):torch.cuda.synchronize();marks["feature_end"]=time.perf_counter()
    model.base.encoder.register_forward_hook(enc_hook)
    decode=model._decode
    def timed_decode(*a,**kw):
        o=decode(*a,**kw);torch.cuda.synchronize();marks["joint_end"]=time.perf_counter();return o
    model._decode=timed_decode
    n=0
    while True:
        p=ROOT/"tmp"/"extension_jobs"/f"{n:04d}.json"
        if not p.exists():
            if (ROOT/"tmp"/"extension_jobs"/"STOP").exists(): break
            time.sleep(0.5);continue
        job=json.loads(p.read_text());W,H=job.get("size",[518,518]);entries=job["entries"]
        if W%14 or H%14:raise ValueError("尺寸需为14倍数")
        crop0=entries[0]["crop"];anchor=job["anchor_top"]
        qx=(anchor[0]-crop0[0]+.5)*W/(crop0[2]-crop0[0])-.5
        qy=(anchor[1]-crop0[1]+.5)*H/(crop0[3]-crop0[1])-.5
        if not(0<=qx<W and 0<=qy<H):raise ValueError("参考点超出裁图")
        grid=torch.tensor([[[[2*qx/(W-1)-1,2*qy/(H-1)-1]]]],dtype=torch.float32,device="cuda")
        t0=time.perf_counter();ims=[]
        for e in entries:
            im=Image.open(ROOT/"inputs"/e["camera"]/f'frame_{e["frame"]:06d}.bmp')
            a=np.asarray(im.crop(e["crop"]).resize((W,H),Image.Resampling.LANCZOS),dtype=np.float32)/255.
            ims.append(torch.from_numpy(a).unsqueeze(0).expand(3,-1,-1).contiguous())
        cpu=torch.stack(ims).unsqueeze(0);readsec=time.perf_counter()-t0
        t0=time.perf_counter();imgs=cpu.cuda();torch.cuda.synchronize();transfer=time.perf_counter()-t0
        torch.cuda.reset_peak_memory_stats();t0=time.perf_counter()
        with torch.inference_mode():
            out=model(imgs,query_frame_idx=0);torch.cuda.synchronize();t1=time.perf_counter()
            uv=torch.nn.functional.grid_sample(out["tracks_pix_norm"][0].permute(0,3,1,2),grid.expand(len(entries),-1,-1,-1),align_corners=True)[:,:,0,0]
            vv=torch.nn.functional.grid_sample(out["visibility_logits"][0].unsqueeze(1),grid.expand(len(entries),-1,-1,-1),align_corners=True)[:,0,0,0]
            uv=(uv*(.5*math.hypot(W,H))+torch.tensor([(W-1)/2,(H-1)/2],device="cuda")).cpu().numpy();vv=vv.cpu().numpy()
        rows=[]
        for e,u,v in zip(entries,uv,vv):
            b=e["crop"];x=(float(u[0])+.5)*(b[2]-b[0])/W-.5+b[0];y=(float(u[1])+.5)*(b[3]-b[1])/H-.5+b[1]
            if not all(math.isfinite(z) for z in [x,y,float(v)]):raise ValueError("非有限输出")
            rows.append(dict(e,x_top=x,y_top=y,visibility_logit=float(v)))
        timing={"clip_id":job["clip_id"],"camera":job["camera"],"frames":[e["frame"] for e in entries],
                "load_seconds":loading if n==0 else 0,"feature_seconds":marks["feature_end"]-t0,
                "joint_seconds":marks["joint_end"]-marks["feature_end"],
                "head_seconds":t1-marks["joint_end"],"total_seconds":t1-t0,
                "read_seconds":readsec,"transfer_seconds":transfer,"peak_gpu_gib":torch.cuda.max_memory_allocated()/1024**3}
        save(ROOT/"tmp"/"extension_jobs"/f"{n:04d}_done.json",{"job":job,"rows":rows,"timing":timing})
        print(json.dumps(timing),flush=True)
        del out,uv,vv,imgs,cpu,ims;gc.collect();n+=1
    save(ROOT/"tmp"/"extension_worker_finished.json",{"extension_jobs":n})
if __name__=="__main__":main()
