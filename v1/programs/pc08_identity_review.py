#!/usr/bin/env python3
"""只读生成 PC08 模型输出审查联系图；人工结论单独保存，不修改原图或模型输出。"""
import argparse,base64,io,json,math
from pathlib import Path
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
STATE=ROOT/"tmp/extension_sequence"
OUT=ROOT/"tmp/extension_review/pc08_identity"
CAMS=("BC-PC08-C0","BC-PC08-C1")
def all_rows():
    rows={}
    for p in sorted(STATE.glob("job_*.json")):
        blob=p.read_bytes();d=json.loads(blob)
        for o in d.get("observations",[]):
            if o["camera"] not in CAMS:continue
            key=(o["camera"],o["frame"])
            if key in rows:raise ValueError("相同相机帧出现重复正式记录")
            rows[key]=dict(o,job_file=str(p.relative_to(ROOT)))
    return rows
def reviewed_keys():
    keys=set()
    if OUT.exists():
        for p in OUT.glob("batch_*.json"):
            for o in json.loads(p.read_text())["records"]:
                key=(o["camera"],o["frame"])
                if key in keys:raise ValueError("人工审查记录重复")
                keys.add(key)
    return keys
def status():
    rows=all_rows();reviewed=reviewed_keys()
    out={}
    for cam in CAMS:
        group=[r for (c,f),r in rows.items() if c==cam]
        out[cam]={"total":len(group),"identified_true":[r["frame"] for r in group if r["identified"]],"pending_true":[r["frame"] for r in group if r["identified"] and (cam,r["frame"]) not in reviewed],"false":[r["frame"] for r in group if not r["identified"]]}
    print(json.dumps(out))
def render(cam,frames):
    rows=all_rows();tw=760;th=510;cols=3
    canvas=Image.new("RGB",(cols*tw,math.ceil(len(frames)/cols)*th),"white");draw=ImageDraw.Draw(canvas)
    for i,f in enumerate(frames):
        o=rows[(cam,f)];src=ROOT/"inputs"/cam/f"frame_{f:06d}.bmp"
        if not src.is_file():raise FileNotFoundError(str(src))
        im=Image.open(src).convert("RGB")
        if im.size!=(4096,3000):raise ValueError("原图尺寸不符")
        x,y=float(o["raw_x_top"]),float(o["raw_y_top"])
        tx=(i%cols)*tw;ty=(i//cols)*th
        draw.text((tx+6,ty+5),f"{cam} frame {f} identified={o['identified']}",fill="black")
        draw.text((tx+6,ty+23),f"RAW ({x:.2f}, {y:.2f})  {Path(o['job_file']).name}",fill="black")
        # 大图保留机翼和尾翼关系，小图显示原始预测附近；标记只用于审查显示。
        left=max(0,min(4096-2400,round(x)-1200));top=max(0,min(3000-2100,round(y)-1050))
        panel=im.crop((left,top,left+2400,top+2100)).resize((500,438))
        canvas.paste(panel,(tx,ty+60));cx=tx+(x-left)*500/2400;cy=ty+60+(y-top)*438/2100
        draw.ellipse((cx-9,cy-9,cx+9,cy+9),outline="cyan",width=2)
        size=180;left2=max(0,min(4096-size,round(x)-size//2));top2=max(0,min(3000-size,round(y)-size//2))
        detail=im.crop((left2,top2,left2+size,top2+size)).resize((250,250))
        canvas.paste(detail,(tx+505,ty+90));cx=tx+505+(x-left2)*250/size;cy=ty+90+(y-top2)*250/size
        draw.ellipse((cx-10,cy-10,cx+10,cy+10),outline="red",width=2)
        draw.text((tx+510,ty+355),"circle = raw MoSE3 point",fill="black")
    b=io.BytesIO();canvas.save(b,format="JPEG",quality=78);print(base64.b64encode(b.getvalue()).decode())
def record(batch,cam,confirmed,wrong,uncertain):
    if not batch.isdigit():raise ValueError("批次名只能是数字")
    rows=all_rows();existing=reviewed_keys();records=[]
    for state,frames in (("confirmed_same_marker",confirmed),("wrong_object",wrong),("cannot_determine",uncertain)):
        for f in frames:
            key=(cam,f)
            if key in existing:raise ValueError("禁止重复人工审查记录")
            o=rows[key]
            if not o["identified"]:raise ValueError("本结论文件只审查 identified=True；不把 False 改成 True")
            records.append({k:o[k] for k in ("camera","frame","raw_x_top","raw_y_top","identified","job_file")}|{"status":state})
    if len({(r["camera"],r["frame"]) for r in records})!=len(records):raise ValueError("同批结论有重复")
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/f"batch_{batch}.json"
    payload={"method":"人工逐帧查看原图上下文及原始 MoSE3 坐标附近，身份审查不评定圆心精度","records":records,"confirmed_frames_by_camera":{cam:confirmed},"wrong_object_frames_by_camera":{cam:wrong},"cannot_determine_frames_by_camera":{cam:uncertain},"temporary_image_files":[]}
    with p.open("x",encoding="utf-8") as out:json.dump(payload,out,ensure_ascii=False,indent=2)
    print(json.dumps({"path":str(p),"records":len(records)}))
def ints(s):return [] if not s else [int(x) for x in s.split(",")]
p=argparse.ArgumentParser();p.add_argument("action",choices=("status","render","record"));p.add_argument("--camera",choices=CAMS);p.add_argument("--frames",default="");p.add_argument("--batch");p.add_argument("--confirmed",default="");p.add_argument("--wrong",default="");p.add_argument("--uncertain",default="")
a=p.parse_args()
if a.action=="status":status()
elif a.action=="render":render(a.camera,ints(a.frames))
else:record(a.batch,a.camera,ints(a.confirmed),ints(a.wrong),ints(a.uncertain))
