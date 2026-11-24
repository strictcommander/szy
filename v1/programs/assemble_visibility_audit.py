#!/usr/bin/env python3
"""汇总实际逐帧审核来源；不从抽样推断未审核帧。"""
from pathlib import Path
import json,argparse
ROOT=Path(__file__).resolve().parents[1]
CAMS=["BC-PC01-C0","BC-PC01-C1","BC-PC08-C0","BC-PC08-C1"]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--final",action="store_true");a=ap.parse_args()
    items={}
    for name in ["extension_visibility_audit_crossview.json","extension_visibility_audit_pc08middle.json","extension_visibility_audit_pc08_failures.json","extension_visibility_audit_pc08_pending.json","extension_visibility_audit_pc08c1_extra.json"]:
        p=ROOT/"tmp"/name
        if not p.exists():continue
        d=json.loads(p.read_text())
        for cam,spans in d["cameras"].items():
            for sp in spans:
                for f in range(sp["start"],sp["end"]+1):
                    k=cam,f
                    value=dict(visibility=sp["visibility"],reason=sp["reason"],review_source=name)
                    if k in items and items[k]["visibility"]!=value["visibility"]:raise ValueError(f"可见性审核冲突：{k}")
                    items[k]=value
    for p in (ROOT/"tmp").glob("extension_identity_audit_*.json"):
        for row in json.loads(p.read_text())["observations"]:
            if row["identity"]!="correct":continue
            k=row["camera"],row["frame"]
            if k in items and items[k]["visibility"]=="not_visible":raise ValueError(f"身份审核与不可见结论冲突：{k}")
            if k not in items:items[k]=dict(visibility="visible",reason="逐帧原图检查模型点身份，确认为同一右主翼白点；不据此认定圆心精确",review_source=p.name)
    result=dict(cameras={c:[] for c in CAMS},method="仅合并实际逐帧审核和逐帧模型点身份检查，没有插值或区间外推")
    missing={}
    for cam in CAMS:
        missing[cam]=[]
        for f in range(201,871):
            k=cam,f
            if k not in items:missing[cam].append(f);continue
            v=items[k];spans=result["cameras"][cam]
            if spans and spans[-1]["end"]==f-1 and all(spans[-1][x]==v[x] for x in v):spans[-1]["end"]=f
            else:spans.append(dict(start=f,end=f,**v))
    if a.final and any(missing.values()):raise ValueError("仍有未审核图像："+str({k:len(v) for k,v in missing.items()}))
    p=ROOT/"tmp/extension_visibility_audit.json";tmp=p.with_suffix(".writing")
    tmp.write_text(json.dumps(result,ensure_ascii=False),encoding="utf-8");tmp.replace(p)
    print(json.dumps(dict(reviewed=len(items),missing={k:len(v) for k,v in missing.items()}),ensure_ascii=False))
if __name__=="__main__":main()
