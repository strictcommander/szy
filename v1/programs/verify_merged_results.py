#!/usr/bin/env python3
"""只读核验本轮导出的图片、最终清单和工作簿；日志只写任务tmp。"""
from __future__ import annotations
import argparse, concurrent.futures, io, json, math, os, sys, time
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
from PIL import Image
from openpyxl import load_workbook

ROOT=Path(os.environ.get("MOSE3_TASK_ROOT",Path(__file__).resolve().parents[1])).resolve()
VERSION=2

def ensure(condition,message):
    if not condition:raise ValueError(message)

def signature(path):
    ensure(path.is_file() and not path.is_symlink(),f"缺少普通文件或遇到符号链接：{path}")
    s=path.stat()
    return [s.st_size,s.st_mtime_ns]

def same_file_record(record):
    # 历史日志含第三项inode；复用只核对大小和修改时间。
    return signature(Path(record["path"]))==record["signature"][:2]

def compare_files(source,destination):
    # 直接流式比较字节，不建立或核对摘要值。
    first=signature(source);second=signature(destination)
    ensure(first[0]==second[0],f"未识别BMP大小不同：{destination}")
    with source.open("rb") as left,destination.open("rb") as right:
        while True:
            a=left.read(1024*1024);b=right.read(1024*1024)
            ensure(a==b,f"未识别BMP与源文件字节不同：{destination}")
            if not a:break
    ensure(first==signature(source) and second==signature(destination),"字节比较期间文件变化")
    return (dict(path=str(source),signature=first,bytes=first[0]),
            dict(path=str(destination),signature=second,bytes=second[0]))

def read_stable(path):
    before=signature(path);blob=path.read_bytes()
    ensure(before==signature(path),f"核验期间文件发生变化：{path}")
    return blob,dict(path=str(path),signature=before,bytes=len(blob))

def decode(blob,fmt,size=None,mode=None):
    with Image.open(io.BytesIO(blob)) as im:
        ensure(im.format==fmt,f"格式不是{fmt}")
        im.load()
        if size:ensure(im.size==tuple(size),f"尺寸错误：{im.size}")
        if mode:ensure(im.mode==mode,f"图像模式错误：{im.mode}")
        return im.copy()

def frame_snapshot(rows,width,height):
    fields=("camera","frame","source","identified","x_top","y_top","display_center_top")
    body={"size":[width,height],"rows":[{k:o.get(k) for k in fields} for o in rows]}
    return body

def paths_for(row,result_root):
    directory=result_root/"原图标记"/row["camera"]
    stem=f"frame_{row['frame']:06d}"
    ext=".png" if row["identified"] else ".bmp"
    return directory/(stem+ext),directory/(stem+(".bmp" if ext==".png" else ".png"))

def check_red_dot(source,marked,x,y):
    """检查实际差异及几何约束，不重新调用绘图算法构造期望图。"""
    height,width=source.shape[:2]
    ensure(math.isfinite(x) and math.isfinite(y) and 0<=x<=width-1 and 0<=y<=height-1,"模型点不在原图")
    changed=np.any(source!=marked,axis=2)
    yy,xx=np.nonzero(changed)
    ensure(len(xx)>0,"识别图没有红点")
    ensure(np.all(marked[changed]==np.array([255,0,0],dtype=np.uint8)),"存在非红色的像素改动")
    # 渲染器半径为6；整数栅格与浮点中心的边界偏差最多约2像素。
    ensure(np.all((xx-x)**2+(yy-y)**2<=8**2),"红色改动超出模型点附近")
    bounds=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]
    if 7<=x<width-7 and 7<=y<height-7:
        ensure(bounds[2]-bounds[0]==12 and bounds[3]-bounds[1]==12,"红点直径不符")
        ensure(abs((bounds[0]+bounds[2])/2-x)<=1 and abs((bounds[1]+bounds[3])/2-y)<=1,"红点中心与模型坐标不符")
    # 中心内圈必须被填满，防止只有零散红像素也通过范围检查。
    l=max(0,math.ceil(x-4.5));r=min(width-1,math.floor(x+4.5))
    t=max(0,math.ceil(y-4.5));b=min(height-1,math.floor(y+4.5))
    gy,gx=np.mgrid[t:b+1,l:r+1]
    core=(gx-x)**2+(gy-y)**2<=4.5**2
    ensure(np.all(marked[t:b+1,l:r+1][core]==[255,0,0]),"红点内部存在未填充像素")
    return {"changed_pixels":len(xx),"changed_bbox_top":bounds,
            "max_changed_distance_px":float(np.sqrt(np.max((xx-x)**2+(yy-y)**2)))}

def verify_frame(payload):
    frame,rows,width,height,result_root,input_root=payload
    started=time.perf_counter();result_root=Path(result_root);input_root=Path(input_root)
    files=[];sources=[];marked_count=0
    for o in rows:
        source=Path(o["source"])
        ensure(source==input_root/o["camera"]/f"frame_{frame:06d}.bmp","源路径不符合相机和帧号")
        destination,other=paths_for(o,result_root)
        ensure(not other.exists() and not other.is_symlink(),f"同帧存在另一输出格式：{other}")
        if o["identified"]:
            source_bytes,source_record=read_stable(source)
            output_bytes,output_record=read_stable(destination)
            ensure(o["x_top"]==o.get("raw_x_top",o["x_top"]) and o["y_top"]==o.get("raw_y_top",o["y_top"]),"有效坐标与原始模型输出不同")
            src=decode(source_bytes,"BMP",(width,height),"L")
            dst=decode(output_bytes,"PNG",(width,height),"RGB")
            output_record.update(check_red_dot(np.asarray(src.convert("RGB")),np.asarray(dst),float(o["x_top"]),float(o["y_top"])))
            marked_count+=1
        else:
            source_record,output_record=compare_files(source,destination)
            with Image.open(destination) as im:
                ensure(im.format=="BMP" and im.size==(width,height) and im.mode=="L","未识别BMP图像属性错误")
                im.load()
        output_record["camera"]=o["camera"];output_record["identified"]=o["identified"]
        files.append(output_record);sources.append(source_record)
    four=result_root/"四视角图"/f"frame_{frame:06d}_四视角.png"
    blob,record=read_stable(four)
    decode(blob,"PNG",(1696,1916),"RGB")
    files.append(record)
    return {"version":VERSION,"status":"passed","frame":frame,
            "observation_snapshot":frame_snapshot(rows,width,height),"files":files,"sources":sources,
            "marked_originals":marked_count,"unchanged_bmps":len(rows)-marked_count,
            "check_seconds":time.perf_counter()-started,
            "embedded_text":"程序核对文件名和图像尺寸；图内标题及标签另作人工抽查"}

def select_frames(spec,available):
    selected=[]
    for part in spec.split(","):
        pieces=part.strip().split(":")
        if len(pieces)==1:selected.append(int(pieces[0]))
        elif len(pieces)==2:
            a,b=map(int,pieces);ensure(a<=b,"帧范围倒置");selected.extend(range(a,b+1))
        else:raise ValueError("帧范围格式错误")
    selected=sorted(set(selected))
    ensure(selected and set(selected)<=set(available),"帧范围不属于输入metadata")
    return selected

def same_value(actual,expected,label):
    if isinstance(expected,(int,float)) and not isinstance(expected,bool):
        ensure(isinstance(actual,(int,float)) and math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-9),f"工作簿数值不符：{label}")
    else:ensure(actual==expected,f"工作簿内容不符：{label}")

def distance(o):
    a=o.get("verification_distance_px");b=o.get("drift_px")
    if a is not None and b is not None:ensure(a==b,"图像中心距离字段冲突")
    return a if a is not None else b

def verify_workbook(path,data,index):
    """直接读取保存后的单元格，对照输入记录与独立求和。"""
    frames=data["metadata"]["frames"];cams=data["metadata"]["cameras"];height=data["metadata"]["height"]
    book=load_workbook(path,read_only=False,data_only=False)
    try:
        ensure(book.sheetnames==["识别总览","坐标明细","处理耗时"],"工作簿页签不符")
        summary,detail,timing=[book[n] for n in book.sheetnames]
        ensure(summary.max_row==len(frames)+5 and detail.max_row==len(frames)*4+1,"工作簿行数不符")
        ensure(detail.max_column==22,"坐标明细列数不符")
        ensure(summary.freeze_panes=="B6" and detail.freeze_panes=="C2","冻结位置不符")
        row_number=2
        for i,frame in enumerate(frames,6):
            same_value(summary.cell(i,1).value,f"frame_{frame:06d}.bmp","总览帧号")
            for j,cam in enumerate(cams,2):
                o=index[cam,frame];found=o["identified"];state="识别到" if found else "未识别到"
                text=state+"\n"+o["center_confidence"];d=distance(o)
                if found and d is not None:text+=f"\nd={d:.2f} px"
                cell=summary.cell(i,j);same_value(cell.value,text,f"总览{cam}:{frame}")
                ensure(cell.fill.fgColor.type=="rgb" and cell.fill.fgColor.rgb[-6:]==("176F42" if found else "F8D7DA"),"总览状态底色错误")
                center=o.get("ellipse_center_top");axes=o.get("ellipse_axes_px")
                rawx=o.get("raw_x_top",o["x_top"]);rawy=o.get("raw_y_top",o["y_top"])
                expected=[cam,frame,f"frame_{frame:06d}.bmp",state,o["center_confidence"],
                    o["x_top"] if found else None,height-1-o["y_top"] if found else None,d,o["reason"],
                    o.get("visibility_logit"),o["reference_frame"],o["clip_id"],
                    rawx,None if rawy is None else height-1-rawy,
                    None if center is None else center[0],None if center is None else height-1-center[1],
                    None if axes is None else axes[0],None if axes is None else axes[1],
                    o.get("ellipse_residual"),o.get("overlap_delta_px"),
                    None if o.get("timestamp") is None else str(o["timestamp"]),
                    o.get(data["metadata"].get("time_field","time_seconds_since_frame135"))]
                for c,value in enumerate(expected,1):same_value(detail.cell(row_number,c).value,value,f"明细{row_number}:{c}")
                row_number+=1
        rows=list(timing.iter_rows(values_only=True))
        headers=[i for i,row in enumerate(rows) if row[0]=="统计范围" and row[1]=="用途"]
        ensure(len(headers)==1,"耗时表头不唯一")
        table=rows[headers[0]+1:]
        ensure(len(table)==len(data["timings"]),"耗时作业行数不符")
        for actual,t in zip(table,data["timings"]):
            expected={0:t.get("scope","输入记录所载批次"),1:"诊断" if t.get("purpose")=="diagnostic" else "正式",
                2:t["clip_id"],3:t["camera"],5:len(t["frames"]),6:t["load_seconds"],7:t["feature_seconds"],
                8:t["joint_seconds"],9:t["head_seconds"],10:t["total_seconds"]}
            for c,value in expected.items():same_value(actual[c],value,f"耗时{t['clip_id']}:{c}")
        formal=[t for t in data["timings"] if t.get("purpose","formal") in ("formal","production")]
        diagnostic=[t for t in data["timings"] if t.get("purpose")=="diagnostic"]
        aggregate={"全报告正式前向合计（s）":sum(t["total_seconds"] for t in formal),
            "全报告诊断前向合计（s）":sum(t["total_seconds"] for t in diagnostic),
            "正式特征合计（s）":sum(t["feature_seconds"] for t in formal),
            "正式联合合计（s）":sum(t["joint_seconds"] for t in formal),
            "正式输出头合计（s）":sum(t["head_seconds"] for t in formal),
            "每图像组摊销（s）":sum(t["total_seconds"] for t in formal)/len(frames)}
        for label,value in aggregate.items():
            matches=[row[2] for row in rows if row[0]==label]
            ensure(len(matches)==1,f"耗时合计标签不唯一：{label}");same_value(matches[0],value,label)
        ensure(not any(cell.data_type in ("e","f") for sheet in book for row in sheet for cell in row),"静态工作簿存在公式或错误单元格")
        return {"detail_rows":len(index),"summary_rows":len(frames),"timing_rows":len(data["timings"])}
    finally:book.close()

def final_inventory(data,index,records,results,logdir,token):
    import csv
    from export_results_csv import build
    frames=data["metadata"]["frames"];cameras=data["metadata"]["cameras"]
    ensure(frames==list(range(135,871)) and len(index)==2944,"最终清单必须覆盖135–870全部2944条")
    prefix=f"frame_{frames[0]:06d}-frame_{frames[-1]:06d}"
    tables=build(data);expected=set();csv_records=[];content={}
    for name,(header,rows) in tables.items():
        path=results/f"{prefix}_{name}.csv"
        blob,record=read_stable(path)
        ensure(blob.startswith(b"\xef\xbb\xbf"),"CSV缺少UTF-8 BOM")
        actual_rows=list(csv.reader(io.StringIO(blob.decode("utf-8-sig"),newline="")))
        expected_rows=[header]+[["" if x is None else str(x) for x in row] for row in rows]
        ensure(actual_rows==expected_rows,f"CSV内容不符：{name}")
        content[name]={"rows":len(rows),"columns":len(header)}
        expected.add(path);csv_records.append(record)
    for f in frames:
        expected.add(results/"四视角图"/f"frame_{f:06d}_四视角.png")
        expected.update(paths_for(index[c,f],results)[0] for c in cameras)
    actual={p for p in results.rglob("*") if p.is_file() or p.is_symlink()}
    ensure(actual==expected,f"最终文件清单不符，缺失={sorted(str(p) for p in expected-actual)[:8]}，额外={sorted(str(p) for p in actual-expected)[:8]}")
    ensure(len(actual)==3683,"最终文件数不是3683")
    file_records=[r for f in frames for r in records[f]["files"]]+csv_records
    ensure({r["path"] for r in file_records}=={str(p) for p in expected},"核验记录未覆盖最终文件")
    target=logdir/f"inventory_{token}.jsonl"
    with target.open("x",encoding="utf-8") as stream:
        for r in sorted(file_records,key=lambda x:x["path"]):
            ensure(same_file_record(r),"最终清单阶段文件发生变化")
            stream.write(json.dumps({k:v for k,v in r.items() if k!="sha256"},ensure_ascii=False)+"\n")
    return {"files":len(actual),"inventory":str(target),"csv":content}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--frames",required=True)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--final",action="store_true")
    args=parser.parse_args()
    ensure(1<=args.workers<=4,"并行进程数必须为1至4")
    path=args.input if args.input.is_absolute() else ROOT/args.input
    input_bytes=path.read_bytes();data=json.loads(input_bytes);meta=data["metadata"]
    frames=select_frames(args.frames,meta["frames"]);cams=meta["cameras"]
    ensure(len(cams)==4 and len(set(cams))==4,"需要四个不同相机")
    width,height=meta["width"],meta["height"]
    ensure((width,height)==(4096,3000),"本轮源尺寸应为4096×3000")
    index={}
    for o in data["observations"]:
        key=o["camera"],o["frame"]
        ensure(key not in index and o["camera"] in cams and o["frame"] in meta["frames"],"观测重复或超范围")
        ensure(type(o["identified"]) is bool,"识别状态必须为布尔值")
        index[key]=o
    for f in frames:ensure(all((c,f) in index for c in cams),f"所选帧{f}不是完整四视角组")
    if args.final:ensure(frames==meta["frames"],"最终核验必须选择metadata全部帧")
    baseline=json.loads((ROOT/"tmp/baseline_archive/measurements_frame_000135-frame_000200.json").read_text())
    for old in baseline["observations"]:
        current=index.get((old["camera"],old["frame"]))
        if current is not None:ensure(all(current.get(k)==v for k,v in old.items() if k!="source_sha256"),"旧264条记录被修改")
    results=ROOT/"results";logdir=ROOT/"tmp/result_checks";logdir.mkdir(exist_ok=True)
    token=f"{frames[0]:06d}_{frames[-1]:06d}_{time.time_ns()}"
    journal=logdir/f"frames_{token}.jsonl";summary_path=logdir/f"summary_{token}.json"
    cache={}
    for p in sorted(logdir.glob("frames_*.jsonl")):
        blob=p.read_bytes()
        ensure(not blob or blob.endswith(b"\n"),f"旧核验日志尾行未完整发布：{p}")
        for line in blob.splitlines():
            row=json.loads(line)
            if row.get("status")=="passed" and row.get("version") in (1,VERSION):cache[row["frame"]]=row
    records={};todo=[];reused=[]
    for f in frames:
        rows=[index[c,f] for c in cams]
        old=cache.get(f)
        if old:
            if "observation_snapshot" in old:
                ensure(old["observation_snapshot"]==frame_snapshot(rows,width,height),f"已核验帧{f}的图像相关观测已改变")
            ensure(all(same_file_record(r) for r in old["files"]+old["sources"]),f"已核验帧{f}的文件已改变")
            ensure(all(not paths_for(o,results)[1].exists() for o in rows),f"已核验帧{f}出现重复格式")
            records[f]=old;reused.append(f)
        else:
            # 只传图像核验必需的字段，避免复制完整轮廓数据给每个子进程。
            small=[{k:o.get(k) for k in ("camera","frame","source","identified","x_top","y_top","raw_x_top","raw_y_top","display_center_top")} for o in rows]
            todo.append((f,small,width,height,str(results),str(ROOT/"inputs")))
    summary={"input":str(path),"selected_frames":frames,
             "reused_groups":len(reused),"new_groups":0,"passed_files":0,"failed_groups":0,"files_modified":0}
    started=time.perf_counter();error=None
    with journal.open("x",encoding="utf-8") as stream:
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures={pool.submit(verify_frame,item):item[0] for item in todo}
                for future in concurrent.futures.as_completed(futures):
                    f=futures[future]
                    try:record=future.result()
                    except Exception as exc:
                        stream.write(json.dumps({"status":"failed","frame":f,"error":str(exc)},ensure_ascii=False)+"\n")
                        stream.flush();summary["failed_groups"]+=1
                        for queued in futures:queued.cancel()
                        raise
                    stream.write(json.dumps(record,ensure_ascii=False)+"\n");stream.flush()
                    records[f]=record;summary["new_groups"]+=1
                    if summary["new_groups"]%20==0:print(json.dumps({"new_groups":summary["new_groups"],"selected_groups":len(frames),"wall_seconds":time.perf_counter()-started}),flush=True)
            ensure(len(records)==len(frames),"核验组数不足")
            summary["passed_files"]=len(records)*5
            summary["marked_originals"]=sum(r["marked_originals"] for r in records.values())
            summary["unchanged_bmps"]=sum(r["unchanged_bmps"] for r in records.values())
            if args.final:summary["final"]=final_inventory(data,index,records,results,logdir,token)
            summary["status"]="passed"
        except Exception as exc:
            summary["status"]="failed";summary["error"]=str(exc);summary["failed_checks"]=1;error=exc
        finally:
            summary["wall_seconds"]=time.perf_counter()-started
            summary["active_frame_seconds"]=sum(records[f]["check_seconds"] for f in records if f not in reused)
            summary["journal"]=str(journal)
            with summary_path.open("x",encoding="utf-8") as out:json.dump(summary,out,ensure_ascii=False,indent=2)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    if error:raise error

if __name__=="__main__":main()
