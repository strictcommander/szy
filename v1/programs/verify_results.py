#!/usr/bin/env python3
"""核对交付数量、表格坐标、红点范围及未识别图片字节一致性。"""
import os,json,math,hashlib,time,sys
from pathlib import Path
import numpy as np
from PIL import Image
from openpyxl import load_workbook
ROOT=Path(os.environ.get("MOSE3_TASK_ROOT",Path(__file__).resolve().parents[1]))
def main():
    started=time.perf_counter();checks=0
    d=json.loads((ROOT/"tmp"/"measurements.json").read_text());obs=d["observations"];cams=d["metadata"]["cameras"]
    book=ROOT/"results"/"frame_000135-frame_000200_识别结果.xlsx"
    wb=load_workbook(book,data_only=True,read_only=False);detail=wb["坐标明细"];summary=wb["识别总览"]
    def require(condition,message):
        nonlocal checks
        if not condition:raise AssertionError(message)
        checks+=1
    require(len(obs)==264 and len({(o["camera"],o["frame"]) for o in obs})==264,"观测数和唯一性")
    require(wb.sheetnames==["识别总览","坐标明细","处理耗时"],"工作表")
    index={(o["camera"],o["frame"]):o for o in obs}
    expected={book}
    original_bytes=0
    for frame in range(135,201):
        plot=ROOT/"results"/f"frame_{frame:06d}_四视角.png";expected.add(plot)
        with Image.open(plot) as im:require(im.size==(1696,1916),"四视角图尺寸")
        for camera in cams:
            o=index[camera,frame];row=2+(frame-135)*4+cams.index(camera)
            require(detail.cell(row,1).value==camera and detail.cell(row,2).value==frame,"明细映射")
            status="识别到" if o["identified"] else "未识别到"
            cell=summary.cell(frame-135+6,cams.index(camera)+2)
            require(cell.value==status+"\n"+o["center_confidence"],"主表状态确定度")
            expected_fill="176F42" if o["identified"] else "F8D7DA"
            require(cell.fill.fgColor.rgb[-6:]==expected_fill,"主表颜色")
            suffix=".png" if o["identified"] else ".bmp"
            p=ROOT/"results"/"原图标记"/camera/f"frame_{frame:06d}{suffix}";expected.add(p)
            require(p.exists(),"原图结果缺失")
            if not o["identified"]:
                with Path(o["source"]).open("rb") as f:a=hashlib.file_digest(f,"sha256").hexdigest()
                with p.open("rb") as f:b=hashlib.file_digest(f,"sha256").hexdigest()
                require(a==b,"未识别原图字节变化")
                require(detail.cell(row,6).value is None and detail.cell(row,7).value is None,"未识别坐标应为空")
            else:
                x,y=o["x_top"],o["y_top"]
                require(math.isclose(detail.cell(row,6).value,x,abs_tol=1e-9) and math.isclose(detail.cell(row,7).value,2999-y,abs_tol=1e-9),"左下坐标转换")
                with Image.open(o["source"]) as im:src=np.asarray(im)
                with Image.open(p) as im:
                    require(im.mode=="RGB" and im.size==(4096,3000),"标记原图尺寸/颜色")
                    marked=np.asarray(im)
                different=np.any(marked!=src[:,:,None],axis=2);ys,xs=np.where(different)
                require(len(xs)>0,"缺少红点")
                require(np.all(marked[ys,xs]==[255,0,0]),"原图出现非红点修改")
                require(max(np.abs(xs-x))<=7 and max(np.abs(ys-y))<=7,"红点位置或半径错误")
            original_bytes+=p.stat().st_size
    actual={p for p in (ROOT/"results").rglob("*") if p.is_file()}
    require(actual==expected and len(actual)==331,"结果文件数或混入中间文件")
    prod=[t for t in d["timings"] if t.get("purpose","production")!="diagnostic"]
    require(sum(t["load_seconds"]>0 for t in prod)==1,"正式模型不是只加载一次")
    for t in prod:require(math.isclose(t["feature_seconds"]+t["joint_seconds"]+t["head_seconds"],t["total_seconds"],abs_tol=1e-8),"阶段计时和总计不等")
    output={"passed":checks,"failed":0,"files":len(actual),"four_view_images":66,"original_images":264,
            "identified":sum(o["identified"] for o in obs),"center_confirmed":sum(o["center_confidence"]=="可确认" for o in obs),
            "result_bytes":sum(p.stat().st_size for p in actual),"validation_seconds":time.perf_counter()-started}
    if "--record" in sys.argv:
        wb["处理耗时"].cell(10,2,output["validation_seconds"])
        wb.save(book)
        d["metadata"]["validation_seconds"]=output["validation_seconds"]
        d["metadata"]["render_seconds"]=wb["处理耗时"].cell(11,2).value
        (ROOT/"tmp"/"measurements.json").write_text(json.dumps(d,ensure_ascii=False,indent=2))
        (ROOT/"tmp"/"delivery_validation.json").write_text(json.dumps(output,ensure_ascii=False,indent=2))
    print(json.dumps(output,ensure_ascii=False))
if __name__=="__main__":main()
