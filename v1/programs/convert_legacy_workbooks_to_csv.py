#!/usr/bin/env python3
"""将本次任务的两个旧工作簿逐表导出为 UTF-8 BOM CSV，保留原簿备份。"""
from pathlib import Path
import csv,json,posixpath,re,zipfile,xml.etree.ElementTree as ET
ROOT=Path("/home/em/szy/v1")
COMPARE=Path("/home/em/szy/v1/tests/accuracy_frame_000135-frame_000200_20261119")
JOBS=[
 (ROOT/"results/frame_000135-frame_000200_识别结果.xlsx",
  ROOT/"tmp/baseline_archive/csv_frame_000135-frame_000200",
  ROOT/"tmp/baseline_archive/frame_000135-frame_000200_识别结果.xlsx"),
 (COMPARE/"results/frame_000135-frame_000200_圆心量化与优化对比.xlsx",
  COMPARE/"results",
  COMPARE/"programs/archive_spreadsheets/frame_000135-frame_000200_圆心量化与优化对比.xlsx")
]
NS={"s":"http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r":"http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
REPORT=ROOT/"programs/legacy_csv_conversion_report.json"
def cell_index(address):
    m=re.fullmatch(r"([A-Z]+)([1-9][0-9]*)",address)
    if not m:raise ValueError("不支持的单元格地址："+address)
    column=0
    for c in m[1]:column=column*26+ord(c)-64
    return int(m[2]),column
def rich_text(element):
    # 保留正文及富文本各段，不把注音信息重复写入正文。
    return "".join(x.text or "" for x in element.findall("s:t",NS)+element.findall("s:r/s:t",NS))
def extract(source):
    tables=[]
    with zipfile.ZipFile(source) as z:
        wb=ET.fromstring(z.read("xl/workbook.xml"))
        rels={x.attrib["Id"]:x.attrib["Target"] for x in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        shared=[]
        if "xl/sharedStrings.xml" in z.namelist():
            shared=[rich_text(x) for x in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        if any("comment" in n.lower() for n in z.namelist()):
            raise ValueError("存在单元格批注，需先明确保存方式："+str(source))
        for sheet in wb.find("s:sheets",NS):
            target=rels[sheet.attrib["{"+NS["r"]+"}id"]]
            member=target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl",target))
            if not member.startswith("xl/worksheets/"):raise ValueError("工作表路径越界")
            xml=ET.fromstring(z.read(member));dimension=xml.find("s:dimension",NS)
            rows=columns=0
            if dimension is not None:
                for endpoint in dimension.attrib["ref"].split(":"):
                    r,c=cell_index(endpoint);rows=max(rows,r);columns=max(columns,c)
            values={};formula_count=0
            for cell in xml.findall("s:sheetData/s:row/s:c",NS):
                r,c=cell_index(cell.attrib["r"]);rows=max(rows,r);columns=max(columns,c)
                if (r,c) in values:raise ValueError("同一单元格重复")
                kind=cell.attrib.get("t","n");value=cell.find("s:v",NS);formula=cell.find("s:f",NS)
                if formula is not None:
                    formula_count+=1
                    if value is None or value.text is None:
                        raise ValueError("公式无缓存："+sheet.attrib["name"]+"!"+cell.attrib["r"])
                if kind=="inlineStr":
                    inline=cell.find("s:is",NS);text="" if inline is None else rich_text(inline)
                elif value is None or value.text is None:text=""
                elif kind=="s":text=shared[int(value.text)]
                elif kind=="b":
                    if value.text not in ("0","1"):raise ValueError("不支持的布尔值")
                    text="TRUE" if value.text=="1" else "FALSE"
                elif kind in ("n","str","e","d"):text=value.text
                else:raise ValueError("不支持的单元格类型："+kind)
                values[(r,c)]=text
            matrix=[[values.get((r,c),"") for c in range(1,columns+1)] for r in range(1,rows+1)]
            tables.append({"sheet":sheet.attrib["name"],"rows":rows,"columns":columns,"formula_count":formula_count,
                           "nonempty_cells":sum(v!="" for v in values.values()),"matrix":matrix})
    return tables
def main():
    plans=[]
    if REPORT.exists():raise FileExistsError(str(REPORT))
    for source,output_dir,archive in JOBS:
        # 只允许明确列出的两个源文件，并禁止链接或已有目标。
        allowed=ROOT if source.is_relative_to(ROOT) else COMPARE
        for path in (source,output_dir,archive):
            if not path.resolve().is_relative_to(allowed.resolve()):raise ValueError("路径越界："+str(path))
        if source.is_symlink():raise ValueError("源文件不能是符号链接")
        if not source.is_file():raise FileNotFoundError(str(source))
        if archive.exists():raise FileExistsError(str(archive))
        tables=extract(source)
        for table in tables:
            name=source.stem+"__"+table["sheet"]+".csv"
            if "/" in name or "\\" in name:raise ValueError("CSV 文件名不合法")
            table["csv"]=output_dir/name
            if table["csv"].exists():raise FileExistsError(str(table["csv"]))
        plans.append((source,output_dir,archive,tables))
    # 先写出并逐单元格验证全部 CSV；任何失败都会中止，不移动原簿。
    checks=[]
    for source,output_dir,archive,tables in plans:
        output_dir.mkdir(parents=True,exist_ok=True)
        for table in tables:
            out=table["csv"]
            with out.open("x",encoding="utf-8-sig",newline="") as f:
                csv.writer(f,lineterminator="\r\n").writerows(table["matrix"])
            with out.open(encoding="utf-8-sig",newline="") as f:actual=list(csv.reader(f))
            if actual!=table["matrix"]:raise ValueError("CSV 单元格值不一致："+str(out))
            with out.open("rb") as f:
                if f.read(3)!=b"\xef\xbb\xbf":raise ValueError("CSV 缺少 BOM："+str(out))
            checks.append({"source_workbook":str(source),"sheet":table["sheet"],"csv":str(out),
                           "rows":table["rows"],"columns":table["columns"],"nonempty_cells":table["nonempty_cells"],
                           "formula_count":table["formula_count"],"cell_values_equal":True,"utf8_bom":True})
    archived=[]
    for source,output_dir,archive,tables in plans:
        archive.parent.mkdir(parents=True,exist_ok=True)
        if archive.exists():raise FileExistsError(str(archive))
        source.rename(archive)
        if source.exists() or not archive.is_file():raise RuntimeError("工作簿归档失败")
        archived.append({"original":str(source),"archive":str(archive)})
    report={"method":"按每张表原始单元格位置导出；保留说明和空白行列；数字保留 xlsx 内原始存储文本；不计算或校验哈希。CSV 不包含格式。",
            "csv_count":len(checks),"workbook_count":len(archived),"sheets":checks,"archived_workbooks":archived}
    with REPORT.open("x",encoding="utf-8") as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":main()
