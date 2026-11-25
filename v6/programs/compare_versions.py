"""唯一允许明确读取其他版本结果的入口；只比较完成的坐标表，不向识别回写。"""
import runtime
import argparse
import csv
import json
import math
from pathlib import Path
from common import save_new


def load(path):
    result={}
    with path.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            key=(row['camera'],int(row['frame']),row['identity'])
            if key in result:raise ValueError('坐标表重复')
            result[key]=row
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--v6',type=Path,required=True);p.add_argument('--other',type=Path,required=True)
    p.add_argument('--name',required=True);a=p.parse_args()
    if not a.v6.resolve().is_relative_to(runtime.ROOT/'results'):raise ValueError('v6只能读取正式结果')
    if Path(a.name).name!=a.name:raise ValueError('比较名无效')
    first,second=load(a.v6),load(a.other)
    differences=[]
    for key in sorted(first.keys()&second.keys()):
        one,two=first[key],second[key]
        if all(row.get('x_top') and row.get('y_top') for row in (one,two)):
            differences.append(math.hypot(float(one['x_top'])-float(two['x_top']),float(one['y_top'])-float(two['y_top'])))
    output=runtime.ROOT/'comparisons'/a.name;output.mkdir()
    save_new(output/'comparison.json',dict(v6=str(a.v6),other=str(a.other),common_records=len(first.keys()&second.keys()),
        both_measured=len(differences),mean_coordinate_difference_px=sum(differences)/len(differences) if differences else None,
        note='差异不等于误差；旧结果不是真值。输入表须含camera,frame,identity,x_top,y_top字段。'))
