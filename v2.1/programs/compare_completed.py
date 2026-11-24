"""仅在全程序结果完成后比较旧结果；本脚本不参与初始化和识别。"""
import argparse,csv,json,math
from collections import Counter
from pathlib import Path
import numpy as np

def main(args):
    run=args.new_run.resolve();complete=json.loads((run/'complete.json').read_text())
    if complete['status']!='complete':raise RuntimeError('新结果尚未完成，不允许读取旧结果比较')
    data=json.loads((run/'observations.json').read_text())
    with args.old_csv.open(encoding='utf-8-sig',newline='') as stream:old_rows=list(csv.DictReader(stream))
    old={}
    for row in old_rows:
        key=(row['相机'],int(Path(row['图片名']).stem.removeprefix('frame_')))
        if key in old:raise ValueError('旧结果有重复观测')
        old[key]=row
    new={(o['camera'],o['frame']):o for o in data['observations']}
    if set(old)!=set(new):raise ValueError('新旧相机或帧范围不一致，不能合并比较')
    args.output.mkdir()
    counts=Counter();per_camera={};distances=[];rows=[]
    for key,o in sorted(new.items(),key=lambda item:(item[0][1],item[0][0])):
        before=old[key];a=int(before['识别状态']);b=int(o['identified'])
        if a not in [0,1]:raise ValueError('旧识别状态不是1/0')
        category={(1,1):'双方识别',(1,0):'本轮减少识别',(0,1):'本轮新增识别',(0,0):'双方缺失'}[a,b]
        counts[category]+=1;per_camera.setdefault(key[0],Counter())[category]+=1
        distance=None
        if a and b:
            previous=[float(before['x_像素']),2999-float(before['y_像素'])]
            distance=math.dist(previous,[o['x_top'],o['y_top']]);distances.append(distance)
        rows.append([f'frame_{key[1]:06d}.bmp',key[0],a,b,category,before['x_像素'],before['y_像素'],o['x_top'] if b else '',2999-o['y_top'] if b else '',distance if distance is not None else '',before.get('原因',''),o['reason']])
    header=['图片名','相机','旧识别状态','全程序识别状态','变化','旧x_像素','旧y_像素','新x_像素','新y_像素','两结果距离_像素','旧原因','全程序原因']
    with (args.output/'逐图比较.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(header);writer.writerows(rows)
    summary=dict(new_run=str(run),old_csv=str(args.old_csv),counts=dict(counts),per_camera=per_camera,
                 coordinate_difference=dict(count=len(distances),mean=float(np.mean(distances)) if distances else None,median=float(np.median(distances)) if distances else None,p95=float(np.quantile(distances,.95)) if distances else None,maximum=max(distances) if distances else None),
                 interpretation='旧结果仅作为历史对照，不是真值；识别数量与坐标差异不能单独证明准确率或物理圆心误差。')
    with (args.output/'比较汇总.json').open('x',encoding='utf-8') as stream:json.dump(summary,stream,ensure_ascii=False,indent=2)
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--new-run',type=Path,required=True);parser.add_argument('--old-csv',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args())
