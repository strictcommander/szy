"""独立原图标注：保留每次人工修订，不导入其他版本坐标。"""
import runtime
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
from catalog import catalog
from common import IDENTITIES,save_new,now


def prepare(name,stride=8):
    if Path(name).name!=name or stride<1:raise ValueError('数据集名称或步长错误')
    root=runtime.ROOT/'datasets'/name;root.mkdir()
    (root/'annotations').mkdir()
    cameras=catalog(runtime.ROOT/'inputs')
    indices=sorted(set.intersection(*(set(f.index for f in frames) for frames in cameras.values())))
    if len(indices)<100:raise ValueError('连续序列过短，不能按本方案划分')
    # 四台相机相同帧号始终属于同一段；分界两侧留出16帧，避免直接相邻帧泄漏。
    cut1,cut2=int(len(indices)*.6),int(len(indices)*.8)
    samples=[]
    for camera,frames in cameras.items():
        by_index={f.index:f for f in frames}
        for position,index in enumerate(indices):
            if position%stride or abs(position-cut1)<16 or abs(position-cut2)<16:continue
            split='train' if position<cut1 else ('val' if position<cut2 else 'test')
            f=by_index[index]
            samples.append(dict(id=f'{camera}_{index:06d}',camera=camera,frame=index,timestamp=f.timestamp,
                image=str(f.path),split=split))
    save_new(root/'manifest.json',dict(created_at=now(),source='original_images_only',identity_order=IDENTITIES,
        samples=samples,stride=stride,split='contiguous_time_sections_all_cameras_grouped',embargo_frames_each_side=16,
        independent_capture_test=False,labels_from_other_versions=False))
    print(json.dumps(dict(dataset=str(root),images=len(samples),labels=0),ensure_ascii=False))
    return root


def validate_label(label,width=4096,height=3000):
    if label.get('source')!='independent_reviewed_original' or label.get('reviewed') is not True or not label.get('reviewer','').strip():
        raise ValueError('必须填写独立原图复核者并明确确认')
    if type(label.get('aircraft_present')) is not bool:raise ValueError('需要确认飞机是否在画面内')
    points=label.get('points',{})
    if set(points)!=set(IDENTITIES):raise ValueError('必须逐点标注四个身份')
    for point in points.values():
        state=point.get('state')
        if state not in ('measurable','not_measurable'):raise ValueError('仍有未确定身份或未标注点，不能进入训练')
        xy=point.get('xy')
        if state=='measurable':
            if not isinstance(xy,list) or len(xy)!=2 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in xy):raise ValueError('点坐标无效')
            if not (0<=xy[0]<width and 0<=xy[1]<height):raise ValueError('点坐标越界')
        elif xy is not None:raise ValueError('不可测点必须没有坐标')
    bbox=label.get('bbox')
    if label['aircraft_present']:
        if not isinstance(bbox,list) or len(bbox)!=4 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in bbox):raise ValueError('整机框无效')
        l,t,r,b=bbox
        if not (0<=l<r<=width and 0<=t<b<=height):raise ValueError('整机框越界或反向')
        if any(p['state']=='measurable' and not(l<=p['xy'][0]<=r and t<=p['xy'][1]<=b) for p in points.values()):raise ValueError('标记点不在整机框内')
    elif bbox is not None or any(p['state']=='measurable' for p in points.values()):raise ValueError('无飞机的图片不能有点或整机框')
    return label


def latest(root,sample_id):
    revisions=sorted((root/'annotations').glob(sample_id+'_*.json'))
    return json.loads(revisions[-1].read_text(encoding='utf-8')) if revisions else None


def save_label(root,sample_id,label):
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if sample_id not in {x['id'] for x in manifest['samples']}:raise ValueError('标注样本不存在')
    validate_label(label)
    label={**label,'sample_id':sample_id,'saved_at':now()}
    target=root/'annotations'/f"{sample_id}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
    save_new(target,label);return target


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--stride',type=int,default=8)
    a=p.parse_args();prepare(a.name,a.stride)
