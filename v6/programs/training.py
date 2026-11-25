"""独立标注导出与显式训练入口；不自动启动训练或发布权重。"""
import runtime
import argparse
import json
from pathlib import Path
import yaml
from annotations import latest,validate_label
from common import IDENTITIES,save_new


def export_dataset(name,export_name):
    if any(Path(x).name!=x for x in (name,export_name)):raise ValueError('数据集名称错误')
    source=runtime.ROOT/'datasets'/name
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    if manifest['source']!='original_images_only':raise ValueError('禁止旧结果作标签')
    reviewed=[]
    for sample in manifest['samples']:
        label=latest(source,sample['id'])
        if label is not None:reviewed.append((sample,validate_label(label)))
    counts={split:sum(sample['split']==split for sample,_ in reviewed) for split in ('train','val','test')}
    if any(n==0 for n in counts.values()):raise ValueError('训练、验证和测试段均须有独立复核标注，目前数量：'+str(counts))
    output=runtime.ROOT/'datasets'/export_name;output.mkdir()
    for split in counts:
        (output/'images'/split).mkdir(parents=True);(output/'labels'/split).mkdir(parents=True)
    for sample,label in reviewed:
        split=sample['split'];image=Path(sample['image']).resolve(strict=True)
        if not image.is_relative_to((runtime.ROOT/'inputs').resolve()):raise ValueError('图片不是共享原图')
        (output/'images'/split/(sample['id']+'.bmp')).symlink_to(image)
        text=''
        if label['aircraft_present']:
            l,t,r,b=label['bbox'];values=[0,(l+r)/8192,(t+b)/6000,(r-l)/4096,(b-t)/3000]
            for name in IDENTITIES:
                point=label['points'][name]
                values.extend([point['xy'][0]/4096,point['xy'][1]/3000,2] if point['state']=='measurable' else [0,0,0])
            text=' '.join(map(str,values))+'\n'
        (output/'labels'/split/(sample['id']+'.txt')).write_text(text)
    config=dict(path=str(output),train='images/train',val='images/val',test='images/test',names={0:'aircraft'},kpt_shape=[4,3],flip_idx=[1,0,3,2])
    (output/'data.yaml').write_text(yaml.safe_dump(config),encoding='utf-8')
    save_new(output/'provenance.json',dict(source_dataset=str(source),label_source='independent_reviewed_originals',
        counts=counts,identity_order=IDENTITIES,independent_capture_test=manifest['independent_capture_test'],
        annotations=[dict(sample=s['id'],reviewer=l['reviewer'],saved_at=l['saved_at']) for s,l in reviewed]))
    return output


def train(dataset,experiment,epochs,device,backbone=None,initial_model=None):
    if Path(experiment).name!=experiment or Path(dataset).name!=dataset or epochs<1:raise ValueError('参数无效')
    data=runtime.ROOT/'datasets'/dataset
    provenance=json.loads((data/'provenance.json').read_text(encoding='utf-8'))
    if provenance['label_source']!='independent_reviewed_originals':raise ValueError('标签来源错误')
    if (runtime.ROOT/'training'/experiment).exists():raise FileExistsError('实验已存在')
    from ultralytics import YOLO
    import torch
    from aircraft_training import AircraftTrainer
    torch.set_num_threads(4)
    # 可复用公开通用检测特征；四点身份只能由本次独立标签学习。
    model=YOLO('yolo11n-pose.yaml')
    if initial_model:
        initial_model=Path(initial_model).resolve(strict=True)
        if not initial_model.is_relative_to(runtime.ROOT/'training'):raise ValueError('续训只使用本版训练权重')
        model=YOLO(str(initial_model),task='pose')
    if backbone:
        backbone=Path(backbone).resolve(strict=True)
        if not backbone.is_relative_to(runtime.ROOT/'dependencies'):raise ValueError('公开初始权重必须位于v6依赖目录')
        model.load(str(backbone))
    model.train(trainer=AircraftTrainer,data=str(data/'data.yaml'),epochs=epochs,imgsz=960,batch=8,device=device,workers=2,
        project=str(runtime.ROOT/'training'),name=experiment,exist_ok=False,pretrained=False,
        fliplr=0,flipud=0,mosaic=0,mixup=0,copy_paste=0,amp=False,cache=False,seed=6,
        optimizer='AdamW',lr0=.001,patience=30,plots=False,save=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    e=sub.add_parser('export');e.add_argument('--dataset',required=True);e.add_argument('--name',required=True)
    t=sub.add_parser('train');t.add_argument('--dataset',required=True);t.add_argument('--experiment',required=True);t.add_argument('--epochs',type=int,required=True);t.add_argument('--device',default='0');t.add_argument('--backbone')
    t.add_argument('--initial-model')
    a=p.parse_args()
    if a.command=='export':print(export_dataset(a.dataset,a.name))
    else:train(a.dataset,a.experiment,a.epochs,a.device,a.backbone,a.initial_model)
