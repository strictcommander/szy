"""从原图清单生成帧率和环境报告，不读取任何旧结果。"""
import runtime
import argparse
import importlib.metadata
import json
from pathlib import Path
from PIL import Image
from catalog import catalog,timing_report
from common import now,save_new


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--inputs',type=Path,default=runtime.ROOT/'inputs')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    config=json.loads((runtime.ROOT/'configs/default.json').read_text(encoding='utf-8'))
    cameras=catalog(args.inputs)
    report=timing_report(cameras,config['timestamp_seconds_per_tick'],config['timestamp_unit_verified'])
    report.update(created_at=now(),latency_target_ms=config['latency_target_ms'],target_is_guarantee=False)
    report['images']={}
    for camera,frames in cameras.items():
        with Image.open(frames[0].path) as image:
            if list(image.size)!=config['input_size'] or image.mode!='L':
                raise ValueError('原图尺寸或通道与配置不同')
            report['images'][camera]=dict(size=image.size,mode=image.mode,example=str(frames[0].path))
    report['packages']={}
    for name in ('torch','torchvision','opencv-python','numpy','ultralytics'):
        try:report['packages'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:report['packages'][name]=None
    args.output.parent.mkdir(parents=True,exist_ok=True)
    save_new(args.output,report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
