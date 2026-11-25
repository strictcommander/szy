"""识别完成后独立导出；正式目录只放三张表和两类标记图。"""
import runtime
import argparse
import csv
import json
from pathlib import Path
from PIL import Image,ImageDraw
from concurrent.futures import ThreadPoolExecutor
from common import IDENTITIES,now,atomic_status


def export(run,image_format='png'):
    if Path(run).name!=run:raise ValueError('运行名无效')
    work=runtime.ROOT/'tmp'/run
    status=json.loads((work/'background/status.json').read_text(encoding='utf-8'))
    if status['phase']!='recognition_complete':raise ValueError('识别未完成，禁止生成正式交付')
    manifest=json.loads((work/'manifest.json').read_text(encoding='utf-8'))
    frames={(x['camera'],x['index']):x for x in manifest['frames']}
    records=[json.loads(line) for line in (work/'observations.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(records)!=len(frames) or {(r['camera'],r['frame']) for r in records}!=set(frames):raise ValueError('输出缺帧或重复')
    for record in records:
        if [r['identity'] for r in record['rows']]!=list(IDENTITIES):raise ValueError('身份顺序错误')
        for r in record['rows']:
            if r['identified']!=(r['x_top'] is not None and r['y_top'] is not None):raise ValueError('坐标与有效性不一致')
    output=runtime.ROOT/'results'/run;output.mkdir()
    marked=output/'原图标记';marked.mkdir();quad=output/'四视角图';quad.mkdir()
    label=f"frame_{min(f[1] for f in frames):06d}-frame_{max(f[1] for f in frames):06d}"
    def table(name,rows,columns):
        with (output/f'{label}_{name}.csv').open('x',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    flat=[r for rec in records for r in rec['rows']]
    table('坐标明细',flat,['camera','frame','timestamp','identity','point_number','identified','x_top','y_top','coordinate_source','model_quality'])
    table('识别结果',flat,['camera','frame','timestamp','identity','identified','state','reason','model_quality'])
    times=[json.loads(line) for line in (work/'timings.jsonl').read_text().splitlines()]
    if len(times)!=len(frames) or {(r['camera'],r['frame']) for r in times}!=set(frames):raise ValueError('耗时记录不完整')
    table('运行时间',times,['camera','frame','decode_ms','network_ms','processing_ms','record_ready_ms','target_missed'])
    groups={}
    colors=['#ff3030','#00df60','#00a0ff','#f3a300']
    if image_format not in ('png','jpg'):raise ValueError('标记图格式错误')
    status.update(phase='exporting',exported_images=0,visualization_format=image_format,original_images_modified=False)
    atomic_status(work/'background/status.json',status)
    def render(rec):
        source=frames[(rec['camera'],rec['frame'])]
        with Image.open(source['path']) as raw:image=raw.convert('RGB')
        draw=ImageDraw.Draw(image)
        if manifest.get('model_quality')=='pilot_not_production_accepted':
            draw.rectangle((0,0,1100,70),fill='#8c2500')
            draw.text((16,16),'V6 TRIAL - MODEL ACCURACY NOT ACCEPTED',fill='white',font_size=28)
        for row in rec['rows']:
            if not row['identified']:continue
            x,y=row['x_top'],row['y_top'];color=colors[row['point_number']-1]
            draw.ellipse((x-9,y-9,x+9,y+9),outline=color,width=3)
            draw.text((x+12,y+5),str(row['point_number']),fill=color,stroke_width=1)
        camera_dir=marked/rec['camera'];camera_dir.mkdir(exist_ok=True)
        path=camera_dir/f"frame_{rec['frame']:06d}.{image_format}"
        if image_format=='png':image.save(path,compress_level=1)
        else:image.save(path,quality=97,subsampling=0)
        image.thumbnail((1024,750));preview=Image.new('RGB',(1024,780),'#202020');preview.paste(image,(0,30))
        ImageDraw.Draw(preview).text((10,7),f"{rec['camera']} frame {rec['frame']}  [frame index, sync unverified]",fill='white')
        return rec,preview
    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0,len(records),4):
            for rec,preview in pool.map(render,records[offset:offset+4]):
                groups.setdefault(rec['frame'],{})[rec['camera']]=preview
                if len(groups[rec['frame']])==4:
                    canvas=Image.new('RGB',(2048,1560),'#202020')
                    for i,cam in enumerate(sorted(groups[rec['frame']])):canvas.paste(groups[rec['frame']][cam],((i%2)*1024,(i//2)*780))
                    canvas.save(quad/f"frame_{rec['frame']:06d}.jpg",quality=90);del groups[rec['frame']]
            status.update(exported_images=min(offset+4,len(records)),updated_at=now());atomic_status(work/'background/status.json',status)
    status.update(phase='complete',completed=True,export_complete=True,exported_at=now(),results=str(output));atomic_status(work/'background/status.json',status)
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--image-format',choices=('png','jpg'),default='png')
    a=p.parse_args();print(export(a.run,a.image_format))
