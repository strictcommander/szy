"""把逐张原图目视标注换算为原始像素坐标；不读任何识别结果。"""
import runtime
import argparse
import json
from annotations import save_label
from common import IDENTITIES,save_new


def main(dataset):
    root=runtime.ROOT/'datasets'/dataset
    manual=json.loads((root/'manual_reviews.json').read_text(encoding='utf-8'))
    sheets=json.loads((root/'review_sheets/index.json').read_text())
    positions={s['id']:s for sheet in sheets for s in sheet['items']}
    counts={'saved':0,'excluded':0,'measurable_points':0};excluded={}
    for sample_id,review in manual['reviews'].items():
        if 'exclude' in review:
            counts['excluded']+=1;excluded[sample_id]=review['exclude'];continue
        info=positions[sample_id];ox,oy=info['offset'];sx,sy=info['scale']
        l,t,r,b=review['bbox'];bbox=[(l-ox)*sx,(t-oy)*sy,(r-ox)*sx,(b-oy)*sy]
        points={}
        for name,xy in zip(IDENTITIES,review['points']):
            points[name]=dict(state='measurable' if xy else 'not_measurable',xy=[(xy[0]-ox)*sx,(xy[1]-oy)*sy] if xy else None)
            counts['measurable_points']+=xy is not None
        label=dict(source='independent_reviewed_original',reviewed=True,reviewer=manual['reviewer'],
            aircraft_present=True,bbox=bbox,points=points,annotation_method='visual_original_review_sheet',
            original_pixels_per_review_pixel=[sx,sy],precision_note='目视训练标注，不作为亚像素精度真值')
        save_label(root,sample_id,label);counts['saved']+=1
    save_new(root/'review_summary.json',dict(**counts,excluded_samples=excluded,previous_version_results_used=False))
    print(json.dumps(counts))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);main(p.parse_args().dataset)
