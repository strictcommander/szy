"""只对已经完成的输出做后验核对，不产生识别结果或参考点。"""
from pathlib import Path
import csv,json,math,collections,concurrent.futures,sys
import numpy as np
import cv2
ROOT=Path('/home/em/szy')
OUT=ROOT/'v3.1/analysis/frame_000135-frame_000870_vs_v1_20261120'
CAMERAS=['BC-PC01-C0','BC-PC01-C1','BC-PC08-C0','BC-PC08-C1']
RUNS={'v1':ROOT/'v1/results','v3':ROOT/'v3/results/frame_000135-frame_000870_auto_v3_20261119','v3.1':ROOT/'v3.1/results/frame_000135-frame_000870_auto_propagation_v4_20261119'}
SCAN=ROOT/'v2.1/tmp/frame_000135-frame_000870_auto_v2_20261119/detections'
FOCUS_RANGES={'BC-PC01-C0':[(189,214),(476,498)],'BC-PC01-C1':[(189,214),(502,524)],'BC-PC08-C0':[(347,366),(787,806)],'BC-PC08-C1':[(364,410),(603,610),(810,817)]}
FOCUS={(c,f) for c,rs in FOCUS_RANGES.items() for a,b in rs for f in range(a,b+1)}
REGRESS={('BC-PC01-C1',526)}|{('BC-PC08-C1',f) for f in [414,422,423,424,425,426,428,429,430,431,435,438,439,602]}

def load_rows(p):
 with p.open(encoding='utf-8-sig') as stream:
  rows=list(csv.DictReader(stream))
 result={(r['相机'],int(r['图片名'][6:12])):r for r in rows}
 if len(rows)!=len(result) or len(rows)!=2944:raise ValueError('行数或唯一性不符')
 return result
ROWS={v:load_rows(p/'frame_000135-frame_000870_坐标明细.csv') for v,p in RUNS.items()}
OBS={}
for v,name in [('v3','frame_000135-frame_000870_auto_v3_20261119'),('v3.1','frame_000135-frame_000870_auto_propagation_v4_20261119')]:
 data=json.loads((ROOT/v/'tmp'/name/'observations.json').read_text())['observations']
 OBS[v]={(r['camera'],r['frame']):r for r in data}

def number(r,key):return float(r[key]) if r.get(key) not in ('',None) else None

def point(r):
 return (float(r['x_像素']),2999-float(r['y_像素'])) if r['识别状态']=='1' else None

def stats(values):
 a=np.asarray(values,float)
 return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),p95=float(np.quantile(a,.95)),max=float(a.max()),within_2=int((a<=2).sum())) if len(a) else dict(n=0)

def write_csv(path,rows):
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with path.open('x',encoding='utf-8-sig',newline='') as stream:
  w=csv.DictWriter(stream,fieldnames=keys);w.writeheader();w.writerows(rows)

def quality():
 details=[];comparison=[];summary={}
 for key in sorted(ROWS['v1']):
  c,f=key;d=json.loads((SCAN/f'{c}_{f:06d}.json').read_text());markers=d['markers'];matched={}
  for v in ROWS:
   r=ROWS[v][key];p=point(r)
   if p is None:continue
   hits=[m for m in markers if cv2.pointPolygonTest(np.asarray(m['white_contour_top'],np.float32),p,False)>=0]
   m=hits[0] if len(hits)==1 else None;matched[v]=m
   row=dict(version=v,camera=c,frame=f,x_top=p[0],y_top=p[1],candidate_count=len(markers),containing_white_regions=len(hits),marker_id=m['id'] if m else None,independent_geometry_ok=d['identity']['ok'],formal_equals_raw=number(r,'x_像素')==number(r,'原始模型x_像素') and number(r,'y_像素')==number(r,'原始模型y_像素'),center_label=r['圆心确定度'])
   if m:
    axes=m['ellipse_axes_px'];center=m['center_top'];row.update(common_contour_center_distance=math.dist(p,center),minor_axis=min(axes),ellipse_residual=m['ellipse_residual'],clear_contour=min(axes)>=8 and m['ellipse_residual']<=.05)
    if d['identity']['ok']:row['agrees_with_independent_geometry']=m['id']==d['identity']['marker']['id']
   details.append(row)
  for v in ['v3','v3.1']:
   if v not in matched or 'v1' not in matched:continue
   a,b=matched['v1'],matched[v];row=dict(version=v,camera=c,frame=f,coordinate_difference=math.dist(point(ROWS['v1'][key]),point(ROWS[v][key])),both_have_unique_white_region=a is not None and b is not None)
   if a is not None and b is not None:
    row['same_white_region']=a['id']==b['id']
    if row['same_white_region']:
     row['v1_distance_to_same_center']=math.dist(point(ROWS['v1'][key]),a['center_top']);row['new_distance_to_same_center']=math.dist(point(ROWS[v][key]),a['center_top']);row['center_distance_change']=row['new_distance_to_same_center']-row['v1_distance_to_same_center'];row['clear_contour']=min(a['ellipse_axes_px'])>=8 and a['ellipse_residual']<=.05
   comparison.append(row)
 for v in ROWS:
  data=[r for r in details if r['version']==v];geometric=[r for r in data if 'agrees_with_independent_geometry' in r]
  summary[v]=dict(accepted=len(data),outside_all_cached_white_regions=sum(r['containing_white_regions']==0 for r in data),multiple_regions=sum(r['containing_white_regions']>1 for r in data),independent_geometry_checked=len(geometric),independent_geometry_conflicts=sum(not r['agrees_with_independent_geometry'] for r in geometric),formal_changed_from_raw=sum(not r['formal_equals_raw'] for r in data),center_distance_on_unique_cached_region=stats([r['common_contour_center_distance'] for r in data if 'common_contour_center_distance' in r]),center_distance_on_clear_cached_region=stats([r['common_contour_center_distance'] for r in data if r.get('clear_contour')]))
 for v in ['v3','v3.1']:
  data=[r for r in comparison if r['version']==v];same=[r for r in data if r.get('same_white_region')];clear=[r for r in same if r['clear_contour']]
  summary[v]['comparison_to_v1']=dict(common_accepted=len(data),both_matched_unique_region=sum(r['both_have_unique_white_region'] for r in data),different_region=sum(r.get('same_white_region') is False for r in data),same_region=len(same),same_clear_region=len(clear),v1_center_distance_same_clear=stats([r['v1_distance_to_same_center'] for r in clear]),new_center_distance_same_clear=stats([r['new_distance_to_same_center'] for r in clear]),center_closer=sum(r['center_distance_change']<0 for r in clear),center_farther=sum(r['center_distance_change']>0 for r in clear))
 write_csv(OUT/'results/quality_all_accepted.csv',details);write_csv(OUT/'results/quality_common_region_comparison.csv',comparison)
 with (OUT/'results/quality_summary.json').open('x',encoding='utf-8') as stream:json.dump(summary,stream,ensure_ascii=False,indent=2)
 return details,comparison,summary

def expected_panel(gray,record):
 # 依据正式记录重建显示位置，核对实际四视角图片，不改变记录。
 p=(record['x_top'],record['y_top']) if record['identified'] else None
 if p is None and record.get('raw_x_top') is not None and 0<=record['raw_x_top']<4096 and 0<=record['raw_y_top']<3000:p=(record['raw_x_top'],record['raw_y_top'])
 canvas=np.full((640,640,3),245,np.uint8);state='accepted' if record['identified'] else 'missing'
 cv2.putText(canvas,f"{record['camera']}  frame_{record['frame']:06d}  {state}",(10,23),cv2.FONT_HERSHEY_SIMPLEX,.5,(25,25,25),1,cv2.LINE_AA)
 if p is None:
  color=cv2.cvtColor(cv2.resize(gray,(640,round(3000*640/4096)),interpolation=cv2.INTER_AREA),cv2.COLOR_GRAY2BGR);top=34+(606-color.shape[0])//2;canvas[top:top+color.shape[0]]=color
 else:
  left=max(0,min(4096-640,round(p[0])-320));top=max(0,min(3000-640,round(p[1])-320));color=cv2.cvtColor(gray[top:top+640,left:left+640],cv2.COLOR_GRAY2BGR)
  if record['identified']:cv2.circle(color,(round(p[0])-left,round(p[1])-top),6,(0,0,255),-1,cv2.LINE_8)
  canvas[34:,17:623]=cv2.resize(color,(606,606),interpolation=cv2.INTER_AREA)
 return canvas,p is not None

def audit_images(key):
 cv2.setNumThreads(1);c,f=key;src=ROOT/'input'/c/f'frame_{f:06d}.bmp';gray=cv2.imread(str(src),cv2.IMREAD_UNCHANGED)
 if gray is None or gray.shape!=(3000,4096):raise ValueError('原图读取失败')
 values=[point(ROWS[v][key]) for v in ROWS if point(ROWS[v][key]) is not None]
 if not values:raise ValueError('此处仅为有历史坐标的比较区间')
 xs=[p[0] for p in values];ys=[p[1] for p in values];edge=max(192,math.ceil(max(max(xs)-min(xs),max(ys)-min(ys))+128));edge=min(edge,3000)
 left=max(0,min(4096-edge,round((min(xs)+max(xs))/2-edge/2)));top=max(0,min(3000-edge,round((min(ys)+max(ys))/2-edge/2)))
 rawcolor=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR);tiles=[];out=[]
 def tile(im,label):
  box=np.full((310,280,3),248,np.uint8);cv2.putText(box,label,(5,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1,cv2.LINE_AA)
  crop=im[top:top+edge,left:left+edge];box[30:310,:]=cv2.resize(crop,(280,280),interpolation=cv2.INTER_NEAREST)
  return box
 tiles.append(tile(rawcolor,'RAW (no overlay)'))
 for v,folder in RUNS.items():
  r=ROWS[v][key];p=point(r);suffix='.png' if p is not None else '.bmp';file=folder/'原图标记'/c/f'frame_{f:06d}{suffix}'
  actual=cv2.imread(str(file),cv2.IMREAD_COLOR)
  if actual is None:raise ValueError('结果图片缺失：'+str(file))
  if p is not None:
   expected=rawcolor.copy();cv2.circle(expected,(round(p[0]),round(p[1])),6,(0,0,255),-1,cv2.LINE_8);same=np.array_equal(expected,actual)
  else:same=np.array_equal(rawcolor,actual)
  result=dict(version=v,camera=c,frame=f,accepted=p is not None,fullsize_matches_csv_and_raw=bool(same),fullsize_image=str(file),focus=key in FOCUS,regression=key in REGRESS)
  if v in OBS:
   record=OBS[v][key];panel,cropped=expected_panel(gray,record);fourpath=folder/'四视角图'/f'frame_{f:06d}_四视角.png';four=cv2.imread(str(fourpath));index=CAMERAS.index(c)
   if four is None or four.shape!=(1280,1280,3):raise ValueError('四视角图片缺失或尺寸不符')
   actualpanel=four[(index//2)*640:(index//2+1)*640,(index%2)*640:(index%2+1)*640]
   result.update(fourview_matches_record=bool(np.array_equal(panel,actualpanel)),missing_panel_is_local_crop=(not record['identified'] and cropped),fourview_image=str(fourpath))
  out.append(result);tiles.append(tile(actual,v+(' accepted' if p is not None else ' missing')))
 sheet=np.concatenate(tiles,axis=1);heading=np.full((54,sheet.shape[1],3),248,np.uint8);cv2.putText(heading,f'{c} frame_{f:06d}  |  audit crop only: x={left}, y={top}, size={edge}',(12,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,20),1,cv2.LINE_AA);cv2.putText(heading,'Crop from completed outputs; this file is never used for recognition.',(12,44),cv2.FONT_HERSHEY_SIMPLEX,.45,(40,40,40),1,cv2.LINE_AA)
 imagepath=OUT/'evidence'/f'{c}_{f:06d}.jpg';success,encoded=cv2.imencode('.jpg',np.concatenate([heading,sheet]),[cv2.IMWRITE_JPEG_QUALITY,92])
 if not success:raise ValueError('证据图编码失败')
 with imagepath.open('xb') as stream:stream.write(encoded.tobytes())
 return out

def main():
 cv2.setNumThreads(1);details,comparison,summary=quality();print(json.dumps({'event':'quality_complete','versions':summary},ensure_ascii=False),flush=True)
 keys=FOCUS|REGRESS
 # 额外纳入版本间最大偏差及几何身份冲突，避免只看恢复的画面。
 for v in ['v3','v3.1']:
  top=sorted([r for r in comparison if r['version']==v],key=lambda r:r['coordinate_difference'],reverse=True)[:8];keys|={(r['camera'],r['frame']) for r in top}
 keys|={(r['camera'],r['frame']) for r in details if r.get('agrees_with_independent_geometry') is False}
 records=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for i,rows in enumerate(pool.map(audit_images,sorted(keys))):
   records.extend(rows)
   if (i+1)%20==0:print(json.dumps({'event':'image_audit','done':i+1,'total':len(keys)}),flush=True)
 write_csv(OUT/'results/image_record_checks.csv',records)
 summary=dict(camera_frames=len(keys),version_image_checks=len(records),fullsize_passed=sum(r['fullsize_matches_csv_and_raw'] for r in records),fullsize_failed=sum(not r['fullsize_matches_csv_and_raw'] for r in records),fourview_passed=sum(r.get('fourview_matches_record') is True for r in records),fourview_failed=sum(r.get('fourview_matches_record') is False for r in records),missing_local_crop_counts={v:sum(r.get('missing_panel_is_local_crop',False) for r in records if r['version']==v) for v in ['v3','v3.1']},scope='201个重点画面、15个退步画面和自动选取的最大偏差/身份冲突；后验核对，不提供初始化数据')
 with (OUT/'results/image_record_summary.json').open('x',encoding='utf-8') as stream:json.dump(summary,stream,ensure_ascii=False,indent=2)
 print(json.dumps({'event':'complete',**summary},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
