"""按各版实际绘图规范核对CSV、原图标记及四视角图，只写后验分析文件。"""
from quality_and_images import *
from PIL import Image,ImageDraw
EVIDENCE=OUT/'evidence_checked'

def audit_images(key):
 cv2.setNumThreads(1);c,f=key;src=ROOT/'input'/c/f'frame_{f:06d}.bmp';gray=cv2.imread(str(src),cv2.IMREAD_UNCHANGED)
 if gray is None or gray.shape!=(3000,4096):raise ValueError('原图读取失败')
 values=[point(ROWS[v][key]) for v in ROWS if point(ROWS[v][key]) is not None]
 if values:
  xs=[p[0] for p in values];ys=[p[1] for p in values];edge=min(3000,max(192,math.ceil(max(max(xs)-min(xs),max(ys)-min(ys))+128)));left=max(0,min(4096-edge,round((min(xs)+max(xs))/2-edge/2)));top=max(0,min(3000-edge,round((min(ys)+max(ys))/2-edge/2)));box=(left,top,left+edge,top+edge)
  crop_label=f'audit crop only: x={left}, y={top}, size={edge}'
 else:
  # 三版都缺失时展示完整原图，不推定目标位置。
  box=(0,0,4096,3000);crop_label='FULL FRAME: no accepted coordinates in any version'
 rawcolor=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR);tiles=[];out=[]
 def tile(im,label):
  panel=np.full((310,280,3),248,np.uint8);cv2.putText(panel,label,(5,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1,cv2.LINE_AA)
  crop=im[box[1]:box[3],box[0]:box[2]];scale=min(280/crop.shape[1],280/crop.shape[0]);width=round(crop.shape[1]*scale);height=round(crop.shape[0]*scale);x=(280-width)//2;y=30+(280-height)//2
  panel[y:y+height,x:x+width]=cv2.resize(crop,(width,height),interpolation=cv2.INTER_NEAREST if scale>=1 else cv2.INTER_AREA)
  return panel
 tiles.append(tile(rawcolor,'RAW (no overlay)'))
 for v,folder in RUNS.items():
  r=ROWS[v][key];p=point(r);suffix='.png' if p is not None else '.bmp';file=folder/'原图标记'/c/f'frame_{f:06d}{suffix}'
  actual=cv2.imread(str(file),cv2.IMREAD_COLOR)
  if actual is None:raise ValueError('结果图片缺失：'+str(file))
  expected=rawcolor
  if p is not None:
   if v=='v1':
    # v1使用Pillow浮点椭圆；后两版用OpenCV整数圆，栅格边界不同。
    marked=Image.fromarray(gray).convert('RGB');ImageDraw.Draw(marked).ellipse((p[0]-6,p[1]-6,p[0]+6,p[1]+6),fill=(255,0,0));expected=cv2.cvtColor(np.asarray(marked),cv2.COLOR_RGB2BGR)
   else:
    expected=rawcolor.copy();cv2.circle(expected,(round(p[0]),round(p[1])),6,(0,0,255),-1,cv2.LINE_8)
  same=np.array_equal(expected,actual)
  result=dict(version=v,camera=c,frame=f,accepted=p is not None,fullsize_matches_csv_and_raw=bool(same),fullsize_image=str(file),focus=key in FOCUS,regression=key in REGRESS,display_mode='comparison_crop' if values else 'full_frame')
  if v in OBS:
   record=OBS[v][key];panel,cropped=expected_panel(gray,record);fourpath=folder/'四视角图'/f'frame_{f:06d}_四视角.png';four=cv2.imread(str(fourpath));index=CAMERAS.index(c)
   if four is None or four.shape!=(1280,1280,3):raise ValueError('四视角图片缺失或尺寸不符')
   actualpanel=four[(index//2)*640:(index//2+1)*640,(index%2)*640:(index%2+1)*640]
   result.update(fourview_matches_record=bool(np.array_equal(panel,actualpanel)),missing_panel_is_local_crop=(not record['identified'] and cropped),fourview_image=str(fourpath))
  out.append(result);tiles.append(tile(actual,v+(' accepted' if p is not None else ' missing')))
 sheet=np.concatenate(tiles,axis=1);heading=np.full((54,sheet.shape[1],3),248,np.uint8);cv2.putText(heading,f'{c} frame_{f:06d}  |  {crop_label}',(12,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1,cv2.LINE_AA);cv2.putText(heading,'Completed output comparison only; never used as recognition input.',(12,44),cv2.FONT_HERSHEY_SIMPLEX,.45,(40,40,40),1,cv2.LINE_AA)
 imagepath=EVIDENCE/f'{c}_{f:06d}.jpg';success,encoded=cv2.imencode('.jpg',np.concatenate([heading,sheet]),[cv2.IMWRITE_JPEG_QUALITY,92])
 if not success:raise ValueError('证据图编码失败')
 with imagepath.open('xb') as stream:stream.write(encoded.tobytes())
 return out

def main():
 EVIDENCE.mkdir();cv2.setNumThreads(1)
 with (OUT/'results/quality_common_region_comparison.csv').open(encoding='utf-8-sig') as stream:comparison=list(csv.DictReader(stream))
 with (OUT/'results/quality_all_accepted.csv').open(encoding='utf-8-sig') as stream:details=list(csv.DictReader(stream))
 keys=FOCUS|REGRESS
 for v in ['v3','v3.1']:
  top=sorted([r for r in comparison if r['version']==v],key=lambda r:float(r['coordinate_difference']),reverse=True)[:8];keys|={(r['camera'],int(r['frame'])) for r in top}
 keys|={(r['camera'],int(r['frame'])) for r in details if r.get('agrees_with_independent_geometry')=='False'}
 records=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for i,rows in enumerate(pool.map(audit_images,sorted(keys))):
   records.extend(rows)
   if (i+1)%20==0:print(json.dumps({'event':'image_audit','done':i+1,'total':len(keys)}),flush=True)
 write_csv(OUT/'results/image_record_checks.csv',records)
 summary=dict(camera_frames=len(keys),version_image_checks=len(records),fullsize_passed=sum(r['fullsize_matches_csv_and_raw'] for r in records),fullsize_failed=sum(not r['fullsize_matches_csv_and_raw'] for r in records),fourview_passed=sum(r.get('fourview_matches_record') is True for r in records),fourview_failed=sum(r.get('fourview_matches_record') is False for r in records),missing_local_crop_counts={v:sum(r.get('missing_panel_is_local_crop',False) for r in records if r['version']==v) for v in ['v3','v3.1']},scope='201个重点画面、15个退步画面和自动选取的最大偏差/身份冲突；后验核对，不提供初始化数据',supersedes='quality_and_images.log内未完成的图片核对；修正无历史坐标画面的全图展示与v1的Pillow绘图规则，原文件保留')
 with (OUT/'results/image_record_summary.json').open('x',encoding='utf-8') as stream:json.dump(summary,stream,ensure_ascii=False,indent=2)
 print(json.dumps({'event':'complete',**summary},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
