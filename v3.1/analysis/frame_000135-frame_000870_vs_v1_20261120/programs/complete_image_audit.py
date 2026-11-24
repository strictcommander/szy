"""补齐全部历史漏检和大坐标差画面，原始图片与识别结果只读。"""
from image_record_audit import *
def main():
 existing=set()
 for name in ['image_record_checks.csv','new_accept_image_checks.csv']:
  with (OUT/'results'/name).open(encoding='utf-8-sig') as f:existing|={(r['camera'],int(r['frame'])) for r in csv.DictReader(f)}
 required={k for k in ROWS['v1'] if ROWS['v1'][k]['识别状态']=='1' and any(ROWS[v][k]['识别状态']=='0' for v in ['v3','v3.1'])}
 with (OUT/'results/quality_common_region_comparison.csv').open(encoding='utf-8-sig') as f:required|={(r['camera'],int(r['frame'])) for r in csv.DictReader(f) if float(r['coordinate_difference'])>10}
 keys=sorted(required-existing);out=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for i,rows in enumerate(pool.map(audit_images,keys)):
   out.extend(rows)
   if (i+1)%20==0:print(json.dumps({'done':i+1,'total':len(keys)}),flush=True)
 write_csv(OUT/'results/additional_image_checks.csv',out)
 result={'camera_frames':len(keys),'fullsize_passed':sum(r['fullsize_matches_csv_and_raw'] for r in out),'fullsize_failed':sum(not r['fullsize_matches_csv_and_raw'] for r in out),'fourview_passed':sum(r.get('fourview_matches_record') is True for r in out),'fourview_failed':sum(r.get('fourview_matches_record') is False for r in out)}
 with (OUT/'results/additional_image_summary.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
