"""补充核对相对v1新增的10项输出图片，保持已有分析文件不变。"""
from image_record_audit import *
def main():
 keys=[k for k in ROWS['v1'] if ROWS['v1'][k]['识别状态']=='0' and ROWS['v3.1'][k]['识别状态']=='1']
 out=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for rows in pool.map(audit_images,sorted(keys)):out.extend(rows)
 write_csv(OUT/'results/new_accept_image_checks.csv',out)
 result={'camera_frames':len(keys),'fullsize_passed':sum(r['fullsize_matches_csv_and_raw'] for r in out),'fullsize_failed':sum(not r['fullsize_matches_csv_and_raw'] for r in out),'fourview_passed':sum(r.get('fourview_matches_record') is True for r in out),'fourview_failed':sum(r.get('fourview_matches_record') is False for r in out)}
 with (OUT/'results/new_accept_image_summary.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
