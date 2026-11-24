"""将已核验数据汇入中文报告和离线逐帧浏览页；不修改源结果。"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,csv,math,html
from quality_and_images import ROWS,FOCUS,REGRESS,RUNS,OUT,point
R=OUT/'results'
def read_csv(name):
 with (R/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def load(name):return json.loads((R/name).read_text())
def table(headers,rows):
 return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(str(x) for x in row)+' |' for row in rows])
def write_new(path,text):
 with path.open('x',encoding='utf-8') as f:f.write(text)
def main():
 stats=load('stats_summary.json');summary=[r for r in stats['version_summary'] if r['camera']=='全部']
 version_table=table(['版本','输出坐标的画面','圆心可确认','相对v1缺失','相对v1新增'],[[r['version'],r['accepted'],r['confirmed'],{'v1':'—','v3':222,'v3.1':189}[r['version']],{'v1':'—','v3':8,'v3.1':10}[r['version']]] for r in summary])
 focus=read_csv('stats_focus_ranges_summary.csv')
 focus_table=table(['相机','帧范围','画面数','v1接受','v3接受','v3.1接受','v3.1相对v1缺失'],[[r['camera'].replace('BC-PC',''),f"{r['first_frame']}至{r['last_frame']}",r['total'],r['v1_accepted'],r['v3_accepted'],r['v3.1_accepted'],r['v3.1_vs_v1_lost']] for r in focus])
 retry_file=sorted(R.glob('retry_regressions_*.csv'))[-1];regress=read_csv(retry_file.name);regress_table=[]
 for row in regress:
  if row['v31_reason']=='模型点不在唯一合格黑底白孔内':reason='正向点出孔';margin=abs(float(row['v31_fine_signed_margin_to_v3_candidate_px']))
  elif row['v31_reason']=='正向与反向关联未落在同一白孔':reason='目标反向点出孔';margin=abs(float(row['v31_reverse_signed_margin_to_v3_candidate_px']))
  elif row['v31_reason']=='反向关联未回到同一来源白孔':reason='来源反向点出孔';margin=abs(float(row['v31_reverse_source_margin_px']))
  else:raise ValueError('未覆盖的拒绝类型')
  label=f"{row['camera'].replace('BC-PC','')}/{row['frame']}";link=f"[{label}](../evidence_checked/{row['camera']}_{int(row['frame']):06d}.jpg)"
  regress_table.append([link,f"{row['v3_reference_frame']} / {row['v31_reference_frame']}",f"{row['v3_gap_frames']} / {row['v31_gap_frames']}",reason,f'{margin:.3f}'])
 regression_table=table(['画面','v3参考 / v3.1参考','帧距','直接拒绝原因','孔外距离/像素'],regress_table)
 checks=[]
 for name in ['image_record_checks.csv','new_accept_image_checks.csv','additional_image_checks.csv']:checks+=read_csv(name)
 keys={(r['camera'],int(r['frame'])) for r in checks}
 assert len(checks)==3*len(keys)
 assert FOCUS<=keys and REGRESS<=keys
 for k in ROWS['v1']:
  if ROWS['v1'][k]['识别状态']=='1' and any(ROWS[v][k]['识别状态']=='0' for v in ['v3','v3.1']):assert k in keys
 full_pass=sum(r['fullsize_matches_csv_and_raw']=='True' for r in checks);full_fail=sum(r['fullsize_matches_csv_and_raw']!='True' for r in checks)
 panel_pass=sum(r.get('fourview_matches_record')=='True' for r in checks);panel_fail=sum(r.get('fourview_matches_record')=='False' for r in checks)
 assert full_fail==panel_fail==0
 assert all((OUT/'evidence_checked'/f'{c}_{f:06d}.jpg').exists() for c,f in keys)
 numeric=load('stats_independent_validation.json');retry=load(sorted(R.glob('retry_scheduler_replay_*.json'))[-1].name);detector=load('detector_selfcheck.json')
 validation=dict(status='passed',camera_frames=len(keys),fullsize_image_checks=dict(passed=full_pass,failed=full_fail),fourview_panel_checks=dict(passed=panel_pass,failed=panel_fail),all_image_checks=dict(passed=full_pass+panel_pass,failed=full_fail+panel_fail),numerical_validation=dict(passed=numeric['passed'],failed=numeric['failed']),candidate_diagnostic_checks=detector,scope='覆盖201项重点、15项退步、v3或v3.1相对v1的全部缺失、超过10像素差异、相对v1新增10项；检查解码像素及坐标一致性，不等于真实识别准确率')
 assert numeric['failed']==0 and detector['failed']==0
 write_new(R/'analysis_validation.json',json.dumps(validation,ensure_ascii=False,indent=2))
 paragraph=f"已将{len(keys)}个不同相机画面的三个版本记录与实际图片核对，覆盖全部重点区间、15项退步、v3或v3.1相对v1的全部缺失、超过10像素的坐标差异，以及新增10项。原尺寸图片检查{full_pass}项通过、{full_fail}项失败；四视角面板检查{panel_pass}项通过、{panel_fail}项失败。红点位置与CSV一致，没有发现导出导致的坐标错位。Pillow与OpenCV两版绘图的栅格差异已分别处理。"
 report=(OUT/'programs/report_template.txt').read_text().replace('其中有589项还能用当前画面独立四点几何身份复查','1018项里有589项还能用当前画面独立四点几何身份复查').replace('原尺寸缺失图本身没有添加红点','已核对的原尺寸缺失图没有添加红点')
 for old,new in [('{{VERSION_TABLE}}',version_table),('{{REGRESSION_TABLE}}',regression_table),('{{FOCUS_TABLE}}',focus_table),('{{RETRY_REGRESSION_FILE}}',retry_file.name),('{{IMAGE_AUDIT_PARAGRAPH}}',paragraph)]:report=report.replace(old,new)
 assert '{{' not in report
 write_new(R/'右翼白点效果对比与优化方案.md',report)
 filters={r['camera']+'_'+str(int(r['frame'])):r for r in read_csv('detector_filter_cases.csv')}
 friendly={'outer_area_above_image_fraction':'黑底连背景/黑区域过大','rectified_center_offset_above_024':'白孔在黑框中偏心超限','rectified_circle_ratio_above_145':'黑框透视校正后圆形比例超限','single_threshold_pass':'只有一个固定阈值通过','black_region_has_multiple_white_holes':'黑区多白孔'}
 payload=[]
 for c,f in sorted(ROWS['v1']):
  k=(c,f);rows=[ROWS[v][k] for v in ['v1','v3','v3.1']];flags=[int(r['识别状态']) for r in rows];a,b=point(rows[0]),point(rows[2]);delta=math.dist(a,b) if a and b else None
  evidence=f'../evidence_checked/{c}_{f:06d}.jpg' if k in keys else None
  detail=filters.get(c+'_'+str(f));payload.append(dict(camera=c,frame=f,states=flags,confidence=[r['圆心确定度'] for r in rows],reasons=[r['原因'] for r in rows],delta=delta,focus=k in FOCUS,regression=k in REGRESS,lost_v31=flags[0]==1 and flags[2]==0,lost_v3=flags[0]==1 and flags[1]==0,new_v31=flags[0]==0 and flags[2]==1,evidence=evidence,detector_reason=friendly.get(detail['deepest_failure'],'') if detail else ''))
 write_new(R/'viewer_data.json',json.dumps(payload,ensure_ascii=False,indent=2))
 page=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>右翼白点：v1、v3、v3.1逐帧对比</title>
<style>body{font-family:system-ui,"Microsoft YaHei",sans-serif;margin:0;background:#f4f6f8;color:#192b3b}main{max-width:1280px;margin:auto;padding:28px}h1{font-size:25px;margin:0 0 12px}p{line-height:1.7}a{color:#145b9a}section{background:white;border:1px solid #cbd5df;border-radius:8px;padding:20px;margin:18px 0}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.card{background:#eef3f8;padding:14px;border-radius:6px}.card strong{display:block;font-size:28px}.controls{display:flex;flex-wrap:wrap;gap:14px;align-items:end}label{display:grid;gap:5px}select,input,button{font:inherit;border:1px solid #8c9da9;border-radius:4px;padding:8px;background:#fff;color:#192b3b}button{cursor:pointer}button:focus,select:focus,input:focus{outline:3px solid #e59400}.tablewrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;text-align:left;border-bottom:1px solid #d8e0e6;vertical-align:top}th{background:#edf2f6;white-space:nowrap}.status{font-weight:600}.missing{color:#7c2932}.accepted{color:#145568}.muted{color:#4e5f6b;font-size:13px}.image-row td{background:#f6f8fa}.image-row img{display:block;width:100%;max-width:1120px;height:auto;border:1px solid #abb9c5}.reason{font-size:13px;margin:8px 0}.pager{display:flex;align-items:center;gap:14px;margin:16px 0}footer{font-size:13px;color:#4e5f6b;margin:24px 0}@media(max-width:700px){main{padding:12px}.cards{grid-template-columns:repeat(2,1fr)}section{padding:12px}h1{font-size:22px}}</style>
<main><h1>右翼白点：v1、v3、v3.1逐帧对比</h1><p>v3.1仍有189项相对v1缺失。它比v3新增50项、丢失15项；圆心定位没有全面改善。v1是历史对照，不是独立真值。</p><div class="cards"><div class="card">v1输出坐标<strong>1197</strong>圆心可确认449</div><div class="card">v3输出坐标<strong>983</strong>圆心可确认379</div><div class="card">v3.1输出坐标<strong>1018</strong>圆心可确认339</div><div class="card">v3.1相对v1缺失<strong>189</strong>其中候选筛选失败95</div></div>
<section><p><a href="右翼白点效果对比与优化方案.md">完整分析与优化方案</a> · <a href="stats_missing_vs_v1.csv">全部相对漏检CSV</a> · <a href="detector_filter_cases.csv">95项候选诊断</a> · <a href="__RETRYFILE__">15项退步明细</a> · <a href="analysis_validation.json">核验汇总</a></p><p class="muted">同一947项清晰白孔，距共同轮廓中心≤2像素的数量：v1为408，v3为371，v3.1为330。版本坐标差和轮廓中心距离都不是真实误差。</p></section>
<section><div class="controls"><label>相机<select id="camera"><option value="">全部相机</option><option>BC-PC01-C0</option><option>BC-PC01-C1</option><option>BC-PC08-C0</option><option>BC-PC08-C1</option></select></label><label>比较范围<select id="scope"><option value="focus">指定重点201项</option><option value="lost31">v3.1相对v1缺失189项</option><option value="lost3">v3相对v1缺失222项</option><option value="regression">v3.1相对v3退步15项</option><option value="new31">v3.1相对v1新增10项</option><option value="bigdelta">v3.1与v1相差超过10像素</option><option value="evidence">已核对实际图片的画面</option><option value="all">全部2944项</option></select></label><label>帧号<input id="frame" type="text" inputmode="numeric" placeholder="例如 526" aria-label="按帧号过滤"></label><label>排序<select id="sort"><option value="frame">相机、帧号</option><option value="delta">坐标差从大到小</option></select></label></div>
<p id="count" aria-live="polite"></p><div class="tablewrap"><table><thead><tr><th>画面</th><th>v1</th><th>v3</th><th>v3.1</th><th>v3.1与v1坐标差</th><th>后验诊断</th><th>实际图片</th></tr></thead><tbody id="rows"></tbody></table></div><div class="pager"><button id="prev">上一页</button><span id="page" aria-live="polite"></span><button id="next">下一页</button></div>
<p class="muted">图片顺序为原图、v1、v3、v3.1。对比裁图只根据已完成输出确定；三版均无坐标时显示全图。证据图仅作显示缩放和JPEG压缩，像素核验使用原始BMP/PNG。点击图片可打开大图。</p></section><footer>离线分析；不加载网络资源、不运行识别，也不改变任何原图或识别结果。生成时间：__DATE__。</footer></main>
<script>const DATA=__DATA__;let page=0;const PAGE_SIZE=25;const $=id=>document.getElementById(id);const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function choose(rows,scope,camera,frame,sort){let out=rows.filter(r=>(!camera||r.camera===camera)&&(!frame||String(r.frame).includes(frame))&&(scope==='all'||scope==='focus'&&r.focus||scope==='lost31'&&r.lost_v31||scope==='lost3'&&r.lost_v3||scope==='regression'&&r.regression||scope==='new31'&&r.new_v31||scope==='bigdelta'&&r.delta!==null&&r.delta>10||scope==='evidence'&&r.evidence));if(sort==='delta')out.sort((a,b)=>(b.delta??-1)-(a.delta??-1));return out;}
function state(r,i){return '<span class="status '+(r.states[i]?'accepted':'missing')+'">'+(r.states[i]?'有坐标':'缺失')+'</span><br><span class="muted">'+esc(r.confidence[i])+'</span>';}
function render(){let list=choose(DATA,$('scope').value,$('camera').value,$('frame').value.trim(),$('sort').value);let pages=Math.max(1,Math.ceil(list.length/PAGE_SIZE));page=Math.max(0,Math.min(page,pages-1));$('count').textContent='当前 '+list.length+' 个相机画面';$('page').textContent=(page+1)+' / '+pages;$('prev').disabled=page===0;$('next').disabled=page>=pages-1;let subset=list.slice(page*PAGE_SIZE,(page+1)*PAGE_SIZE);$('rows').innerHTML=subset.map((r,i)=>{let id='e'+i;return '<tr><td>'+esc(r.camera.replace('BC-PC',''))+' / '+String(r.frame).padStart(6,'0')+'</td><td>'+state(r,0)+'</td><td>'+state(r,1)+'</td><td>'+state(r,2)+'</td><td>'+(r.delta===null?'无共同坐标':r.delta.toFixed(3)+' px')+'</td><td>'+esc(r.detector_reason||r.reasons[2])+'</td><td>'+(r.evidence?'<button data-open="'+id+'">展开对照图</button>':'无图片抽查')+'</td></tr>'+(r.evidence?'<tr id="'+id+'" class="image-row" hidden><td colspan="7"><p class="reason">v1：'+esc(r.reasons[0])+'<br>v3：'+esc(r.reasons[1])+'<br>v3.1：'+esc(r.reasons[2])+'</p><a href="'+esc(r.evidence)+'" target="_blank" rel="noopener"><img loading="lazy" src="'+esc(r.evidence)+'" alt="'+esc(r.camera)+' '+r.frame+' 原图与三版本实际标记结果"></a></td></tr>':'');}).join('');}
['camera','scope','frame','sort'].forEach(id=>$(id).addEventListener(id==='frame'?'input':'change',()=>{page=0;render()}));$('prev').onclick=()=>{page--;render()};$('next').onclick=()=>{page++;render()};$('rows').addEventListener('click',e=>{let id=e.target.getAttribute('data-open');if(id){let row=$(id);row.hidden=!row.hidden;e.target.textContent=row.hidden?'展开对照图':'收起对照图'}});render();
</script></html>'''
 page=page.replace('__DATA__',json.dumps(payload,ensure_ascii=False).replace('</','<\\/')).replace('__RETRYFILE__',retry_file.name).replace('__DATE__',datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y-%m-%d %H:%M'))
 write_new(R/'重点画面对比浏览.html',page)
 manifest=dict(created=datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),report='results/右翼白点效果对比与优化方案.md',viewer='results/重点画面对比浏览.html',source_mapping='/home/em/szy/版本路径映射.json',versions=stats['version_mapping'],raw_root='/home/em/szy/input',new_recognition_run=False,originals_modified=False,hash_used=False,evidence_images=len(keys),image_checks=validation['all_image_checks'],interpretation='旧输出仅在新结果完成后的分析中使用；所有图和判断指标来自程序，GPT未人工点选目标')
 write_new(OUT/'manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
 print(json.dumps(manifest,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
