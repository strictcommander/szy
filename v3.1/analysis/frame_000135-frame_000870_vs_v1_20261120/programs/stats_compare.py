"""只读比较v1、v3和v3.1保存结果；不识别图片、不调用模型、不计算哈希。"""
from pathlib import Path
from collections import Counter
import csv,json,math,re,time
import numpy as np

ROOT=Path('/home/em/szy')
TASK=ROOT/'v3.1/analysis/frame_000135-frame_000870_vs_v1_20261120'
OUT=TASK/'results'
STEM='frame_000135-frame_000870'
CAMERAS=['BC-PC01-C0','BC-PC01-C1','BC-PC08-C0','BC-PC08-C1']
VERSIONS=['v1','v3','v3.1']
FOLDERS={'v1':ROOT/'v1/results','v3':ROOT/'v3/results/frame_000135-frame_000870_auto_v3_20261119',
         'v3.1':ROOT/'v3.1/results/frame_000135-frame_000870_auto_propagation_v4_20261119'}
FOCUS_RANGES={'BC-PC01-C0':[(189,214),(476,498)],'BC-PC01-C1':[(189,214),(502,524)],
              'BC-PC08-C0':[(347,366),(787,806)],'BC-PC08-C1':[(364,410),(603,610),(810,817)]}
FOCUS={(c,f) for c,ranges in FOCUS_RANGES.items() for start,end in ranges for f in range(start,end+1)}
CLAIMED_REGRESSIONS={('BC-PC01-C1',526)}|{('BC-PC08-C1',f) for f in [414,*range(422,427),*range(428,432),435,438,439,602]}
PAIRS=[('v1','v3'),('v1','v3.1'),('v3','v3.1')]
checks=[]
source_stats={}


def check(name,condition):
    checks.append(dict(name=name,passed=bool(condition)))
    if not condition:raise ValueError('核查失败：'+name)


def number(value):
    if value=='':return None
    result=float(value)
    if not math.isfinite(result):raise ValueError('坐标或测量字段含非有限数值')
    return result


def source_record(path):
    info=path.stat()
    source_stats[str(path)]=dict(size=info.st_size,mtime_ns=info.st_mtime_ns)


def dump(name,value):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def write_csv(name,rows,fields=None):
    if fields is None:
        if not rows:raise ValueError('空CSV需要显式列名')
        fields=list(rows[0])
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f:
        actual=list(csv.DictReader(f))
    check(name+'_rows',len(actual)==len(rows))


def load(version):
    path=FOLDERS[version]/(STEM+'_坐标明细.csv');source_record(path)
    with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    table={}
    for row in rows:
        match=re.fullmatch(r'frame_(\d{6})\.bmp',row['图片名'])
        if match is None:raise ValueError('非标准图片名')
        camera,frame=row['相机'],int(match.group(1));key=camera,frame
        if key in table:raise ValueError('相机帧号重复')
        if row['识别状态'] not in ['0','1']:raise ValueError('识别状态不是0/1')
        accepted=int(row['识别状态']);x,y=number(row['x_像素']),number(row['y_像素'])
        raw_x,raw_y=number(row['原始模型x_像素']),number(row['原始模型y_像素'])
        center_x,center_y=number(row['轮廓中心x_像素']),number(row['轮廓中心y_像素'])
        confidence=row['圆心确定度']
        if accepted:
            if x is None or y is None or not(0<=x<=4095 and 0<=y<=2999):raise ValueError('有效坐标缺失或越界')
            if confidence not in ['可确认','不确定']:raise ValueError('有效点确定度异常')
            if (x,y)!=(raw_x,raw_y):raise ValueError('正式坐标与模型原始坐标不一致')
        elif x is not None or y is not None or confidence!='无法判断':raise ValueError('缺失点有正式坐标或错误确定度')
        table[key]=dict(version=version,camera=camera,frame=frame,file=row['图片名'],accepted=accepted,
            confidence=confidence,x=x,y=y,raw_x=raw_x,raw_y=raw_y,center_x=center_x,center_y=center_y,
            center_distance=number(row['中心差_像素']),major=number(row['轮廓长轴_像素']),minor=number(row['轮廓短轴_像素']),
            ellipse_residual=number(row['轮廓残差']),visibility_logit=number(row['模型可见性分数']),
            reason=row['原因'],reference=row['参考图片名'],clip=row['片段编号'])
    expected={(c,f) for c in CAMERAS for f in range(135,871)}
    check(version+'_unique_complete_keys',set(table)==expected and len(rows)==2944)
    # 另一张导出表用于检查状态与确定度是否一致，不将其当作独立识别真值。
    recognition=FOLDERS[version]/(STEM+'_识别结果.csv');source_record(recognition)
    with recognition.open(encoding='utf-8-sig',newline='') as f:wide=list(csv.DictReader(f))
    check(version+'_wide_rows',len(wide)==736)
    wide_keys=set()
    for row in wide:
        frame=int(Path(row['图片名']).stem.removeprefix('frame_'))
        if frame in wide_keys:raise ValueError('识别结果表帧号重复')
        wide_keys.add(frame)
        for camera in CAMERAS:
            d=table[camera,frame]
            if int(row[camera+'_识别状态'])!=d['accepted'] or row[camera+'_圆心确定度']!=d['confidence']:
                raise ValueError('识别表与明细表不一致')
    check(version+'_wide_detail_match',wide_keys==set(range(135,871)))
    return table


def distributions(values):
    a=np.asarray(values,float)
    if len(a)==0:return dict(count=0,mean=None,rms=None,q0=None,q25=None,q50=None,q75=None,q90=None,q95=None,q99=None,q100=None,iqr_upper=None,above_iqr_upper=0,above_2_px=0,above_5_px=0,above_10_px=0,above_20_px=0)
    quantiles=np.quantile(a,[0,.25,.5,.75,.9,.95,.99,1],method='linear')
    upper=float(quantiles[3]+1.5*(quantiles[3]-quantiles[1]))
    result=dict(count=len(a),mean=float(a.mean()),rms=float(np.sqrt(np.mean(a*a))))
    result.update({key:float(value) for key,value in zip(['q0','q25','q50','q75','q90','q95','q99','q100'],quantiles)})
    result.update(iqr_upper=upper,above_iqr_upper=int(np.sum(a>upper)),above_2_px=int(np.sum(a>2)),above_5_px=int(np.sum(a>5)),above_10_px=int(np.sum(a>10)),above_20_px=int(np.sum(a>20)))
    return result


def category(a,b):
    return {(1,1):'双方接受',(1,0):'相对基准减少',(0,1):'相对基准新增',(0,0):'双方拒绝'}[a,b]


def flat_record(key,tables):
    camera,frame=key
    out=dict(camera=camera,frame=frame,file=f'frame_{frame:06d}.bmp',focus_201=int(key in FOCUS),claimed_15_regression=int(key in CLAIMED_REGRESSIONS))
    for v in VERSIONS:
        d=tables[v][key]
        for field in ['accepted','confidence','x','y','raw_x','raw_y','center_x','center_y','center_distance','major','minor','ellipse_residual','visibility_logit','reason','reference','clip']:
            out[v+'_'+field]=d[field]
    for old,new in PAIRS:
        a,b=tables[old][key],tables[new][key];label=new+'_vs_'+old
        out[label+'_category']=category(a['accepted'],b['accepted'])
        out[label+'_distance_px']=math.hypot(b['x']-a['x'],b['y']-a['y']) if a['accepted'] and b['accepted'] else None
    return out



def write_common_three(tables):
    keys=sorted([k for k in tables['v1'] if all(tables[v][k]['accepted'] for v in VERSIONS)])
    records=[]
    for key in keys:
        r=flat_record(key,tables)
        r['v31_minus_v3_distance_to_v1_px']=r['v3.1_vs_v1_distance_px']-r['v3_vs_v1_distance_px']
        records.append(r)
    summaries=[]
    for camera in ['全部',*CAMERAS]:
        chosen=[r for r in records if camera=='全部' or r['camera']==camera]
        changes=[r['v31_minus_v3_distance_to_v1_px'] for r in chosen]
        for candidate in ['v3','v3.1']:
            summaries.append(dict(camera=camera,candidate=candidate,baseline='v1',cohort='三版本均接受',
                **distributions([r[candidate+'_vs_v1_distance_px'] for r in chosen])))
    overall=[r['v31_minus_v3_distance_to_v1_px'] for r in records]
    result=dict(cohort='三版本均接受的同一相机同一帧',count=len(keys),coordinate_summary=summaries,
        historical_difference_change=dict(closer_to_v1=sum(x < -1e-9 for x in overall),farther_from_v1=sum(x > 1e-9 for x in overall),
            equal_within_1e_9=sum(abs(x)<=1e-9 for x in overall),mean=float(np.mean(overall)) if overall else None,
            median=float(np.median(overall)) if overall else None),
        confirmed_counts={v:sum(tables[v][k]['confidence']=='可确认' for k in keys) for v in VERSIONS},
        note='只表示同一批画面对历史v1坐标的接近程度，不是精度提升或下降的判定。')
    write_csv('stats_common_all_three.csv',records)
    write_csv('stats_common_all_three_coordinate_summary.csv',summaries)
    dump('stats_common_all_three_summary.json',result)
    return result



def write_common_clear_centers(tables):
    source=OUT/'quality_all_accepted.csv';source_record(source)
    with source.open(encoding='utf-8-sig',newline='') as f:source_rows=list(csv.DictReader(f))
    quality={}
    for row in source_rows:
        version,camera,frame=row['version'],row['camera'],int(row['frame']);identity=version,camera,frame
        if identity in quality:raise ValueError('同一版本质量记录重复')
        original=tables[version][camera,frame]
        if original['accepted']!=1:raise ValueError('质量表包含未接受点')
        if abs(float(row['x_top'])-original['x'])>1e-8 or abs((2999-float(row['y_top']))-original['y'])>1e-8:
            raise ValueError('质量表点位不等于原CSV正式点')
        if row['clear_contour'] not in ['True','False','']:raise ValueError('清晰轮廓字段异常')
        row=dict(row,clear=None if row['clear_contour']=='' else row['clear_contour']=='True',distance=number(row['common_contour_center_distance']))
        if row['clear'] and not(float(row['minor_axis'])>=8 and float(row['ellipse_residual'])<=.05):
            raise ValueError('清晰轮廓标志与统一阈值不一致')
        quality[identity]=row
    expected={(v,c,f) for v in VERSIONS for (c,f),d in tables[v].items() if d['accepted']}
    check('quality_source_matches_all_accepted',set(quality)==expected)
    common=[key for key in tables['v1'] if all(tables[v][key]['accepted'] for v in VERSIONS)]
    chosen=[]
    for camera,frame in sorted(common):
        rows=[quality[v,camera,frame] for v in VERSIONS]
        if not all(r['clear'] for r in rows):continue
        if not all(r['containing_white_regions']=='1' and r['distance'] is not None for r in rows):
            raise ValueError('清晰共同点没有唯一公共白孔')
        if len({r['marker_id'] for r in rows})!=1 or len({r['minor_axis'] for r in rows})!=1 or len({r['ellipse_residual'] for r in rows})!=1:
            raise ValueError('三版并未使用同一白孔轮廓')
        record=dict(camera=camera,frame=frame,file=f'frame_{frame:06d}.bmp',marker_id=int(rows[0]['marker_id']),
            minor_axis_px=float(rows[0]['minor_axis']),ellipse_residual=float(rows[0]['ellipse_residual']),focus_201=int((camera,frame) in FOCUS))
        for v,r in zip(VERSIONS,rows):
            record[v+'_common_center_distance_px']=r['distance'];record[v+'_within_2_px']=int(r['distance']<=2)
        chosen.append(record)
    summaries=[]
    for camera in ['全部',*CAMERAS]:
        rows=[r for r in chosen if camera=='全部' or r['camera']==camera]
        for v in VERSIONS:
            distances=[r[v+'_common_center_distance_px'] for r in rows]
            passed=sum(d<=2 for d in distances)
            summaries.append(dict(version=v,camera=camera,**distributions(distances),within_2_px=passed,within_2_px_fraction=passed/len(rows) if rows else None))
    paired=[]
    for before,after in PAIRS:
        differences=[r[after+'_common_center_distance_px']-r[before+'_common_center_distance_px'] for r in chosen]
        paired.append(dict(comparison=after+'_vs_'+before,count=len(chosen),
            center_distance_decreased=sum(x < -1e-9 for x in differences),center_distance_increased=sum(x > 1e-9 for x in differences),
            equal_within_1e_9=sum(abs(x)<=1e-9 for x in differences),mean_change_px=float(np.mean(differences)),median_change_px=float(np.median(differences)),
            newly_within_2_px=sum(r[before+'_within_2_px']==0 and r[after+'_within_2_px']==1 for r in chosen),
            newly_outside_2_px=sum(r[before+'_within_2_px']==1 and r[after+'_within_2_px']==0 for r in chosen)))
    write_csv('stats_common_clear_center_observations.csv',chosen)
    write_csv('stats_common_clear_center_summary.csv',summaries)
    write_csv('stats_common_clear_center_paired_changes.csv',paired)
    result=dict(source=str(source),all_three_common_count=len(common),clear_common_count=len(chosen),
        rule='三版均接受同一相机同一帧，且同一原图缓存白孔短轴>=8px、归一化椭圆残差<=0.05；三版均落在该同一白孔内。',
        center_distance_unit='原图像素',summaries=summaries,paired_changes=paired,
        note='这是相对于同一图像白孔椭圆中心的一致性比较；图像椭圆中心不等于透视后的真实物理圆心，不代表绝对定位误差。')
    dump('stats_common_clear_center_summary.json',result)
    check('quality_source_unchanged',dict(size=source.stat().st_size,mtime_ns=source.stat().st_mtime_ns)==source_stats[str(source)])
    return result


def main():
    start=time.perf_counter();mapping=ROOT/'版本路径映射.json';source_record(mapping)
    version_labels=json.loads(mapping.read_text())['versions']
    check('focus_requested_201',len(FOCUS)==201)
    check('claimed_regressions_15',len(CLAIMED_REGRESSIONS)==15)
    tables={v:load(v) for v in VERSIONS};keys=sorted(tables['v1'],key=lambda x:(x[0],x[1]))
    common_three=write_common_three(tables)
    clear_common_centers=write_common_clear_centers(tables)
    overview=[]
    for v in VERSIONS:
        for camera in ['全部',*CAMERAS]:
            rows=[d for d in tables[v].values() if camera=='全部' or d['camera']==camera]
            counts=Counter(d['confidence'] for d in rows);accepted=sum(d['accepted'] for d in rows)
            overview.append(dict(version=v,description=version_labels[v],camera=camera,total=len(rows),accepted=accepted,rejected=len(rows)-accepted,
                confirmed=counts['可确认'],uncertain=counts['不确定'],unjudgeable=counts['无法判断'],accepted_fraction=accepted/len(rows),confirmed_fraction_of_accepted=counts['可确认']/accepted if accepted else None))
        vector=np.asarray([tables[v][k]['accepted'] for k in keys])
        check(v+'_count_independent_array',int(np.count_nonzero(vector))==next(x['accepted'] for x in overview if x['version']==v and x['camera']=='全部'))
    write_csv('stats_version_summary.csv',overview)
    matrix=[flat_record(k,tables) for k in keys];write_csv('stats_all_observations.csv',matrix)
    pair_rows=[];pair_summary=[];coordinate_summary=[];outliers=[]
    for old,new in PAIRS:
        label=new+'_vs_'+old;local=[]
        for key in keys:
            a,b=tables[old][key],tables[new][key];both=a['accepted'] and b['accepted']
            dx=b['x']-a['x'] if both else None;dy=b['y']-a['y'] if both else None
            local.append(dict(comparison=label,baseline=old,candidate=new,camera=key[0],frame=key[1],file=a['file'],
                baseline_accepted=a['accepted'],candidate_accepted=b['accepted'],category=category(a['accepted'],b['accepted']),
                baseline_x=a['x'],baseline_y=a['y'],candidate_x=b['x'],candidate_y=b['y'],dx_px=dx,dy_px=dy,distance_px=math.hypot(dx,dy) if both else None,
                baseline_confidence=a['confidence'],candidate_confidence=b['confidence'],baseline_reason=a['reason'],candidate_reason=b['reason'],focus_201=int(key in FOCUS)))
        global_distribution=distributions([r['distance_px'] for r in local if r['distance_px'] is not None]);cutoff=global_distribution['iqr_upper']
        for r in local:
            r['iqr_outlier_global']=int(r['distance_px'] is not None and r['distance_px']>cutoff)
            if r['iqr_outlier_global']:outliers.append(dict(r,iqr_upper_px=cutoff))
        pair_rows.extend(local)
        for camera in ['全部',*CAMERAS]:
            rows=[r for r in local if camera=='全部' or r['camera']==camera];counts=Counter(r['category'] for r in rows)
            summary=dict(comparison=label,camera=camera,total=len(rows),both_accepted=counts['双方接受'],lost_vs_baseline=counts['相对基准减少'],added_vs_baseline=counts['相对基准新增'],both_rejected=counts['双方拒绝'])
            summary['net_accepted_change']=summary['added_vs_baseline']-summary['lost_vs_baseline']
            pair_summary.append(summary)
            coordinate_summary.append(dict(comparison=label,camera=camera,**distributions([r['distance_px'] for r in rows if r['distance_px'] is not None])))
        check(label+'_categories_partition',sum(Counter(r['category'] for r in local).values())==2944)
        check(label+'_counts_reconcile',sum(r['candidate_accepted']-r['baseline_accepted'] for r in local)==sum(tables[new][k]['accepted']-tables[old][k]['accepted'] for k in keys))
    write_csv('stats_pair_summary.csv',pair_summary)
    write_csv('stats_coordinate_summary.csv',coordinate_summary)
    write_csv('stats_pair_observations.csv',pair_rows)
    common=sorted([r for r in pair_rows if r['distance_px'] is not None],key=lambda r:(r['comparison'],-r['distance_px'],r['camera'],r['frame']))
    write_csv('stats_common_coordinate_differences.csv',common)
    write_csv('stats_coordinate_outliers_iqr.csv',sorted(outliers,key=lambda r:(r['comparison'],-r['distance_px'])),fields=[*list(pair_rows[0]),'iqr_upper_px'])
    missing=[];added=[]
    for key in keys:
        for v in ['v3','v3.1']:
            base=tables['v1'][key];candidate=tables[v][key]
            record=dict(candidate_version=v,**flat_record(key,tables))
            if base['accepted'] and not candidate['accepted']:missing.append(record)
            if not base['accepted'] and candidate['accepted']:added.append(record)
    write_csv('stats_missing_vs_v1.csv',missing,fields=['candidate_version',*list(matrix[0])])
    write_csv('stats_added_vs_v1.csv',added,fields=['candidate_version',*list(matrix[0])])
    reasons=[]
    for v in ['v3','v3.1']:
        for scope in ['全部拒绝','v1接受而本版拒绝','重点201中v1接受而本版拒绝']:
            for camera in ['全部',*CAMERAS]:
                rows=[d for k,d in tables[v].items() if not d['accepted'] and (camera=='全部' or k[0]==camera)
                    and (scope=='全部拒绝' or tables['v1'][k]['accepted']) and (scope!='重点201中v1接受而本版拒绝' or k in FOCUS)]
                for reason,count in sorted(Counter(r['reason'] for r in rows).items()):reasons.append(dict(version=v,scope=scope,camera=camera,reason=reason,count=count))
    write_csv('stats_rejection_reasons.csv',reasons)
    focus=[r for r in matrix if r['focus_201']];write_csv('stats_focus_201_observations.csv',focus)
    focus_summary=[]
    for camera,ranges in FOCUS_RANGES.items():
        for lo,hi in ranges:
            subset=[(camera,f) for f in range(lo,hi+1)]
            row=dict(camera=camera,first_frame=lo,last_frame=hi,total=len(subset))
            for v in VERSIONS:row[v+'_accepted']=sum(tables[v][k]['accepted'] for k in subset)
            for old,new in PAIRS:
                counter=Counter(category(tables[old][k]['accepted'],tables[new][k]['accepted']) for k in subset)
                row[new+'_vs_'+old+'_lost']=counter['相对基准减少'];row[new+'_vs_'+old+'_added']=counter['相对基准新增']
            focus_summary.append(row)
    write_csv('stats_focus_ranges_summary.csv',focus_summary)
    regression_keys={k for k in keys if tables['v3'][k]['accepted'] and not tables['v3.1'][k]['accepted']}
    regressions=[r for r in matrix if (r['camera'],r['frame']) in regression_keys]
    write_csv('stats_v31_regressions_vs_v3.csv',regressions,fields=list(matrix[0]))
    claimed=[r for r in matrix if r['claimed_15_regression']];write_csv('stats_claimed_15_check.csv',claimed)
    improvements=[r for r in matrix if not tables['v3'][r['camera'],r['frame']]['accepted'] and tables['v3.1'][r['camera'],r['frame']]['accepted']]
    write_csv('stats_v31_gains_vs_v3.csv',improvements,fields=list(matrix[0]))
    check('actual_regressions_have_unique_keys',len(regressions)==len(regression_keys))
    focus_counts={v:sum(tables[v][k]['accepted'] for k in FOCUS) for v in VERSIONS}
    check('focus_matrix_201',len(focus)==201)
    check('missing_rows_reconcile',len(missing)==sum(r['lost_vs_baseline'] for r in pair_summary if r['camera']=='全部' and r['comparison'] in ['v3_vs_v1','v3.1_vs_v1']))
    check('all_source_files_unchanged',all(dict(size=Path(path).stat().st_size,mtime_ns=Path(path).stat().st_mtime_ns)==before for path,before in source_stats.items()))
    summary=dict(scope=dict(frames=[135,870],cameras=CAMERAS,unique_camera_frames=2944,baseline='v1',coordinate_system='原图像素，左下角像素中心，x向右y向上'),
        version_mapping=version_labels,sources=source_stats,common_all_three=common_three,common_clear_centers=clear_common_centers,version_summary=overview,pair_summary=pair_summary,coordinate_summary=coordinate_summary,
        focus=dict(requested_count=201,ranges=FOCUS_RANGES,accepted=focus_counts,range_summary=focus_summary),
        regression_check=dict(claimed_count=15,actual_count=len(regression_keys),matches_claimed=regression_keys==CLAIMED_REGRESSIONS,claimed_but_not_regressed=[dict(camera=c,frame=f) for c,f in sorted(CLAIMED_REGRESSIONS-regression_keys)],unlisted_regressions=[dict(camera=c,frame=f) for c,f in sorted(regression_keys-CLAIMED_REGRESSIONS)],frames=[dict(camera=c,frame=f) for c,f in sorted(regression_keys)]),
        outlier_rule='每个版本配对的所有共同接受点：距离大于Q75+1.5*(Q75-Q25)。分位数为线性插值；这是统计离群，不是错误判定。',
        coordinate_cohort_note='各配对只比较双方接受的图像，样本集合不同；只对共同接受点作坐标差统计。',
        limitations=['v1是半程序半AI历史对照，不是独立真值；接受数差异不能直接解释为准确率。','坐标差是两个版本二维输出之差，不是物理圆心误差。','圆心可确认是模型点与图像轮廓一致性门槛，不是绝对正确概率。','重点201是指定区间，不代表全部失败画面。'],
        no_images_read=True,no_gpu_used=True,no_hash=True,elapsed_seconds=time.perf_counter()-start,
        checks=dict(passed=sum(x['passed'] for x in checks),failed=sum(not x['passed'] for x in checks),details=checks))
    dump('stats_summary.json',summary)
    print(json.dumps(dict(version_summary=[r for r in overview if r['camera']=='全部'],pair_summary=[r for r in pair_summary if r['camera']=='全部'],coordinate_summary=[r for r in coordinate_summary if r['camera']=='全部'],focus_accepted=focus_counts,regressions=len(regression_keys),passed=summary['checks']['passed'],failed=summary['checks']['failed']),ensure_ascii=False),flush=True)


def independent_validate():
    """独立用标准库重算，复核已保存统计；不调用上面的统计实现。"""
    validations=[]
    def require(name,ok):
        validations.append(dict(name=name,passed=bool(ok)))
        if not ok:raise ValueError('独立复核失败：'+name)
    def csv_rows(path):
        with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
    def linear_quantile(values,fraction):
        values=sorted(values);position=(len(values)-1)*fraction;low=math.floor(position);high=math.ceil(position)
        return values[low]+(values[high]-values[low])*(position-low)
    def close(a,b):return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-10)
    def verify_distribution(name,values,record):
        wanted={'count':len(values),'mean':math.fsum(values)/len(values),'rms':math.sqrt(math.fsum(x*x for x in values)/len(values))}
        for percentile in [0,25,50,75,90,95,99,100]:wanted['q'+str(percentile)]=linear_quantile(values,percentile/100)
        require(name,all(close(wanted[k],record[k]) for k in wanted))
    original={v:FOLDERS[v]/(STEM+'_坐标明细.csv') for v in VERSIONS}
    before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in original.values()}
    raw={v:{(r['相机'],int(r['图片名'][6:12])):r for r in csv_rows(p)} for v,p in original.items()}
    report=json.loads((OUT/'stats_summary.json').read_text())
    accepted={v:{k for k,r in rows.items() if r['识别状态']=='1'} for v,rows in raw.items()}
    for r in report['version_summary']:
        keys=set(raw[r['version']]) if r['camera']=='全部' else {k for k in raw[r['version']] if k[0]==r['camera']}
        active=keys&accepted[r['version']]
        require(r['version']+r['camera']+'_counts',len(keys)==r['total'] and len(active)==r['accepted'] and len(keys-active)==r['rejected'] and sum(raw[r['version']][k]['圆心确定度']=='可确认' for k in active)==r['confirmed'])
    for r in report['pair_summary']:
        new,base=r['comparison'].split('_vs_');keys=set(raw[base]) if r['camera']=='全部' else {k for k in raw[base] if k[0]==r['camera']}
        a=accepted[base]&keys;b=accepted[new]&keys
        require(r['comparison']+r['camera']+'_partition',len(a&b)==r['both_accepted'] and len(a-b)==r['lost_vs_baseline'] and len(b-a)==r['added_vs_baseline'] and len(keys-(a|b))==r['both_rejected'])
    for r in report['coordinate_summary']:
        new,base=r['comparison'].split('_vs_');keys=accepted[base]&accepted[new]
        if r['camera']!='全部':keys={k for k in keys if k[0]==r['camera']}
        values=[math.hypot(float(raw[new][k]['x_像素'])-float(raw[base][k]['x_像素']),float(raw[new][k]['y_像素'])-float(raw[base][k]['y_像素'])) for k in keys]
        verify_distribution(r['comparison']+r['camera']+'_distances',values,r)
    quality={(r['version'],r['camera'],int(r['frame'])):r for r in csv_rows(OUT/'quality_all_accepted.csv')}
    common=set.intersection(*accepted.values());clear=[]
    for camera,frame in sorted(common):
        records=[quality[v,camera,frame] for v in VERSIONS]
        if all(r['clear_contour']=='True' for r in records):
            require(f'{camera}_{frame}_shared_contour',len({r['marker_id'] for r in records})==1 and all(r['containing_white_regions']=='1' and float(r['minor_axis'])>=8 and float(r['ellipse_residual'])<=.05 for r in records))
            clear.append((camera,frame))
    center_report=json.loads((OUT/'stats_common_clear_center_summary.json').read_text())
    require('clear_shared_cohort',center_report['all_three_common_count']==len(common) and center_report['clear_common_count']==len(clear))
    exported={(r['camera'],int(r['frame'])) for r in csv_rows(OUT/'stats_common_clear_center_observations.csv')}
    require('clear_cohort_export_keys',exported==set(clear))
    for r in center_report['summaries']:
        keys=clear if r['camera']=='全部' else [k for k in clear if k[0]==r['camera']]
        values=[float(quality[r['version'],c,f]['common_contour_center_distance']) for c,f in keys]
        verify_distribution(r['version']+r['camera']+'_shared_center_distances',values,r)
        count=sum(x<=2 for x in values)
        require(r['version']+r['camera']+'_within_2',count==r['within_2_px'] and close(count/len(values),r['within_2_px_fraction']))
    require('claimed_regressions_match',accepted['v3']-accepted['v3.1']==CLAIMED_REGRESSIONS)
    require('focus_201',len(FOCUS)==201 and all(len(accepted[v]&FOCUS)==n for v,n in [('v1',185),('v3',18),('v3.1',59)]))
    require('sources_size_mtime_unchanged',all((p.stat().st_size,p.stat().st_mtime_ns)==before[str(p)] for p in original.values()))
    result=dict(method='独立从原坐标CSV读取，用标准库集合、hypot和线性插值分位数重算；不复用主统计函数。',passed=sum(r['passed'] for r in validations),failed=sum(not r['passed'] for r in validations),details=validations,no_images_read=True,no_gpu_used=True,no_hash=True)
    dump('stats_independent_validation.json',result)
    return result

if __name__=='__main__':main()
