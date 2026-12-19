"""Aggregate-only G18/G19 output. No operator, data or model opens on import."""
import csv
import hashlib
import importlib.util
import io
import json
import math
import re
import sys
import zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'g18_budget_20261211'
def sha(b): return hashlib.sha256(b).hexdigest()
def check(ok,s):
    if not ok: raise ValueError(s)
OLD_TABLE=PREV/'tables.py'
check(sha(OLD_TABLE.read_bytes())=='1e33810da25e078472e37401719ebdaf3fb3be484662ee4fc366496b93cc73ad','prior disclosure code changed')
spec=importlib.util.spec_from_file_location('g18_signed_disclosure_rules',OLD_TABLE)
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
FORMS=old.FORMS
SEVEN=('asinmiss','extreme','logresvar','mdistance','gnorm','lz','u3')
TARGETS=('A','B')
SCOPES=('ALL58','CURRENT7_FIXED_OTHERS')
NAMES={'C9_shap.csv':'G18_five_source_SHAP.csv','C9_shap_density.csv':'C9_shap_density.csv','C9_shap_coverage.csv':'C9_shap_coverage.csv'}
G='G18_five_source_SHAP.csv'; P='benchmark_parity.csv'; R='ranking_stability.csv'; BGR='background_rank_stability.csv'
PARITY_FIELDS=('source','phase','width','people_band','result','sealed_mean','engine_mean','mean_signed_difference',
               'mean_absolute_difference','maximum_absolute_difference','pearson_r','maximum_repeat_error',
               'maximum_intermediate_context_error','seconds','peak_mib')
RANK_FIELDS=('source','people_band','result','spearman_seven','top_rank_set_agrees')
FIELDS={NAMES[k]:tuple(v)+('target','feature_scope') for k,v in old.SCHEMAS.items()}
FIELDS.update({P:PARITY_FIELDS,R:RANK_FIELDS,BGR:RANK_FIELDS})
SOURCE_SET=set(FORMS)|{'ALL_FIVE'}
DECISIONS={'COMPLETE','BUDGET_INFEASIBLE','PARITY_UNSTABLE','QC_FAILED','UNSUPPORTED'}
REASONS={'AC_COMPLETE','B_COMPLETE','MINIMUM_OVER_BUDGET','SHORT_FUNCTION_UNSTABLE','NATIVE_CONTEXT_NOT_VERIFIED',
         'FORMAL_PARITY_FAILED','WALLCLOCK','PILOT_NOT_SUPPORTED','LOW_ARCHIVE_AGREEMENT','B_RANK_NOT_MEASURED','TECHNICAL_FAILURE'}
METRIC={'elapsed_seconds','native_calls','native_attempts','oom_calls','native_reference_mid_max','native_rows','mask_states','cache_hits','max_additivity_error',
        'max_endpoint_error','max_archive_gap','pilot_calls','gpu_peak_mib','rank_spearman_seven',
        'projected_full58_hours','projected_current7_hours'}
COUNTS={'native_calls','native_attempts','oom_calls','native_rows','mask_states','cache_hits','pilot_calls'}
FLAGS={'comparison_rank_available','native_reference_checked','batch_dependence_seen','width_dependence_seen','repeat_instability_seen','native_reference_mid_pass'}
PUBLIC_OLD=PREV/'LQR_FI_G18_BUDGET_INFEASIBLE_历史与本次核准汇总_ChatGPT.zip'
HISTORIC_SHA='e448ba63aad4220463ab3d72aa5c4446e21de8815a8b244369fede528ac8aeaf'
VERS=('python','tabpfn','torch','cuda','numpy','pandas','scipy','sklearn','shap','tabpfn_extensions')

def runtime_versions():
    """Versions of modules actually loaded by the worker, not an unrelated shell's libraries."""
    from importlib.metadata import version,PackageNotFoundError
    v={k:None for k in VERS};v['python']='.'.join(map(str,sys.version_info[:3]))
    active_torch=getattr(sys.modules.get('local_models'),'torch',None)
    for k in VERS:
        if k in ('python','cuda') or k not in sys.modules:continue
        if k=='torch' and active_torch is None:continue
        x=getattr(active_torch if k=='torch' else sys.modules[k],'__version__',None)
        if x is None:
            try:x=version({'sklearn':'scikit-learn','tabpfn_extensions':'tabpfn-extensions'}.get(k,k))
            except PackageNotFoundError:pass
        if x is not None and re.fullmatch(r'[0-9][A-Za-z0-9.*+_-]{0,48}',str(x)):v[k]=str(x)
    x=getattr(getattr(active_torch,'version',None),'cuda',None)
    if x is not None and re.fullmatch(r'[0-9.]{1,12}',str(x)):v['cuda']=str(x)
    return v

def summarize(scores,q,ix,selected,phi,names,current,disease,history,forms,target,scope,xq):
    import numpy as np
    a=list(names); cur=list(current); ids=np.asarray(selected,dtype=int); sources=q.iloc[ids].db
    counts=sources.value_counts().to_dict()
    check(target in TARGETS and scope in SCOPES and len(a)==58 and set(cur)==set(SEVEN),'invalid frozen input or attribution definition')
    check(set(counts)==set(FORMS) and len(set(counts.values()))==1 and len(ids)//5 in (32,64,128),'invalid sampling coverage')
    if scope=='CURRENT7_FIXED_OTHERS':
        xq=np.asarray(xq)[:,[a.index(f) for f in cur]];a=cur
    rows=old.summarize(scores,q,ix,ids,phi,a,cur,disease,history,forms,'sample'+str(len(ids)//5),xq)
    return {NAMES[k]:[dict(r,target=target,feature_scope=scope) for r in v] for k,v in rows.items()}

def parity_row(source,phase,width,archive,endpoint,repeat_error,mid_error,seconds,peak_mib=None):
    import numpy as np
    check(source in SOURCE_SET and phase in ('PILOT','PILOT_ALL','FORMAL'),'parity scope')
    a=np.asarray(archive,dtype=float).reshape(-1); b=np.asarray(endpoint,dtype=float).reshape(-1)
    check(len(a)==len(b) and np.isfinite(a).all() and np.isfinite(b).all() and
          ((0<=a)&(a<=1)&(0<=b)&(b<=1)).all(),'parity array')
    r=dict.fromkeys(PARITY_FIELDS,None);n=len(a)
    r.update(source=source,phase=phase,width=int(width),people_band=old.band(n),result='support_not_releasable')
    if n<10: return r
    gap=b-a
    def err(x):
        if x is None or np.size(x)==0:return None
        v=np.asarray(x,dtype=float);check(np.isfinite(v).all(),'nonfinite parity');return float(np.max(np.abs(v)))
    corr=None if min(np.ptp(a),np.ptp(b))==0 else float(np.clip(np.corrcoef(a,b)[0,1],-1,1))
    r.update(result='estimated',sealed_mean=float(a.mean()),engine_mean=float(b.mean()),mean_signed_difference=float(gap.mean()),
             mean_absolute_difference=float(abs(gap).mean()),maximum_absolute_difference=float(abs(gap).max()),
             pearson_r=corr,maximum_repeat_error=err(repeat_error),maximum_intermediate_context_error=err(mid_error),
             seconds=None if seconds is None else float(seconds),peak_mib=None if peak_mib is None else float(peak_mib))
    return r

def rank_row(source,n,vector1,vector2):
    import numpy as np
    check(source in SOURCE_SET and type(n) in (int,np.int64,np.int32) and n>=0,'ranking scope')
    r=dict(source=source,people_band=old.band(n),result='support_not_releasable' if n<10 else 'not_measured',
           spearman_seven=None,top_rank_set_agrees=None)
    if n<10 or vector1 is None or vector2 is None:return r
    a,b=np.asarray(vector1,float),np.asarray(vector2,float)
    check(a.shape==b.shape==(7,) and np.isfinite(a).all() and np.isfinite(b).all(),'ranking shape')
    if np.ptp(a)==0 or np.ptp(b)==0:r['result']='undefined_ties';return r
    def midranks(x):
        return (x[None,:]<x[:,None]).sum(1)+.5*(x[None,:]==x[:,None]).sum(1)+.5
    r.update(result='estimated',spearman_seven=float(np.corrcoef(midranks(a),midranks(b))[0,1]),
             top_rank_set_agrees=int(np.array_equal(a==a.max(),b==b.max())))
    return r

def validate(tables,d):
    check(isinstance(tables,dict) and not set(tables)-set(FIELDS),'unknown aggregate file')
    keys={'decision','target','scope','per_source','width'}
    check(isinstance(d,dict) and keys<=d.keys() and not(d.keys()-keys-METRIC-FLAGS-{'reason_code','failed_stage','failed_check','environment','lock_sha256'}),'unknown decision key')
    check(d['decision'] in DECISIONS and d['target'] in (*TARGETS,'NONE') and d['scope'] in (*SCOPES,'NONE') and
          type(d['per_source']) is int and d['per_source'] in (0,32,64,128) and type(d['width']) is int and d['width'] in (0,1,8,32,64,128),'unknown disposition')
    for k in METRIC & d.keys():
        v=d[k]
        check(v is None or (type(v) in (float,int) and math.isfinite(v)
              and (k not in COUNTS or (type(v) is int and v>=0)) and (-1<=v<=1 if k=='rank_spearman_seven' else v>=0)),'invalid diagnostic metric')
    check('reason_code' not in d or d['reason_code'] in REASONS,'unknown reason')
    check(all(type(d[k]) is bool for k in FLAGS & d.keys()),'invalid diagnostic flag')
    check('failed_stage' not in d or d['failed_stage'] in {'STARTUP','PREP','PILOT','FORMAL','AGGREGATE','REVIEW','GUARD'},'unknown stage')
    if 'lock_sha256' in d:check(isinstance(d['lock_sha256'],str) and re.fullmatch('[0-9a-f]{64}',d['lock_sha256']),'software hash')
    if 'failed_check' in d:
        check(isinstance(d['failed_check'],str) and re.fullmatch(r'CHECK_AT_(OPERATOR|ENGINE|MATH|TABLES|BUDGET_ENGINE|LEGACY_PREP|R1_GATE)_L[0-9]{1,4}|NOT_CLASSIFIED',d['failed_check']),'unsafe failure location')
    if 'environment' in d:
        env=d['environment'];check(isinstance(env,dict) and set(env)==set(VERS) and
                                   all(v is None or isinstance(v,str) and re.fullmatch(r'[0-9][A-Za-z0-9.*+_-]{0,48}',v) for v in env.values()),'invalid versions')
    def empty(x):return x is None or x==''
    def qty(x,lo,hi):return not empty(x) and math.isfinite(float(x)) and lo<=float(x)<=hi
    for file,rows in tables.items():
        for r in rows: check(set(r)==set(FIELDS[file]),'unexpected report fields')
    check(len({(r['source'],r['phase'],r['width']) for r in tables.get(P,[])})==len(tables.get(P,[])) and
          all(len({r['source'] for r in tables.get(k,[])})==len(tables.get(k,[])) for k in (R,BGR)),'duplicate diagnostic panel')
    for r in tables.get(P,[]):
        check(r['source'] in SOURCE_SET and r['phase'] in ('PILOT','PILOT_ALL','FORMAL') and str(r['width']) in ('1','8','32','64','128') and old.valid_band(r['people_band']),'unexpected parity row')
        small=r['people_band'] in ('0','1-9')
        check(r['result']==('support_not_releasable' if small else 'estimated'),'parity disclosure status')
        if small:check(all(empty(r[f]) for f in PARITY_FIELDS[5:]),'small parity cell');continue
        for f in PARITY_FIELDS[5:]:
            if empty(r[f]):check(f in {'pearson_r','maximum_repeat_error','maximum_intermediate_context_error','seconds','peak_mib'},'missing parity summary')
            else:check(qty(r[f],-1 if f in ('pearson_r','mean_signed_difference') else 0,math.inf if f in ('seconds','peak_mib') else 1),'parity metric range')
    for r in list(tables.get(R,[]))+list(tables.get(BGR,[])):
        check(r['source'] in SOURCE_SET and old.valid_band(r['people_band']) and r['result'] in ('estimated','not_measured','support_not_releasable','undefined_ties'),'ranking status')
        if r['result']=='estimated':check(r['people_band'] not in ('0','1-9') and qty(r['spearman_seven'],-1,1) and str(r['top_rank_set_agrees']) in ('0','1'),'ranking disclosure')
        else:check(empty(r['spearman_seven']) and empty(r['top_rank_set_agrees']),'unmeasured rank')
    if d['decision']!='COMPLETE':
        check(not any(tables.get(n) for n in NAMES.values()),'partial attribution not publishable');return
    check(d['target'] in TARGETS and d['scope'] in SCOPES and d['per_source']>=32 and d['width']>0
          and all(k in tables for k in NAMES.values()) and tables.get(P)
          and qty(d.get('max_endpoint_error'),0,1e-4) and qty(d.get('max_additivity_error'),0,1e-8)
          and float(d['max_additivity_error'])<1e-8,'missing verification for completed attribution')
    if d['target']=='A':check(qty(d.get('max_archive_gap'),0,1e-4),'A diverged from archive')
    else:check(d.get('max_archive_gap') is not None,'B lacks comparison with archive')
    required=set(FORMS)
    check({r['source'] for r in tables[P] if r['phase']=='FORMAL' and r['result']=='estimated'}>=required,'incomplete formal archive comparison')
    if d['target']=='B':
        check({r['source'] for r in tables.get(R,[])}>=required,'missing B ranking disposition')
    restored={}
    for oldname,new in NAMES.items():
        rr=tables[new];restored[oldname]=[{k:r[k] for k in old.SCHEMAS[oldname]} for r in rr]
        check(all(r['target']==d['target'] and r['feature_scope']==d['scope'] for r in rr),'mixed explanation definitions')
    old.validate(restored,FORMS,'sample'+str(d['per_source']))
    for source in FORMS:
        features={r['feature'] for r in tables[G] if r['source']==source and r['stratum']=='all'}
        if features:check(len(features)==(58 if d['scope']=='ALL58' else 7) and set(SEVEN)<=features,'incorrect feature universe')

def note(t,d):
    def flag(k):
        v=d.get(k);return '已观察到' if v is True else '在所做测试中未观察到' if v is False else '未确定'
    def fmt(k):
        v=d.get(k);return '未测得' if v is None else f'{float(v):.6g}'
    target={'NONE':'未采用可报告的解释函数','A':'冻结衰弱评分；等同性仅限已测端点和中间状态',
            'B':'本次固定短查询函数（相同权重与训练支持，不是原批冻结评分函数）'}[d['target']]
    scope={'NONE':'未形成正式估计','ALL58':'全部58列','CURRENT7_FIXED_OTHERS':'固定每人的人口学、疾病及历史信息，仅扰动当前七项回应指标'}[d['scope']]
    reason={'COMPLETE':'完成预定抽样解释','BUDGET_INFEASIBLE':'预算内未完成','PARITY_UNSTABLE':'查询或重复预测的稳定性未满足约定条件',
            'QC_FAILED':'未通过数值或实施校验','UNSUPPORTED':'支持不足，未进入可报告估计'}[d['decision']]
    s=[f'# 五队列快速排列 SHAP：{reason}', '',
       '本轮只解释冻结的辅助 A4 BDR（aux_BDR_de908ef0f445e790b5176d00，32 个集成成员，温度 0.8，类别顺序 0/1/2）的未经校准 P(FI30≥0.20)。既有中国 T1 主模型性能、疾病与回应信息增量和既往解释均未改动。',
       '',f'解释目标：{target}。解释范围：{scope}。',
       f'小批组成影响：{flag("batch_dependence_seen")}；批宽影响：{flag("width_dependence_seen")}；相同输入重复不稳定：{flag("repeat_instability_seen")}。',
       'R1 曾在恢复终点时出现 MASKED_ENDPOINT。新测试即使发现短批差异，也不能追溯证明 R1 的唯一根因。',
       f'当前供比较的冻结预测最大绝对差：{fmt("max_archive_gap")}；解释函数端点最大绝对差：{fmt("max_endpoint_error")}；贡献加和最大绝对差：{fmt("max_additivity_error")}。',
       '',f'原生调用：{fmt("native_calls")}；被评价遮盖状态：{fmt("mask_states")}；缓存命中：{fmt("cache_hits")}；本轮实测时间（秒）：{fmt("elapsed_seconds")}。这些计数的定义和预算规则见执行代码。',
       '上一轮采用逐状态原批原位复算：55 次原生调用，实际用时 1,743.31 秒；按那种算法每库32人估计 184.7–244.7 小时。不能把两种算法的预测函数、测算工期或测得的调用次数直接等同。']
    if d.get('reason_code'):
        why={'AC_COMPLETE':'短批端点及受检中间态通过，按冻结评分的有限一致性解释报告。',
             'B_COMPLETE':'冻结权重的另一确定性查询函数通过自身核验。',
             'MINIMUM_OVER_BUDGET':'按本机实测，候选的每库32人最低档仍不在剩余预算内。',
             'SHORT_FUNCTION_UNSTABLE':'受检查询函数在同一输入、换批或中间状态复查时不满足稳定条件。',
             'NATIVE_CONTEXT_NOT_VERIFIED':'原批参照或其与短批的中间状态对照未通过。',
             'FORMAL_PARITY_FAILED':'正式样本的端点对应、贡献加和或与原评分的可比性校验未通过。',
             'WALLCLOCK':'累计计算时限到达，研究未自动延长。','PILOT_NOT_SUPPORTED':'没有足够可核对的先导条件，或未进入有效先导。',
             'LOW_ARCHIVE_AGREEMENT':'固定短批函数与原评分的配对差异或排序一致性不支持解释推广。',
             'B_RANK_NOT_MEASURED':'没有可报告的两个查询函数之间的七项排名比较。',
             'TECHNICAL_FAILURE':'执行或接口检查未能完成，不将技术停点解释为科学发现。'}
        s+=['','本次判定：'+why[d['reason_code']]]
    if d.get('failed_stage') or d.get('failed_check'):
        s+=['核准的故障位置：'+str(d.get('failed_stage',''))+' '+str(d.get('failed_check',''))+'。行号对应包内冻结代码，不导出原始报错或个人值。']
    if d.get('projected_full58_hours') is not None or d.get('projected_current7_hours') is not None:
        s.append(f'在当时剩余的计算预算内，本机按每来源32人估算：全58列 {fmt("projected_full58_hours")} 小时，固定其他信息的七项 {fmt("projected_current7_hours")} 小时（若未到该分支，记未测得）。这是预测耗时，而非已经运行时长。')
    if d.get('environment'):
        s.append('研究者工作进程中实际加载的软件版本：'+ '；'.join(f'{k} {d["environment"][k]}' for k in sorted(d['environment']) if d['environment'][k] is not None)+'。未加载或无法核实的版本在决策 JSON 中记 null。')
    if d['decision']=='COMPLETE':
        rr=t[G];cover=t['C9_shap_coverage.csv']
        nsrc=sum(r['stratum']=='all' and r['result']=='estimated' for r in cover)
        s+=['',f'每来源按同一预定序列不放回抽取 {d["per_source"]} 人；正式宽度 {d["width"]}。{nsrc}/5 个来源达到总体归因披露条件。',
            'G18_five_source_SHAP.csv 的平均绝对值和有向均值以概率百分点为单位。share_all 的分母是本次实际扰动的全部特征；七项条件解释时它不是对58列的份额。以两个已冻结训练背景、正反向排列近似计算，非精确穷举或因果效应。未实测特征的非零贡献不能解释为真实作答。',
            'G19：只披露支持充足的年龄、性别、教育层，不以学历代替识字。C9_shap_coverage.csv 记录不予披露的层；既有 AUROC 保持原评价名单，未对这些子样本重新估计性能。']
        if d['target']=='B':
            measured=sum(r['result']=='estimated' and r['source'] in FORMS for r in t.get(R,[]))
            s.append(f'改变了评分函数。逐来源配对均差、最大差及相关性见 benchmark_parity.csv 的 FORMAL 行。七项排名的成对复核可披露来源：{measured}/5。ranking_stability.csv 对比单条输入与使用训练背景固定填充的小批函数；background_rank_stability.csv 则对比两个背景的排列贡献。二者均不是五地原批全量 SHAP 排名。')
    else:s+=['','没有可报告的五队列归因或 G19 分层归因；任何未完成、未测或不稳定不代表特征贡献为零。']
    s+=['','旧中国 T1 的 person_calibrated 解释见 T1_China_既有放行解释.csv。本次 A4 与其模型、输出尺度、采样及背景均不同，只作并列参照，不把数值拼接或推广到其他来源。',
       '测速试点每地仅两人，单库数值不对外输出；若有足够支持，benchmark_parity.csv 中的 ALL_FIVE 是五地合计技术诊断，不是跨地性能汇总。表中空值表示未测、无定义或不满足披露条件，不代表差异或贡献为零。']
    return '\n'.join(s)+'\n'

def svg(rows):
    selected={r['source']:{s:None for s in SEVEN} for r in rows if r['stratum']=='all' and r['feature'] in SEVEN}
    if not selected:return None
    for r in rows:
        if r['stratum']=='all' and r['feature'] in SEVEN:selected[r['source']][r['feature']]=float(r['mean_absolute_SHAP_pp'])
    scale=max([v for feat in selected.values() for v in feat.values() if v is not None]+[.001])
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 328"><title>Current questionnaire response features, by cohort</title><rect width="1080" height="328" fill="white"/><g font-family="Arial, sans-serif" fill="#172733">',
         '<text x="22" y="29" font-size="19">Current questionnaire response features</text><text x="22" y="53" font-size="14">Mean absolute contribution (probability percentage points); common scale across panels</text>']
    for j,s in enumerate(FORMS):
        x=135+185*j
        out.append(f'<text x="{x}" y="84" font-size="15">{s}</text>')
        if s not in selected:out.append(f'<text x="{x}" y="109" font-size="12">Not releasable</text>')
        for i,f in enumerate(SEVEN):
            y=106+29*i
            if not j:out.append(f'<text x="22" y="{y+9}" font-size="13">{f}</text>')
            if s in selected:
                v=selected[s][f];w=110*v/scale
                out.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="10" fill="#246b89"/><text x="{x+max(4,w+4):.2f}" y="{y+9}" font-size="11">{v:.2f}</text>')
    out.append('</g></svg>');return ''.join(out).encode()

def _csv(columns,rows):
    s=io.StringIO(newline=''); writer=csv.DictWriter(s,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    return s.getvalue().encode('utf-8-sig')
def textrows(b,columns):
    csvdata=csv.DictReader(io.StringIO(b.decode('utf-8-sig'),newline=''))
    check(tuple(csvdata.fieldnames or [])==tuple(columns),'CSV header changed');return list(csvdata)

def render(tables,result):
    validate(tables,result)
    data={'G18_fast_decision.json':json.dumps(result,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2).encode(),
          '00_问题定位_CN.md':note(tables,result).encode('utf-8')}
    for k in (P,R,BGR):
        data[k]=_csv(FIELDS[k],tables.get(k,[]))
    if result['decision']=='COMPLETE':
        for n in NAMES.values():data[n]=_csv(FIELDS[n],tables[n])
        figure=svg(tables[G])
        if figure:data['G18_current_seven_by_source.svg']=figure
    return data

def write_review(review,tables,result):
    d=dict(result);d['lock_sha256']=sha((HERE/'fast_lock.json').read_bytes())
    d.setdefault('environment',runtime_versions())
    data=render(tables,d);path=Path(review)
    for k,b in data.items():
        p=path/k;check(p.resolve()==p and not p.is_symlink(),'redirected review item')
        p.write_bytes(b)
    return {k:sha(b) for k,b in data.items()}

def finish_reviewed_aggregate(released_zip,receipt_sha256,output_dir):
    packet=Path(released_zip).read_bytes()
    check(sha(packet)==receipt_sha256,'no matching approved receipt')
    with zipfile.ZipFile(io.BytesIO(packet)) as z:
        m=json.loads(z.read('MEMBER_SHA256.json'));keys=set(m)
        limit={'G18_fast_decision.json','00_问题定位_CN.md','G18_current_seven_by_source.svg'}|set(FIELDS)
        check(keys<=limit and keys|{'MEMBER_SHA256.json'}==set(z.namelist()) and len(z.namelist())==len(keys)+1 and not z.testzip(),'invalid reviewed ZIP')
        data={k:z.read(k) for k in keys};check(all(sha(data[k])==m[k] for k in data),'changed review members')
    d=json.loads(data['G18_fast_decision.json']);t={k:textrows(data[k],FIELDS[k]) for k in FIELDS if k in keys}
    check(render(t,d)==data,'noncanonical or unsafe report')
    historical=PUBLIC_OLD.read_bytes();check(sha(historical)==HISTORIC_SHA,'superseded archive changed')
    with zipfile.ZipFile(io.BytesIO(historical)) as z:
        cs=csv.DictReader(io.StringIO(z.read('24项核对_仅更新G18_G19.csv').decode('utf-8-sig'),newline=''));items=list(cs)
        with zipfile.ZipFile(io.BytesIO(z.read('历史交付_原样.zip'))) as zz:
            (old_t1,)=[n for n in zz.namelist() if n.endswith('/02_frozen/matched_explanations.csv')]
            t1=zz.read(old_t1)
    check(len(items)==24 and [r['编号'] for r in items]==[f'G{j:02d}' for j in range(1,25)],'original checklist mismatch')
    completed=d['decision']=='COMPLETE';ab='快速A4解释采用评分函数 '+d['target']+'、范围 '+d['scope']+'。' if completed else '快速解释未形成可报告的归因估计。'
    for j in (17,18):
        items[j]['本次验收结论']=ab if j==17 else '既有分层AUC保留。'+ab
        items[j]['证据定位（原放行文件名）']='G18_fast_decision.json；benchmark_parity.csv'+('；G18_five_source_SHAP.csv；C9_shap_coverage.csv' if completed else '')
        items[j]['已证实的范围']='见此次核准的完整范围、抽样及分项诊断；旧中国T1仅作参照。'
        items[j]['仍缺／不能据此声称']='不以短批等价检验代替五地精确全人群归因，也不以学历代替识字。'
        items[j]['后续处理']='本轮结束。'
    files=dict(data);files.update({'24项核对_快速解释更新.csv':_csv(cs.fieldnames,items),'历史交付_原样.zip':historical,
                                 'T1_China_既有放行解释.csv':t1,'本次人工核准.zip':packet})
    lock=(HERE/'fast_lock.json').read_bytes();reg=json.loads(lock);check(d.get('lock_sha256')==sha(lock),'release not bound to this software version')
    files['implementation/fast_lock.json']=lock
    for n in reg:
        check(Path(n).name==n and (n.endswith('.py') or n in ('METHOD_CN.md','RUN_G18_FAST.cmd')),'unexpected locked artifact')
        b=(HERE/n).read_bytes();check(sha(b)==reg[n],'implementation changed');files['implementation/'+n]=b
    contents={k:sha(v) for k,v in files.items()};manifest='SHA256.json'
    out=Path(output_dir)/('LQR_FI_G18_FAST_'+d['decision']+'_ChatGPT.zip')
    def verified(p):
        with zipfile.ZipFile(p) as z:
            check(set(z.namelist())==set(files)|{manifest} and len(z.namelist())==len(files)+1 and not z.testzip()
                  and json.loads(z.read(manifest))==contents and all(sha(z.read(k))==v for k,v in contents.items()),'final ZIP validation')
    if not out.exists():
        from uuid import uuid4
        tmp=out.with_name(out.name+'.'+uuid4().hex+'.partial')
        with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED) as z:
            for name,value in files.items():z.writestr(name,value)
            z.writestr(manifest,json.dumps(contents,ensure_ascii=False,sort_keys=True,indent=2))
        verified(tmp);tmp.rename(out)
    verified(out);return out
