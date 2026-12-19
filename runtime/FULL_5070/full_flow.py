"""Five complete representative cohorts, strict local checks and aggregate-only release."""
import csv,io,json,math,zipfile
import numpy as np
import aggregate as agg
import fastengine,fasttables as ft,four,pair5070
import engine_full as eng
from vault import Fault,need,encode,key,prefix

SOURCES=eng.SOURCE_ORDER
band=ft.old.band
FEATURE=tuple(k for k in agg.FULL_FIELDS if k!="target")
SEVEN=FEATURE+("rank_seven",)
QC=("source","people_band","local_checks","mean_abs_gap","max_abs_gap","pearson_r",
    "max_repeat","max_pack_error","max_additivity","donor_rank","spearman_seven","top_rank_set_agrees")
FIXED=dict(version=eng.VERSION,status="LOCAL_INDEPENDENT_FULL_COMPLETE",local_checks="PASS",
           cross_machine_equivalence_claimed=False,definition="A4_BDR_B_uncalibrated_P_frail",
           scope="FIVE_FULL_REPRESENTATIVE_FORMS_ALL58",width=128,device="RTX5070_DEFAULT",
           model="TabPFN-2.0.9",torch="2.7.1+cu128",backgrounds=2,paths_per_person=4)
NOTE="""G18　新机独立全量结果
计算范围为五库留出测试集及中国外部集各自冻结的代表问卷，按库分别汇总。
解释对象为 A4/BDR 的 B 口径，固定 128 行上下文中未经校准的衰弱类别概率。
使用原 58 列、2 个训练背景和每人 4 条置换路径。未评估结局、AUC 或新模型。
G18_FULL_58.csv 每库 58 行，绝对与有符号平均贡献以百分点计，份额为比例。
G18_CURRENT_7.csv 从同一 58 项解释提取当次 7 项，另给七项内份额与排名。
贡献排名按披露的四位小数平均绝对贡献降序，并列同名次。原始观测与模型可用性分列。
G18_QC.csv 对照本机原生与固定短批次，误差按概率计，背景稳定性基于两套七项绝对贡献排名。
SUMMARY.json 记录独立运行口径和原 CHARLS 32 人跨机分箱状态。INCONCLUSIVE 表示一致性未确认。
即使该项为 MATCH 也只代表本次 32 人分箱一致。整套结果独立报告，不与旧机混用。
未使用两块测速充抵全量进度。推理秒数仅累计本次独立运行的有效 128 行调用，不含暂停及准备。
此包仅含汇总，未经研究者另行授权不得外发。个体结果与断点仅保存在本机加密工作区。
"""

def progress(slots,total):
    need(type(total) is int and total>0,"EMPTY_PLAN")
    saved=prefix(slots,"block",total)
    pending=prefix(slots,"call",512)
    n=prefix(slots,"native",53)
    need(len(slots)==saved+pending+n+int("complete" in slots) and
         (saved<total or not pending) and ("complete" not in slots or saved==total),"CHECKPOINT_SHAPE")
    return saved,pending

def parity(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    need(a.shape==b.shape and a.ndim==1 and len(a)>0 and
         all(np.isfinite(v).all() and ((v>=0)&(v<=1)).all() for v in (a,b)) and
         fastengine.archive_agreement(a,b,True),"LOCAL_NATIVE_AGREEMENT")
    d=np.abs(a-b)
    rho=float(np.clip(np.corrcoef(a,b)[0,1],-1.,1.)) if np.ptp(a)>0 else None
    return float(d.mean()),float(d.max()),rho

def moment(d,raw):
    a=raw[d["rows"]]
    b=np.asarray(d["endpoint"],float)
    gap=np.abs(a-b)
    ma,mb=a.mean(),b.mean()
    vals=(ma,mb,np.sum((a-ma)**2),np.sum((b-mb)**2),np.dot(a-ma,b-mb),gap.mean(),gap.max())
    return dict(moments=list(map(float,vals)),repeat=d["repeat"],mid=d["mid"],add=d["add"])

def summarize(s,ids,q,x,raw,parts):
    n=len(ids)
    need(n>=32 and np.array_equal(np.concatenate([d["rows"] for d in parts]),ids),"COHORT_ORDER")
    g=q.iloc[ids]
    need(g.db.eq(s).all() and g.family.eq(agg.FORMS[s]).all() and g.person.is_unique,"COHORT_MEMBERSHIP")
    mean,peak,rho=parity(raw[ids],np.concatenate([d["endpoint"] for d in parts]))
    phi=np.concatenate([d["phi"] for d in parts])
    donors=np.abs(np.concatenate([d["donor7"] for d in parts])).mean(axis=0)
    a=np.abs(phi).mean(axis=0)
    signed=phi.mean(axis=0)
    need(phi.shape==(n,58) and donors.shape==(2,7) and
         np.all(a[eng.SEVEN]<=donors.mean(axis=0)+eng.m.ADD),"COHORT_SUMS")
    total,current=float(a.sum()),float(a[eng.SEVEN].sum())
    need(total>0 and current>0,"UNDEFINED_SHARES")
    available=np.isfinite(x[ids]).sum(axis=0)
    rows=[]
    for j,f in enumerate(agg.NAMES):
        status,observed="original_observation_unknown",""
        if f in g:
            count=int(g[f].notna().sum())
            status="observed_input" if count else "not_observed_on_full_form"
            observed=band(count)
        rows.append(dict(source=s,questionnaire=agg.FORMS[s],mode="full",stratum="all",
                    level="all",people_band=band(n),feature=f,feature_group=agg._group(f),
                    mean_absolute_SHAP_pp=round(float(a[j])*100,4),mean_signed_SHAP_pp=round(float(signed[j])*100,4),
                    share_all=round(float(a[j])/total,4),
                    share_current_seven=round(float(a[j])/current,4) if f in agg.SEVEN else "",
                    observation_status=status,observed_band=observed,input_available_band=band(int(available[j])),
                    feature_scope="ALL58"))
    agg._rank(rows,"share_all","rank_all")
    sev=[dict(r) for r in rows if r["feature"] in agg.SEVEN]
    agg._rank(sev,"share_current_seven","rank_seven")
    ranks=ft.rank_row(s,n,*donors)
    qc=dict(source=s,people_band=band(n),local_checks="PASS",mean_abs_gap=mean,max_abs_gap=peak,
            pearson_r=rho,max_repeat=max(d["repeat"] for d in parts),max_pack_error=max(d["mid"] for d in parts),
            max_additivity=max(d["add"] for d in parts),donor_rank=ranks["result"],
            spearman_seven=ranks["spearman_seven"],top_rank_set_agrees=ranks["top_rank_set_agrees"])
    return rows,sev,qc

def calculate(q,x,bg,order,blocks,anchor,old,predict,db,control,notify,*,before_commit=None):
    control.check()
    slots=db.keys()
    saved,pending=progress(slots,len(blocks))
    need(not pending or pending<=blocks[saved].calls,"CALL_COUNT")
    need(np.array_equal(anchor,order["CHARLS"][:32]) and
         all(np.array_equal(order[s],np.concatenate([b.rows for b in blocks if b.db==s])) for s in SOURCES),
         "PLAN_PARTICIPANTS")
    selected=np.concatenate([order[s] for s in SOURCES])
    need(len(np.unique(selected))==len(selected),"DUPLICATED_PARTICIPANT")
    notify("progress",saved,sum(b.calls for b in blocks[:saved])+pending)
    raw=np.full(len(q),np.nan)
    raw[selected]=eng.native(x,selected,predict,db,control,notify)
    cross="MATCH" if pair5070.probability_check(raw[anchor],old["shift"])==old else "INCONCLUSIVE"
    notify("cross",cross)
    parts={s:[] for s in SOURCES}
    last={s:max(i for i,d in enumerate(blocks) if d.db==s) for s in SOURCES}
    summaries={}
    seconds=0.
    calls=0
    for i,b in enumerate(blocks):
        control.check()
        d=eng.block(i,b,q,x,bg,raw[b.rows],predict,db,control,notify)
        items=parts[b.db]
        items.append(d)
        need(b.part==len(items),"BLOCK_SEQUENCE")
        if len(items)==2:
            four.parity(b.db,[moment(item,raw) for item in items])
        calls+=d["calls"]
        seconds+=d["seconds"]
        if i==last[b.db]:
            summaries[b.db]=summarize(b.db,order[b.db],q,x,raw,items)
            notify("cohort",b.db)
            items.clear()
        control.check()
    need(progress(db.keys(),len(blocks))==(len(blocks),0) and
         calls==sum(b.calls for b in blocks) and set(summaries)==set(SOURCES),"UNFINISHED")
    result=dict(summary=dict(FIXED,native_32_vs_old=cross,people_band=band(len(selected)),block_count=len(blocks),
                            calls=calls,short_inference_seconds=round(seconds,6)),
                features=[r for s in SOURCES for r in summaries[s][0]],
                seven=[r for s in SOURCES for r in summaries[s][1]],qc=[summaries[s][2] for s in SOURCES])
    validate(result)
    if before_commit is not None:before_commit()
    control.check()
    if "complete" not in slots:db.save("complete",result)
    need(encode(db.read("complete"))==encode(result),"COMPLETION_RECORD")
    return result

BANDS=frozenset(band(n) for n in range(0,81800,100))|{"1-9","10-99"}
def numeric(v,lo,hi):
    return type(v) in (float,int) and math.isfinite(v) and lo<=v<=hi

def validate(d):
    need(type(d) is dict and set(d)=={"summary","features","seven","qc"},"EXPORT_KEYS")
    h=d["summary"]
    need(set(h)==set(FIXED)|{"native_32_vs_old","people_band","block_count","calls","short_inference_seconds"}
         and encode({k:h[k] for k in FIXED})==encode(FIXED)
         and h["native_32_vs_old"] in ("MATCH","INCONCLUSIVE") and h["people_band"] in BANDS
         and type(h["block_count"]) is int and 10<=h["block_count"]<5200 and type(h["calls"]) is int
         and h["block_count"]<h["calls"]<h["block_count"]*512
         and numeric(h["short_inference_seconds"],0,1.e9),"SUMMARY_SCHEMA")
    for name,n,fields in (("features",290,FEATURE),("seven",35,SEVEN),("qc",5,QC)):
        need(type(d[name]) is list and len(d[name])==n and
             all(type(r) is dict and set(r)==set(fields) for r in d[name]),"TABLE_FIELDS")
    for i,s in enumerate(SOURCES):
        rows=d["features"][58*i:58*(i+1)]
        seven=d["seven"][7*i:7*(i+1)]
        c=d["qc"][i]
        n=c["people_band"]
        need(n in BANDS-{"0","1-9"} and c["source"]==s and c["local_checks"]=="PASS" and
             numeric(c["max_abs_gap"],0,.02) and numeric(c["mean_abs_gap"],0,min(.005,c["max_abs_gap"])) and
             (c["pearson_r"] is None and c["max_abs_gap"]==0 or numeric(c["pearson_r"],.95,1)) and
             all(numeric(c[k],0,eng.m.TOL) for k in ("max_repeat","max_pack_error")) and
             numeric(c["max_additivity"],0,eng.m.ADD) and c["max_additivity"]<eng.m.ADD,"QC_SCHEMA")
        need((c["donor_rank"]=="undefined_ties" and c["spearman_seven"] is c["top_rank_set_agrees"] is None)
             or (c["donor_rank"]=="estimated" and numeric(c["spearman_seven"],-1,1) and
                 type(c["top_rank_set_agrees"]) is int and c["top_rank_set_agrees"] in (0,1)),"RANK_SCHEMA")
        for f,r in zip(agg.NAMES,rows):
            need((r["source"],r["feature"],r["feature_group"],r["questionnaire"],r["mode"],r["stratum"],
                  r["level"],r["people_band"],r["feature_scope"])==
                 (s,f,agg._group(f),agg.FORMS[s],"full","all","all",n,"ALL58"),"FEATURE_SCHEMA")
            status=r["observation_status"]
            ob=r["observed_band"]
            need(r["input_available_band"] in BANDS and
                 ((status=="not_observed_on_full_form" and ob=="0") or
                  (status=="original_observation_unknown" and ob=="") or
                  (status=="observed_input" and ob in BANDS-{"0"})),"COVERAGE_SCHEMA")
            for k,lo,hi in (("mean_absolute_SHAP_pp",0,100),("mean_signed_SHAP_pp",-100,100),("share_all",0,1),
                            ("share_current_seven",0,1)):
                if k=="share_current_seven" and f not in agg.SEVEN:
                    need(r[k]=="","SEVEN_ONLY")
                else:need(numeric(r[k],lo,hi) and r[k]==round(r[k],4),"NUMERIC_SCHEMA")
            need(abs(r["mean_signed_SHAP_pp"])<=r["mean_absolute_SHAP_pp"],"SHAP_UNITS")
        copy=[dict(r) for r in rows]
        agg._rank(copy,"share_all","rank_all")
        subset=[dict(r) for r in copy if r["feature"] in agg.SEVEN]
        agg._rank(subset,"share_current_seven","rank_seven")
        need(encode(copy)==encode(rows) and encode(subset)==encode(seven),"RANK_MISMATCH")
    encode(d)

def contents(d):
    validate(d)
    files={"SUMMARY.json":json.dumps(d["summary"],sort_keys=True,indent=2,allow_nan=False).encode(),
           "README_CN.txt":NOTE.encode("utf-8-sig")}
    for name,field,columns in (("G18_FULL_58.csv","features",FEATURE),
                               ("G18_CURRENT_7.csv","seven",SEVEN),("G18_QC.csv","qc",QC)):
        buf=io.StringIO(newline="")
        w=csv.DictWriter(buf,fieldnames=columns)
        w.writeheader()
        w.writerows(d[field])
        files[name]=buf.getvalue().encode("utf-8-sig")
    return files

def export_bytes(d):
    buf=io.BytesIO()
    files=contents(d)
    with zipfile.ZipFile(buf,"w") as z:
        for name,content in files.items():
            z.writestr(zipfile.ZipInfo(name),content,compress_type=zipfile.ZIP_DEFLATED)
    data=buf.getvalue()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        need(z.testzip() is None and len(z.namelist())==5 and
             {k:z.read(k) for k in z.namelist()}==files,"ARCHIVE_CONTENTS")
    return data
