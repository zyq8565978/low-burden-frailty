"""Fixed, researcher-operated evaluation. No data access on import; no optimisation."""
import ctypes, gc, hashlib, json, os, sys, time, traceback, zipfile
from datetime import datetime
from importlib import metadata
from pathlib import Path

HERE=Path(__file__).resolve().parent
TOP=HERE.parent
V2=TOP/'lqr_fi_joint_gain_v2_representation'
V21=TOP/'lqr_fi_joint_gain_v2_1_country_budget_population'
V22=TOP/'lqr_fi_joint_gain_v2_2_final_optimization'
sys.path[:0]=list(map(str,[V2,V21,V22,TOP/'lqr_fi_joint_gain_v1',TOP/'lqr_fi_v41_evidence',TOP/'lqr_fi_v4_1',TOP/'lqr_fi_manuscript_final']))
from run_evidence import SITE,OLD,V41,sha,read,write,bind,check,archive
JOB=SITE/HERE.name
SAFE='FINAL_T1_REVIEWED_AGGREGATES.zip'
ALGS=('TabPFN','CatBoost','LightGBM','XGBoost')
def mark(stage,**kw):
    write(HERE/'RUN_STATUS.json',dict(stage=stage,time=datetime.now().astimezone().isoformat(timespec='seconds'),**kw))
    print(stage,kw,flush=True)
def verify():
    lock=read(HERE/'FINAL_T1_SOFTWARE_R2.json')
    check(all(sha(TOP/k)==v for k,v in lock['files'].items()),'software/source changed after lock')
    return sha(HERE/'FINAL_T1_SOFTWARE_R2.json')
def append_history(x,z,cols):
    import numpy as np
    return np.column_stack((x,z.reindex(columns=cols).to_numpy(float))) if cols else x
def engine(software):
    import numpy as np
    import pandas as pd
    from analysis21 import Study,official_country
    from analysis_v2 import mat,new_cols
    from external22 import prior_plans
    from rules21 import SOURCES,band
    from core41 import factory,support
    from clinical22 import freeze_tolerances
    from score_t1 import evaluate,explain
    a=archive(); ex=read(V41/'execution_lock.json'); sel=read(V41/'source_selection.json')
    for n,k in [('execution_lock','lock_sha256'),('source_selection','source_selection_sha256'),('external_prediction_seal','external_seal_sha256')]:
        check(sha(V41/(n+'.json'))==a[k],'original model seal changed')
    gate=OLD/'receipts/human_run_lock.json';seal=OLD/'receipts/all_predictions_sealed.json'
    check(sha(gate)==ex['prior_run_lock'] and sha(seal)==ex['prior_seal'],'licenced run receipts changed')
    check(all(sha(OLD/p)==v for p,v in read(gate)['assets'].items()) and all(sha(TOP/'lqr_fi_v4_1'/p)==v for p,v in ex['code'].items()),'asset signature mismatch')
    sys.path[:0]=[str(OLD/'src'),str(SITE/'lqr_fi_v3/src')]
    from cohort_data import isolate
    isolate()
    import human_train as h
    from local_models import WEIGHTS,torch
    check(all(metadata.version(k)==v for k,v in a['environment'].items()),'runtime changed')
    h.initialize(); check(torch.cuda.is_available() and sha(WEIGHTS['class'])==ex['weight'],'offline checkpoint mismatch')
    cfg={i:sel['configs'][sel[i]] for i in ('BR','BDR')}; cfg.update(B=cfg['BR'],BD=cfg['BDR'])
    check(all(cfg[i]['n_estimators']==n and cfg[i]['context_rows']==3000 and cfg[i]['softmax_temperature']==t and cfg[i]['average_before_softmax'] for i,n,t in [('BDR',32,.8),('BR',64,1.)]),'settings changed')
    chosen=read(OLD/'receipts/development_choice.json')['per_algorithm'];tree={}
    for alg in ALGS[1:]:
        k='main_CHARLS_'+alg+'_BR';r=OLD/'receipts'/(k+'.json')
        check(sha(r)==read(seal)['flows'][k]['receipt_sha256'] and read(r)['signature']['parameters']==chosen[alg]['params'] and chosen[alg]['params'] in h.params()[alg],'unverified tree settings')
        tree[alg]=chosen[alg]['params']
    prev=SITE/V2.name;up=read(V22/'prior_receipts.json');dec=read(prev/'selection_before_external.json')
    for k,root in [('V2',V2),('V2.1',V21)]:
        m=up['releases'][k]; check(sha(root/m['name'])==sha(SITE/root.name/m['name'])==m['sha256'],'review mismatch')
    check(dec['winner']=='T1' and dec['lock']==sha(prev/'lock.json') and all(up['V2_decision'].get(k)==v for k,v in dec.items()),'representation lock changed')
    plans,eligible=prior_plans(TOP,up)
    prior=plans['A_country_matched','BDR','T1',0]
    units=[*filter(lambda x:x!='SHARE',SOURCES),*eligible]
    check(len(set(units))==len(units)==18 and set(prior)=={'pooled',*units},'not the matched study')
    spec=dict(software=software,upstream_seal=up['V21_seal'],units=units,weight=ex['weight'],configs=cfg,trees=tree,representations=['current and historical','corresponding base'])
    original=None
    if (JOB/'lock.json').is_file():
        predecessor=read(JOB/'lock.json')
        check(predecessor==dict(spec,software='bf2d85f079569d21a8b230f199162a67e308ea395a1864c97ee944c937faee5c'),'not the exact pre-alignment configuration')
        original=sha(JOB/'lock.json')
    r1='7f9c9680e777725e4026c934a800e66e7c22da049faab781a470ae6bbc0ff42d'
    check(sha(HERE/'FINAL_T1_SOFTWARE_R1.json')==r1,'alignment algorithm change')
    bind(JOB/'lock_alignment_r1.json',dict(spec,software=r1,predecessor=original))
    bind(JOB/'runtime_cache_read_r2.json',dict(software=software,scientific_lock=sha(JOB/'lock_alignment_r1.json')))
    lock=sha(JOB/'lock_alignment_r1.json');pr=JOB/'private'
    def rows(s):
        base=h.records(s);base=base[h.valid_scope(base)].reset_index(drop=True)
        f=prev/'private'/(s+'_original_forms.dpapi');m=read(prev/'private'/(s+'_features.json'))
        check(m['inputs']['lock']==dec['lock'] and sha(f)==m['hashes'][0],'feature provenance mismatch')
        z=h.get_private(f);keys=['person','family','household']
        check(z[keys].reset_index(drop=True).equals(base[keys]) and not z.duplicated(keys[:2]).any() and not {'stage','fi'}.intersection(z)
              and z.age.ge(50).all() and h.valid_scope(z).all(),'different roster or phenotype leak')
        if s!='CHARLS':check(z.role.reset_index(drop=True).equals(base.role),'changed role')
        return z
    d=pd.concat([rows(s) for s in SOURCES],ignore_index=True);cn=rows('CHARLS').reset_index(drop=True)
    d=d.assign(nation=official_country(d)[0]);d=d[d.nation.isin(units)].reset_index(drop=True)
    tr,ca=Study.roles(d)
    for u,v in ((tr,ca),(tr,cn),(ca,cn)):
        check(set(u.person).isdisjoint(v.person) and set(u.household).isdisjoint(v.household),'role overlap')
    y=h.labels(d.person.unique(),SOURCES);cy=y.loc[ca.person.unique()];check(set(cy)=={0,1,2},'development calibration classes')
    def put(k,frame,memo):
        f=pr/(k+'.dpapi');h.put_private(f,frame);m=dict(memo,path=str(f),digest=sha(f),status='ok',lock=lock)
        bind(f.with_suffix('.json'),m);return m
    def bound(m):
        p=Path(m['path']);check(sha(p)==m['digest'],'prediction seal changed');return h.get_private(p)
    def fit(i,alg,live=False):
        k='full_'+i+'_'+alg;rc=pr/(k+'.json'); gold=prior['pooled'] if (i,alg)==('BDR','TabPFN') else None
        if rc.exists() and not live:
            m=read(rc);check(m['lock']==lock or (i in ('B','BD') and original and m['lock']==original),'cache from earlier configuration');bound(m);return m
        mark('FIXED_MODEL',input=i,algorithm=alg,explanation_replay=live)
        tab=alg=='TabPFN';xx,cats,prep=h.matrices(tr,[ca,cn],i,tab)
        hx=[k for k in new_cols(tr,'T1') if tr[k].nunique(dropna=True)>1 or (tr[k].notna().any() and tr[k].isna().any())] if 'R' in i else []
        xt,xc,xq=[append_history(x,z,hx) for x,z in zip(xx,[tr,ca,cn])]
        if tab and 'R' in i:
            expected,ec,eh=mat(h,tr,[ca,cn],i,'T1')
            check(ec==cats and eh==hx and all(np.array_equal(x,v,equal_nan=True) for x,v in zip(expected,[xt,xc,xq])),'not original T1 matrix')
            del expected
        model=factory(cfg[i],cats) if tab else h.model(alg,tree[alg],cats)
        model.fit(xt,tr.person.map(y).to_numpy(dtype=int));check(list(model.classes_)==[0,1,2],'probability class map')
        fingerprint=support(model,tr,cfg[i],ex['weight'])['fitted_core_sha256'] if tab else None
        pred=lambda x:h.predict(model,x,tab)
        cp=pred(xc);out=pred(xq);mc=h.means(ca,cp);off=h.calibrator(mc,cy);mu=h.means(cn,out)
        pc=pd.Series(h.cal_apply(mu.to_numpy(),off)[:,2],index=mu.index)
        df=cn[['person','family','household']].assign(raw_p2=out[:,2],person_p2=cn.person.map(pc))
        check(np.isfinite(df[['raw_p2','person_p2']]).all().all(),'invalid probabilities')
        m=dict(offset=off.tolist(),cuts=freeze_tolerances(cy.loc[mc.index].eq(2),h.cal_apply(mc.to_numpy(),off)[:,2]),fit=fingerprint)
        if gold:
            memo=read(Path(gold['path']).with_suffix('.json'));check(memo['fit']==fingerprint,'different fitted model from released primary')
        old=gold if gold else read(rc) if rc.exists() else None
        if old:
            reference_rows=bound(old).set_index(['person','family'],verify_integrity=True).sort_index()
            chk=df.set_index(['person','family'],verify_integrity=True).sort_index()
            check(reference_rows.index.equals(chk.index) and reference_rows.household.equals(chk.household) and np.max(abs(reference_rows[['raw_p2','person_p2']].to_numpy()-chk[['raw_p2','person_p2']].to_numpy()))<=1e-4,'fixed-model replay tolerance exceeded')
        if gold:m=dict(m,**gold)
        elif not rc.exists():m=put(k,df,m)
        else:m=read(rc)
        if live:return m,pred,xt,xq,prep['columns']+hx
        del model;gc.collect();torch.cuda.empty_cache();return m
    arms={'BDR':prior,'BR':{a:plans['A0_databases','BR','T1',0][a] for a in SOURCES if a!='SHARE'}}
    algs={};issues=[]
    for i in ('BD','BDR','B','BR'):
        for alg in ALGS if 'R' in i else ALGS[:1]:
            if (i,alg)==('BDR','TabPFN'):
                algs[i,alg]=prior['pooled'];continue
            try:algs[i,alg]=fit(i,alg)
            except (RuntimeError,ArithmeticError,MemoryError) as err:
                issues.append(dict(module='fixed_model',input=i,algorithm=alg,status=type(err).__name__))
    if ('BR','TabPFN') in algs:arms['BR']['pooled']=algs['BR','TabPFN']
    study=Study(h,JOB,lock,cfg,ex['weight'],mark,d,cn);study.rich_ch=cn;study.phase='same 18-country model I'
    for a in eligible:
        m=study.fit('BR',*study.roles(d[d.nation.eq(a)]),'MM',a,'T1')
        if m['status']=='ok':arms['BR'][a]=m
        else:issues.append(dict(module='fixed_model_I_single_country',scope=a,status=m['status']))
    bind(JOB/'all_predictions_sealed.json',dict(lock=lock,models={i+'|'+a:m['digest'] for (i,a),m in algs.items()},arms={i:{a:m['digest'] for a,m in z.items()} for i,z in arms.items()}))
    mark('ALL_AVAILABLE_PREDICTIONS_SEALED')
    from types import SimpleNamespace
    b=SimpleNamespace(h=h,tr=tr,ca=ca,cn=cn,y=y,pr=pr,units=units,algs=algs,arms=arms,plans=plans,bound=bound,issues=issues,lock=lock)
    # Only now may any China FI label be joined. No further selection is made.
    tables=evaluate(b,h.labels(cn.person.unique(),['CHARLS']))
    try:
        m,fn,xt,xq,names=fit('BDR','TabPFN',live=True)
        tables['explanations']=explain(b,m,fn,xt,xq,names,mark)
        from score_t1 import cutrows
        g=cn[['person']].drop_duplicates().set_index('person').sort_index()
        pc=bound(m).groupby('person').person_p2.first().reindex(g.index).to_numpy()
        ys=h.labels(g.index,['CHARLS']).loc[g.index].eq(2).to_numpy(int)
        tables['clinical'].extend(cutrows('BDR',m,pc,ys))
    except (ValueError,RuntimeError,ArithmeticError,MemoryError) as e:
        (pr/'explanation_fault_local.txt').write_text(traceback.format_exc(),encoding='utf-8')
        issues.append(dict(module='primary_model_replay_explanations',status=type(e).__name__))
    tables['issues']=issues
    tables['analytic_sample']=[dict(role=n,unique_people_band=band(x.person.nunique()),form_rows_band=band(len(x)),distinct_forms=int(x.family.nunique())) for n,x in [('train',tr),('calibrate',ca),('CHARLS',cn)]]
    from score_t1 import package
    package(JOB,tables,lock,SAFE)
def main():
    import msvcrt
    check(not sys.argv[1:] and sys.stdin.isatty() and sys.stdout.isatty() and SITE.is_dir(),'local researcher console required')
    sw=verify()
    with (SITE/'operator.lock').open('a+b') as f:
        while True:
            f.seek(0)
            try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);break
            except OSError:time.sleep(10)
        for p in (JOB,JOB/'private',JOB/'review'):
            check(p.resolve()==p,'redirected path');p.mkdir(exist_ok=True)
            api=ctypes.windll.kernel32;attr=api.GetFileAttributesW(str(p));check(attr!=-1 and api.SetFileAttributesW(str(p),attr|0x2000),'index exclusion')
        if (HERE/SAFE).exists():
            check(sha(HERE/SAFE)==read(JOB/'complete.json')['package'],'release changed');return
        if not (JOB/'complete.json').exists():
            mark('RESEARCHER_STARTED_FINAL_T1')
            try:engine(sw)
            except Exception:
                (JOB/'private/last_fault_local.txt').write_text(traceback.format_exc(),encoding='utf8');raise
        check(sha(JOB/SAFE)==read(JOB/'complete.json')['package'] and read(JOB/'runtime_cache_read_r2.json')==dict(software=sw,scientific_lock=sha(JOB/'lock_alignment_r1.json')),'fixed run/package mismatch')
        mark('AWAITING_RESEARCHER_DISCLOSURE_REVIEW');os.startfile(str(JOB/'review'))
        print('Review the aggregate tables. Y releases the aggregate ZIP only; any other key keeps it local.',flush=True)
        if msvcrt.getwch().lower()!='y':mark('COMPLETED_HELD_LOCALLY');return
        with (HERE/SAFE).open('xb') as out:out.write((JOB/SAFE).read_bytes())
        check(sha(HERE/SAFE)==sha(JOB/SAFE),'release verification failed')
        mark('DISCLOSURE_REVIEWED_RELEASED',sha256=sha(HERE/SAFE))
if __name__=='__main__':
    try:main()
    except Exception as e:
        frames=traceback.extract_tb(e.__traceback__);loc=frames[-1]
        safe=[{'file':Path(t.filename).name,'function':t.name,'line':t.lineno} for t in frames if Path(t.filename).name in ('local_t1.py','score_t1.py','analysis21.py','external22.py','metrics.py','explain.py','human_train.py')]
        mark('STOPPED',exception=type(e).__name__,module=Path(loc.filename).name,line=loc.lineno,project_frames=safe);sys.exit(1)
