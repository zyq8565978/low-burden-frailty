"""Operator-run offline supplement; not an API for exporting participant-level records."""
import hashlib,json,os,sys,time,zipfile
from datetime import datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent
TOP=HERE.parent
SITE=Path(os.environ['LOCALAPPDATA'])/'LQR_FI_V4_Researcher_20261129'
OLD=SITE/'lqr_fi_v4_mhas_family_r1'; V41=SITE/'lqr_fi_v4_1'; WORK=SITE/'lqr_fi_v41_evidence'
PR=WORK/'private'; REVIEW=WORK/'review'
ARCH=TOP/'lqr_fi_v4_1/SAFE_LQR_FI_V4_1.zip'
ARCH4=TOP/'lqr_fi_v4/mhas_family_repair_v1/SAFE_LQR_FI_V4.zip'
SHA41='336fe88b4a6e8f59ed0a97390c3f108c8ad4613f92c16d48202ed57adc69de3e'
SHA4='e15b20833b63c3a83efb1475346c87235eec63e2ba4bde71bbbe77d6a816628f'
CODE=('PROTOCOL_CN.md','flows.py','explain.py','metrics.py','run_evidence.py','evidence_eval.py','report.py','public_evidence.py','test_evidence.py','RUN_EVIDENCE_LOCAL.cmd')
SAFE='SAFE_LQR_FI_V41_EVIDENCE.zip'
def check(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,v):
    tmp=p.with_suffix('.partial')
    with tmp.open('w',encoding='utf-8') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False,sort_keys=True)
    tmp.replace(p)
def bind(p,v):
    if p.is_file():check(read(p)==v,'Changed frozen record: '+p.name)
    else:write(p,v)
def notify(stage,**kw):
    write(HERE/'RUN_STATUS.json',dict(stage=stage,time=datetime.now().astimezone().isoformat(timespec='seconds'),**kw))
    print(stage,kw,flush=True)
def archive():
    check(sha(ARCH)==SHA41 and sha(ARCH4)==SHA4,'Changed upstream authorised release')
    with zipfile.ZipFile(ARCH) as f:
        for name,v in json.loads(f.read('MANIFEST_SHA256.json')).items():check(hashlib.sha256(f.read(name)).hexdigest()==v,'Upstream member mismatch')
        return json.loads(f.read('execution_and_seal.json'))

def engine():
    import pandas as pd
    import numpy as np
    from importlib import metadata
    from flows import ANAMES,activity,permute,four_trees,fit
    sys.path[:0]=[str(OLD/'src'),str(SITE/'lqr_fi_v3/src'),str(TOP/'lqr_fi_v4_1')]
    from cohort_data import isolate
    isolate()
    import human_train as h
    from local_models import WEIGHTS,torch
    s=archive()
    for pkg,version in s['environment'].items():check(metadata.version(pkg)==version,'Runtime mismatch '+pkg)
    for name,key in [('execution_lock','lock_sha256'),('source_selection','source_selection_sha256'),('external_prediction_seal','external_seal_sha256')]:
        check(sha(V41/(name+'.json'))==s[key],'Old seal mismatch: '+name)
    exe=read(V41/'execution_lock.json')
    check(sha(OLD/'receipts/all_predictions_sealed.json')==exe['prior_seal'] and sha(OLD/'receipts/human_run_lock.json')==exe['prior_run_lock'],'V4 seal mismatch')
    for k,v in read(OLD/'receipts/human_run_lock.json')['assets'].items():check(sha(OLD/k)==v,'Old asset mismatch')
    for k,v in exe['code'].items():check(sha(TOP/'lqr_fi_v4_1'/k)==v,'Version 4.1 code changed')
    h.initialize();check(torch.cuda.is_available() and sha(WEIGHTS['class'])==exe['weight'],'Unmatched offline model')
    lock={'archive':SHA41,'archive4':SHA4,'prior_seal':s['external_seal_sha256'],'code':{p:sha(HERE/p) for p in CODE},
          'contract':'49b754f6b52695ed9685e3d460efd92babcc20f611c2ec424251d247171ecba1'}
    bind(WORK/'lock.json',lock)
    if (WORK/'local_complete.json').is_file():
        final=read(WORK/'local_complete.json');check(final['sha256']==sha(WORK/SAFE) and final['lock']==sha(WORK/'lock.json'),'Changed completed package')
        return
    notify('SAME_FOUR_DEVELOPMENT_SOURCES');old=read(V41/'external_prediction_seal.json')['flows']
    choice=read(V41/'source_selection.json')
    dev=pd.concat([h.records(db) for db in h.DEVS],ignore_index=True)
    ch=h.records('CHARLS');ch=ch[h.valid_scope(ch)|ch.MM12.eq(1)].reset_index(drop=True)
    dev=dev[h.valid_scope(dev)].reset_index(drop=True)
    ids=h.index_rows(dev);kept=h.select(ids,1.,1301);check(set(dev.person)==set(kept),'Changed full-budget roster')
    tr=dev[dev.role.eq('train')].reset_index(drop=True);ca=dev[dev.role.eq('calibrate')].reset_index(drop=True)
    check(set(tr.db)==set(ca.db)==set(h.DEVS) and set(tr.household).isdisjoint(ca.household) and set(tr.person).isdisjoint(ca.person)
        and set(dev.person).isdisjoint(ch.person) and set(dev.household).isdisjoint(ch.household) and not {'fi','stage'}&set(ch),'Role crossing')
    # Frozen signature covers order, raw predictors, households, and eligibility.
    ref=read(OLD/'receipts/main_CHARLS_TabPFN_BDR.json')['signature']
    check(h.signature(dev,ch,tr,ca,'BDR',{})==ref,'Model populations/features no longer equal to the released analysis')
    check(h.frame_hash(ch[['person','household','family','MM7_scope_reviewed','MM12']])==read(V41/'external_prediction_seal.json')['target'],'Changed test')
    y=h.labels(tr.person.unique(),h.DEVS);cy=h.labels(ca.person.unique(),h.DEVS)
    manifest={}
    for nm,alias in [('TabPFN_'+i,'TabPFN_'+i) for i in ('B','BR','BD','BDR')]+[
        ('prior_TabPFN_BR','V4_TabPFN_BR'),('logistic_BR','V4_logistic_BR'),('logistic_BD','logistic_BD'),('logistic_BDR','logistic_BDR'),
        *[('CatBoost_'+i,'V4_CatBoost_'+i) for i in ('BR','BD','BDR')],('LightGBM_BR','V4_LightGBM_BR'),('XGBoost_BR','V4_XGBoost_BR')]:
        f=old[alias];p=(OLD if f['old'] else V41)/'private'/f['name']
        check(sha(p)==f['digest'],'Historical prediction asset changed')
        manifest[nm]=dict(path=p,digest=f['digest'],archive_key=alias)
    def checkpoint(k,fn):
        p=PR/(k+'.json')
        if not p.is_file():write(p,fn())
        return read(p)
    def block(tag,fn):
        p=PR/(tag+'.dpapi');r=PR/(tag+'.sha.json')
        if r.is_file():check(read(r)['sha']==sha(p),'Checkpoint changed: '+tag);return h.get_private(p)
        d=fn();h.put_private(p,d);bind(r,{'sha':sha(p)});return d
    specs,folds=four_trees(h,tr,ca,ch,y,cy,checkpoint);dispositions=[];aa=None;aud=[]
    try:aa,aud=activity(h,dev)
    except (KeyError,FileNotFoundError,ValueError) as e:
        (PR/'activity_diagnostic.txt').write_text(str(e),encoding='utf-8')
        dispositions.append(dict(module='activity_transfer',state='not evaluated',reason='Published activity binding, individual linkage or observed activity support failed: see local diagnostic; no substituted activity'))
    if aa is not None:
        cat=read(OLD/'receipts/development_choice.json')['per_algorithm']['CatBoost']['params']
        for alt in ('actual','1301','1302','1303'):
            vv=aa if alt=='actual' else permute(dev,aa,int(alt))
            arrays=(vv[dev.role.eq('train')].to_numpy(float),vv[dev.role.eq('calibrate')].to_numpy(float))
            for alg,kw in [('CatBoost',cat),('TabPFN',choice['configs'][choice['BR']])]:specs[alg+'_BRA_'+alt]=(alg,'BR',kw,arrays)
    selected={k:v[2] for k,v in specs.items()}
    bind(WORK/'selection_before_evaluation.json',{'specs':selected,'activities':[a for a in ANAMES] if aa is not None else [],
          'four_folds':[dict(f) for f in folds],'dispositions':dispositions,'no_target_outcomes':True})
    for i,(k,(alg,inf,kw,A)) in enumerate(specs.items()):
        notify('FROZEN_FINAL_PREDICTION',flow=k,progress=f'{i+1}/{len(specs)}')
        block(k,lambda:fit(h,alg,inf,kw,A,tr,ca,ch,y,cy));path=PR/(k+'.dpapi')
        manifest[k]=dict(path=path,digest=sha(path));torch.cuda.empty_cache()
    bind(WORK/'all_predictions_sealed.json',{'lock':sha(WORK/'lock.json'),'choice':sha(WORK/'selection_before_evaluation.json'),
        'flows':{k:v['digest'] for k,v in manifest.items()},'no_target_outcomes_in_selection_or_training':True})
    notify('SEALED_EVALUATION_CALIBRATION_AND_DCA')
    from evidence_eval import run as evaluate
    # Aggregate-only checkpoint: do not repeat bootstrap because an explanation needs resuming.
    ep=PR/'metrics_ready.json'
    if ep.exists():
        ed=read(ep);check(ed['seal']==sha(WORK/'all_predictions_sealed.json'),'Old evaluation')
        d={}
        for name,digest in ed['tables'].items():
            path=PR/(name+'.csv');check(sha(path)==digest,'Changed evaluated table')
            d[name]=pd.read_csv(path).to_dict('records')
    else:
        d=evaluate(h,manifest,ch,ARCH);tbl={}
        for name,v in d.items():
            path=PR/(name+'.csv');pd.DataFrame(v).to_csv(path,index=False,encoding='utf-8-sig');tbl[name]=sha(path)
        bind(ep,dict(seal=sha(WORK/'all_predictions_sealed.json'),tables=tbl))
    from explain import run as explain
    sr=[];diag=[];ss=[]
    for info in ('BR','BDR'):
        notify('RESTORING_FROZEN_SHAP_MODEL',info=info)
        try:
            r,lim,q=explain(h,info,old['TabPFN_'+info],OLD,V41,choice,tr,ca,ch,y,exe['weight'],block,notify)
            sr+=r;ss+=lim;diag.append(q)
        except (ValueError,MemoryError,RuntimeError) as e:
            import traceback
            (PR/('shap_'+info+'_diagnostic.txt')).write_text(traceback.format_exc(),encoding='utf-8')
            dispositions.append(dict(module='SHAP '+info,state='not estimable in this run',reason=str(e) if str(e) in
                ('Restored frozen support/model or preprocessing differs','Exact-context reproduction exceeds original tolerance','Permutation path additivity failed') else 'Local numerical/resource or support check failed; inspect private diagnostic'))
    d['SHAP_aggregates']=sr;d['SHAP_suppressed']=ss
    d['development_grid']=[{**v,'params':json.dumps(v['params']), 'auc':round(v['auc'],3),'brier':round(v['brier'],3)} for v in folds]
    d['final_specs']=[dict(model=k,parameters=json.dumps(v,sort_keys=True)) for k,v in selected.items()]
    d['activity_support']=[dict(source=a['source'],role=a['role'],feature=a['feature'],observed_share_rounded_5pct=round(20*a['observed']/a['eligible'])/20)
                           for a in aud if a['observed']>=10 and (a['eligible']==a['observed'] or a['eligible']-a['observed']>=10)]
    d['module_dispositions']=dispositions
    from report import build
    sig=dict(prior=SHA41,prediction_seal=sha(WORK/'all_predictions_sealed.json'),selection=sha(WORK/'selection_before_evaluation.json'),explanations=diag,
        activity_control_seeds=[1301,1302,1303] if aa is not None else [],new_final_flows=len(selected))
    build(HERE,REVIEW,WORK/SAFE,d,sig,CODE)
    bind(WORK/'local_complete.json',dict(sha256=sha(WORK/SAFE),lock=sha(WORK/'lock.json')))

def operator():
    import ctypes,msvcrt
    check(sys.stdin.isatty() and sys.stdout.isatty(),'Use the established interactive researcher session')
    check(SITE.is_dir() and OLD.is_dir() and V41.is_dir(),'Licensed local site unavailable')
    for p in (WORK,PR,REVIEW):
        check(p.resolve()==p,'Redirected researcher folder');p.mkdir(exist_ok=True)
    kernel=ctypes.windll.kernel32;flags=kernel.GetFileAttributesW(str(PR))
    check(flags!=-1 and kernel.SetFileAttributesW(str(PR),flags|0x2000),'Private directory not excluded from indexing')
    with (SITE/'operator.lock').open('a+b') as f:
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        engine();notify('READY_FOR_EXISTING_DISCLOSURE_REVIEW')
        print('Review the aggregate exhibits. Y releases ONLY the reviewed aggregate package; any other key keeps it local.',flush=True)
        os.startfile(str(REVIEW))
        if msvcrt.getwch().lower()=='y':
            src=WORK/SAFE;dest=HERE/SAFE
            if dest.exists():check(sha(dest)==sha(src),'Different released file already exists')
            else:
                with dest.open('xb') as f:f.write(src.read_bytes())
            notify('DISCLOSURE_REVIEWED_RELEASED',file=SAFE,sha256=sha(dest))
        else:notify('COMPLETED_HELD_LOCALLY')
if __name__=='__main__':
    try:operator()
    except Exception as e:
        import traceback
        if PR.is_dir():(PR/'last_error_local.txt').write_text(traceback.format_exc(),encoding='utf-8')
        b=traceback.extract_tb(e.__traceback__)[-1]
        notify('STOPPED',error=type(e).__name__,module=Path(b.filename).name,line=b.lineno)
        sys.exit(1)
