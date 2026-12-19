"""Frozen A6 learning curves and A5 retraining. Called only inside the local operator."""
import ast, gc, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ARMS=('R_language','BR','BDR')
ALGS=('TabPFN','CatBoost','LightGBM','XGBoost')
KEY=['person','family','household']
ROLES=('ICL','reserved_weight_update','validation','test')
def require(ok,msg):
    if not ok: raise ValueError(msg)

def ranked(keys,tag):
    return sorted(set(keys),key=lambda v:hashlib.sha256((tag+'|'+str(v)).encode()).digest())

def base_roles(d):
    from b_scores import draw
    u=d.household.map(lambda k:draw(k,'GAO_AUXILIARY_HH_13'))
    return pd.Series(np.select([u<.1,u<.4,u<.65],ROLES[:3],default=ROLES[3]),index=d.index)

def repeat_roles(d,base,seed):
    # Preserve the cut sizes in DISTINCT households within source from the A4 auxiliary split.
    by=d[['db','household']].assign(base=base).drop_duplicates()
    require(by.household.is_unique,'inconsistent source or base role of a household')
    lut={}
    for db,g in by.groupby('db',sort=True):
        hh=ranked(g.household,'E1-'+str(seed)+'-'+db);start=0
        for s in ROLES:
            n=int(g.base.eq(s).sum());lut.update(dict.fromkeys(hh[start:start+n],s));start+=n
        require(start==len(hh),'unassigned household')
    return d.household.map(lut)

def budget(t,pct):
    require(pct in range(10,101,10),'unlisted training fraction')
    hh=set()
    for _,g in t.groupby('db',sort=True):
        a=ranked(g.household,'E2-fixed-130021');hh.update(a[:max(1,round(len(a)*pct/100))])
    return t.loc[t.household.isin(hh)].reset_index(drop=True)

def design(d,cn,roles):
    require(roles.notna().all() and set(roles)==set(ROLES),'invalid split')
    z=d.assign(split=roles)
    require(z.groupby('person').split.nunique().max()==1 and z.groupby('household').split.nunique().max()==1,'role overlap')
    require(not set(d.person)&set(cn.person) and not set(d.household)&set(cn.household),'China/development overlap')
    t=z[z.split.eq('ICL')].reset_index(drop=True)
    q=pd.concat([z[z.split.eq('test')].assign(evaluation='overseas test'),cn.assign(evaluation='China')],ignore_index=True)
    require(not q.duplicated(['person','family']).any() and not set(t.person)&set(q.person),'repeated or shared evaluation key')
    return t,q

def settings(root):
    src=root/'lqr_fi_gao_method_completion_v1/release_reviewed/tables'
    old=pd.read_csv(src/'E1_split_runs.csv')
    seeds=sorted(old.seed.unique().tolist())
    require(seeds==list(range(20261130,20261230)),'archived list does not contain the 100 specified seeds')
    df=pd.read_csv(src/'E2_support_learning_curve.csv')
    pars={}
    for arm,legacy in zip(ARMS,('Rlang','BR','BDR')):
        for alg in ALGS[1:]:
            g=df[(df['info']==legacy)&(df.model==alg)&df.status.eq('completed')]
            ps={json.dumps(ast.literal_eval(x),sort_keys=True) for x in g.config.dropna()}
            require(len(ps)==1,'no unique published tree setting');pars[arm,alg]=json.loads(ps.pop())
    return seeds,pars

def matrix(h,t,q,arm,tab):
    from aux_next import aux_matrices
    if tab:return aux_matrices(h,t,[q],arm)
    if arm=='R_language':
        def narrow(x):return x.assign(age=np.nan,sex=np.nan,education=np.nan)
        xs,cats,pr=h.matrices(narrow(t),[narrow(q)],'R',False)
        require(set(pr['columns'])<={'language',*h.R},'R-only feature leak');return xs,cats
    from analysis_v2 import new_cols
    from local_t1 import append_history
    xs,cats,_=h.matrices(t,[q],arm,False)
    hs=[k for k in new_cols(t,'T1') if t[k].nunique(dropna=True)>1 or (t[k].notna().any() and t[k].isna().any())]
    return [append_history(x,z,hs) for x,z in zip(xs,(t,q))],cats

def band(n):
    n=int(n)
    return '0' if n==0 else '<10' if n<10 else '10-99' if n<100 else f'{n//100*100}-{n//100*100+99}'

def measures(q,score,labs):
    require(len(q)==len(score) and np.isfinite(score).all() and ((score>=0)&(score<=1)).all(),'invalid sealed probabilities')
    z=q[['person','db','family','evaluation']].assign(score=np.asarray(score),y=q.person.map(labs))
    require(z.y.isin([0,1,2]).all(),'missing or invalid known evaluation FI')
    z['y']=z.y.eq(2);out=[]
    for area,g in z.groupby('evaluation',sort=True):
        vals=[]
        def one(u,f):
            y=f.y;v=float(roc_auc_score(y,f.score)) if min(y.sum(),len(y)-y.sum())>=10 else None
            out.append(dict(evaluation=area,unit=u,people_band=band(f.person.nunique()),AUROC=v))
            return v
        ok=[]
        for (db,fam),f in g.groupby(['db','family'],sort=True):
            v=one(db+' / '+fam,f)
            if v is not None:vals.append(v);ok.append(f.person)
        out.append(dict(evaluation=area,unit='equal weight across supported questionnaires',people_band=band(pd.concat(ok).nunique() if ok else 0),AUROC=float(np.mean(vals)) if vals else None))
        one('participant mean of raw probabilities',g.groupby('person',sort=False,as_index=False).agg(y=('y','first'),score=('score','mean')))
    return out

def reference(ctx,prior,d,base,q,arm):
    sig=dict(lock=ctx.seal,arm=arm,roles=ctx.h.frame_hash(d[KEY].assign(split=base)),config=ctx.cfg['BDR' if arm=='BDR' else 'BR'])
    z=prior.get('AUX_'+arm,sig)
    if z is None:return None
    require(not z.duplicated(KEY).any(),'A4 cache contains duplicate keys')
    idx=pd.MultiIndex.from_frame(q[KEY]);s=z.set_index(KEY).score.reindex(idx)
    require(s.notna().all() and s.between(0,1).all(),'A4 cache differs from the fixed test roster')
    return s.to_numpy()

def run(ctx,prior,store,root,mark,module):
    """No China labels in fit/selection; each entire prediction bank is committed before evaluation."""
    from core41 import factory
    from local_models import torch
    from operator_models import china_labels
    from researcher_stage import savejson,sha
    h=ctx.h;d=ctx.dev.reset_index(drop=True);cn=ctx.cn.reset_index(drop=True)
    base=base_roles(d);seeds,trees=settings(root);basic=design(d,cn,base)
    cases=([(k,a,m) for k in range(10,101,10) for a in ARMS for m in ALGS] if module=='A6' else [(s,a,'TabPFN') for s in seeds for a in ARMS])
    manifest=[];k0=None;fitlabels=None
    for j,(k,arm,alg) in enumerate(cases,1):
        key=f'{module}_{k}_{arm}_{alg}';cfg=ctx.cfg['BDR' if arm=='BDR' else 'BR'] if alg=='TabPFN' else trees[arm,alg]
        if k!=k0:
            pool,q=basic if module=='A6' else design(d,cn,repeat_roles(d,base,k))
            t=budget(pool,k) if module=='A6' else pool
            require(set(t.db)==set(ctx.sources),'one of the four development sources is missing')
            fitlabels=h.labels(t.person.unique(),ctx.sources);yy=t.person.map(fitlabels).to_numpy(int)
            require(len(yy)==len(t) and set(np.unique(yy))<={0,1,2},'invalid ICL labels')
            qt=h.frame_hash(q[KEY+['evaluation']]);tt=h.frame_hash(t[KEY]);k0=k
        sig=dict(lock=ctx.seal,case=key,train=tt,test=qt,config=cfg,weight=ctx.weight,software=store.lock)
        marker=store.base/(key+'_done.json')
        if marker.exists():
            m=json.loads(marker.read_text('utf8'))
            require(m['signature']==sig and (m['hash'] is None or sha(store.path(key))==m['hash']),'saved flow changed')
        else:
            mark(module+'_RUNNING',unit=j,total=len(cases),input=arm,algorithm=alg,fraction_or_seed=k)
            start=time.monotonic();sc=None;ss='computed'
            use=module=='A6' and k==100 and alg=='TabPFN'
            nmax=None;nmin=None
            if set(np.unique(yy))!={0,1,2}:ss='not estimable: fixed training pool lacks a class'
            else:
                if use:sc=reference(ctx,prior,d,base,q,arm)
                if sc is not None:
                    ss='matched A4 auxiliary predictions';nmin=nmax=min(len(t),cfg['context_rows'])
                else:
                    xs,cat=matrix(h,t,q,arm,alg=='TabPFN')
                    fit=factory(cfg,cat) if alg=='TabPFN' else h.model(alg,cfg,cat)
                    fit.fit(xs[0],yy)
                    require(list(fit.classes_)==[0,1,2],'incorrect class order')
                    if alg=='TabPFN':
                        counts=[len(t) if c.subsample_ix is None else len(c.subsample_ix) for c in fit.executor_.ensemble_configs]
                        nmin=min(counts);nmax=max(counts)
                    sc=h.predict(fit,xs[1],alg=='TabPFN')[:,2]
                    del fit,xs;gc.collect();torch.cuda.empty_cache()
            if sc is not None:
                require(len(sc)==len(q) and np.isfinite(sc).all() and ((sc>=0)&(sc<=1)).all(),'invalid held-out prediction')
                store.h.put_private(store.path(key),pd.DataFrame({'score':sc}))
            m=dict(signature=sig,hash=sha(store.path(key)) if sc is not None else None,status=ss,seconds=round(time.monotonic()-start,2),
                   training_people=band(t.person.nunique()),training_households=band(t.household.nunique()),training_rows=band(len(t)),
                   pool_people=band(pool.person.nunique()),context_min=band(nmin) if nmin is not None else '',context_max=band(nmax) if nmax is not None else '')
            savejson(marker,m)
        manifest.append((key,k,arm,alg,m))
    bank={x[0]:x[-1]['hash'] for x in manifest}
    store.commit(module+'_sealed',bank);mark(module+'_SCORING_SEALED_PREDICTIONS',total=len(bank))
    yc=china_labels(h,cn);rows=[];support=[];k0=None
    for key,k,arm,alg,m in manifest:
        if k!=k0:
            _,q=basic if module=='A6' else design(d,cn,repeat_roles(d,base,k))
            yo=h.labels(q.loc[q.evaluation.eq('overseas test'),'person'].unique(),ctx.sources)
            labs=pd.concat([yo,yc]);require(labs.index.is_unique,'label overlap');k0=k
        common=dict(fraction_or_seed=k,input=arm,algorithm=alg)
        support.append(dict(**common,**{a:m[a] for a in ('status','seconds','pool_people','training_people','training_households','training_rows','context_min','context_max')}))
        if m['hash'] is not None:
            require(h.frame_hash(q[KEY+['evaluation']])==m['signature']['test'] and sha(store.path(key))==m['hash'],'sealed roster or bytes changed')
            rows.extend(dict(**common,**r) for r in measures(q,h.get_private(store.path(key)).score.to_numpy(),labs))
    names={module+'_AUROC.csv':rows,module+'_flow_status.csv':support}
    if module=='A5':
        vals=pd.DataFrame(rows);summary=[]
        ref={}
        cq=basic[1].loc[basic[1].evaluation.eq('China')].reset_index(drop=True)
        for a in ARMS:
            p=reference(ctx,prior,d,base,cq,a)
            if p is not None:ref[a]={r['unit']:r['AUROC'] for r in measures(cq,p,yc)}
        if not vals.empty:
            for (a,v,u),g in vals.groupby(['input','evaluation','unit']):
                x=g.AUROC.dropna();sd=x.std(ddof=1) if len(x)>1 else None
                refval=ref.get(a,{}).get(u) if v=='China' else None
                summary.append(dict(input=a,evaluation=v,unit=u,planned=100,estimable=len(x),mean=x.mean() if len(x) else None,SD=sd,
                    fixed_A4_reference=refval,reference_Z=(refval-x.mean())/sd if refval is not None and sd is not None and sd>0 else None))
        names['A5_between_split_summary.csv']=summary
    return names
