"""G12: frozen A4 BR vs BR+A; imported only within the protected researcher session.
Raw p(frail) discrimination, paired by persons, independent of target-side probability
calibration. Source-specific columns are NEVER imputed into deprived cohorts.
"""
import gc
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from aux_replay import KEY, array_hash, design, fit_with_support, require

NAMES=('HRS_web','HRS_can_drive','ELSA_web_use','ELSA_web_frequency')
SUPPLIERS=('HRS','ELSA')
TARGETS=('SHARE','MHAS','CHARLS')
SEEDS=(1301,1302,1303)

def features(frame):
    """Identical raw fields and rules to the accepted V4.1 activity correction."""
    from cohort_data import load_table,idstr
    from bindings import itemmap
    from overnight_models import band
    one=frame[['person','db','split']].drop_duplicates().set_index('person',verify_integrity=True)
    out=pd.DataFrame(np.nan,index=one.index,columns=NAMES)
    manifest=[]
    for db,f,key,cols in (('HRS','F12621','hhidpn',['r13email','r13drive']),('ELSA','F09171','idauniq',['scint'])):
        require(all((f,c) not in deps for c in cols for deps in itemmap(db).values()),'Activity overlaps a direct FI item')
        data=load_table(f,[key]+cols)
        require(data[key].notna().all(),'Invalid activity key')
        data.index=db+':'+idstr(data[key])
        require(data.index.is_unique,'Non-unique supplied activity key')
        dest=one.index[one.db.eq(db)]
        require(len(dest.intersection(data.index))>0,'No linkage to native activity product')
        v=data.reindex(dest)
        if db=='HRS':
            for k,c in zip(NAMES[:2],cols):
                value=pd.to_numeric(v[c],errors='raise')
                out.loc[dest,k]=value.where(value.isin([0,1])).to_numpy(dtype=float,na_value=np.nan)
        else:
            freq=pd.to_numeric(v.scint,errors='raise');freq=freq.where(freq.isin(range(1,7)))
            out.loc[dest,NAMES[2]]=freq.lt(6).astype(float).where(freq.notna()).to_numpy(float)
            out.loc[dest,NAMES[3]]=freq.to_numpy(dtype=float,na_value=np.nan)
    for (db,role),g in one.groupby(['db','split'],sort=True):
        for col in NAMES:
            x=out.loc[g.index,col]; n=len(x); obs=int(x.notna().sum())
            safe=all(z==0 or z>=10 for z in (obs,n-obs))
            status=('not supplied in this representation; native absence not inferred' if db not in SUPPLIERS else
                    'column specific to other supplying cohort' if not col.startswith(db+'_') else
                    'no observations' if obs==0 else 'observed')
            manifest.append(dict(source=db,role=role,activity=col,people_band=band(n),
                 observed_fraction_nearest_5pct=round(20*obs/n)/20 if n and safe else None,
                 availability=status))
    require(out.loc[one.index[one.db.isin(TARGETS)]].isna().all().all(),'Unexpected target activity')
    return out,one,manifest

def permute(a,one,seed):
    """Shuffle whole person vectors within source, A4 role and response-missing pattern."""
    dest=a.copy()
    masks=a.notna().to_numpy()@(2**np.arange(len(NAMES)))
    rng=np.random.default_rng(seed)
    for (_,_,mask),s in one.groupby(['db','split',masks],sort=True):
        if mask and len(s)>1:
            ids=sorted(s.index)
            dest.loc[ids,:]=a.loc[ids,:].to_numpy()[rng.permutation(len(ids))]
    require(dest.isna().equals(a.isna()),'Permutation moved structural missingness')
    return dest

def get_baseline(ctx,prior,t,q,full,alg,cfg):
    """Exact frozen A4 bank for TabPFN; A6/100% matches tree test-only ordering."""
    import overnight_operator as night
    from researcher_stage import sha
    h=ctx.h
    if alg=='TabPFN':
        sig=dict(lock=ctx.seal,arm='BR',roles=h.frame_hash(full[KEY+['split']]),config=cfg)
        r=prior.get('AUX_BR',sig)
        require(r is not None and not r.duplicated(KEY[:2]).any(),'No frozen BR replay bank')
        aligned=r.set_index(KEY).score.reindex(pd.MultiIndex.from_frame(q[KEY]))
        require(aligned.between(0,1).all(),'A4 baseline query key mismatch')
        return aligned.to_numpy(),sha(prior.path('AUX_BR'))
    k='A6_100_BR_'+alg
    s=night.LocalStore(h,sha(night.SPECS)); path=s.path(k); receipt=s.base/(k+'_done.json')
    if not receipt.exists():
        return None,None
    m=night.read(receipt)
    expect=dict(lock=ctx.seal,case=k,train=h.frame_hash(t[KEY]),
             test=h.frame_hash(q[KEY+['evaluation']]),config=cfg,weight=ctx.weight,software=s.lock)
    require(m['signature']==expect and m['hash']==sha(path),'A6 100% BR tree baseline differs in role/configuration')
    a=h.get_private(path).score.to_numpy()
    require(len(a)==len(q) and np.isfinite(a).all() and ((a>=0)&(a<=1)).all(),'Invalid A6 baseline')
    return a,m['hash']

def score_case(ctx,store,mark,training,q,tlabels,source,alg,cfg,act,variants,reused=None,plans_in=None):
    from overnight_models import matrix,band
    from core41 import factory
    from local_models import torch
    from researcher_stage import sha
    h=ctx.h
    t=training if source=='pooled' else training[training.db.eq(source)].reset_index(drop=True)
    yy=t.person.map(tlabels); require(yy.notna().all(),'Missing ICL target')
    classes=sorted(yy.unique())
    if classes!=[0,1,2]:
        return {},[dict(training_source=source,algorithm=alg,arm=v,status='fixed training role lacks a class',
              classes_present='/'.join(map(str,classes)),training_people_band=band(t.person.nunique())) for v in variants]
    y=yy.to_numpy(int); tab=alg=='TabPFN';(xt,xq),cats=matrix(h,t,q,'BR',tab)
    # Drop a locally all-NA activity column. If none are available, A and BR have
    # identical design matrices by construction; report the identity, not a new fit.
    at=act['actual'].loc[t.person]
    keep=[c for c in NAMES if at[c].notna().any()]
    sig0=dict(lock=ctx.seal,configuration=cfg,weight=ctx.weight,source=source,algorithm=alg,
        train=h.frame_hash(t[KEY]),query=h.frame_hash(q[KEY]),y=array_hash(y),base_x=array_hash(xt),
        base_q=array_hash(xq),training_feature_version='A4_BR_T1_2016_HRS_ELSA_native_v1')
    pred={}; fits=[]; plans=plans_in; keys=[]
    def putplans(k,arr,sig):
        existing=store.get(k,sig)
        if existing is None:store.put(k,pd.DataFrame(arr).rename(columns=str),sig)
        else:require(np.array_equal(existing.to_numpy(),np.stack(arr)),'Baseline support changed')
    for v in variants:
        k='G12_'+source+'_'+alg+'_'+v
        extra=(v!='base' and bool(keep))
        z=act[v] if extra else None
        tx=np.column_stack((xt,z.loc[t.person,keep].to_numpy(float))) if extra else xt
        qx=np.column_stack((xq,z.loc[q.person,keep].to_numpy(float))) if extra else xq
        sig=dict(**sig0,arm=v,extra=keep if extra else [],tx=array_hash(tx),qx=array_hash(qx),
                 matched_support=array_hash(np.stack(plans)) if tab and v!='base' and plans is not None else None,
                 archived_baseline=reused[1] if reused and v=='base' else None)
        saved=store.get(k,sig); started=time.monotonic(); how='matched encrypted checkpoint'
        plank='G12_'+source+'_'+alg+'_BR_members'
        if saved is None:
            if v!='base' and not extra:
                probs=pred['base'];how='identical by frozen all-NA column exclusion'
            elif v=='base' and reused is not None:
                probs=reused[0];how='exact old baseline, role and configuration matched'
            else:
                mark('G12_FITTING_'+source+'_'+alg+'_'+v)
                model=factory(cfg,cats) if tab else h.model(alg,cfg,cats)
                if tab:
                    if v!='base':require(plans is not None,'Missing locked support set')
                    pp=fit_with_support(model,tx,y,plans,cfg)
                    if v=='base':
                        plans=pp;putplans(plank,plans,sig0)
                else:model.fit(tx,y)
                require(list(model.classes_)==[0,1,2],'Wrong model class order')
                probs=h.predict(model,qx,tab)[:,2]
                del model;gc.collect();torch.cuda.empty_cache();how='new locked fit'
            require(len(probs)==len(q) and np.isfinite(probs).all() and ((probs>=0)&(probs<=1)).all(),'Invalid activity prediction')
            saved=q[KEY].assign(score=probs);store.put(k,saved,sig)
        if tab and v=='base' and plans is None:
            pp=store.get(plank,sig0);require(pp is not None,'Missing sealed baseline supports');plans=list(pp.to_numpy(dtype=np.int64))
        require(saved[KEY].reset_index(drop=True).equals(q[KEY].reset_index(drop=True)) and saved.score.between(0,1).all(),'Restored score roster mismatch')
        pred[v]=saved.score.to_numpy()
        fits.append(dict(training_source=source,algorithm=alg,arm=v,fit_id=store.fit_id(k,sig),status=how,
                     training_people_band=band(t.person.nunique()),retained_activities='/'.join(keep) if extra else 'none',
                     seconds_this_invocation=round(time.monotonic()-started,1),settings='fixed BR; uncalibrated p_frail'))
        keys.append(k)
    store.commit('G12_'+source+'_'+alg+'_sealed',{k:sha(store.path(k)) for k in keys})
    return pred,fits

def weighted_auc(scores,labels,w):
    """Same weighted AUROC as sklearn, 0.5 credit to tied true+/true- pairs."""
    order=np.argsort(scores,kind='stable');s=scores[order];y=labels[order]
    starts=np.r_[0,np.flatnonzero(np.diff(s))+1]; ws=w[:,order]
    a=np.add.reduceat(ws*y,starts,axis=1);b=np.add.reduceat(ws*(1-y),starts,axis=1)
    den=a.sum(1)*b.sum(1); out=np.full(len(w),np.nan)
    return np.divide(np.sum(a*(np.cumsum(b,axis=1)-.5*b),axis=1),den,out=out,where=den>0)

def evaluate(q,ys,bank,training,alg):
    from overnight_models import band
    from scipy.stats import ttest_1samp
    z=q[['person','db','family']].copy();z['target']=z.person.map(ys)
    require(z.target.isin([0,1,2]).all(),'Missing held-out labels');z['target']=z.target.eq(2).astype(int)
    for name,a in bank.items():z[name]=a
    comps=[('actual','base')]+[('actual',str(s)) for s in SEEDS if str(s) in bank]
    output=[];paired=[]
    for scope in list(SUPPLIERS)+list(TARGETS)+['combined_target_questionnaires']:
        zz=(z[z.db.isin(TARGETS)] if scope=='combined_target_questionnaires' else z[z.db.eq(scope)]).reset_index(drop=True)
        if zz.empty:continue
        people=pd.Index(zz.person.unique());pid=people.get_indexer(zz.person);n=len(people)
        groups=[];okidx=[]
        for (db,form),gg in zz.groupby(['db','family'],sort=True):
            yy=gg.target.to_numpy();ok=min(int(yy.sum()),int(len(yy)-yy.sum()))>=10
            ii=gg.index.to_numpy()
            if ok:okidx.append(ii)
            groups.append((db,form,ii,ok))
        for high,low in comps:
            # Restart the same person samples for each contrast in this scope.
            rng=np.random.default_rng(20261209)
            reps={f'{s}/{f}':[] for s,f,_,ok in groups if ok};pooled_reps=[]
            for start in range(0,1000,16):
                nr=min(16,1000-start); w=rng.multinomial(n,np.full(n,1/n),size=nr)
                dd=[]
                for s,f,ii,ok in groups:
                    if not ok:continue
                    weights=w[:,pid[ii]]; y=zz.target.to_numpy()[ii]
                    dif=weighted_auc(zz[high].to_numpy()[ii],y,weights)-weighted_auc(zz[low].to_numpy()[ii],y,weights)
                    reps[f'{s}/{f}'].extend(dif);dd.append(dif)
                if dd:pooled_reps.extend(np.mean(dd,axis=0))
            observed=[];right=[];left=[]
            def row(form,coverage,av,bv,r):
                rv=np.array(r);good=rv[np.isfinite(rv)]
                lo,hi=np.percentile(good,[2.5,97.5]) if len(good)>=950 else (None,None)
                v=lambda a:round(float(a),4) if a is not None else None
                output.append(dict(training_source=training,algorithm=alg,evaluation_source=scope,questionnaire=form,
                        contrast=high+' minus '+low,people_band=band(coverage),auc_first=v(av),auc_second=v(bv),
                        paired_difference=v(av-bv) if av is not None else None,lower95=v(lo),upper95=v(hi),
                        valid_resamples=len(good),resampling='1000 person clusters; raw FI>=0.20 probabilities',
                        interpretation='missing activities in this representation' if scope in TARGETS or scope.startswith('combined') else 'source has measured activities'))
            for s,f,ii,ok in groups:
                if not ok:
                    if scope!='combined_target_questionnaires':row(f,len(set(pid[ii])),None,None,[])
                    continue
                g=zz.iloc[ii];u=roc_auc_score(g.target,g[high]);v=roc_auc_score(g.target,g[low]);observed.append(u-v);left.append(u);right.append(v)
                if scope!='combined_target_questionnaires':row(f,len(set(pid[ii])),u,v,reps[f'{s}/{f}'])
            if observed:
                row('equal weight across supported source-questionnaires',len(set(pid[np.concatenate(okidx)])),np.mean(left),np.mean(right),pooled_reps)
            if scope=='combined_target_questionnaires':
                test=ttest_1samp(observed,0).pvalue if len(observed)>1 and np.std(observed)>0 else None
                paired.append(dict(training_source=training,algorithm=alg,contrast=high+' minus '+low,
                      source_questionnaires=len(observed),mean_difference=round(float(np.mean(observed)),4) if observed else None,
                      nominal_p=round(float(test),6) if test is not None and np.isfinite(test) else None,
                      note='secondary paired t-test; source-questionnaires can share people and need not be independent'))
    return output,paired

def run(ctx,store,prior,mark):
    import researcher_stage as orig
    from overnight_models import settings
    from operator_models import china_labels
    d,t,all_q,cn=design(ctx); h=ctx.h
    q=all_q[all_q.split.isin(['test','China'])].copy().reset_index(drop=True)
    q['evaluation']=np.where(q.split.eq('China'),'China','overseas test')
    role=h.frame_hash(d[KEY+['split']])
    labs=h.labels(t.person.unique(),ctx.sources);yy=t.person.map(labs)
    require(set(yy.unique())=={0,1,2},'Four-source ICL role lacks a class')
    armsig=dict(parent_fit=ctx.seal,weight=ctx.weight,roles=role,query=h.frame_hash(all_q[KEY+['split']]),
                train=h.frame_hash(t[KEY]),train_targets=array_hash(yy.to_numpy(int)),replay_version=1)
    conf=ctx.cfg['BR']
    pp=store.get('members_BR',dict(**armsig,base='BR',configuration=conf))
    require(pp is not None,'Run bound A4 BR replay first; no unpaired replacement')
    plans=list(pp.to_numpy(dtype=np.int64))
    a,one,support=features(pd.concat([d,cn],ignore_index=True))
    acts={'actual':a,**{str(seed):permute(a,one,seed) for seed in SEEDS}}
    _,pars=settings(orig.TOP)
    bank={}; fits=[]
    for source in ['pooled',*ctx.sources]:
        for alg in (('TabPFN','CatBoost','LightGBM','XGBoost') if source=='pooled' else ('TabPFN',)):
            cfg=conf if alg=='TabPFN' else pars['BR',alg]
            # The original TabPFN A4 scored validation, test and China together.
            # Reproduce that input order/batch geometry in both arms for TabPFN;
            # trees' archived A6 used only test and China. Report only test and China.
            qfit=all_q if alg=='TabPFN' else q
            take=qfit.split.isin(['test','China']).to_numpy()
            require(qfit.loc[take,KEY].reset_index(drop=True).equals(q[KEY]),'Evaluation order differs')
            reused=get_baseline(ctx,prior,t,qfit,d,alg,cfg) if source=='pooled' else None
            if reused and reused[0] is None:reused=None
            variants=['base','actual']+([str(s) for s in SEEDS] if (source,alg)==('pooled','TabPFN') else [])
            scores,rows=score_case(ctx,store,mark,t,qfit,labs,source,alg,cfg,acts,variants,reused,plans if (source,alg)==('pooled','TabPFN') else None)
            fits.extend(rows)
            if scores:bank[source,alg]={name:arr[take] for name,arr in scores.items()}
    # Labels in the analytic test roles are opened only after every actual/negative-control prediction bank is sealed.
    target=pd.concat([h.labels(q.loc[q.split.eq('test'),'person'].unique(),ctx.sources),china_labels(h,cn)])
    require(target.index.is_unique,'Evaluation label overlap')
    comparisons=[];tt=[]
    for (s,k),v in bank.items():
        mark('G12_PAIRED_EVALUATION_'+s+'_'+k)
        rows,stats=evaluate(q,target,v,s,k);comparisons.extend(rows);tt.extend(stats)
    return {'C9_activity_support.csv':support,'C9_activity_fits.csv':fits,'C9_activity_contrasts.csv':comparisons,'C9_activity_t_summary.csv':tt}
