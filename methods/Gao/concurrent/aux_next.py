"""A3/A4 only: genuine new auxiliary fits on a pre-defined household split, not the published model."""
import gc
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def aux_matrices(h,t,qs,arm):
    from analysis_v2 import mat
    if arm in ('BR','BDR'):return mat(h,t,qs,arm,'T1')[:2]
    banned=['age','sex','education'] if arm=='R_language' else ['language'];info='R' if arm=='R_language' else 'B'
    frames=[q.assign(**dict.fromkeys(banned,np.nan)) for q in [t,*qs]]
    xs,cats,p=h.matrices(frames[0],frames[1:],info,True);allowed=({'language',*h.R} if arm=='R_language' else {'age','sex','education'})
    if not set(p['columns'])<=allowed:raise ValueError('auxiliary feature boundary violated')
    return xs,cats

def run(ctx,store,mark):
    from b_scores import draw,band,check
    from core41 import factory
    from operator_models import china_labels
    from local_models import torch
    h=ctx.h;d=ctx.dev.copy();u=d.household.map(lambda k:draw(k,'GAO_AUXILIARY_HH_13'))
    d['split']=np.select([u<.10,u<.40,u<.65],['ICL','reserved_weight_update','validation'],default='test');cn=ctx.cn.assign(nation='CHARLS',split='China')
    check(d.groupby('person').split.nunique().max()==1 and d.groupby('household').split.nunique().max()==1 and not set(cn.person)&set(d.person),'auxiliary split overlap')
    t=d[d.split.eq('ICL')].reset_index(drop=True);q=pd.concat([d[d.split.isin(['validation','test'])],cn],ignore_index=True);ys=h.labels(t.person.unique(),ctx.sources)
    check(set(ys)=={0,1,2},'missing development ICL class in the fixed A3/A4 split')
    keys=['db','person','household','family','nation','split','age','education'];scores=q[keys].copy();id0=h.frame_hash(d[['person','family','household','split']]);arms=('R_language','demographics','BR','BDR')
    for arm in arms:
        key='AUX_'+arm;conf=ctx.cfg['BDR' if arm=='BDR' else 'BR'];sig=dict(lock=ctx.seal,arm=arm,roles=id0,config=conf);pred=store.get(key,sig)
        if pred is None:
            mark('A3_A4_TRAIN_'+arm);(xt,xq),cats=aux_matrices(h,t,[q],arm);alg=factory(conf,cats);alg.fit(xt,t.person.map(ys).to_numpy(int));mark('A3_A4_PREDICT_'+arm)
            f=h.predict(alg,xq,True);pred=q[['person','family','household']].copy();pred['score']=f[:,2];store.put(key,pred,sig);del alg;gc.collect();torch.cuda.empty_cache()
        check(np.array_equal(q[['person','family','household']].to_numpy(object),pred[['person','family','household']].to_numpy(object)) and pred.score.between(0,1).all(),'A3/A4 sealed roster mismatch');scores[arm]=pred.score.to_numpy()
    store.seal('AUX',['AUX_'+a for a in arms]);mark('A3_A4_EVALUATE_AFTER_FOUR_SEALS')
    labels=pd.concat([h.labels(d.loc[d.split.isin(['validation','test']),'person'].unique(),ctx.sources),china_labels(h,cn)]);check(not labels.index.has_duplicates,'auxiliary evaluation key duplicated')
    scores['frail']=scores.person.map(labels);check(scores.frail.isin([0,1,2]).all(),'missing evaluation FI');scores.frail=scores.frail.eq(2);a3=[];a4=[];by={}
    for role,group in scores.groupby('split',sort=True):
        areas=[('all','all',group)]+[(var,str(k),v) for var in ('db','nation') for k,v in group.groupby(var) if v.person.nunique()>=10]
        for dimension,unit,g in areas:
            for arm in arms:
                bag={}
                for (db,fam),sub in g.groupby(['db','family']):
                    y=sub.frail;v=roc_auc_score(y,sub[arm]) if min(y.sum(),(~y).sum())>=10 else None;bag[db+'/'+fam]=v
                    if dimension=='nation':a3.append(dict(split=role,country=unit,source=db,questionnaire=fam,subgroup='all',input=arm,people_band=band(len(sub)),AUROC=None if v is None else round(v,4)))
                by[(role,dimension,unit,arm)]=bag
        for (db,fam),g in group.groupby(['db','family']):
            for sk,sub in [('age >=65 / low education',g[(g.age>=65)&g.education.eq(1)]),('age 50-64',g[g.age.between(50,64.9999)]),('age >=65',g[g.age.ge(65)])]:
                for arm in arms:
                    y=sub.frail;v=roc_auc_score(y,sub[arm]) if min(y.sum(),(~y).sum())>=10 else None
                    a3.append(dict(split=role,country='',source=db,questionnaire=fam,subgroup=sk,input=arm,people_band=band(len(sub)),AUROC=None if v is None else round(v,4)))
    for (role,dim,unit,arm),val in by.items():
        if role!='validation':continue
        test=by.get(('test',dim,unit,arm),{});ok=sorted(k for k,v in val.items() if v is not None and test.get(k) is not None)
        def one(f,ks):
            x=np.mean([val[k] for k in ks]) if ks else None;y=np.mean([test[k] for k in ks]) if ks else None
            return dict(group=dim,unit=unit,input=arm,questionnaire=f,eligible_form_count=len(ks),validation_AUROC=round(x,4) if ks else None,test_AUROC=round(y,4) if ks else None,validation_minus_test=round(x-y,4) if ks else None,test_minus_validation=round(y-x,4) if ks else None)
        a4.append(one('equal weight across jointly supported forms',ok))
        if dim=='nation':a4.extend(one(k,[k] if k in ok else []) for k in sorted(set(val)|set(test)))
    flow=[dict(split=k,people_band=band(g.person.nunique()),households_band=band(g.household.nunique()),person_forms_band=band(len(g))) for k,g in pd.concat([d,cn],ignore_index=True).groupby('split')]
    return {'A3_questionnaire_AUC.csv':a3,'A4_validation_and_test.csv':a4,'A4_auxiliary_roles.csv':flow}
