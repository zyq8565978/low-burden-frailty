"""G17: one predeclared class-stratified repair, otherwise original binary adaptation.
Data/individual predictions never leave the researcher's offline operator run.
"""
import gc,hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def allocation(y,k):
    n=y.value_counts().reindex([0,1,2],fill_value=0).to_numpy(dtype=int)
    if k<3 or (n==0).any() or k>n.sum():return None
    target=k*n/n.sum()
    counts=np.clip(np.floor(target).astype(int),1,n)
    while counts.sum()<k:counts[np.argmax(np.where(counts<n,target-counts,-np.inf))]+=1
    while counts.sum()>k:counts[np.argmax(np.where(counts>1,counts-target,-np.inf))]-=1
    return counts

def pick(labels,old):
    if set(labels.loc[list(old)])=={0,1,2}:return sorted(old),'original_three_class'
    a=allocation(labels,len(old))
    if a is None:return sorted(old),'binary_original_members'
    key=lambda p:hashlib.sha256(('C9_G17_STRATIFIED_13|'+str(p)).encode()).digest()
    output=[]
    for j in range(3):output+=sorted(labels[labels.eq(j)].index,key=key)[:int(a[j])]
    return sorted(output),'revised_stratified_three_class'

def paired(d):
    from companion_metrics import safe,band
    y=d.y.to_numpy(bool);a=d.local.to_numpy();b=d.international.to_numpy();n=len(d)
    if not safe(y):return dict(people_band=band(n),status='insufficient class support')
    _,hh=np.unique(d.household,return_inverse=True);nh=hh.max()+1
    score=lambda s,w=None:roc_auc_score(y,s,sample_weight=w)
    rng=np.random.default_rng(13);arr=[]
    # No re-training or reselection in the paired resamples.
    for _ in range(1000):
        w=np.bincount(rng.integers(nh,size=nh),minlength=nh)[hh]
        if w[y].sum() and w[~y].sum():arr.append(score(a,w)-score(b,w))
    ci=np.quantile(arr,[.025,.975]) if len(arr)>=900 else [np.nan,np.nan]
    return dict(people_band=band(n),local_AUC=round(score(a),4),international_AUC=round(score(b),4),local_minus_international=round(score(a)-score(b),4),lower=round(ci[0],4),upper=round(ci[1],4),valid_replicates=len(arr),status='paired fixed fits')

def run(ctx,store):
    from analysis_v2 import mat
    from core41 import factory
    from operator_models import uniform,china_labels
    from local_models import torch
    from companion_metrics import band
    n=ctx.cn;h=ctx.h;u=n.household.map(lambda v:uniform(v,'GAO_FINAL_A8_13'))
    test=n[u.ge(.1)&u.lt(.45)].reset_index(drop=True)
    pool=n[~(u.ge(.1)&u.lt(.45))].reset_index(drop=True)
    old=n.loc[u<.1,'person'].unique().tolist()
    assert not(set(pool.person)&set(test.person) or set(pool.household)&set(test.household))
    y=china_labels(h,pool);ids,mode=pick(y,old)
    tr=pool[pool.person.isin(ids)].reset_index(drop=True)
    assert len(ids)==len(old)==tr.person.nunique() and len(set(ids))==len(ids)
    ys=y.loc[ids];targets=ys.eq(2).astype(int) if mode.startswith('binary') else ys.astype(int)
    if set(targets)!=({0,1} if mode.startswith('binary') else {0,1,2}):
        return {'C9_local10_flow.csv':[dict(mode=mode,status='no trainable contrast',people_band=band(len(ids)))]}
    flow=[]
    for role,keys in [('candidate_excluding_test',list(y.index)),('original',old),('used',ids)]:
        sel=y.loc[keys];flow.append(dict(role=role,mode=mode,people_band=band(len(sel)),low_band=band(sel.eq(0).sum()),prefrail_band=band(sel.eq(1).sum()),frail_band=band(sel.eq(2).sum())))
    preds={};keys=['person','family','household']
    for arm in ('BR','BDR'):
        k='C9_G17_'+arm;spec=dict(seal=ctx.seal,input=arm,mode=mode,train=h.frame_hash(tr[keys]),test=h.frame_hash(test[keys]),cfg=ctx.cfg[arm],rule='one-fixed-stratification13-v1')
        m=store.get(k,spec)
        if m is None:
            (xt,xv),cats,_=mat(h,tr,[test],arm,'T1');model=factory(ctx.cfg[arm],cats);model.fit(xt,tr.person.map(targets).to_numpy(int))
            pos=1 if mode.startswith('binary') else 2
            cls=list(model.classes_);assert cls.count(pos)==1
            # Frozen helper conserves inference chunk size; binary helper variant must not assume three columns.
            if len(cls)==3:p=h.predict(model,xv,True)
            else:
                p=np.concatenate([model.predict_proba(xv.iloc[i:i+128] if hasattr(xv,'iloc') else xv[i:i+128]) for i in range(0,len(xv),128)])
            assert p.shape==(len(test),len(cls)) and np.isfinite(p).all() and np.allclose(p.sum(axis=1),1,atol=1e-5)
            m=test[keys].assign(local=p[:,cls.index(pos)]);store.put(k,m,spec);del model;gc.collect();torch.cuda.empty_cache()
        if not m[keys].equals(test[keys]):raise ValueError('G17 prediction keys changed')
        z=m.merge(ctx.pool[arm][keys+['raw_p2','person_p2']],on=keys,how='left',validate='one_to_one')
        assert z[['local','raw_p2','person_p2']].notna().all().all() and len(z)==len(test)
        preds[arm]=z
    # All local models and international probability matches exist before reading test labels.
    store.seal('C9_LOCAL10', ['C9_G17_BR','C9_G17_BDR'])
    ytest=china_labels(h,test);out=[]
    for arm,z in preds.items():
        z['y']=z.person.map(ytest).eq(2)
        for fam,d in z.groupby('family'):
            out.append(dict(arm=arm,model_role=mode,questionnaire=fam,**paired(d.assign(international=d.raw_p2))))
        d=z.groupby(['person','household'],as_index=False).agg(local=('local','mean'),international=('person_p2','first'),y=('y','first'))
        out.append(dict(arm=arm,model_role=mode,questionnaire='PERSON: local mean raw; frozen international calibrated',**paired(d)))
    return {'C9_local10_flow.csv':flow,'C9_local10_comparison.csv':out}
