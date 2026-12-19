"""A4 companion models. Invoked only inside the licensed operator; no data access on import."""
import gc
import hashlib
import json
from unittest.mock import patch
import numpy as np
import pandas as pd

KEY = ['person', 'family', 'household']
ARMS = ['BR', 'BDR', 'B', 'BD', 'R_T1', 'R_current', 'demographics']
OLD = {'BR':'BR', 'BDR':'BDR', 'R_current':'R_language', 'demographics':'demographics'}
TOL = 1e-4

def require(test, msg):
    if not test:
        raise ValueError(msg)

def design(ctx):
    from overnight_models import base_roles
    d=ctx.dev.copy()
    d['split']=base_roles(d)
    cn=ctx.cn.assign(nation='CHARLS',split='China')
    for field in ('person','household'):
        require(not d[field].isna().any() and not cn[field].isna().any() and
                d.groupby(field).split.nunique().max()==1 and set(d[field]).isdisjoint(cn[field]),
                'Missing or overlapping role key: '+field)
    require(set(d.split)=={'ICL','reserved_weight_update','validation','test'},'A4 roles missing')
    t=d[d.split.eq('ICL')].reset_index(drop=True)
    q=pd.concat([d[d.split.isin(['validation','test'])],cn],ignore_index=True)
    require(not q[KEY].isna().any().any() and not q.duplicated(KEY[:2]).any() and
            not t.duplicated(KEY[:2]).any(),'Duplicate/unbound person-questionnaire')
    return d,t,q,cn

def matrices(h,t,q,arm):
    from aux_next import aux_matrices
    from analysis_v2 import mat
    if arm in OLD:
        return aux_matrices(h,t,[q],OLD[arm])
    if arm in ('B','BD'):
        xs,cat,meta=h.matrices(t,[q],arm,True)
        require(set(meta['columns'])<=set(h.B+(h.D if arm=='BD' else [])),'Unexpected B/BD inputs')
        return xs,cat
    require(arm=='R_T1','Unknown arm')
    tt,qq=(f.assign(age=np.nan,sex=np.nan,education=np.nan) for f in (t,q))
    xs,cat,hx=mat(h,tt,[qq],'R','T1')
    require(bool(hx) and all(k.startswith('hx_') for k in hx),'Historical columns missing')
    return xs,cat

def verify(p,keyframe,old=None):
    require(np.array_equal(keyframe[KEY].to_numpy(object),p[KEY].to_numpy(object)) and
            not p.duplicated(KEY[:2]).any(),'Full probability roster differs')
    a=p[['p0','p1','p2']].to_numpy(float)
    require(np.isfinite(a).all() and ((a>=0)&(a<=1)).all() and
            np.allclose(a.sum(1),1,rtol=0,atol=1e-5),'Invalid three-class probabilities')
    if old is None:return None
    require(np.array_equal(p[KEY].to_numpy(object),old[KEY].to_numpy(object)) and
            not old.duplicated(KEY[:2]).any() and old.score.between(0.,1.).all(),'Archived roster differs')
    error=float(np.abs(a[:,2]-old.score.to_numpy(float)).max())
    require(error<=TOL,'Frozen p_frail replay exceeds absolute tolerance')
    return error

def getplans(m,n,conf):
    pp=[np.arange(n,dtype=np.int64) if c.subsample_ix is None else np.asarray(c.subsample_ix,dtype=np.int64) for c in m.executor_.ensemble_configs]
    require(len(pp)==conf['n_estimators'] and all(len(x)==min(n,conf['context_rows']) and
            np.all((x>=0)&(x<n)) and len(np.unique(x))==len(x) for x in pp),'Actual support invalid')
    return pp

def fit_with_support(model,x,y,plans,conf):
    if plans is None or len(x)<=conf['context_rows']:
        model.fit(x,y)
    else:
        import tabpfn.preprocessing as tp
        original=tp.generate_index_permutations
        def fixed(n,*,max_index,subsample,random_state):
            original(n,max_index=max_index,subsample=subsample,random_state=random_state)
            require((n,max_index,subsample)==(len(plans),len(x),conf['context_rows']),'Unexpected sampler call')
            return [a.copy() for a in plans]
        with patch.object(tp,'generate_index_permutations',fixed):
            model.fit(x,y)
    actual=getplans(model,len(x),conf)
    if plans is not None:
        require(len(plans)==len(actual) and all(np.array_equal(a,b) for a,b in zip(plans,actual)),'Paired support rows differ')
    return actual

def array_hash(arr):
    a=np.ascontiguousarray(arr)
    return hashlib.sha256(repr((a.shape,str(a.dtype))).encode()+a.tobytes()).hexdigest()

def replay(ctx,store,prior,mark):
    from operator_models import china_labels
    from core41 import factory
    from local_models import torch
    import researcher_stage as orig
    from b_scores import band
    h=ctx.h; d,t,q,cn=design(ctx)
    y=h.labels(t.person.unique(),ctx.sources)
    y=t.person.map(y)
    require(not y.isna().any() and set(y)=={0,1,2},'ICL lacks a frozen class')
    y=y.to_numpy(int)
    role=h.frame_hash(d[KEY+['split']])
    armsig=dict(parent_fit=ctx.seal,weight=ctx.weight,roles=role,query=h.frame_hash(q[KEY+['split']]),
                train=h.frame_hash(t[KEY]),train_targets=array_hash(y),replay_version=1)
    fields=KEY+['db','nation','split','age','education','sex','language']+list(h.R)
    historic=prior.path('AUX_BR').parent/'AUX_sealed.json'
    archived=json.loads(historic.read_text('utf8'))
    require(archived==dict(software=prior.lock,hashes={'AUX_'+k:orig.sha(prior.path('AUX_'+k)) for k in OLD.values()}),
            'Prior A4 prediction seal changed or contains an unexpected model')
    scores=q[fields].copy(); receipt=[]; started={}
    for arm in ARMS:
        import time
        start=time.monotonic()
        ref='BDR' if arm in ('BDR','BD') else 'BR'
        conf=ctx.cfg[ref];old=None
        if arm in OLD:
            oa=OLD[arm];old=prior.get('AUX_'+oa,dict(lock=ctx.seal,arm=oa,roles=role,config=conf))
            require(old is not None,'Missing archived primary score '+oa)
        (x,query),cats=matrices(h,t,q,arm)
        sig=dict(**armsig,arm=arm,config=conf,training_matrix=array_hash(x),query_matrix=array_hash(query),
                 old_sha=orig.sha(prior.path('AUX_'+OLD[arm])) if arm in OLD else None)
        pred=store.get('p_'+arm,sig)
        psig=dict(**armsig,base=ref,configuration=conf)
        if pred is None:
            mark('FIT_'+arm)
            alg=factory(conf,cats)
            oldplans=None
            if arm in ('B','BD','R_T1'):
                origplans=store.get('members_'+ref,psig)
                require(origplans is not None,'Missing primary member support')
                oldplans=list(origplans.to_numpy(dtype=np.int64))
            plans=fit_with_support(alg,x,y,oldplans,conf)
            require(list(alg.classes_)==[0,1,2],'Unexpected ordered FI classes')
            if arm in ('BR','BDR'):
                saved=store.get('members_'+arm,psig)
                if saved is None:store.put('members_'+arm,pd.DataFrame(plans).rename(columns=str),psig)
                else:require(np.array_equal(saved.to_numpy(),np.stack(plans)),'Replay support changed')
            mark('PREDICT_'+arm)
            v=h.predict(alg,query,True)
            pred=q[KEY].assign(p0=v[:,0],p1=v[:,1],p2=v[:,2]);verify(pred,q,old)
            store.put('p_'+arm,pred,sig);del alg;gc.collect();torch.cuda.empty_cache()
        delta=verify(pred,q,old)
        for j in range(3):scores[arm+'_'+str(j)]=pred['p'+str(j)].to_numpy()
        receipt.append(dict(specification=arm,fit_id=store.fit_id(arm,sig),calibration='raw before validation calibration',
                            role_fingerprint=role,people=band(q.person.nunique()),ensemble=conf['n_estimators'],
                            temperature=conf['softmax_temperature'],reference='archived row probabilities' if arm in OLD else 'new matched baseline',
                            max_abs_replay_difference=delta,result='PASS'))
        started[arm]=round(time.monotonic()-start,1)
        mark('SAVED_'+arm)
    store.seal('all_aux_predictions',['p_'+k for k in ARMS])
    overseas=d[d.split.isin(['validation','test'])]
    lab=pd.concat([h.labels(overseas.person.unique(),ctx.sources),china_labels(h,cn)])
    scores['y']=scores.person.map(lab)
    require(lab.index.is_unique and scores.y.isin([0,1,2]).all() and scores.groupby('person').y.nunique().max()==1,'Invalid evaluation endpoint')
    for r in receipt:r['seconds_this_invocation']=started[r['specification']]
    return scores,receipt
