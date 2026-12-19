"""V4.1 frozen candidate factory. Inputs supplied by caller; no participant I/O here."""
import hashlib
import json
from dataclasses import asdict
from importlib import metadata
from time import perf_counter
from unittest.mock import patch

import numpy as np

GRID = {f'T{i+1:02d}': dict(context_rows=rows, average_before_softmax=avg,
                            softmax_temperature=temp, n_estimators=32)
        for i,(rows,avg,temp) in enumerate((r,a,t) for r in (3000,6000)
                                            for a in (True,False) for t in (.8,1.))}
LOG = {f'L{i+1}': {'C':c} for i,c in enumerate((.1,1.,10.))}

def need(ok, message):
    if not ok: raise ValueError(message)

def canon(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x).__name__)

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False,default=canon).encode()).hexdigest()

def factory(conf,cats):
    from local_models import WEIGHTS,torch
    from tabpfn import TabPFNClassifier
    need(metadata.version('tabpfn')=='2.0.9' and torch.cuda.is_available(),'Frozen TabPFN/CUDA unavailable')
    m=TabPFNClassifier(n_estimators=conf['n_estimators'],random_state=13,ignore_pretraining_limits=True,
        inference_config={'SUBSAMPLE_SAMPLES':conf['context_rows']},model_path=WEIGHTS['class'],
        device='cuda',n_jobs=1,fit_mode='fit_preprocessors',categorical_features_indices=cats,
        average_before_softmax=conf['average_before_softmax'],softmax_temperature=conf['softmax_temperature'],
        balance_probabilities=False)
    a=m.get_params(deep=False)
    need((a['n_estimators'],a['inference_config']['SUBSAMPLE_SAMPLES'],a['average_before_softmax'],
          a['softmax_temperature'])==(conf['n_estimators'],conf['context_rows'],
          conf['average_before_softmax'],conf['softmax_temperature']),'Constructor ignored parameter')
    return m

def support(m,tr,conf,weight_hash):
    """Keep full actual ensemble settings and row checksums locally; no participant keys in release."""
    enc=m.executor_; ix=[]; members=[]; h=hashlib.sha256(weight_hash.encode())
    for j,(cfg,xt,yt,ci) in enumerate(zip(enc.ensemble_configs,enc.X_trains,enc.y_trains,enc.cat_ixs,strict=True)):
        rows=np.arange(len(tr)) if cfg.subsample_ix is None else np.asarray(cfg.subsample_ix)
        need(rows.ndim==1 and np.issubdtype(rows.dtype,np.integer) and
             len(rows)==min(len(tr),conf['context_rows']) and len(np.unique(rows))==len(rows)
             and rows.min()>=0 and rows.max()<len(tr),'Invalid actual member support')
        sub=tr.iloc[rows]; d=asdict(cfg); ix.append(rows)
        h.update(json.dumps(d,default=canon,sort_keys=True).encode())
        for a in (xt,yt,ci):
            v=np.asarray(a);h.update(repr((v.dtype.str,v.shape)).encode()+np.ascontiguousarray(v).tobytes())
        from human_train import frame_hash
        members.append(dict(member=j+1,rows=len(sub),people=sub.person.nunique(),
            households=sub.household.nunique(),support_hash=frame_hash(sub[['person','household','family']]),
            config={k:v for k,v in d.items() if k!='subsample_ix'},
            subsample_hash=hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest()))
    need(len(ix)==conf['n_estimators'],'Incorrect ensemble size')
    u=tr.iloc[np.unique(np.concatenate(ix))]
    return dict(members=members,union=dict(rows=len(u),people=u.person.nunique(),households=u.household.nunique()),
                fitted_core_sha256=h.hexdigest())

def actual_params(m):
    a=m.get_params(deep=False)
    return {k:(v.name if k=='model_path' else v) for k,v in a.items()}

def tab_predict(tr,xt,y,xv,cats,variants,weight_hash):
    """Only share forward outputs for identical fitted cores and identical V4 batches.
    Probability transformations always use the installed classifier's own predict_proba.
    Unused logits never leave this call. No cached cross-fold or cross-target logits."""
    from local_models import torch
    from predict import unique_predict
    configs=list(variants.values()); baseconf=configs[0]
    need(all((c['n_estimators'],c['context_rows'])==(baseconf['n_estimators'],baseconf['context_rows'])
             for c in configs),'Cannot share different model cores')
    torch.cuda.reset_peak_memory_stats();ts=perf_counter()
    models=[factory(c,cats) for c in configs]; m=models[0];m.fit(xt,y)
    audit=support(m,tr,baseconf,weight_hash);fit_s=perf_counter()-ts
    for sibling in models[1:]:
        # In 2.0.9 these two hyperparameters affect only predict_proba, never fit().
        for k,v in vars(m).items():
            if k not in m.get_params(deep=False):setattr(sibling,k,v)
    need(all(list(a.classes_)==[0,1,2] for a in models),'Incomplete class support')
    times=[0.]*len(models);batches=0
    class NativeBatch:
        def predict_proba(self,x):
            nonlocal batches
            batches+=1
            if len(models)==1:return m.predict_proba(x)
            seen=[]; state={}; original=m.executor_.iter_outputs
            def capture(X,**kw):
                state['x']=X;state['kw']=kw
                for output,c in original(X,**kw):
                    seen.append((output,c));yield output,c
            def replay(X,**kw):
                need(np.array_equal(np.asarray(X),np.asarray(state['x']),equal_nan=True)
                     and kw==state['kw'] and len(seen)==baseconf['n_estimators'],'Non-identical native input')
                return iter(seen)
            out=[]
            for i,model in enumerate(models):
                begin=perf_counter()
                with patch.object(model.executor_,'iter_outputs',capture if i==0 else replay):
                    out.append(model.predict_proba(x))
                times[i]+=perf_counter()-begin
            return np.concatenate(out,axis=1)
    batch=unique_predict(NativeBatch(),'class',xv,True)
    pps=np.split(batch,len(models),axis=1)
    for pp in pps:
        need(pp.shape==(len(xv),3) and np.isfinite(pp).all() and pp.min()>=0 and pp.max()<=1
             and np.allclose(pp.sum(1),1,atol=2e-5,rtol=0),'Invalid native probabilities')
    audit.update(params={k:actual_params(z) for k,z in zip(variants,models)},fit_seconds=fit_s,
                 group_seconds=perf_counter()-ts,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                 peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,native_batches_including_retries=batches,
                 native_seconds_including_shared_forward_on_first=times if len(models)>1 else None)
    return dict(zip(variants,pps)),audit

def select(ids,rows):
    from human_train import winner,DEVS
    result=[]
    for cid in ids:
        b=[r for r in rows if r['id']==cid and r['status']=='ok']
        if len(b)==len(DEVS) and set(x['fold'] for x in b)==set(DEVS):
            result.append(dict(id=cid,auc=float(np.mean([x['auc'] for x in b])),
                               brier=float(np.mean([x['brier'] for x in b]))))
    need(result,'No complete four-source candidate')
    return winner(result)['id'],result
