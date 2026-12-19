"""Interventional permutation Shapley paths for frozen models, preserving questionnaire rows."""
import hashlib
import time
from importlib import metadata
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import spearmanr
from flows import stable_ids,require

def calibrated(q,offset):
    return softmax(np.log(np.clip(q,1e-8,1))+np.r_[0,offset],axis=-1)[...,2]

def paths(predict,examples,background,offset,itemseed,donors=2):
    # Each example is all questionnaire rows for one person. Every step replaces
    # ONE original variable across all their rows, never one-hot levels separately.
    pieces=[];plans=[]
    for pid,x in examples:
        seed=int.from_bytes(hashlib.sha256(f'{itemseed}|{pid}'.encode()).digest()[:8],'big')
        rng=np.random.default_rng(seed);ds=rng.choice(len(background),donors,replace=False)
        for donor in ds:
            perm=rng.permutation(x.shape[1])
            for order in (perm,perm[::-1]):
                block=np.broadcast_to(background[donor],(len(x[0])+1,*x.shape)).copy()
                for i,k in enumerate(order):block[i+1:,:,k]=x[:,k]
                pieces.append(block.reshape(-1,x.shape[1]));plans.append((pid,*x.shape,order))
    pp=predict(np.concatenate(pieces));res={};i=0
    for pid,n,d,order in plans:
        q=pp[i:i+(d+1)*n].reshape(d+1,n,3);i+=(d+1)*n
        cp=calibrated(q.mean(axis=1),offset);row=q[:,:,2]
        indiv=np.empty(d);indiv[order]=np.diff(cp)
        form=np.empty((n,d));form[:,order]=np.diff(row,axis=0).T
        if pid not in res:res[pid]=[]
        res[pid].append((indiv,form,cp[0],cp[-1],row[0],row[-1]))
    out={}
    for k,v in res.items():
        a,b,lo,hi,lrow,hrow=[np.mean(g,axis=0) for g in zip(*v)]
        require(abs(a.sum()-(hi-lo))<1e-8 and np.max(np.abs(b.sum(axis=1)-(hrow-lrow)))<1e-8,'Permutation path additivity failed')
        out[k]=(a,b,float(lo),float(hi),lrow,hrow)
    return out

def sample(z,db):
    z=z[z.db.eq(db)]
    ids=stable_ids(z.person,'people:'+db)[:128]
    require(len(ids)==128,'Insufficient frozen explanation sample: '+db)
    if db=='CHARLS':require(z[z.person.isin(ids)].family.nunique()==2,'Both Chinese forms required')
    return ids

def backgrounds(tr,xt):
    keys=sorted(tr.groupby(['db','family']).indices); chosen=[];seen=set()
    require(len(keys)<=32,'Background must cover development forms')
    for k in keys:
        ix=tr.groupby(['db','family']).indices[k]
        j=next(j for j in sorted(ix,key=lambda j:hashlib.sha256(('13|background|'+str(tr.person.iat[j])+str(k)).encode()).digest()) if j not in seen)
        chosen.append(j);seen.add(j)
    # Rotate sources for remaining slots, without quota based on labels.
    for j,db in enumerate(np.resize(sorted(tr.db.unique()),32-len(chosen))):
        remain=[i for i in np.flatnonzero(tr.db.eq(db)) if i not in seen]
        k=min(remain,key=lambda v:hashlib.sha256(f'13|extra|{j}|{tr.person.iat[v]}|{tr.family.iat[v]}'.encode()).digest())
        chosen.append(k);seen.add(k)
    return xt[chosen]

def agg(block,names,B,D,R,info,db,group,estimand):
    n=block.person.nunique()
    if n<10:return [],[dict(model=info,source=db,stratum=group,output=estimand,reason='below existing disclosure threshold')]
    a=np.stack(block.phi);x=np.stack(block.x);rows=[]
    for j,k in enumerate(names):
        col=a[:,j];v=x[:,j];good=np.isfinite(v)
        rho=None
        if good.sum()>=10 and len(np.unique(v[good]))>1 and len(np.unique(col[good]))>1:
            rho=round(float(spearmanr(v[good],col[good]).statistic),2)
        rows.append(dict(feature=k,group='B' if k in B else 'D' if k in D else 'R',kind='feature',
           mean_abs=float(np.mean(abs(col))),mean_signed=float(col.mean()),p10=float(np.quantile(col,.1)),
           p50=float(np.median(col)),p90=float(np.quantile(col,.9)),value_attribution_spearman=rho))
    rank={r['feature']:i+1 for i,r in enumerate(sorted([r for r in rows if r['group']=='R'],key=lambda z:-z['mean_abs']))}
    for r in rows:r['rank_within_R']=rank.get(r['feature'])
    for label,cols in [('B',B),('D',D),('R',R)]:
        ix=[i for i,f in enumerate(names) if f in cols]
        if ix:
            signed=a[:,ix].sum(axis=1);rows.append(dict(feature=label,group=label,kind='sum_of_attributions',
                mean_abs=float(abs(signed).mean()),mean_signed=float(signed.mean()),sum_mean_abs=float(abs(a[:,ix]).sum(axis=1).mean())))
    for r in rows:
        r.update(model=info,source=db,stratum=group,output=estimand,people_band='10-99' if n<100 else f'{n//100*100}-{n//100*100+99}')
        for k in ('mean_abs','mean_signed','p10','p50','p90','sum_mean_abs'):
            if k in r:r[k]=round(r[k],4)
    return rows,[]

def run(h,info,flow,old,new,choice,tr,ca,ch,y,weight_sha,save_block,notify):
    from core41 import factory,support,fingerprint,actual_params
    from local_models import torch
    from pathlib import Path
    import json
    cfg=choice['configs'][choice[info]]; (xt,xc,xe),cats,prep=h.matrices(tr,[ca,ch],info,True)
    m=factory(cfg,cats);m.fit(xt,tr.person.map(y).astype(int))
    core=support(m,tr,cfg,weight_sha)['fitted_core_sha256']
    actual=core if flow['old'] else fingerprint([core,actual_params(m)])
    require(actual==flow['model_sha256'] and fingerprint(prep)==flow['preprocessor_sha256'],'Restored frozen support/model or preprocessing differs')
    if flow['old']:
        name='main_CHARLS_TabPFN_'+info
        rr=h.js(old/'receipts'/(name+'.json'));f='cal_parameters_'+name+'.dpapi'
        require(h.sha(old/'private'/f)==rr['outputs'][f],'Old calibration offsets changed')
        offset=h.get_private(old/'private'/f)[['offset1','offset2']].iloc[0].to_numpy()
    else:
        rr=h.js(new/'private'/('final_TabPFN_'+info+'.json'))
        require(rr['digest']==flow['digest'] and rr['model_sha256']==actual,'Model receipt mismatch')
        offset=np.asarray(rr['class_offsets'])
    pred=lambda a:h.predict(m,a,True)
    sealed_path=(old if flow['old'] else new)/'private'/flow['name']
    require(h.sha(sealed_path)==flow['digest'],'Original external prediction seal mismatch')
    sp=h.get_private(sealed_path).set_index('person',verify_integrity=True)
    # Same concatenation/batch composition as the original inference. No target FI.
    qq=h.means(ch,pred(np.concatenate([xc,xe]))[len(ca):]);archive=sp.loc[qq.index]
    err=float(np.max(abs(calibrated(qq.to_numpy(),offset)-archive.p2.to_numpy())))
    rawerr=float(np.max(abs(qq.to_numpy()-archive[['raw_'+k for k in h.P]].to_numpy())))
    require(max(err,rawerr)<=1e-4,'Exact-context reproduction exceeds original tolerance')
    bg=backgrounds(tr,xt);names=prep['columns']
    z=pd.concat([ch,ca],ignore_index=True);X=np.vstack([xe,xc])
    z=z.assign(pos=np.arange(len(z)));z=z[h.valid_scope(z)].copy()
    choices=['CHARLS']+(list(h.DEVS) if info=='BDR' else [])
    picks={db:sample(z,db) for db in choices};zs=z[z.person.isin(sum(picks.values(),[]))]
    groups={k:g.sort_values('family') for k,g in zs.groupby('person')}
    def example(k,line=False):
        g=groups[k]
        if line and g.db.iat[0]!='CHARLS':
            order=stable_ids(g.family,'representative-form:'+str(k));g=g[g.family.eq(order[0])]
        return g,X[g.pos]
    # Balance the pilot across sources for a useful real-clock estimate.
    seq=[picks[db][i] for i in range(128) for db in choices];pilot=seq[:8]
    def timed(line):
        t=time.perf_counter(); v=paths(pred,[(k,example(k,line)[1]) for k in pilot],bg,offset,13)
        return time.perf_counter()-t,v
    ts,first=timed(False);line=(ts/8*len(seq)>4*3600)
    rowpilot=None
    if line:rowpilot,first=timed(True)
    try:shapv=metadata.version('shap')
    except metadata.PackageNotFoundError:shapv='not installed in frozen runtime'
    diag=dict(information=info,model_hash_verified=True,original_raw_max_abs_error=rawerr,
        original_calibrated_max_abs_error=err,package_shap=shapv,implementation='model-agnostic Monte Carlo permutation Shapley; native frozen predictions',
        background_rows=32,orders_per_person=4,background_draws_per_person=2,pilot_people=8,pilot_seconds=round(ts,2),
        row_pilot_seconds=None if rowpilot is None else round(rowpilot,2),main_output='raw form p2' if line else 'calibrated person p2',
        checks='all sampled paths passed additivity to 1e-8',repeat='independent donor/order draw for the eight pilot persons')
    again=paths(pred,[(k,example(k,line)[1]) for k in pilot],bg,offset,130013)
    delta=np.vstack([((first[k][1]-again[k][1]) if line else (first[k][0]-again[k][0])[None,:]) for k in pilot])
    diag['pilot_repeat_mean_absolute_attribution_difference']=round(float(np.mean(abs(delta))),5)
    diag['pilot_repeat_largest_feature_mean_absolute_difference']=round(float(np.mean(abs(delta),axis=0).max()),5)
    main=[];forms=[];start=time.perf_counter()
    for i in range(0,len(seq),8):
        chunk=seq[i:i+8]
        def compute():
            vv=first if i==0 else paths(pred,[(k,example(k,line)[1]) for k in chunk],bg,offset,13)
            rows=[]
            for k in chunk:
                a,b,*_=vv[k];g,x=example(k,line);meta=g.iloc[0][['person','db','age','sex','education']].to_dict()
                if not line:
                    n=np.isfinite(x).sum(axis=0);vx=np.divide(np.nansum(x,axis=0),n,out=np.full(x.shape[1],np.nan),where=n>0)
                    rows.append(dict(**meta,family='person',phi=a.tolist(),x=vx.tolist()))
                for j,f in enumerate(g.family):
                    rows.append(dict(**meta,family=f,phi=b[j].tolist(),x=x[j].tolist()))
            return pd.DataFrame(rows)
        block=save_block(f'shap_{info}_{i:04d}',compute)
        forms.extend(block[block.family.ne('person')].to_dict('records'));main.extend(block[block.family.eq('person')].to_dict('records'))
        if (i+8)%64==0 or i+8>=len(seq):notify('SHAP_BATCH',info=info,completed=min(i+8,len(seq)),planned=len(seq))
    f=pd.DataFrame(forms);main=pd.DataFrame(main)
    res=[];skip=[]
    def add(b,db,group,est):
        r,s=agg(b,names,h.B,h.D,h.R,info,db,group,est);res.extend(r);skip.extend(s)
    for db in choices:
        if not line:primary=main[main.db.eq(db)];est='calibrated individual p2'
        else:
            # Equal persons for source comparisons; this is mean raw-row attribution,
            # never the attribution to a calibrated individual probability.
            ff=f[f.db.eq(db)];rr=[]
            for pid,g in ff.groupby('person'):
                z0=g.iloc[0].to_dict();z0['phi']=np.mean(np.stack(g.phi),axis=0)
                xx=np.stack(g.x);ct=np.isfinite(xx).sum(0);z0['x']=np.divide(np.nansum(xx,0),ct,out=np.full(len(names),np.nan),where=ct>0);rr.append(z0)
            primary=pd.DataFrame(rr);est='equal-person mean of raw form p2 attributions'
        add(primary,db,'all',est)
        if db=='CHARLS':
            xx=f[f.db.eq(db)]
            for fam,b in xx.groupby('family'):add(b,db,'form: '+fam,'uncalibrated questionnaire-row p2')
            for col,groupspec in [('age',{'50-64':primary.age.lt(65),'65+':primary.age.ge(65)}),
               ('sex',{'male':primary.sex.eq(1),'female':primary.sex.eq(2)}),
               ('education',{str(i):primary.education.eq(i) for i in [1,2,3]})]:
                for sub,mask in groupspec.items():add(primary[mask],db,col+': '+sub,est)
    diag['actual_people']=len(seq);diag['postpilot_seconds']=round(time.perf_counter()-start,2)
    del m;torch.cuda.empty_cache()
    return res,skip,diag
