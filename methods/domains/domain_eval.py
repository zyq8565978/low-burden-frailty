"""Aggregate evaluation only. Leave structurally unavailable endpoints unavailable."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from domains import DOM,band,need

def run(pred,china,dev,tr,ca,status):
    c=china.loc[pred.index];cov=[];res=[];diff=[];bins=[];comp=[];macros=[];details=[]
    for role,frame in [('train',dev.loc[tr.person.unique()]),('calibration',dev.loc[ca.person.unique()]),('China',c)]:
        for db,g in frame.groupby('db'):
            for d,(items,nmin) in DOM.items():
                valid=g[d].dropna()
                cov.append(dict(role=role,source=db,domain=d,base_people_band=band(len(g)),scorable_people_band=band(len(valid)),all_items_band=band(g[d+'_known'].eq(len(items)).sum()),complete_five_band=band(g[list(DOM)].notna().all(axis=1).sum()),avg_observed=float(valid.mean()) if len(valid)>=10 else None,min_items=nmin))
    for key in pred:
        _,d,alg,info=key.split('_');y=c[d].to_numpy(float);raw=pred[key].to_numpy(float);p=raw.clip(0,1)
        for mode,m in [('all_scorable',np.isfinite(y)),('complete_items',c[d+'_known'].eq(len(DOM[d][0])).to_numpy())]:
            m=m&np.isfinite(raw)
            if m.sum()<10:continue
            v=y[m];a=p[m];e=a-v;variance=v.var()
            res.append(dict(domain=d,algorithm=alg,inputs=info,scope=mode,people_band=band(len(a)),MAE=np.abs(e).mean(),RMSE=np.sqrt((e**2).mean()),R2=1-e.var()/variance-e.mean()**2/variance if variance>0 else None,Spearman=spearmanr(v,a).statistic if np.ptp(v)>0 and np.ptp(a)>0 else None,clip_fraction=np.mean(raw[m]!=a),observed_mean=v.mean(),predicted_mean=a.mean(),observed_zero=np.mean(v==0),observed_one=np.mean(v==1)))
            if mode=='all_scorable':
                for j in range(5):
                    take=(np.minimum((a*5).astype(int),4)==j)
                    if take.sum()>=10:bins.append(dict(domain=d,algorithm=alg,inputs=info,group=j,people_band=band(take.sum()),observed=v[take].mean(),predicted=a[take].mean()))
                if alg=='TabPFN' and info=='BDR':
                    for vclass in (0,1,2):
                        ix=(c.stage==vclass).to_numpy()&m
                        if ix.sum()>=10:details.append(dict(domain=d,FI_class=vclass,people_band=band(ix.sum()),observed=y[ix].mean(),predicted=p[ix].mean(),MAE=np.abs(y[ix]-p[ix]).mean()))
    names=[('TabPFN_BD','TabPFN_BDR'),('XGBoost_BD','XGBoost_BDR'),('spline_risk','TabPFN_BDR'),('TabPFN_BDC','TabPFN_BDCR')]
    from metrics import household_draws
    family,index=np.unique(c.household.to_numpy(),return_inverse=True);index=index.ravel()
    terms={};bs={}
    for alginfo in set(key.split('_',2)[2] for key in pred):
        keys=['domain_'+d+'_'+alginfo for d in DOM]
        if all(k in pred for k in keys):
            e=np.abs(pred[keys].clip(0,1).to_numpy()-c[list(DOM)].to_numpy())
            if (np.isfinite(e).sum(axis=0)>=10).all():
                macros.append(dict(algorithm_inputs=alginfo,scope='five equal domains on respective scorable samples',MAE=np.mean(np.nanmean(e,axis=0))))
            full=np.isfinite(e).all(axis=1)
            if full.sum()>=10:macros.append(dict(algorithm_inputs=alginfo,scope='same complete-five participants',people_band=band(full.sum()),MAE=e[full].mean()))
    for old,new in names:
        arr=[]
        for d in DOM:
            k='domain_'+d+'_'
            if k+old not in pred or k+new not in pred:continue
            x=c[d].to_numpy();v=abs(pred[k+old].clip(0,1).to_numpy()-x)-abs(pred[k+new].clip(0,1).to_numpy()-x)
            if np.isfinite(v).sum()<10:continue
            arr.append(v);terms[d,old,new]=v
        if len(arr)==5:
            full=np.vstack(arr).T
            if np.isfinite(full).all(axis=1).sum()>=10:terms['complete_five',old,new]=full.mean(axis=1)
    for k,v in terms.items():bs[k]=[]
    for draw in household_draws(len(family))[1:]:
        w=draw[index]
        for k,v in terms.items():
            i=np.isfinite(v);bs[k].append(np.average(v[i],weights=w[i]) if w[i].sum() else np.nan)
    def summary(k,est,rep):
        rep=np.array(rep);rep=rep[np.isfinite(rep)]
        lo,hi=np.quantile(rep,[.025,.975]) if len(rep)>=900 else (None,None)
        return dict(domain=k[0],reference=k[1],candidate=k[2],MAE_reduction=est,lower95=lo,upper95=hi,valid_draws=len(rep))
    for k,v in terms.items():diff.append(summary(k,np.nanmean(v),bs[k]))
    for old,new in names:
        keys=[(d,old,new) for d in DOM]
        if all(k in terms for k in keys):diff.append(summary(('five_equal',old,new),np.mean([np.nanmean(terms[k]) for k in keys]),np.mean([bs[k] for k in keys],axis=0)))
    return {'domain_model_status.csv':status,'domain_coverage.csv':cov,'domain_performance.csv':res,
            'domain_macro.csv':macros,'domain_paired_increment.csv':diff,'domain_calibration.csv':bins,'domain_FI_strata.csv':details}
