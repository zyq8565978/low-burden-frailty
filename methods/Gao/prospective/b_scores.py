"""Pair before fitting, and seal every prediction before scoring the external endpoint."""
import hashlib,json,gc
import numpy as np
import pandas as pd
from b_inputs import check,KEYS,D,MET
from charls_frame import band
from measurement import ITEMS,score

ARMS=(('early','BR'),('early','BDR'),('early','BD'),('same_visit','BR'),('same_visit','BDR'))
def draw(key,tag):return int.from_bytes(hashlib.sha256((tag+'|'+key).encode()).digest()[:8],'big')/2**64

def allocation(hhs,previous):
    z=hhs.copy();check(z.person.is_unique and z.notna().all().all(),'invalid participant allocation')
    parent={}
    def root(k):
        parent.setdefault(k,k)
        while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
        return k
    for h0,h1 in zip(z.hh0,z.hh1):
        a=root('0|'+h0);b=root('1|'+h1)
        if a!=b:parent[max(a,b)]=min(a,b)
    z['household']=[root('0|'+k) for k in z.hh0];z['old']=z.person.map(previous)
    def role(c,g):
        if g.person.str.startswith('CHARLS:').all():return 'China'
        old=set(g.old.dropna());check(old<={'train','calibrate'},'unexpected prior development role')
        if len(old)>1:return 'conflict'  # pre-outcome only; do not reassign an existing calibration member
        if 'calibrate' in old:return 'calibrate'
        if not old and draw(c,'Gao_B_new_cal_13')<.2:return 'calibrate'
        return 'overseas_test' if draw(c,'Gao_B_holdout_13')<.25 else 'train'
    g=z.groupby('household',sort=False);roles={c:role(c,q) for c,q in g};z['role']=z.household.map(roles)
    for c in ('hh0','hh1','household'):check(z.groupby(c).role.nunique().max()==1,'a household crosses the auxiliary split')
    return z[['person','household','role']]

def labels(items,ids):
    ids=pd.Index(ids,name='person').unique();x=items.loc[ids,ITEMS];check(x.index.equals(ids),'FI members differ');v=score(x);check(v.stage.notna().all() and v.known.between(27,30).all(),'unscorable FU FI');return v.stage.astype(int)

def estimate(h,ctx,e,l,dx,base,load_pred,save_pred,seal,mark):
    from core41 import factory
    from analysis_v2 import mat
    from local_models import torch
    for f in (e,l):
        for k in ('age','education','sex'):f[k]=pd.to_numeric(f[k],errors='raise').astype(float)
        f['language']=f.language.astype('string')
    check(e[KEYS+['role','household']].equals(l[KEYS+['role','household']]),'paired membership or role changed between arms')
    tr=e.role.eq('train');ca=e.role.eq('calibrate');test=e.role.isin(['China','overseas_test']);check(set(e.role)=={'train','calibrate','overseas_test','China'},'incomplete time-comparison roles')
    check(set(e.loc[tr,'db'])=={'HRS','ELSA','SHARE','MHAS'},'a pooled development source is absent')
    yt=labels(dx,e.loc[tr,'person']);yc=labels(dx,e.loc[ca,'person']);check(set(yt)=={0,1,2},'an overseas training class is absent');loaded={}
    for window,info in ARMS:
        key=window+'_'+info;frame=e if window=='early' else l
        spec=dict(bind=base,arm=key,weight=ctx.weight,config=ctx.cfg['BR' if info=='BR' else 'BDR']);p=load_pred(key,spec)
        if p is None:
            mark('B_TRAIN_'+key);t,c,n=[frame[m].reset_index(drop=True) for m in (tr,ca,test)];xx,cats,cols=mat(h,t,[c,n],info,'H0' if info=='BD' else 'T1');clf=factory(spec['config'],cats)
            clf.fit(xx[0],t.person.map(yt).to_numpy(int));check(list(clf.classes_)==[0,1,2],'not the frozen classes')
            mark('B_PREDICT_'+key);pc,pn=[h.predict(clf,x,True) for x in xx[1:]];p=n[['db',*KEYS,'household','role']].copy();p['raw']=pn[:,2]
            if set(yc)=={0,1,2}:
                v=h.means(n,pn);offset=h.calibrator(h.means(c,pc),yc);v=pd.Series(h.cal_apply(v.to_numpy(),offset)[:,2],index=v.index);p['personal']=p.person.map(v)
            else:p['personal']=np.nan
            save_pred(key,p,spec);del clf;gc.collect();torch.cuda.empty_cache()
        k=KEYS+['household','role'];check(np.array_equal(p[k].to_numpy(object),frame.loc[test,k].to_numpy(object)) and p.raw.between(0,1).all(),'restored prediction target mismatch');loaded[key]=p
    seal([a+'_'+b for a,b in ARMS]);mark('B_PAIRED_EVALUATION_AFTER_FIVE_PREDICTION_SEALS')
    target=e[test];y=labels(dx,target.person).eq(2);return summarize(loaded,y)

def weighted_auc(indices,groups,y,w):
    p=np.bincount(groups,weights=(w*y)[indices]);n=np.bincount(groups,weights=(w*(1-y))[indices]);den=p.sum()*n.sum()
    return np.nan if den==0 else p@(np.cumsum(n)-n*.5)/den

def summaries(q,ys,columns,personal):
    if personal:q=q.drop_duplicates('person').reset_index(drop=True)
    else:q=q.reset_index(drop=True)
    y=q.person.map(ys);check(y.notna().all(),'unknown future FI during evaluation');y=y.to_numpy(int);units=(pd.Series('person',index=q.index) if personal else q.db+' / '+q.family)
    hh,hi=np.unique(q.household.to_numpy(),return_inverse=True);hdb=q[['household','db']].drop_duplicates().set_index('household',verify_integrity=True).reindex(hh).db
    strata=[np.flatnonzero(hdb.to_numpy()==d) for d in hdb.unique()];cache={};counts={}
    for u in sorted(units.unique()):
        i=np.flatnonzero(units.to_numpy()==u);counts[u]=band(q.iloc[i].person.nunique());ok=min(int(y[i].sum()),int(len(i)-y[i].sum()))>=10
        for col in columns:
            v=q[col].to_numpy()[i]
            if not ok or not np.isfinite(v).all():continue
            order=np.argsort(v,kind='stable');sortedv=v[order];grp=np.cumsum(np.r_[True,sortedv[1:]!=sortedv[:-1]])-1;cache[u,col]=(i[order],grp)
    u0=list(counts);res=np.full((1001,len(u0),len(columns)),np.nan);rng=np.random.default_rng(13)
    for b in range(1001):
        wt=np.ones(len(hh))
        if b:
            wt=np.zeros(len(hh));
            for ind in strata:wt[ind]=np.bincount(rng.integers(0,len(ind),len(ind)),minlength=len(ind))
        w=wt[hi]
        for i,u in enumerate(u0):
            for j,col in enumerate(columns):
                if (u,col) in cache:res[b,i,j]=weighted_auc(*cache[u,col],y,w)
    if not personal:
        available=np.isfinite(res[0]).all(1);avg=res[:,available,:].mean(axis=1) if available.any() else np.full((1001,len(columns)),np.nan)
        res=np.concatenate((res,avg[:,None,:]),axis=1);u0.append('equal weight across supported source/questionnaires');counts[u0[-1]]=band(q.loc[units.isin([u for u,ok in zip(list(counts),available) if ok]),'person'].nunique())
    return u0,counts,res

def summarize(models,y):
    keys=list(models);first=models[keys[0]];out=[];contrast=[]
    def stat(x):
        v=x[1:];v=v[np.isfinite(v)];ok=np.isfinite(x[0]);ci=np.quantile(v,[.025,.975]) if ok and len(v)>=900 else (np.nan,np.nan)
        return dict(estimate=round(float(x[0]),4) if ok else None,lower95=round(float(ci[0]),4) if np.isfinite(ci[0]) else None,upper95=round(float(ci[1]),4) if np.isfinite(ci[1]) else None,valid_draws=len(v),status='estimated' if ok else 'not estimable under fixed support rules')
    pairs=[('early_BDR','early_BR'),('same_visit_BDR','same_visit_BR'),('early_BDR','early_BD'),('early_BR','same_visit_BR'),('early_BDR','same_visit_BDR')]
    for site in ('overseas_test','China'):
        pick=first.role.eq(site);q=first.loc[pick,['person','family','db','household']].copy()
        for layer in ('raw','personal'):
            for k,m in models.items():check(np.array_equal(m[KEYS].to_numpy(object),first[KEYS].to_numpy(object)),'arm order changed');q[k]=m.loc[pick,layer].to_numpy()
            units,counts,res=summaries(q,y,keys,layer=='personal')
            for i,u in enumerate(units):
                common=dict(evaluation=site,unit=u,people_band=counts[u],level=layer)
                for j,k in enumerate(keys):out.append(dict(**common,arm=k,**stat(res[:,i,j])))
                for a,b in pairs:contrast.append(dict(**common,comparison=a+' minus '+b,**stat(res[:,i,keys.index(a)]-res[:,i,keys.index(b)])))
    return out,contrast
