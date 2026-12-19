"""No outcome argument: index-reference scores, time linkage and personal profile."""
import hashlib,warnings
import numpy as np
import pandas as pd
from forms_v2 import forms,INDEX,COMMON,ncat
from native_v2 import Reader,paired_clock
MET=['asinmiss','extreme','logresvar','mdistance','gnorm','lz','u3']
def nanmedian(a,axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);return np.nanmedian(a,axis=axis)
def bat(ref,k):
    from lqr import Battery,fit_normal,item_response,hd,order_stats
    x=ref.to_numpy(float);j=x.shape[1];obj=Battery();obj.K=k
    obj.donors=x[np.isfinite(x).all(1)];out={}
    supported=len(obj.donors)>=30 and all(np.unique(x[np.isfinite(x[:,i]),i]).size>=2 for i in range(j))
    obj.normal=(np.zeros(j),np.eye(j),np.zeros(j),np.zeros(j),np.ones(j),False,False,0,0);obj.nrm=obj.grm={'ok':False};obj.ordered=None
    if not supported:return obj,dict(status='insufficient independent support; omission only')
    # Binary endpoints do not measure extreme-option response style. Retain only
    # omission and ordered G/U contrasts, not ordinal latent metrics on dichotomised data.
    if k>2:
        for name,func in [('normal',lambda:fit_normal(x*10/(k-1))),('nrm',lambda:item_response(x,k,'nrm')),('grm',lambda:item_response(x,k,'grm'))]:
            try:
                val=func();setattr(obj,name,val);out[name]=str(val[5:7] if name=='normal' else bool(val['ok']))
            except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:out[name]='unavailable:'+type(e).__name__
    else:out['ordinal_latent_models']='not applicable to binary response style'
    filled=hd(x,obj.donors,ref.index.to_numpy())
    obj.ordered=order_stats(filled[np.isfinite(filled).all(1)],k)
    return obj,out
def apply_bat(model,raw,people):
    scores=pd.DataFrame(np.nan,index=people,columns=MET)
    use=raw.reindex(people).dropna(how='all')
    for i in range(0,len(use),1500):
        z=use.iloc[i:i+1500];out,_=model.transform(z.to_numpy(),z.index.to_numpy())
        scores.loc[z.index]=out
    return scores
def latest_values(current,history,clocks):
    ix=current.index;n=len(ix);nan=np.full(current.shape,np.nan)
    prev=nan.copy();diff=nan.copy();stability=nan.copy();gap=np.full(n,np.nan);found=np.zeros(n,bool)
    two=np.zeros(n,bool);hist=[]
    for past,months in history:
        a=past.reindex(ix).to_numpy();m=months.reindex(ix).to_numpy(float)
        ok=np.isfinite(m)&(m>0)&np.isfinite(a[:,1:]).any(1)
        # The most recent observed whole block, not different visits selected for different metrics.
        use=ok&~found;prev[use]=a[use];gap[use]=m[use];found|=use
        hist.append((a,m,ok))
    if len(hist)==2:
        (a,m,k),(b,l,j)=hist;two=k&j&(l>m)
        stability[two]=np.abs(a[two]-b[two])/np.sqrt(2)
    diff=current.to_numpy()-prev
    return prev,diff,stability,gap,two
def profile(d,h):
    from fit_gain import add_reference
    from contexts import E
    z,_=add_reference(h,str(d.db.iloc[0]),d.copy())
    z['_token']=[hashlib.sha256(('profile13|'+str(p)+'|'+f).encode()).hexdigest() for p,f in zip(z.person,z.family)]
    g=z.sort_values('_token').groupby('person',sort=False).head(2).groupby('person')[E]
    return pd.concat([g.median().add_prefix('prof_med_'),g.max().add_prefix('prof_max_'),g.std().add_prefix('prof_sd_'),g.size().rename('prof_count')],axis=1)
def build(h,db,rows,include_profile=True):
    from private_cache import get
    from measurement import reference_role
    reader=Reader(db);all_specs=[s for s in forms() if s['db']==db];cur=[s for s in all_specs if s['w']==INDEX[db]]
    ref=get('analysis_'+db,columns=['person','household','age','self'])
    refs=pd.Index(ref.loc[reference_role(ref.household)&ref.age.ge(50)&ref.self,'person'])
    people=pd.Index(rows.person.drop_duplicates(),name='person')
    if refs.has_duplicates or len(refs.intersection(people)):raise ValueError('Invalid measurement reference')
    current={};previous={};delta={};sd={};gaps={};twos={};info=[];extra=pd.DataFrame(index=people);common=[]
    present={};timing={}
    for s in cur:
        b=s['b'];base=reader.get(s);rr=base.loc[base.index.isin(refs)]
        model,facts=bat(rr,ncat(s));obs=apply_bat(model,base,people);current[b]=obs.to_numpy()
        present[b]=np.isfinite(obs.iloc[:,1:]).any(axis=1).to_numpy()
        if b in COMMON:
            # Identical item keys on each row of the separate common-form analysis.
            zz=obs.loc[present[b]].copy();zz.columns=['common_'+k for k in MET];zz['family']=b
            common.append(zz.reset_index())
        hist=[];timing[b]=[]
        for t in sorted([v for v in all_specs if v['b']==b and v['w']<s['w']],key=lambda v:-v['w']):
            if t['layout']!=s['layout'] and not(db=='MHAS' and s['layout']=='yes12' and t['layout']=='yes01'):raise ValueError('Time scoring changed')
            a=reader.get(t);m=paired_clock(reader.time(t['w']),reader.time(s['w']));a=a.reindex(a.index.intersection(m.dropna().index))
            scored=apply_bat(model,a,people);hist.append((scored,m))
            ids=scored.index[scored.iloc[:,1:].notna().any(axis=1)];timing[b].append((t['w'],ids,m))
        previous[b],delta[b],sd[b],gaps[b],twos[b]=latest_values(obs,hist,None)
        info.append(dict(source=db,block=b,reference_people=len(rr),diagnostics=str(facts),current=int(present[b].sum()),history=int(np.isfinite(gaps[b]).sum()),two_histories=int(twos[b].sum())))
    # Common blocks are kept in separate columns; the medians below are matched, calibrated response-behaviour metrics, NOT combined symptom scores.
    for prefix,blocks in [('cx',current),('hx',previous),('dx',delta),('sx',sd)]:
        use=[b for b in blocks if prefix!='cx' or b in COMMON]
        for b in use:
            for j,k in enumerate(MET):extra[prefix+'_'+b+'_'+k]=blocks[b][:,j]
        # Generic summaries only for distribution-free/bounded, meaning-aligned features.
        # Longitudinal differences are taken before summary and always within one identical block.
        for j in (0,3,4,6):extra[prefix+'_shared_'+MET[j]]=nanmedian(np.stack([blocks[b][:,j] for b in use]),axis=0)
    extra['hx_gap_months']=nanmedian(np.stack(list(gaps.values())),axis=0)
    extra['had_history']=np.any(np.isfinite(np.stack(list(gaps.values()))),axis=0)
    extra['hx_available']=extra.had_history.astype(float)
    extra['had_two']=np.stack(list(twos.values())).any(0)
    extra['had_common']=np.stack([v for b,v in present.items() if b in COMMON]).any(0)
    if include_profile:extra=extra.join(profile(rows,h),validate='one_to_one')
    tagged=rows.merge(extra,left_on='person',right_index=True,how='left',sort=False,validate='many_to_one')
    if not tagged[['person','family']].equals(rows[['person','family']]):raise ValueError('Original row order/identity changed')
    common=pd.concat(common,ignore_index=True)
    person=rows.drop_duplicates('person')[['person','household','db','role',*h.B,*h.D]]
    common=common.merge(person,on='person',validate='many_to_one')
    # Reference-free proof of time coverage at the frozen primary membership, with separate denominators.
    counts=[]
    for role,rg in rows.groupby('role'):
        pp=pd.Index(rg.person.unique());mask=people.isin(pp);n=len(pp)
        for label,v in [('original frozen people',np.ones(len(people),bool)),('any currently scorable common form',extra.had_common.to_numpy()),('any past scorable form',extra.had_history.to_numpy()),('two earlier scorable forms (same block)',extra.had_two.to_numpy()),('all-main people retained; historical NA allowed',np.ones(len(people),bool))]:
            counts.append((db,role,label,n,int(np.sum(v&mask)),None))
        for b,v in present.items():
            counts.append((db,role,b+' current',n,int((mask&v).sum()),None))
            for w,ids,m in timing[b]:
                use=pp.intersection(ids);counts.append((db,role,b+' W'+str(w)+' historical with time and scores',n,len(use),float(m.loc[use].median()) if len(use)>=10 else None))
    return tagged,common,info,counts
