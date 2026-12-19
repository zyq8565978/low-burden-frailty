"""Five-source companion model evaluation, run only after upstream prediction seals."""
import warnings
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

ARMS=('BR','BDR','B','BD','R_current','R_T1','demographics')
SOURCES=('HRS','ELSA','MHAS','SHARE','CHARLS')
TABLES=('auc','dispersion','gap','calibration','bins','dca','threshold','capacity','selected_forms','clinical_paired')

def band(n):
    return '0' if n==0 else ('1-9' if n<10 else ('10-99' if n<100 else f'{n//100*100}-{n//100*100+99}'))

def linear_calibration(y,p):
    y=np.asarray(y,dtype=float);x=logit(np.clip(np.asarray(p),1e-7,1-1e-7))
    if np.unique(y).size!=2 or np.std(x)<1e-9:return None
    def fn(b):
        e=b[0]+b[1]*x
        return np.mean(np.logaddexp(0,e)-y*e),np.array([np.mean(expit(e)-y),np.mean((expit(e)-y)*x)])
    r=minimize(fn,(0.,1.),jac=True,method='BFGS',options={'gtol':1e-8})
    return r.x if np.isfinite(r.x).all() and np.max(np.abs(r.jac))<1e-6 and np.max(np.abs(r.x))<50 else None

def safe(y):return np.bincount(np.asarray(y,int),minlength=2).min()>=10
def safe_cells(c):return all(k==0 or k>=10 for k in c)
def counts(y,call):
    return np.bincount(np.array(y,int)*2+np.array(call,int),minlength=4)
def disclosure_thresholds(y,pr,cuts):
    # Apply the historical adjacency protection to grid and operating points together.
    grid=sorted(set([j/100 for j in range(1,91)]+[float(x) for x in cuts]))
    points={a:np.bincount(y[pr>=a].astype(int),minlength=2) for a in grid}
    release={-1.:np.bincount(y.astype(int),minlength=2),2.:np.zeros(2,int)}
    for a in dict.fromkeys([.10,.20,.30,.50,.70,*cuts,*grid]):
        l=max(z for z in release if z<a);r=min(z for z in release if z>a)
        if safe_cells(release[l]-points[a]) and safe_cells(points[a]-release[r]):release[a]=points[a]
    return set(release)
def trade(c):
    tn,fp,fn,tp=c;n=c.sum()
    return dict(sensitivity=tp/(tp+fn),miss=fn/(tp+fn),FPR=fp/(fp+tn),PPV=tp/(tp+fp) if tp+fp else None,
        referral=(tp+fp)/n,TP1000=1000*tp/n,FP1000=1000*fp/n,FN1000=1000*fn/n,referred1000=1000*(tp+fp)/n)
def benefit(c,t):
    tn,fp,fn,tp=c;n=c.sum();w=t/(1-t);base=(tp+fn)/n
    return (tp-w*fp)/n,base-(1-base)*w,base
def rounding(row):
    return {k:(round(float(x),4) if np.isfinite(x) else None) if isinstance(x,(float,np.floating)) else x for k,x in row.items()}

def run(scores,ctx):
    f=scores.copy()
    keys=['db','person','family']
    if f.duplicated(keys).any() or not f.y.isin([0,1,2]).all():raise ValueError('Invalid roster or labels')
    if set(f.db)!=set(SOURCES) or not set(f.split)=={'test','China','validation'}:raise ValueError('Unexpected source/role coverage')
    if f.groupby('person').split.nunique().max()!=1 or f.groupby('household').split.nunique().max()!=1:raise ValueError('Repeated role')
    out={k:[] for k in TABLES}
    def put(k,**row):out[k].append(rounding(row))
    val=f[f.split=='validation']
    # Equal weight per questionnaire within source for choosing its representative; deterministic ties.
    chosen={}
    for db in SOURCES:
        if db=='CHARLS':
            family='cesd_somatic_after_FI'
            rule='fixed for companion after prior China results; descriptive'
        else:
            candidates=[]
            for fam,g in val[val.db==db].groupby('family'):
                if safe(g.y.eq(2)):candidates.append((-roc_auc_score(g.y.eq(2),g.BDR_2),fam))
            if not candidates:raise ValueError('No supported representative form in '+db)
            family=min(candidates)[1];rule='highest BDR validation AUROC; alphabetical tie'
        if not len(f[(f.db==db)&(f.family==family)]):raise ValueError('Absent representative form')
        chosen[db]=family;put('selected_forms',source=db,questionnaire=family,rule=rule)
    pcols=[arm+'_'+str(j) for arm in ARMS for j in range(3)]
    for arm in ARMS:
        a=f[[arm+'_'+str(j) for j in range(3)]].to_numpy()
        if not np.isfinite(a).all() or a.min()<0 or a.max()>1 or not np.allclose(a.sum(axis=1),1,atol=1e-5):raise ValueError(arm+' probabilities')
    idx=['db','nation','split','person','household','age','sex','education','y']
    if 'literacy' in f:idx+=['literacy']
    person=f.groupby(['db','split','person'],sort=False)[pcols].mean().reset_index().merge(f[idx].drop_duplicates(),on=['db','split','person'],validate='one_to_one')
    person['family']='PERSON'
    log=[]
    for (role,db,fam),g in pd.concat([f,person],ignore_index=True).groupby(['split','db','family']):
        groups=[('all','all',g)]
        if fam!='PERSON' and db=='SHARE':
            groups.extend(('country',str(k),v) for k,v in g.groupby('nation'))
        if fam==chosen[db]:
            categories=pd.cut(g.age,[50,65,75,85,np.inf],right=False,labels=['50-64','65-74','75-84','85+'])
            groups += [('age',lev,g[categories==lev]) for lev in categories.cat.categories]
            for var in ['sex','education']+(['literacy'] if 'literacy' in g and db in ('MHAS','CHARLS') else []):
                groups.extend((var,str(k),v) for k,v in g.groupby(var))
        if fam!='PERSON':groups.append(('age80_low_education','80+ and frozen low education',g[g.age.ge(80)&g.education.eq(1)]))
        for subgroup,lev,h in groups:
            for arm in ARMS:
                values=[]
                for j in range(3):
                    y=h.y.eq(j); ok=safe(y); a=float(roc_auc_score(y,h[f'{arm}_{j}'])) if ok else None
                    values.append(a)
                    row=dict(role=role,source=db,questionnaire=fam,subgroup=subgroup,level=lev,model=arm,task=['low_vs_rest','prefrail_vs_rest','frail_vs_rest'][j],people_band=band(len(h)),AUC=a)
                    put('auc',**row)
                    if j==2 and fam!='PERSON' and subgroup=='all' and ok:log.append((role,db,fam,arm,a))
                put('auc',**{**row,'task':'macro_ovr','AUC':np.mean(values) if None not in values else None})
                for j in (1,2):
                    k=h[h.y.isin([0,j])];y=k.y.eq(j);den=k[f'{arm}_0']+k[f'{arm}_{j}']
                    put('auc',**{**row,'task':('prefrail' if j==1 else 'frail')+'_vs_low','people_band':band(len(k)), 'AUC':roc_auc_score(y,k[f'{arm}_{j}']/den) if safe(y) and den.gt(0).all() else None})
    metrics=pd.DataFrame(log,columns=['role','source','form','model','AUC'])
    for (role,db,arm),g in metrics.groupby(['role','source','model']):
        put('dispersion',role=role,source=db,model=arm,weighting='equal supported forms',forms=len(g),mean=g.AUC.mean(),sd=g.AUC.std(),minimum=g.AUC.min(),maximum=g.AUC.max())
    p=metrics.pivot(index=['source','form','model'],columns='role',values='AUC')
    for (db,fam,arm),r in p.iterrows():
        d=r.get('validation',np.nan)-r.get('test',np.nan)
        put('gap',source=db,questionnaire=fam,model=arm,validation_minus_test=d if np.isfinite(d) else None,reason='no China validation' if db=='CHARLS' else ('matched roles' if np.isfinite(d) else 'unsupported role'))
    for unit,tab in [('questionnaire',f),('person',person)]:
        vs=tab[tab.split=='validation'];co=linear_calibration(vs.y.eq(2),vs.BDR_2)
        if co is None:raise ValueError(unit+' development Platt not estimable')
        cal=lambda x:expit(co[0]+co[1]*logit(np.clip(x,1e-7,1-1e-7)))
        pos=cal(vs.loc[vs.y.eq(2),'BDR_2'].to_numpy())
        cuts={m:np.quantile(pos,m,method='lower') for m in [.05,.10,.15,.20,.25]}
        test=tab[tab.split.isin(['China','test'])]
        for (db,fam),h in test.groupby(['db','family']):
            partitions=[('source',db,h)]
            if db=='SHARE' and unit=='questionnaire':partitions.extend(('country',str(a),gg) for a,gg in h.groupby('nation'))
            for grouping,group,g in partitions:
                y=g.y.eq(2).to_numpy();pr=cal(g.BDR_2.to_numpy())
                meta=dict(source=db,unit=unit,scope=grouping,group=group,questionnaire=fam,model='AUX_BDR',primary_panel=grouping=='source' and fam==chosen[db])
                if not safe(y):
                    put('calibration',**meta,people_band=band(len(g)),status='class support insufficient');continue
                ev=linear_calibration(y,pr)
                put('calibration',**meta,people_band=band(len(g)),Brier=np.mean((pr-y)**2),eval_intercept=ev[0] if ev is not None else None,eval_slope=ev[1] if ev is not None else None,validation_Platt_a=co[0],validation_Platt_b=co[1],status='tested; evaluation slope not applied')
                for b in range(10):
                    mask=np.minimum((pr*10).astype(int),9)==b;cl=np.bincount(y[mask].astype(int),minlength=2);ok=mask.sum()>=10 and safe_cells(cl)
                    put('bins',**meta,bin=b+1,people_band=band(mask.sum()),predicted=pr[mask].mean() if ok else None,observed=y[mask].mean() if ok else None)
                allowed=disclosure_thresholds(y,pr,cuts.values())
                for j in range(1,91):
                    t=j/100;call=pr>=t;c=counts(y,call);ok=safe_cells(c) and t in allowed;nb,allnb,base=benefit(c,t)
                    put('dca',**meta,risk_threshold=t,NB=nb if ok else None,assess_all=allnb if ok else None,assess_none=0 if ok else None,sNB=nb/base if ok else None,all_sNB=allnb/base if ok else None,none_sNB=0 if ok else None,status='reported' if ok else 'suppressed')
                    if ok and meta['primary_panel'] and j in (5,30,50,70):
                        _,hh=np.unique(g.household.to_numpy(),return_inverse=True);n=hh.max()+1
                        w=t/(1-t);model=call*(y-(~y)*w);everyone=y-(~y)*w
                        sums=np.column_stack([np.bincount(hh,weights=z,minlength=n) for z in (model-everyone,model,np.ones(len(y)))])
                        rng=np.random.default_rng(13);deltas=[]
                        for _ in range(1000):
                            v=sums[rng.integers(n,size=n)].sum(axis=0);deltas.append(v[:2]/v[2])
                        for k,ref in enumerate(('all','none')):
                            l,u=np.quantile(np.array(deltas)[:,k],[.025,.975])
                            put('clinical_paired',**meta,risk_threshold=t,comparison='model_minus_'+ref,absolute_NB_diff=nb-(allnb if k==0 else 0),lower=l,upper=u,replicates=1000)
                for m,t in cuts.items():
                    c=counts(y,pr>=t);ok=safe_cells(c) and t in allowed
                    put('threshold',**meta,dev_miss=m,risk_threshold=t,status='reported' if ok else 'suppressed',**(trade(c) if ok else {}))
                # Person-based service allocation, not ranked duplicate questionnaire rows.
                if unit=='person':
                    order=np.lexsort((g.person.astype(str).to_numpy(),-pr))
                    for k in (200,300,500):
                        call=np.zeros(len(g),dtype=bool);call[order[:int(np.floor(len(g)*k/1000))]]=True;c=counts(y,call);ok=safe_cells(c)
                        put('capacity',**meta,slots_per_1000=k,status='reported' if ok else 'suppressed',**(trade(c) if ok else {}))
    return {'C9_'+k+'.csv':v for k,v in out.items()}
