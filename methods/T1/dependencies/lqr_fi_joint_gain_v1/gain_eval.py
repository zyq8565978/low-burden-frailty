"""Paired AUROCs; no fitting or file access. All competitors have the same people and draws."""
import numpy as np
import pandas as pd
from metrics import household_draws,summary

SOURCES=('HRS','ELSA','SHARE','MHAS')
FORMS=('cesd_affect_after_FI','cesd_somatic_after_FI')
EQ='equal_questionnaire_raw'

def auc(y,p,g,W):
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('illegal probability')
    ranks=np.unique(p,return_inverse=True)[1].ravel();v=[]
    for w in W:
        weights=w[g];pos=np.bincount(ranks,weights=weights*y);neg=np.bincount(ranks,weights=weights*(1-y))
        den=pos.sum()*neg.sum()
        v.append(float(np.sum(pos*(np.cumsum(neg)-.5*neg))/den) if den else np.nan)
    return np.array(v)

def evaluate(roster,frames,stage,forms,source,draw,person=False):
    p=roster[['person','household']].drop_duplicates().set_index('person',verify_integrity=True).sort_index()
    y=stage.loc[p.index]
    if not y.isin([0,1,2]).all():raise ValueError('invalid/missing reference')
    y=y.eq(2).to_numpy(int);_,g=np.unique(p.household,return_inverse=True);g=g.ravel()
    keys=roster.set_index(['person','family'],verify_integrity=True).sort_index().index
    if set(keys.get_level_values(1))!=set(forms):raise ArithmeticError('not all frozen forms in roster')
    H=int(g.max())+1
    if not draw:W=np.ones((1,H),dtype=np.int16)
    elif source not in SOURCES:W=household_draws(H)
    else:
        rg=np.random.default_rng(np.random.SeedSequence([130021,SOURCES.index(source)]))
        W=np.vstack([np.ones(H,np.int16),*[np.bincount(rg.integers(H,size=H),minlength=H).astype(np.int16) for _ in range(1000)]])
    def score(k,v):
        if np.any(k<0):raise ValueError('unknown person')
        if len(k)<100 or min(np.bincount(y[k],minlength=2))<10 or len(np.unique(g[k]))<10:
            raise ArithmeticError('frozen form or population fails aggregate support; no partial mean')
        return auc(y[k],v,g[k],W)
    layers={k:{} for k in [*forms,EQ,*(['calibrated_person'] if person else [])]}
    for name,frame in frames.items():
        f=frame.set_index(['person','family'],verify_integrity=True).sort_index()
        if not f.index.equals(keys) or not np.array_equal(f.household.to_numpy(),p.loc[keys.get_level_values(0)].household.to_numpy()):
            raise ValueError('incompatible matched people/forms/households')
        for q in forms:
            part=f.xs(q,level=1);layers[q][name]=score(p.index.get_indexer(part.index),part.raw_p2.to_numpy())
        layers[EQ][name]=np.mean([layers[q][name] for q in forms],axis=0)
        if person:
            if f.person_p2.isna().any() or not f.groupby(level=0).person_p2.nunique().eq(1).all():raise ValueError('inconsistent personal score')
            layers['calibrated_person'][name]=score(np.arange(len(p)),f.groupby(level=0).person_p2.first().loc[p.index].to_numpy())
    return layers

def measures(x,sources):
    single=np.stack([x[s] for s in sources]);avg=single.mean(0);best=single.max(0)
    out=dict(x,mean_single=avg,best_single=best,delta=x['pooled']-avg,pooled_minus_best=x['pooled']-best)
    out.update({'pooled_minus_'+s:x['pooled']-x[s] for s in sources})
    return out

def decompose(old,new,strong,sources):
    a,b,c=[measures(z,sources) for z in (old,new,strong)]
    d=dict(change_pooled=b['pooled']-a['pooled'],change_mean_single=b['mean_single']-a['mean_single'],
           change_delta=b['delta']-a['delta'],new_pooled_minus_old_mean=b['pooled']-a['mean_single'],
           new_pooled_minus_old_best=b['pooled']-a['best_single'],new_pooled_minus_matched_mean=b['delta'],
           new_pooled_minus_development_selected_mean=b['pooled']-c['mean_single'],
           new_pooled_minus_development_selected_best=b['pooled']-c['best_single'])
    for s in sources:d['change_single_'+s]=new[s]-old[s];d['new_pooled_minus_old_'+s]=new['pooled']-old[s];d['new_pooled_minus_selected_'+s]=new['pooled']-strong[s]
    if not np.allclose(d['change_delta'],d['change_pooled']-d['change_mean_single'],atol=1e-13,equal_nan=True):
        raise ValueError('paired decomposition differs')
    return d

def eligible(old,new):
    p=new['pooled']-old['pooled'];gap=new['delta']-old['delta']
    return p>0 and gap>0 and old['mean_single']-new['mean_single']<p

def packed(v):
    if len(v)>1:return summary(v)
    return dict(estimate=round(float(v[0]),3),lower95=None,upper95=None,valid=0)
