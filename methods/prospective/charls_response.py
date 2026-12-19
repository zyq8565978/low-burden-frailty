"""2013 measurement on a held, unlabelled reference; only grouped diagnostics are written."""
import os
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '2'
from charls_frame import by_id, cd, np, pd, band, HERE, save_csv, CORE, MAP, early_diseases
from native_v2 import Reader, paired_clock
from forms_v2 import forms, ncat
from represent_v2 import MET, bat, apply_bat, latest_values
from measurement import reference_role
from lqr import Battery
from missing_types import reason, KIND, with_native_tags
from bindings import scales


def build():
    cd.isolate()
    hk=['r2'+MAP[i] for i in CORE]
    h=by_id('F08915',['hhid','r2agey','r2nhmliv','r2iwstat',*hk,*[s[:-1]+'f' for s in hk]])
    n=by_id('F08831',['xrtype','db032','zda008_1_','zda008_5_',*[p+str(i)+'_' for p in ('da007_','zda007_','da007_w2_1_','da007_w2_2_') for i in CORE]]).reindex(h.index)
    hh=cd.idstr(h.hhid); hh=hh.where(hh.str.fullmatch('[0-9]+',na=False))
    hh='CHARLS:'+hh
    clock=Reader('CHARLS'); d0=clock.time(2).reindex(h.index)
    base=h.r2iwstat.eq(1)&h.r2agey.between(50,114)&n.db032.eq(1)&d0.notna()
    refmask=reference_role(hh)&hh.notna()
    eligible=base&h.r2nhmliv.eq(0)&n.xrtype.isin([1,2])&early_diseases(n,h).eq(1).sum(axis=1).ge(2)
    if (eligible&hh.isna()).any():raise ValueError('Eligible participant without verified household')
    refs=h.index[base&refmask];people=h.index[eligible&~refmask]
    if len(refs.intersection(people)) or set(hh.loc[refs]) & set(hh.loc[people]):raise ValueError('Overlapping measurement roles')
    ss=scales('CHARLS');fields=list(dict.fromkeys(k for s in ss for k in s['items']))
    raw=with_native_tags('F08831',['ID',*fields]);raw.index='CHARLS:'+cd.idstr(raw.ID)
    if not raw.index.is_unique or not raw.index.isin(h.index).all():raise ValueError('Unresolved personal key in questionnaire')
    facts=[];current={};past={};gap={};sp=[s for s in forms() if s['db']=='CHARLS']
    for s in ss:
        f=s['family'];ks=s['items'];k=s['K'];x=raw[ks].apply(cd.num);x=x.where(x.isin(range(1,k+1)))
        offered=x.notna().any(axis=1)
        reasons=np.column_stack([reason(raw[i],x[i].notna(),'F08831',i,offered) for i in ks])
        bad=np.isin(reasons,[KIND[v] for v in ('skip','not_applicable','not_administered','proxy','technical','illegal_value')]).any(axis=1)
        allow=pd.Series(np.isin(reasons,[KIND[v] for v in ('observed','ordinary_item_blank','unknown','refusal')]).all(axis=1),index=x.index)
        x=(x-1).loc[offered&~bad];x[s['reverse']]=k-1-x[s['reverse']]
        rr=x.loc[x.index.isin(refs)];target=x.loc[x.index.isin(people)];model=Battery().fit(rr.to_numpy(),k,rr.index.to_numpy(),allow.loc[rr.index].to_numpy())
        z=[]
        for i in range(0,len(target),1500):
            t=target.iloc[i:i+1500];y,filled=model.transform(t.to_numpy(),t.index.to_numpy(),allow.loc[t.index].to_numpy());valid=np.isfinite(t.to_numpy())
            if not np.array_equal(filled[valid],t.to_numpy()[valid]) or np.isinf(y).any():raise ValueError('Invalid psychometric transformation')
            z.append(pd.DataFrame(y,index=t.index,columns=MET))
        scores=pd.concat(z);current[f]=scores
        for j in MET:facts.append(dict(source='CHARLS',asof=2013,block=f,kind='current original R',metric=j,reference_people=band(len(rr)),eligible_with_block=band(len(scores)),scorable=band(scores[j].notna().sum()),nrm_valid=bool(model.nrm['ok']),grm_valid=bool(model.grm['ok']),median_prior_gap_months=''))
    for s in [v for v in sp if v['w']==2]:
        b=s['b'];rx=clock.get(s);rr=rx.loc[rx.index.isin(refs)];mod,diag=bat(rr,ncat(s))
        now=apply_bat(mod,rx,people);old=next(a for a in sp if a['w']==1 and a['b']==b)
        if old['layout']!=s['layout'] or old['items']!=s['items'] or old['reverse']!=s['reverse']:raise ValueError('Nonmatching early items')
        months=paired_clock(clock.time(1),d0);hx=apply_bat(mod,clock.get(old),people)
        prev,_,_,g,_=latest_values(now,[(hx,months)],None);past[b]=pd.DataFrame(prev,index=people,columns=MET);gap[b]=pd.Series(g,index=people)
        if np.isfinite(g).any() and not np.all(g[np.isfinite(g)]>0):raise ValueError('Nonpositive prior interval')
        for j in MET:facts.append(dict(source='CHARLS',asof=2013,block=b,kind='strictly prior 2011 H',metric=j,reference_people=band(len(rr)),eligible_with_block=band(len(people.intersection(set().union(*(a.index for a in current.values()))))),scorable=band(past[b].loc[past[b].index.isin(set().union(*(a.index for a in current.values()))),j].notna().sum()),nrm_valid=bool(mod.nrm['ok']) if ncat(s)>2 else 'not applicable',grm_valid=bool(mod.grm['ok']) if ncat(s)>2 else 'not applicable',median_prior_gap_months=float(np.nanmedian(g)) if np.isfinite(g).any() else ''))
    return facts,current,past,gap


if __name__=='__main__':
    out,*_=build()
    save_csv(HERE/'CHARLS_early_response_measurement.csv',out)
    print('W2 independent measurement and strictly earlier W1 history: grouped diagnostics saved; no W3 outcome, AUC or person-level output.')
