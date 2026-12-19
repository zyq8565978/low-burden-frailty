"""Outcome-free budget designs. A person can contribute several fixed questionnaire rows."""
import hashlib
import pandas as pd

SOURCES=('HRS','ELSA','SHARE','MHAS')
SEEDS=(130021,130022,130023)
FORMS=('cesd_affect_after_FI','cesd_somatic_after_FI')
INFOS=('BDR','BR')
POOL='pooled'
def check(test,msg):
    if not test:raise ValueError(msg)
def band(n):
    return '0' if n==0 else ('1-9' if n<10 else ('10-99' if n<100 else f'{n//100*100}-{n//100*100+99}'))
def ranked(frame,key,seed):
    """No FI argument. One rank per person, not per questionnaire; preserve original order at fitting."""
    z=frame[['person',key]].drop_duplicates()
    check(not z.person.duplicated().any() and not z.isna().any().any(),'invalid ID / sampling unit')
    return {str(k):sorted(d.person.tolist(),key=lambda p:hashlib.sha256(f'{seed}|{p.split(":")[0]}|{p}'.encode()).digest()) for k,d in z.groupby(key,sort=True)}
def take(ranks,units,n,distributed=False):
    """Equal quotas within one person; do not replace shortfalls by sampling another unit."""
    units=sorted(units)
    check(n>0 and units and len(units)==len(set(units)),'invalid budget design')
    q={s:n if distributed else n//len(units)+int(i<n%len(units)) for i,s in enumerate(units)}
    actual={s:min(len(ranks.get(s,[])),q[s]) for s in units}
    ids={p for s in units for p in ranks.get(s,[])[:actual[s]]}
    check(len(ids)==sum(actual.values()),'person crosses sampling units')
    return ids,actual==q,q
def v21_plans(pool,capacity):
    """All prespecified primary plans retained; matched subset added only on sample capacity."""
    units=list(pool)
    for mode,budgets in [('B1_equal_total',(500,1000,2000)),('B2_shared',(250,500,1000))]:
        for n in budgets:
            yield mode,n,units,'all_four'
            feasible=[s for s in units if capacity.get(s,0)>=n]
            if 2<=len(feasible)<len(units):yield mode,n,feasible,'matched_available'
def health_description(d,y,h,scope):
    """Only bands / coarse summaries leave the local account. Actual dates and keys never leave."""
    out=[]
    for src,z in d.groupby('db'):
        p=z.drop_duplicates('person');a=p.age;v=y.reindex(p.person)
        check(v.notna().all(),'invalid descriptive label coverage')
        def add(item,count,detail=''):
            out.append(dict(population=scope,source=src,measure=item,count_band=band(int(count)),statistic=detail))
        add('eligible people',len(p));add('questionnaire records',len(z));add('frail',v.eq(2).sum(),
            str(5*round(20*v.eq(2).mean()))+'% (nearest 5 percentage points)' if min(v.eq(2).sum(),v.ne(2).sum())>=10 and len(v)>=100 else '')
        add('age; median [Q1,Q3], years',a.notna().sum(),'; '.join(str(round(a.quantile(t))) for t in (.5,.25,.75)) if a.notna().sum()>=100 else '')
        flags=p[h.D]
        for k in h.D:
            add(k+': known positive',flags[k].eq(1).sum());add(k+': unknown',flags[k].isna().sum())
        for j in range(8):add(f'{j} confirmed diseases (lower bound if any unknown)',flags.eq(1).sum(axis=1).eq(j).sum())
        for form,f in z.groupby('family'):add('questionnaire: '+str(form),f.person.nunique())
    return out
