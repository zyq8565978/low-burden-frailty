"""Common questionnaire/person support, before any supervised fit or FI class is revealed."""
import os,sys
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='2'
from types import FunctionType
from charls_frame import cd,pd,by_id,CORE,MAP,early_diseases,only_known,band,HERE,save_csv
from overseas_frame import frame,original_raw,EARLY,LATE
from measurement import reference_role
from native_v2 import Reader

def early_china(baseline_only=False):
    ks=['r2'+MAP[k] for k in CORE]
    b=by_id('F08915',['hhid','r2agey','r2iwstat','r2nhmliv',*ks,*[k[:-1]+'f' for k in ks]])
    n=by_id('F08831',['db032','xrtype','zda008_1_','zda008_5_',*[v+str(i)+'_' for v in ('da007_','zda007_','da007_w2_1_','da007_w2_2_') for i in CORE]]).reindex(b.index)
    clock=Reader('CHARLS');d0=clock.time(2).reindex(b.index)
    own=b.r2iwstat.eq(1)&n.db032.eq(1)&d0.notna()
    _,raw=original_raw('CHARLS',2,own)
    dis=early_diseases(n,b)
    inc=own&b.r2agey.between(50,114)&b.r2nhmliv.eq(0)&n.xrtype.isin([1,2])&dis.eq(1).sum(axis=1).ge(2)
    if baseline_only:return inc,b,raw,dis
    return inc,b.hhid,raw,d0,clock.time(3).reindex(b.index),None

def calculate(db):
    if db not in ('HRS','ELSA','SHARE','CHARLS'):raise ValueError('This entry only handles the four approved direct sources')
    cd.isolate()
    if db=='CHARLS':inc,hh,raw,d0,d1,ub=early_china()
    else:
        q=frame(db,baseline_only=True);inc=q['inc'];hh=q['base'][q['hh']];raw=q['raw'];d0=q['early'];d1=Reader(db).time(LATE[db]).reindex(inc.index)
        ub={'HRS':2013*12+4,'ELSA':2012*12+10,'SHARE':None}[db]
    c=cd.build;counter=FunctionType(c.__code__,dict(c.__globals__,score=only_known),c.__name__,c.__defaults__,c.__closure__)
    y,_,_=counter(db,tagged=True);y=y.set_index('person',verify_integrity=True).reindex(inc.index)
    if y.fi.notna().any():raise ValueError('An FI value was generated during an unlabelled support check')
    hh=cd.idstr(hh);hgood=hh.notna() & ~hh.str.fullmatch(r'|-[0-9]+',na=False)
    earlyforms=pd.DataFrame({k:inc.index.isin(x.index) for k,x in raw.items()},index=inc.index)
    inc=inc & earlyforms.any(axis=1)
    if (inc & ~hgood).any():raise ValueError('Baseline household unknown')
    dated=d1.gt(d0)&(d1.gt(ub) if ub is not None else True)
    ep=y.interview.eq(True)&dated&y.known.ge(27)
    t0role=~reference_role(db+':'+hh);t1role=y.household_observed.eq(True)&~reference_role(y.household)
    lateforms=y[['form_'+k for k in earlyforms]].eq(True);lateforms.columns=earlyforms.columns
    common=earlyforms & lateforms
    any0=inc&t0role;early_only=any0&ep
    rawpair=early_only&y.self.eq(True)&common.any(axis=1)
    both=rawpair&t1role
    if not (both<=rawpair).all() or not (rawpair<=early_only).all():raise ValueError('Illogical nesting')
    rows=[]
    def add(scope,unit,n):rows.append(dict(source=db,waves='2->3' if db=='CHARLS' else f'{EARLY[db]}->{LATE[db]}',stage=scope,unit=unit,count_band=band(n)))
    for scope,mask in [('baseline: eligible with an original form',inc),('baseline: outside early reference households',any0),('eligible early form and observable later FI, outside early reference households',early_only),('same person and specific form, before later reference check',rawpair),('same person and specific form, outside both reference allocations',both)]:add(scope,'distinct people',mask.sum())
    for k in common:add('same specific form, outside both reference allocations: '+k,'distinct people in this form',int((both & common[k]).sum()))
    add('same person and specific form, outside both reference allocations','person-form records',common.loc[both].sum().sum())
    return rows

if __name__=='__main__':
    for db in sys.argv[1:]:
        a=calculate(db);save_csv(HERE/(db+'_paired_source_support.csv'),a);print(db,'completed; grouped counts only, no individual records, split selection, FI class or AUC',flush=True)
