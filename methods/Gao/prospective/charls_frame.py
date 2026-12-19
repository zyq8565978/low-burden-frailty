"""2013 inception frame, 2015 endpoint *availability*. No FI values, stages or predictions leave this process."""
from pathlib import Path
from types import FunctionType
import csv, hashlib, json, sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT/'lqr_fi_v3/src'), str(ROOT/'lqr_fi_v4/charls'),
                str(ROOT/'lqr_fi_joint_gain_v2_representation')]
import cohort_data as cd
from charls_scope import CORE, MAP, native
from bindings import scales
from measurement import ITEMS
from native_v2 import Reader
from forms_v2 import forms

def band(n):
    n = int(n)
    return '0' if n == 0 else '<10' if n < 10 else f'{n//100*100}-{n//100*100+99}' if n >= 100 else '10-99'

def by_id(fid, cols):
    x = cd.load_table(fid, list(dict.fromkeys(['ID', *cols])))
    keys = cd.idstr(x.ID)
    if keys.isna().any() or not keys.str.fullmatch(r'\d{12}').all() or not keys.is_unique:
        raise ValueError('Invalid or repeated official 12-digit key: '+fid)
    x.index = pd.Index('CHARLS:'+keys, name='person')
    return x

def early_diseases(a, h):
    out = {}
    for i in CORE:
        k = 'r2'+MAP[i]; v = cd.num(h[k]); v = v.where(v.isin([0,1])); flag = cd.num(h[k[:-1]+'f'])
        original = v.where(flag.isin([0,2,3,4,5,6]))
        original = original.mask(flag.eq(5)&v.eq(1),0.).mask(flag.eq(6)&v.eq(0),1.)
        original = original.mask((flag.eq(5)&~v.eq(1)) | (flag.eq(6)&~v.eq(0)))
        actual = native(a,i); bad = actual.notna() & original.notna() & actual.ne(original)
        out[i] = actual.combine_first(original).mask(bad)
    return pd.DataFrame(out, index=h.index)

def only_known(x):
    if list(x.columns) != ITEMS: raise ValueError('FI30 order changed')
    k=x.notna().sum(axis=1)
    if not k.between(0,30).all(): raise ValueError('Invalid FI denominator')
    # The historical builder expects an FI column to build its *concurrent* joint mask.
    # Deliberately leave it blank: neither that mask nor the FI classification is used here.
    return pd.DataFrame({'known':k,'fi':np.nan},index=x.index)

def endpoint_availability(db):
    fn=cd.build
    counter=FunctionType(fn.__code__,dict(fn.__globals__,score=only_known),fn.__name__,fn.__defaults__,fn.__closure__)
    d,_,_=counter(db)
    if d.person.hasnans or d.person.duplicated().any() or d.fi.notna().any(): raise ValueError('Endpoint mask invalid')
    return d.set_index('person',verify_integrity=True)[['known','n_forms','interview','self','community']]

def charls():
    cd.isolate()
    available=endpoint_availability('CHARLS')
    hs=['r2'+MAP[i] for i in CORE]
    h=by_id('F08915',['r2agey','r2nhmliv','r2iwstat','r3iwstat','r2iwy','r2iwm','r3iwy','r3iwm',*hs,*[s[:-1]+'f' for s in hs]])
    nativecols=['householdID','xrtype','db032','zda008_1_','zda008_5_',
                *[p+str(i)+'_' for p in ('da007_','zda007_','da007_w2_1_','da007_w2_2_') for i in CORE]]
    n=by_id('F08831',nativecols).reindex(h.index)
    baseline=h.r2iwstat.eq(1); age=cd.num(h.r2agey); community=h.r2nhmliv.eq(0)
    r=Reader('CHARLS'); spec=[s for s in forms() if s['db']=='CHARLS' and s['w']==2 and s['b'] in ('cn_affect','cn_somatic')]
    if len(spec)!=2: raise ValueError('Original questionnaires not matched')
    original={frozenset(s['items']) for s in scales('CHARLS')}
    if {frozenset(s['items']) for s in spec}!=original: raise ValueError('Frozen item set changed')
    forms0={s['b']:h.index.isin(r.get(s).index) for s in spec}
    t0=r.time(2).reindex(h.index); t1=r.time(3).reindex(h.index)
    d=early_diseases(n,h); dpos=d.eq(1).sum(axis=1); dmiss=d.isna().sum(axis=1)
    selfhome=baseline & community & age.between(50,114) & n.db032.eq(1) & n.xrtype.isin([1,2]) & t0.notna()
    mm=selfhome & dpos.ge(2); form=mm & (forms0['cn_affect']|forms0['cn_somatic'])
    stat=h.r3iwstat; follow=stat.eq(1); dated=t1.gt(t0); denom=available.known.reindex(h.index)
    fi27=denom.ge(27); measured=form & follow & dated & fi27
    both=measured & available.n_forms.reindex(h.index).gt(0) & available.self.reindex(h.index).eq(True)
    out=[]
    def row(label,mask,den='all harmonized IDs',unit='distinct people'):
        out.append(dict(source='CHARLS',t0='2013 W2',t1='2015 W3',stage=label,denominator=den,unit=unit,count_band=band(mask.sum())))
    row('interviewed at t0',baseline);row('age 50+ at t0, community, self, dated',selfhome)
    row('at least two of seven diseases confirmed at t0',mm,'eligible interview')
    row('disease threshold cannot be classified',selfhome & dpos.lt(2) & (dpos+dmiss).ge(2),'eligible interview')
    row('inception: >=1 original questionnaire administered at t0',form,'t0 confirmed multimorbidity')
    row('both original questionnaires at t0',form & forms0['cn_affect'] & forms0['cn_somatic'],'inception')
    status_masks={'dated later visit; FI >=27 known':measured,'dated later visit; FI <27 known':form&follow&dated&~fi27,
        'later interview but dates do not establish ordering':form&follow&~dated,
        'recorded dead by W3':form&stat.isin([5,6]),'alive, not interviewed at W3':form&stat.eq(4),
        'dropped, survival unknown, other or missing status':form&~stat.isin([1,4,5,6])}
    if not pd.DataFrame(status_masks).sum(axis=1).eq(form.astype(int)).all():raise ValueError('Incomplete attrition accounting')
    for key,mask in status_masks.items():row(key,mask,'inception; mutually exclusive W3 ascertainment')
    row('also has at least one self-reported later original form',both,'dated later visit; FI >=27 known')
    clock=(t1-t0)[measured];stats=dict(source='CHARLS',scope='eligible t0, >=1 t0 original form, dated later FI30 ascertainable; before role allocation',
        q25_months=float(clock.quantile(.25)),median_months=float(clock.median()),q75_months=float(clock.quantile(.75)),
        endpoint_label_calculated=False,external_performance_opened=False,
        mutually_exclusive_attrition_check=True,unique_person_keys=True,
        rule='W2 DB032=1; W2 native disease route plus available-as-of harmonized diagnosis; no W3 MM/age/post-interview eligibility for inception')
    return out,stats

def save_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':
    out,stats=charls();save_csv(HERE/'charls_prospective_flow.csv',out)
    (HERE/'charls_timing_check.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),'utf8')
    print('CHARLS: aggregate inception/follow-up counts saved; FI classes and predictions never calculated.')
