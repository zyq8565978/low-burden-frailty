"""Offline source adapters. No participant/household rows are written or printed here."""
import os,sys,socket
from pathlib import Path
from functools import lru_cache
import sqlite3
import numpy as np
import pandas as pd
from measurement import ROOT,ITEMS,score
from bindings import DBS,HARM,NATIVE,KEY,WAVE,scales,itemmap
SKILL=Path(os.environ.get('PIG_SKILL_DIR',Path.home()/'.codex/skills/seven-aging-pig-skill'))
sys.path.insert(0,str(SKILL/'scripts'))
from data import load_table,table_info
def offline(*args,**kwargs):raise RuntimeError('Private analysis has no network')
def isolate():
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TRANSFORMERS_OFFLINE='1',DO_NOT_TRACK='1',TABPFN_DISABLE_TELEMETRY='1')
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=offline
@lru_cache(None)
def meta(f):
    with sqlite3.connect((SKILL/'data-store/catalog/catalog.sqlite').as_uri()+'?mode=ro',uri=True) as c:
        return {k:(l or '',s) for k,l,s in c.execute('select name,label,label_set from variables where file_id=?',(f,))}
@lru_cache(None)
def vl(f,k):
    with sqlite3.connect((SKILL/'data-store/catalog/catalog.sqlite').as_uri()+'?mode=ro',uri=True) as c:
        return dict(c.execute('select code,label from value_labels where file_id=? and label_set=?',(f,meta(f)[k][1])))
def num(x):
    x=pd.to_numeric(x,errors='coerce').astype(float);return x.where(x.abs()<1e16)
def idstr(x):return x.astype('string').str.strip().str.replace(r'\.0$','',regex=True)
def pick(x,lo,hi):return num(x).where(num(x).between(lo,hi))
def cols(f,fields):return list(dict.fromkeys(k for k in fields if k in meta(f)))
def joined(d,z,keys,validate):
    if z.duplicated(keys).any():raise ValueError('Non-unique respondent/household lookup; review source grain before merging')
    return d.merge(z[keys+[k for k in z if k not in keys and k not in d]],on=keys,how='left',validate=validate)
def build(db,tagged=False):
    if db=='KLoSA':raise ValueError('No participant processing: KLoSA FI30 not harmonized')
    isolate(); fid=HARM[db]; nat=NATIVE[db];w=WAVE[db];p='r'+str(w)
    key,hh=KEY[db]; maps=itemmap(db); ss=scales(db)
    aitems=list(dict.fromkeys(k for s in ss for k in s['items']))
    base=[k for deps in maps.values() for f,k in deps if f==fid]
    extra='iwstat agey agey_b nhmliv proxy iwmode iwy iwm iwindy iwindm iwnrsy iwnrsm iwendy iwendm lbelig lbcomp scwtresp wtresp nwtresp lang_s lang_l pmbmi wtrespb walk1kma walk100a fallslp wakent wakeup'.split()
    for k in [x.removeprefix(p) for x in base]:
        if k in 'imrc8 dlrc8 imrc dlrc mo dy dw yr'.split():extra+=['f'+k,'f'+k+'_l']
    from missing_types import with_native_tags,reason,KIND
    rd=with_native_tags if tagged else load_table
    d=rd(fid,cols(fid,[key,hh,'rabyear','rafbyear','ragender','raeduc','raeducl','country','unhhid','np','hacohort','racohbyr']+base+[p+k for k in extra]))
    if d[key].isna().any() or d[key].duplicated().any():raise ValueError(db+' harmonized participant key not unique')
    d['_pid']=idstr(d[key])
    def attach(f,fields):
        nonlocal d
        keys=([key] if key in meta(f) else (['HHID','PN'] if db=='HRS' else ['cunicah','np']))
        sub=rd(f,cols(f,keys+fields));sub['row_'+f]=1
        if key in sub:sub['_pid']=idstr(sub[key])
        elif db=='HRS':sub['_pid']=idstr(num(sub.HHID)*1000+num(sub.PN))
        else:
            lk=pd.DataFrame({'_h':idstr(num(d.unhhid)),'_n':idstr(num(d.np)),'_pid':d._pid})
            sub['_h']=idstr(num(sub.cunicah));sub['_n']=idstr(num(sub.np))
            sub=sub.merge(lk,on=['_h','_n'],how='inner',validate='one_to_one')
        d=joined(d,sub,['_pid'],'one_to_one')
    keysx={'HRS':['PLBCOMP'],'ELSA':['idahhw6','finstatw6','w6scwt','indager'],'CHARLS':['proxy','dc011','dc015','dc017'],'SHARE':[],
           'MHAS':['c22a_12','subhog_12','tipent_12','a2b_12','a2a2_3_12','aa2_3_12'],'LASI':['ht219','ht220','ht221','ht222']}[db]
    assert set(aitems+keysx)<=set(meta(nat)),db+' unbound original fields'
    attach(nat,aitems+keysx)
    if db=='SHARE':attach('F13415',['mh037_'])
    if db=='HRS':
        attach('F12621',['r13scproxy','r13scwtresp']);attach('F11760',['PA012','PA019'])
    if db=='MHAS':
        j=load_table('F13061',['cunicah','subhog_12','j4_12','j19_12'])
        for k in ('cunicah','subhog_12'):
            if k=='cunicah':d[k]=idstr(num(d.unhhid))
            else:d[k]=idstr(num(d[k]))
            j[k]=idstr(num(j[k]))
        j['verified_home']=(num(j.j4_12).isin([1,2,3,4,5])|num(j.j19_12).isin([1,2,3])).astype(int)
        j=j.dropna(subset=['cunicah','subhog_12']).groupby(['cunicah','subhog_12'],as_index=False).verified_home.max()
        d=joined(d,j,['cunicah','subhog_12'],'many_to_one')
    null=pd.Series(np.nan,index=d.index)
    def g(k):return num(d[k]) if k in d else null
    def r(k):return g(p+k)
    def direct(f,k):
        a=g(k)
        for fk in [p+'f'+k.removeprefix(p),p+'f'+k.removeprefix(p)+'_l']:
            if fk in d and k.startswith(p):a=a.where(g(fk).eq(0))
        return a
    x=pd.DataFrame(index=d.index)
    for j,(label,dep) in enumerate(maps.items()):
        assert all(k in meta(f) for f,k in dep),(db,label,dep)
        vals=[direct(f,k) if label in ('immediate','delayed','date') else g(k) for f,k in dep]
        v=vals[0] if vals else null
        if j<15:x[label]=v.map({0:0.,1:1.,2:1.} if db=='HRS' else {0:0.,1:1.})
        elif label=='srh':x[label]=(pick(v,1,5)-1)/4
        elif label=='bmi':x[label]=((v<18.5)|(v>30)).astype(float).where(v.gt(0))
        elif label in ('immediate','delayed'):
            mx=8 if db=='MHAS' else 10;x[label]=1-pick(v,0,mx)/mx
        elif label=='date':
            vs=pd.concat([pick(z,0,1) for z in vals],axis=1);x[label]=1-vs.sum(axis=1,min_count=len(vals))/len(vals)
        elif label in ('depressed','lonely','sleep') and db in ('LASI','CHARLS'):x[label]=v.map({1:0.,2:0.,3:1.,4:1.})
        elif label=='lonely' and db=='SHARE':x[label]=v.map({1:1.,2:0.,3:0.})
        elif label=='heart' and db=='MHAS':x[label]=v.map({1:1.,2:0.})
        elif label=='lung' and db=='LASI':
            vs=pd.concat([pick(z,0,1) for z in vals],axis=1);x[label]=vs.max(axis=1).where(vs.eq(1).any(axis=1)|vs.notna().all(axis=1))
        else:x[label]=pick(v,0,1)
    a=score(x);a['person']=db+':'+d._pid
    if hh not in d:raise ValueError('No bound household key')
    h=idstr(d[hh]);a['household']=db+':'+h.fillna('PERSON-'+d._pid)
    a['household_observed']=h.notna();a['db']=db;a['wave']=w
    a['sex']=pick(g('ragender'),1,2);a['education']=pick(g('raeducl'),1,3) if db!='HRS' else g('raeduc').map({1:1,2:2,3:2,4:2,5:3})
    a['age']=r('agey_b' if db=='HRS' else 'agey')
    a['interview']=r('iwstat').isin([1,2] if db=='HRS' else [1])
    # 2015 CAPI uses 0 for the self route and 1 for proxy. Its generic value set
    # also lists an unobserved 2; the actual routing, not the unused label, decides.
    a['self']=(g('proxy').eq(0) if db=='CHARLS' else r('proxy').eq(0))
    if db=='MHAS':a['self'] &= g('tipent_12').isin([1,2])
    a['community']=g('verified_home').eq(1) if db=='MHAS' else (True if db=='LASI' else r('nhmliv').eq(0))
    a['year']=r({'ELSA':'iwindy','HRS':'iwendy'}.get(db,'iwy'))
    a['birth_year']=g('rabyear');a['age_dob_delta']=(a.year-a.birth_year-a.age).abs()
    a['age_conflicting']=a.age_dob_delta.gt(2)
    a['age_as_supplied']=a.age;a['age_qc']='dated index age'
    conflict=a.age_conflicting
    if db in ('HRS','MHAS','ELSA'):
        k={'HRS':'PA019','MHAS':'a2b_12','ELSA':'indager'}[db]
        native=pick(g(k),18,114);use=conflict&native.notna()
        a.loc[use,'age']=native[use];a.loc[use,'age_qc']='native interview age at index'
        covered=use.copy()
        if db=='ELSA':
            cens=conflict&g('indager').eq(-7)
            a.loc[cens,'age']=a.loc[cens,'age'].clip(lower=90);a.loc[cens,'age_qc']='official 90+ age top code';covered|=cens
        if db=='MHAS':
            born=pick(g('a2a2_3_12'),1880,2000).fillna(pick(g('aa2_3_12'),1880,2000))
            agree=conflict&~covered&(a.year-born-a.age).abs().le(1)
            a.loc[agree,'age_qc']='current-wave birth year corroborates interview age';covered|=agree
        a.loc[conflict&~covered,'age']=np.nan;a.loc[conflict&~covered,'age_qc']='discordant age not independently resolved'
    # >=115 is reviewed, not a statistical trimming rule. Keep a corroborated extreme.
    plausible=a.age.lt(115)|(a.age_dob_delta.le(1)&a.age.le(125))
    a['eligible']=a.interview & a.self & a.community & a.age.ge(45)&plausible
    a['country']=g('country') if db=='SHARE' else db
    a['language']=pd.Series(pd.NA,index=a.index,dtype='string')
    lk={'SHARE':p+'lang_s','LASI':p+'lang_l'}.get(db)
    if lk:a['language']=g(lk).map({int(k):v.split('.',1)[-1].strip() for k,v in vl(fid,lk).items() if str(k).isdigit()})
    if db=='HRS':a['language']=g('PA012').map({1:'English',2:'Spanish'})
    a['weight']=r('scwtresp' if db=='HRS' else 'wtresp')
    if db=='ELSA':a['weight']=g('w6scwt')
    a['age_bin']=pd.cut(a.age,[45,50,55,65,75,np.inf],right=False,labels=['45-49','50-54','55-64','65-74','75+'])
    a['date180']='same scheduled wave; exact span unavailable'
    if db=='ELSA':
        start=pd.to_datetime(dict(year=r('iwindy'),month=r('iwindm'),day=1),errors='coerce')
        stop=pd.to_datetime(dict(year=r('iwnrsy'),month=r('iwnrsm'),day=1),errors='coerce')
        hi=pd.concat([((stop+pd.offsets.MonthEnd(0))-start).dt.days,((start+pd.offsets.MonthEnd(0))-stop).dt.days],axis=1).max(axis=1)
        lo=pd.concat([(stop-(start+pd.offsets.MonthEnd(0))).dt.days,(start-(stop+pd.offsets.MonthEnd(0))).dt.days],axis=1).max(axis=1).clip(lower=0)
        a.loc[hi.le(180),'date180']='core/nurse definitely <=180d; questionnaire return not dated'
        a.loc[lo.gt(180),'date180']='core/nurse definitely >180d; questionnaire return not dated'
        a.loc[lo.le(180)&hi.gt(180),'date180']='180d unresolved within month intervals'
    a['sample_role']='not identified from person-level frame flag'
    if db=='ELSA':
        rr=g('finstatw6').map({int(k):v.split('.',1)[-1] for k,v in vl(nat,'finstatw6').items() if k.isdigit()})
        a['sample_role']=np.select([rr.str.endswith('CM',na=False).astype(bool),rr.str.contains('YP|OP|NP|CP',na=False).astype(bool)],['core member','partner'],default='other/unknown')
    a['modality']={'CHARLS':'interviewer','SHARE':'interviewer','ELSA':'self-completion','HRS':'leave-behind','LASI':'interviewer','MHAS':'interviewer'}[db]
    a['nonmental']=x.iloc[:,:24].sum(1,min_count=22)/x.iloc[:,:24].notna().sum(1)
    chronic=x['hypertension diabetes cancer lung heart stroke arthritis'.split()]
    a['multiple_conditions']=np.where(chronic.sum(axis=1)>=2,1,np.where(chronic.sum(axis=1)+chronic.isna().sum(axis=1)<2,0,np.nan))
    a['missing_pattern']=x.isna().apply(lambda row:'|'.join(x.columns[row.to_numpy()]),axis=1)
    for s in ss:
        norm={}
        for k in s['items']:
            v=g(k).where(g(k).isin(range(1,s['K']+1)));a[k]=(s['K']-v if k in s['reverse'] else v-1)
            norm[k]=reason(d[k],v.notna(),nat,k)
        valid=a[s['items']].notna().any(axis=1);m=np.column_stack(list(norm.values()))
        offer=valid|np.isin(m,[KIND['unknown'],KIND['refusal'],KIND['ordinary_item_blank']]).any(axis=1)
        if db=='HRS':offer &= r('lbcomp').eq(1)&r('scproxy').eq(0)
        for j,k in enumerate(s['items']):
            rr=m[:,j].copy();rr[d[k].isna()&offer]=KIND['ordinary_item_blank']
            rr[d['row_'+nat].isna()]=KIND['missing_source_row']
            a['m_'+k]=rr
        # A block with no valid response cannot yield a personal trait. Source-
        # coded individual skips are not an invitation to hot-deck the skip.
        bad_route=np.isin(m,[KIND[x] for x in ('skip','not_applicable','not_administered','proxy','technical','illegal_value')]).any(axis=1)
        a['offered_'+s['family']]=offer
        a['form_'+s['family']]=offer&valid&~bad_route
    a['n_forms']=a.filter(like='form_').sum(axis=1)
    a['n_answers']=a[aitems].notna().sum(axis=1)
    a['joint']=a.eligible & a.fi.notna() & a.n_forms.gt(0)
    return a,x,d
