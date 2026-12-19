"""Observed baseline eligibility and later ascertainment, without classifying anyone's future frailty."""
from charls_frame import cd, pd, np, HERE, band, endpoint_availability, save_csv, scales
from forms_v2 import HARM,KEY
from native_v2 import Reader
from missing_types import with_native_tags, reason, KIND
import re, sys

EARLY={'HRS':11,'ELSA':5,'SHARE':5}
LATE={'HRS':13,'ELSA':6,'SHARE':6}
COUNTRIES={11,12,13,15,16,17,18,19,20,23,25,28,31,35,47}
D=['hypertension','diabetes','cancer','lung','heart','stroke','arthritis']
SUFFIX=['hibpe','diabe','cancre','lunge','hearte','stroke','arthre']
HRSQ={'002':'003','020':'021','021':'022','022':'023','027':'028','029':'030','031':'033','033':'035'}

def take(db,fid,fields,tagged=False):
    key=KEY[db]; columns=([key] if key in cd.meta(fid) else ['HHID','PN'])
    rr=(with_native_tags if tagged else cd.load_table)(fid,list(dict.fromkeys(columns+list(fields))))
    if key not in rr and db!='HRS':raise ValueError('Unverified source key')
    ids=cd.idstr(rr[key]) if key in rr else cd.idstr(cd.num(rr.HHID)*1000+cd.num(rr.PN))
    if ids.isna().any() or ids.eq('').any() or ids.duplicated().any():raise ValueError('Invalid person-link key: '+fid)
    rr.index=pd.Index(db+':'+ids,name='person');return rr

def original_specs(db,w):
    fid={'CHARLS':{2:'F08831',3:'F08868'},'ELSA':{5:'F09165',6:'F09171'},'SHARE':{5:'F13352',6:'F13386'},'HRS':{11:'F10992',12:'F11393',13:'F11779'}}[db][w]
    later={'CHARLS':'F08868','ELSA':'F09171','SHARE':'F13386','HRS':'F11779'}[db]
    def sig(t):return ' '.join(re.sub(r'[^A-Z0-9 ]','',re.sub(r'^Q[^. ]+[. ]+','',t.upper())).split())
    def key(k):return ('NLB'+HRSQ[k[3:6]]+k[6:]) if db=='HRS' and w==11 else ('O'+k[1:]) if db=='HRS' and w==12 else k
    forms=[]
    for s in scales(db):
        ks=[key(k) for k in s['items']]
        if not set(ks)<=set(cd.meta(fid)):raise ValueError('Original items absent: '+s['family'])
        if db=='HRS' and w==11 and any(sig(cd.meta(fid)[t][0])!=sig(cd.meta(later)[k][0]) for k,t in zip(s['items'],ks)):
            raise ValueError('Changed HRS item meaning: '+s['family'])
        forms.append(dict(s,items=ks,reverse=[key(k) for k in s['reverse']]))
    return fid,forms

def original_raw(db,w,allowed,need_allow=False):
    fid,ss=original_specs(db,w); fields=list(dict.fromkeys(k for s in ss for k in s['items']))
    d=take(db,fid,fields,True);out={};donor_ok={}
    for s in ss:
        fs=s['items']; k=s['K'];x=d[fs].apply(cd.num);v=x.where(x.isin(range(1,k+1)))
        valid=v.notna().any(axis=1); tags=np.column_stack([reason(d[c],v[c].notna(),fid,c,offered=valid) for c in fs]);good=valid & ~np.isin(tags,[KIND[q] for q in ('skip','not_applicable','not_administered','proxy','technical','illegal_value')]).any(1)
        good &= allowed.reindex(d.index).eq(True)
        v=v-1;v[s['reverse']]=k-1-v[s['reverse']];out[s['family']]=v.loc[good]
        if need_allow:donor_ok[s['family']]=pd.Series(np.isin(tags,[KIND[t] for t in ('observed','ordinary_item_blank','unknown','refusal')]).all(1),index=v.index).loc[good]
    return (ss,out,donor_ok) if need_allow else (ss,out)

def disease(db,w,idx):
    pre='r'+str(w)
    if db=='HRS':
        pref={11:'N',12:'O'}[w];fid={11:'F10975',12:'F11376'}[w];ks=[pref+'C'+s for s in ('005','010','018','030','036','053','070')]
        a=take(db,fid,ks).reindex(idx);o={}
        for k,n in zip(ks,D):
            coding={1:1.,3:1.,4:0.,5:0.};
            if n=='stroke':coding[2]=1.
            o[n]=cd.num(a[k]).map(coding)
        return pd.DataFrame(o,index=idx)
    if db=='ELSA':
        vs=[pre+s for s in SUFFIX];fs=[s[:-1]+'f' for s in vs];a=take(db,HARM[db],vs+fs).reindex(idx);o={}
        for n,v,f in zip(D,vs,fs):
            x=cd.num(a[v]);fl=cd.num(a[f]);x=x.where(x.isin([0,1]));o[n]=x.where(fl.isin([0,2,3])).mask(fl.eq(6)&x.eq(0),1.)
            # Flag 4 is a subsequent dispute corroborating an already-negative report at t0.
            o[n]=o[n].mask(fl.eq(4)&x.eq(0),0.)
        return pd.DataFrame(o,index=idx)
    # Harmonized SHARE F manual, Health pp. 215–217: first-ever and subsequent current
    # reports PLUS interval events feed forward. W5 was the last dispute wave; W6+
    # did not back-update these diagnoses. Do not treat raw PH006 nonselection as "never".
    if db!='SHARE' or w!=5:raise ValueError('As-of reconstruction verified only for SHARE W5')
    ks=[pre+s for s in SUFFIX];flags=['r5cancrf','r5heartf','r5strokf']
    h=take(db,HARM[db],ks+flags).reindex(idx)
    if h[flags].isin([5,6]).any().any():raise ValueError('Unexpected future-dispute code at W5; adjudicate before treating as baseline')
    d=h[ks].apply(cd.num);d=d.where(d.isin([0,1]));d.columns=D
    return d

def frame(db,w=None,baseline_only=False):
    if db not in EARLY:raise ValueError('This routine is not a protected-source reader')
    cd.isolate();w=EARLY[db] if w is None else w;r=Reader(db);p='r'+str(w);p1='r'+str(LATE[db]);age=p+('agey_b' if db=='HRS' else 'agey');hh={'HRS':'hhid','ELSA':'idahhw'+str(w),'SHARE':'hhid'+str(w)}[db]
    a=take(db,HARM[db],[age,p+'nhmliv',p+'proxy','ragender']+([] if db=='ELSA' else [hh])+(['country'] if db=='SHARE' else []));ix=a.index
    if db=='ELSA':a[hh]=take(db,'F09165',[hh])[hh].reindex(ix)
    stat=cd.num(r.wide[p+'iwstat']).reindex(ix);self0=cd.num(a[p+'proxy']).eq(0);wide_scope=pd.Series(True,index=ix)
    if db=='SHARE':wide_scope=cd.num(a.country).isin(COUNTRIES)
    early=r.time(w).reindex(ix);participated=stat.isin([1,2] if db=='HRS' else [1]) & wide_scope
    home=participated&self0&cd.num(a[p+'nhmliv']).eq(0)&cd.num(a[age]).between(50,114)&early.notna()
    offered=self0 & early.notna()
    if db=='HRS':offered &= cd.num(r.wide[p+'lbcomp']).reindex(ix).eq(1)&cd.num(r.wide[p+'scproxy']).reindex(ix).eq(0)
    if baseline_only:orig,raw,donor_ok=original_raw(db,w,offered,True)
    else:orig,raw=original_raw(db,w,offered)
    form=pd.Series(False,index=ix)
    for f in raw.values():form|=ix.isin(f.index)
    dis=disease(db,w,ix);mm=home & dis.eq(1).sum(axis=1).ge(2);inc=mm & form
    if baseline_only:return dict(base=a,early=early,offered=offered,inc=inc,dis=dis,raw=raw,specs=orig,hh=hh,donor_ok=donor_ok,measurement_reference_eligibility=participated&offered&cd.num(a[age]).between(50,114))
    late=r.time(LATE[db]).reindex(ix);av=endpoint_availability(db).reindex(ix);s1=cd.num(r.wide[p1+'iwstat']).reindex(ix)
    # End of the official fieldwork window is an upper bound on the early wave, not a person-level return date.
    # England uses the more conservative end of first public deposit month for W5 core + self-completion data.
    ub={'ELSA':2012*12+10,'HRS':(2013*12+4 if w==11 else 2015*12+4),'SHARE':None}[db]
    date_ok=late.gt(early) & (late.gt(ub) if ub is not None else True)
    interviewed=s1.isin([1,2] if db=='HRS' else [1]);ok=interviewed & date_ok & av.known.ge(27);dated=inc & ok
    dead=s1.isin([3,5,6] if db=='HRS' else [5,6]);alive=s1.eq(4)
    reason={'dated later visit; FI >=27 known':dated,'dated later visit; FI <27 known':inc&interviewed&date_ok&~av.known.ge(27),
            'later visit; time order not certifiable':inc&interviewed&~date_ok,'recorded dead before/as of later assessment':inc&dead,
            'alive at later wave, not interviewed':inc&alive,'other or unknown later status':inc&~(interviewed|dead|alive)}
    if not pd.DataFrame(reason).sum(axis=1).eq(inc.astype(int)).all():raise ValueError('Nonexhaustive follow-up')
    both=dated & av.self.eq(True) & av.n_forms.gt(0)
    flow={'interviewed at t0 within designated countries':participated,'age 50+ at t0; self, community, dated':home,'at least two confirmed diseases at t0':mm,'inception: t0 eligibility plus original questionnaire':inc,**reason,'also has an original self-reported later questionnaire (any family)':both}
    tab=[dict(source=db,t0=w,t1=LATE[db],stage=k,count_band=band(v.sum()),denominator='within designated countries; before reference and independent-role exclusions') for k,v in flow.items()]
    delta=(late-early)[dated];tim=dict(source=db,early_wave=w,later_wave=LATE[db],q25_months=delta.quantile(.25),median_months=delta.median(),q75_months=delta.quantile(.75),definition='individual core-interview month difference; not elapsed days since booklet return',time_bound=ub)
    return dict(tab=tab,tim=tim,base=a,homes=home,early=early,late=late,offered=offered,inc=inc,matched=both,date_ok=date_ok,fi_known=av.known.ge(27),dis=dis,raw=raw,specs=orig,hh=hh)

if __name__=='__main__':
    for s in sys.argv[1:]:
        a=frame(s);stem='SHARE_verified' if s=='SHARE' else s;save_csv(HERE/(stem+'_prospective_flow.csv'),a['tab']);save_csv(HERE/(stem+'_time.csv'),[a['tim']]);print(s,'completed; only grouped coverage, no FI labels or scores',flush=True)
