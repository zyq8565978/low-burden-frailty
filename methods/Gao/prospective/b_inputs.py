"""Two dated questionnaire waves. No FI value, stage or prediction enters these feature constructors."""
from types import FunctionType
import numpy as np
import pandas as pd
from charls_frame import cd, by_id, CORE, MAP, early_diseases, only_known
from overseas_frame import frame, take, D, SUFFIX, HARM, EARLY, LATE
from bindings import scales
from measurement import reference_role
from lqr import Battery
from missing_types import KIND
from native_v2 import Reader, paired_clock
from forms_v2 import forms,ncat
from represent_v2 import bat,apply_bat,latest_values,nanmedian,MET

KEYS=['person','family']
def check(ok,msg):
    if not ok:raise ValueError(msg)

def blind_wave(db):
    b=cd.build;fn=FunctionType(b.__code__,dict(b.__globals__,score=only_known),b.__name__,b.__defaults__,b.__closure__)
    a,x,_=fn(db,tagged=True);check(a.fi.isna().all() and 'stage' not in a and a.person.is_unique,'endpoint visible in feature construction')
    x.index=pd.Index(a.person,name='person');return a.set_index('person',verify_integrity=True),x

def valid_hh(s):return s.notna() & ~s.astype('string').str.fullmatch(r'|-[0-9]+',na=False)

def observed_hh(db,s):return (db+':'+cd.idstr(s)).where(valid_hh(cd.idstr(s)))

def battery_scores(raw,allow,specs,refs,people):
    out={}
    for s in specs:
        f=s['family'];x=raw[f];r=x.loc[x.index.isin(refs)];t=x.loc[x.index.isin(people)]
        if t.empty:continue
        check(len(r.dropna())>=30 and r.index.intersection(t.index).empty,'independent measurement reference insufficient or overlapping')
        m=Battery().fit(r.to_numpy(float),s['K'],r.index.to_numpy(),allow[f].loc[r.index].to_numpy(bool));parts=[]
        for p in range(0,len(t),1500):
            v=t.iloc[p:p+1500];ar=v.to_numpy(float);a,b=m.transform(ar,v.index.to_numpy(),allow[f].loc[v.index].to_numpy(bool));seen=np.isfinite(ar)
            check(not np.isinf(a).any() and np.array_equal(ar[seen],b[seen]),'measurement changed observed answers')
            parts.append(pd.DataFrame(a,index=v.index,columns=MET))
        out[f]=pd.concat(parts)
    return out

def frozen_forms(a,db):
    ss=scales(db);raw={};ok={}
    for s in ss:
        f=s['family'];a0=a[a['form_'+f].eq(True)];raw[f]=a0[s['items']];ok[f]=pd.Series(np.isin(a0[['m_'+k for k in s['items']]], [KIND[k] for k in ('observed','ordinary_item_blank','unknown','refusal')]).all(1),index=a0.index)
    return ss,raw,ok

def history(db,reader,specs,w,refs,ids,times):
    blocks={};gaps={};ans={};ids=pd.Index(ids,name='person')
    for cur in (s for s in specs if s['w']==w):
        past=sorted([s for s in specs if s['w']<w and s['b']==cur['b']],key=lambda s:-s['w'])
        if not past:continue
        x=reader.get(cur);rr=x[x.index.isin(refs)];obj,_=bat(rr,ncat(cur));now=apply_bat(obj,x,ids);items=[]
        for prev in past:
            check(prev['layout']==cur['layout'] or (db=='MHAS' and {prev['layout'],cur['layout']}=={'yes12','yes01'}),'changed historical scale')
            dt=paired_clock(times[prev['w']],times[w]);upper={'ELSA':{4:2010*12+8,5:2012*12+10},'HRS':{11:2013*12+4,12:2015*12+4}}.get(db,{}).get(prev['w'])
            if upper is not None and prev['mode'] in ('self-completion','leave-behind'):dt=dt.where(times[w]>upper)
            items.append((apply_bat(obj,reader.get(prev),ids),dt))
        # latest_values uses the most recent scorable whole block in chronological order.
        b=cur['b'];pa,_,_,gap,_=latest_values(now,items,None);blocks[b]=pa;gaps[b]=gap
        for j,k in enumerate(MET):ans['hx_'+b+'_'+k]=pa[:,j]
    if gaps:
        for j in (0,3,4,6):ans['hx_shared_'+MET[j]]=nanmedian(np.stack([a[:,j] for a in blocks.values()]),axis=0)
        g=np.stack(list(gaps.values()));check((g[np.isfinite(g)]>0).all(),'nonprior history');ans['hx_gap_months']=nanmedian(g,axis=0);ans['hx_available']=np.isfinite(g).any(0).astype(float)
    else:ans.update(hx_gap_months=np.full(len(ids),np.nan),hx_available=np.zeros(len(ids)))
    return pd.DataFrame(ans,index=ids)

def assemble(db,z):
    # Pair-specific target; first derive t0 eligibility and t1 ascertainment, then require comparable forms.
    good=z['inc'] & z['dated'] & z['known'].ge(27) & z['self1'];idx=good.index
    for s in ('0','1'):
        hh=z['hh'+s].reindex(idx);native=z['native'+s].reindex(idx);ref=z['refs'+s];native_ref=set(z['native'+s].reindex(ref).dropna())
        good &= hh.notna() & native.notna() & ~reference_role(hh) & ~native.isin(native_ref) & ~idx.isin(ref)
    people=idx[good];early=[];late=[];flow=[]
    for s,out in [('0',early),('1',late)]:
        ww=z['w'+s];current=battery_scores(z['raw'+s],z['allow'+s],z['spec'+s],z['refs'+s],people)
        hx=history(db,z['reader'],z['history_specs'],ww,z['refs'+s],people,z['times']);ph=z['b'+s].join(hx,how='left',validate='one_to_one')
        for fam,v in current.items():
            q=v.join(ph,how='left',validate='one_to_one').rename_axis('person').reset_index();q['family']=fam;out.append(q)
    check(early and late,'no dated scorable questionnaire');e,l=[pd.concat(x,ignore_index=True).set_index(KEYS,verify_integrity=True) for x in (early,late)]
    keys=e.index.intersection(l.index).sort_values();e,l=e.loc[keys].reset_index(),l.loc[keys].reset_index();ids=pd.Index(e.person.unique(),name='person');check(len(ids)>0,'no matched people')
    for q in (e,l):q['db']=db
    hh=pd.DataFrame(dict(hh0=z['native0'].reindex(ids),hh1=z['native1'].reindex(ids)),index=ids).reset_index();check(hh.notna().all().all(),'unknown paired household')
    dx=z['items1'].loc[ids];check(dx.notna().sum(1).ge(27).all(),'paired FI denominator');return e,l,hh,dx.reset_index(),int(good.sum())

def demographics0(db,q):
    a=q['base'];p=pd.DataFrame(index=a.index);p['language']=pd.Series(pd.NA,index=a.index,dtype='string')
    if db=='CHARLS':
        p['age']=a.r2agey;p['sex']=by_id('F08831',['xrgender']).xrgender.where(lambda v:v.isin([1,2]));ed=by_id('F08826',['zbd001','bd001','bd001_w2_1','bd001_w2_3','bd001_w2_4']);old=ed.zbd001.where(ed.bd001_w2_1.eq(1)).combine_first(ed.bd001_w2_3.where(ed.bd001_w2_1.eq(2)))
        v=ed.bd001_w2_4.where(ed.bd001_w2_4.between(1,11)).combine_first(old.where(ed.bd001_w2_4.eq(12))).combine_first(ed.bd001.where(ed.bd001.between(1,11)));p['education']=v.map({**dict.fromkeys(range(1,6),1),6:2,7:2,8:3,9:3,10:3,11:3})
    elif db=='HRS':
        pre=take(db,'F11001',['NX060_R']);d=take(db,'F10974',['NB014','NB015','NB016','NB017M']);p['age']=a.r11agey_b;p['sex']=pre.NX060_R.where(lambda v:v.isin([1,2]));p['language']=take(db,'F10973',['NA012']).NA012.map({1:'English',2:'Spanish'})
        # RAND's high category is college graduate: do not classify an associate degree or years alone as a bachelor's.
        degree=d.NB017M;edu=pd.Series(np.nan,index=d.index);edu.loc[d.NB015.isin([1,2])]=2;edu.loc[d.NB015.eq(5)]=1;edu.loc[d.NB016.eq(5)&d.NB014.between(13,17)]=2
        p['education']=edu.mask(d.NB016.eq(1)&degree.isin([2,3]),3).mask(d.NB016.eq(1)&degree.eq(1),2)
    elif db=='ELSA':
        p['age']=a.r5agey;p['sex']=take(db,'F09165',['indsex']).indsex.where(lambda v:v.isin([1,2]));p['education']=take(db,'F09167',['edqual']).edqual.map({1:3,2:3,3:2,4:1,5:1,7:1})
    else:
        p['age']=a.r5agey;p['sex']=take(db,'F13359',['gender']).gender.where(lambda v:v.isin([1,2]));p['education']=take(db,'F13372',['isced1997_r']).isced1997_r.map({0:1,1:1,2:1,3:2,4:2,5:3,6:3});p['language']=take(db,HARM[db],['r5lang_s']).r5lang_s.map({int(k):v.split('.',1)[-1].strip() for k,v in cd.vl(HARM[db],'r5lang_s').items() if k.isdigit() and int(k)>0})
    return p.join(q['dis'][D],validate='one_to_one')

def direct(db):
    from overseas_frame import original_raw
    from paired_sample import early_china
    cd.isolate();r=Reader(db);a1,items=blind_wave(db);w0=EARLY.get(db,2);w1=LATE.get(db,3);a1=a1.copy();s1,x1,o1=frozen_forms(a1,db);spec=[s for s in forms() if s['db']==db];times={i:r.time(i) for i in r.clocks}
    if db=='CHARLS':
        inc,a,_,ds=early_china(baseline_only=True);ds.columns=D;n=by_id('F08831',['db032','householdID']);off=a.r2iwstat.eq(1)&n.db032.reindex(a.index).eq(1)&times[2].reindex(a.index).notna();ss,x0,o0=original_raw(db,2,off,True);hh0=observed_hh(db,a.hhid);nat0=observed_hh(db,n.householdID);nat1=observed_hh(db,by_id('F08868',['householdID']).householdID);q=dict(base=a,dis=ds);ref0=off & a.r2agey.between(50,114)
        d3=by_id('F08868',['xrtype','zda008_1_','zda008_5_',*[v+str(i)+'_' for v in ('da007_','zda007_','da007_w2_1_','da007_w2_2_') for i in CORE]])
        k3=['r3'+MAP[i] for i in CORE];harm=by_id('F08915',k3+[k[:-1]+'f' for k in k3]);harm.columns=[k.replace('r3','r2',1) for k in harm.columns];d1=early_diseases(d3,harm);d1.columns=D
    else:
        q=frame(db,baseline_only=True);inc=q['inc'];ss=q['specs'];x0=q['raw'];o0=q['donor_ok'];hh0=observed_hh(db,q['base'][q['hh']]);nat0=hh0;nat1=a1.household.where(a1.household_observed);ref0=q['measurement_reference_eligibility']
        if db=='HRS':
            f='F11762';ks=['PC'+k for k in ('005','010','018','030','036','053','070')];check(all(k in cd.meta(f) for k in ks),'native HRS W13 disease dictionary');v=take(db,f,ks);d1=pd.DataFrame({nm:v[k].map({1:1.,3:1.,4:0.,5:0.,**({2:1.} if nm=='stroke' else {})}) for nm,k in zip(D,ks)},index=v.index)
        else:
            cols=['r6'+k for k in SUFFIX];fs=['r6'+k for k in 'hibpf diabf cancrf lungf heartf strokf arthrf'.split()];v=take(db,HARM[db],cols+(fs if db=='ELSA' else []));d1=v[cols].apply(cd.num);d1=d1.where(d1.isin([0,1]));d1.columns=D
            if db=='ELSA':
                for nm,f in zip(D,fs):
                    fl=cd.num(v[f]);x=d1[nm];d1[nm]=x.where(fl.isin([0,2,3,4])).mask(fl.eq(6)&x.eq(0),1.).mask(fl.eq(5)&x.eq(1),0.)
    hb1=a1.household.where(a1.household_observed);rr0=hh0.index[ref0.reindex(hh0.index).fillna(False)&hh0.notna()&reference_role(hh0)];rr1=a1.index[a1.age.ge(50)&a1.self&hb1.notna()&reference_role(hb1)]
    ix=inc.index;dt=times[w1].reindex(ix);dated=dt.gt(times[w0].reindex(ix)) & a1.interview.reindex(ix).eq(True);ub={'HRS':2013*12+4,'ELSA':2012*12+10}.get(db)
    if ub:dated &= dt.gt(ub)
    return assemble(db,dict(inc=inc,dated=dated,known=a1.known.reindex(ix),self1=a1.self.reindex(ix).eq(True),hh0=hh0,hh1=hb1,native0=nat0,native1=nat1,refs0=rr0,refs1=rr1,w0=w0,w1=w1,spec0=ss,raw0=x0,allow0=o0,spec1=s1,raw1=x1,allow1=o1,b0=demographics0(db,q),b1=a1[['age','sex','education','language']].join(d1),reader=r,history_specs=spec,times=times,items1=items))
