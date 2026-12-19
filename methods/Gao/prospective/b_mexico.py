"""2012→2015; called only from the operator session with inherited 2015 native-product scope."""
def prepare(scope):
    if scope is not True:raise PermissionError('The earlier operator scope does not cover the native 2015 product')
    from b_inputs import pd,np,cd,check,blind_wave,frozen_forms,observed_hh,reference_role,assemble,D,Reader,forms
    from bindings import itemmap
    from measurement import ITEMS
    from missing_types import with_native_tags,reason,KIND
    a,_=blind_wave('MHAS');ss,x0,o0=frozen_forms(a,'MHAS');p='F12859';mp=itemmap('MHAS');r=Reader('MHAS')
    suffix=['hibpe','diabe','cancre','respe','hrtatte','stroke','arthre'];cols=['unhhidnp','unhhid','np','h3hhid','h4hhid']
    for w in (1,2,3,4):cols+=['r'+str(w)+'iwf']
    for w in (3,4):cols+=['r'+str(w)+k for k in ['iwstat','proxy','iwy','iwm','agey',*suffix]]
    for name,dep in mp.items():
        if name in ('heart','bmi'):continue
        for _,k in dep:
            cols+=['r4'+k[2:]]
            if name in ('immediate','delayed','date'):cols+=['r4f'+k[2:]]
    check('r4mbmi' not in cd.meta(p),'measured BMI now available: recheck 2015 release')
    wide=cd.load_table(p,list(dict.fromkeys(cols)));wide.index=r.pid(wide.unhhidnp);check(wide.index.is_unique and set(wide.index)==set(a.index),'MHAS roster mismatch');wide=wide.reindex(a.index)
    def raw(w,fields):
        yr={3:'12',4:'15'}[w];fid={3:'F13055',4:'F13117'}[w];d=with_native_tags(fid,list(dict.fromkeys(['cunicah','np',*fields])))
        keys=r.mxkey(d,'cunicah');check(keys.is_unique and keys.isin(r.lookup.index).all(),'MHAS native key does not match official linkage')
        d.index=pd.Index(r.lookup.reindex(keys).to_numpy(),name='person');return d.reindex(a.index)
    old=raw(3,['a1_12','aa4a1_12']);s1=[dict(s,items=[k.replace('_12','_15') for k in s['items']],reverse=[k.replace('_12','_15') for k in s['reverse']]) for s in ss]
    late=raw(4,['a1_15','aa4a1_15','a2b_15','tipent_15','c22a_15',*[k for s in s1 for k in s['items']]])
    def clock(w):
        u='r'+str(w);y=cd.num(wide[u+'iwy']);m=cd.num(wide[u+'iwm']);return (12*y+m).where(y.between(1990,2030)&m.between(1,12)&wide[u+'iwf'].eq(0)&wide[u+'iwstat'].eq(1))
    oldclock=r.time;tm={w:oldclock(w).where(wide['r'+str(w)+'iwf'].eq(0)) for w in (1,2)};tm.update({w:clock(w) for w in (3,4)})
    r.wide['r4proxy']=wide.r4proxy.reindex(r.wide.index);r.time=lambda w:tm[w]
    spec=[s for s in forms() if s['db']=='MHAS'];spec+= [dict(s,w=4,f='F13117',items=tuple(k.replace('_12','_15') for k in s['items'])) for s in spec if s['w']==3]
    for s in spec:
        if s['w']==4:check(all(k in cd.meta('F13117') for k in s['items']),'missing 2015 dated repeated block')
    part=late.tipent_15.isin([1,2]) & wide.r4proxy.eq(0)&tm[4].notna();x1={};o1={}
    for s in s1:
        f=s['family'];ks=s['items'];v=late[ks].apply(cd.num);v=v.where(v.isin(range(1,s['K']+1)));off=v.notna().any(axis=1)
        tags=np.column_stack([reason(late[k],v[k].notna(),'F13117',k,off) for k in ks]);permitted=np.isin(tags,[KIND[k] for k in ('observed','ordinary_item_blank','unknown','refusal')]).all(1)
        valid=part&off&~np.isin(tags,[KIND[k] for k in ('skip','not_applicable','not_administered','proxy','technical','illegal_value')]).any(1);v=v-1;v[s['reverse']]=s['K']-1-v[s['reverse']];x1[f]=v[valid];o1[f]=pd.Series(permitted,index=v.index)[valid]
    x=pd.DataFrame(index=a.index)
    for name,deps in mp.items():
        if name=='bmi':x[name]=np.nan;continue
        if name=='heart':x[name]=cd.num(late.c22a_15).map({1:1.,2:0.});continue
        vals=[]
        for _,k in deps:
            v=cd.num(wide['r4'+k[2:]])
            if name in ('date','immediate','delayed'):v=v.where(wide['r4f'+k[2:]].eq(0))
            vals.append(v)
        v=vals[0]
        if name=='srh':x[name]=(v.where(v.between(1,5))-1)/4
        elif name in ('immediate','delayed'):x[name]=1-v.where(v.between(0,8))/8
        elif name=='date':x[name]=1-pd.concat([k.where(k.isin([0,1])) for k in vals],axis=1).sum(axis=1,min_count=len(vals))/len(vals)
        else:x[name]=v.where(v.isin([0,1]))
    check(list(x)==ITEMS,'unexpected MHAS FI definition');hh0=observed_hh('MHAS',wide.h3hhid);hh1=observed_hh('MHAS',wide.h4hhid)
    # In an earlier visit, never reuse lifetime education updated at a future wave.
    edmap={0:1.,1:1.,2:1.,4:2.,6:3.,7:3.};ed0=cd.num(old.aa4a1_12).map(edmap);ed1=cd.num(late.aa4a1_15).map(edmap)
    ed1=ed1.where(late.aa4a1_15.notna(),ed0);b0=pd.DataFrame(dict(age=a.age,sex=cd.num(old.a1_12).where(old.a1_12.isin([1,2])),education=ed0,language=pd.Series(pd.NA,index=a.index,dtype='string')))
    age=cd.num(late.a2b_15).where(lambda v:v.between(18,114)).combine_first(cd.num(wide.r4agey).where(lambda v:v.between(18,114)))
    b1=pd.DataFrame(dict(age=age,sex=cd.num(late.a1_15).where(late.a1_15.isin([1,2])).combine_first(b0.sex),education=ed1,language=b0.language))
    for w,b in [(3,b0),(4,b1)]:
        for n,k in zip(D,suffix):b[n]=cd.num(wide['r'+str(w)+k]).where(lambda v:v.isin([0,1]))
    inc=a.interview&a.self&a.community&a.age.between(50,114)&tm[3].notna()&b0[D].eq(1).sum(1).ge(2)&a.n_forms.gt(0)
    rr0=a.index[a.self&a.age.ge(50)&tm[3].notna()&hh0.notna()&reference_role(hh0)];rr1=a.index[part&age.ge(50)&hh1.notna()&reference_role(hh1)]
    return assemble('MHAS',dict(inc=inc,dated=tm[4].gt(tm[3]),known=x.notna().sum(1),self1=part,hh0=hh0,hh1=hh1,native0=hh0,native1=hh1,refs0=rr0,refs1=rr1,w0=3,w1=4,spec0=ss,raw0=x0,allow0=o0,spec1=s1,raw1=x1,allow1=o1,b0=b0,b1=b1,reader=r,history_specs=spec,times=tm,items1=x))
