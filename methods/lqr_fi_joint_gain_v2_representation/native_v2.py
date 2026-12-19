"""Narrow, label-free item/time reader. No FI, disease, or outcome columns are read."""
from functools import lru_cache
import numpy as np
import pandas as pd
from forms_v2 import HARM,INDEX,KEY,ncat

def recode(x,layout,reverse):
    k=2 if layout in ('yes15','yes12','yes01','freq4binary') else 3 if layout.startswith('sw') else 4
    vals={'yes15':{1:1,5:0},'yes12':{1:1,2:0},'yes01':{0:0,1:1},'freq4binary':{1:0,2:0,3:1,4:1},'sw7up':{1:0,2:0,3:0,4:1,5:2,6:2,7:2},'sw7down':{1:2,2:2,3:2,4:1,5:0,6:0,7:0},'sw3down':{1:2,2:1,3:0},'ord4':{1:0,2:1,3:2,4:3}}[layout]
    a=np.full(x.shape,np.nan)
    for key,v in vals.items():a[x==key]=v
    if reverse:a[:,list(reverse)]=k-1-a[:,list(reverse)]
    return a

class Reader:
    def __init__(self,db):
        from cohort_data import idstr,meta,num,load_table
        self.db=db;self.key=KEY[db];self.idstr=idstr;self.meta=meta;self.num=num
        p=HARM[db];needed=[self.key];self.clocks={}
        for w in (INDEX[db],INDEX[db]-1,INDEX[db]-2):
            y,m={'ELSA':('iwindy','iwindm'),'HRS':('iwendy','iwendm')}.get(db,('iwy','iwm'))
            cols=['r'+str(w)+j for j in [y,m,'iwstat']+(['proxy'] if db!='CHARLS' else [])+(['lbcomp'] if db=='HRS' else [])]
            needed+=cols;self.clocks[w]=cols
        if db=='CHARLS':needed.append('ID_w1')
        if db=='MHAS':needed+=['unhhid','np']
        self.wide=load_table(p,list(dict.fromkeys(needed)))
        self.wide.index=self.pid(self.wide[self.key])
        if not self.wide.index.is_unique or self.wide.index.hasnans:raise ValueError('Non-unique harmonized personal key')
        if db=='HRS':
            pf=['r'+str(w)+'scproxy' for w in self.clocks]
            a=load_table('F12621',[self.key,*pf]);a.index=self.pid(a[self.key])
            self.wide=self.wide.join(a[pf],validate='one_to_one')
        self.lookup=None
        if db=='CHARLS':
            a=idstr(self.wide['ID_w1']);a=a[a.str.fullmatch('[0-9]{11}',na=False)];self.lookup=pd.Series(a.index,index=a);self.unique_lookup()
        if db=='MHAS':
            a=self.wide.dropna(subset=['unhhid','np']);self.lookup=pd.Series(a.index,index=self.mxkey(a,'unhhid'));self.unique_lookup()
    def unique_lookup(self):
        if not self.lookup.index.is_unique:raise ValueError('ambiguous official crosswalk')
    def pid(self,col):return pd.Index(self.db+':'+self.idstr(col),name='person')
    def mxkey(self,a,hh):
        return pd.MultiIndex.from_arrays([self.idstr(self.num(a[hh])),self.idstr(self.num(a.np))])
    def time(self,w):
        c=self.clocks[w];a=self.wide;year=self.num(a[c[0]]);month=self.num(a[c[1]])
        # Vendor missing/invalid, household non-interview and deceased do not supply a clock.
        return (12*year+month).where(year.between(1980,2030)&month.between(1,12)&self.num(a[c[2]]).isin([1,2] if self.db=='HRS' else [1]))
    @lru_cache(None)
    def table(self,fid,cols):
        from missing_types import with_native_tags
        return with_native_tags(fid,list(cols))
    def get(self,s):
        from missing_types import reason,KIND
        db,w,f,b=s['db'],s['w'],s['f'],s['b'];key=self.key;fs=list(s['items'])
        keys=[key] if key in self.meta(f) else (['HHID','PN'] if db=='HRS' else ['cunicah','np'])
        extra=([s['gate']] if s['gate'] else [])+(['proxy' if w in (1,3) else 'db032'] if db=='CHARLS' else [])
        a=self.table(f,tuple(dict.fromkeys(keys+fs+extra))).copy()
        if db=='CHARLS' and w==1:
            a.index=pd.Index(self.idstr(a[key]).map(self.lookup),name='person')
        elif db=='HRS' and key not in a:a.index=self.pid(self.num(a.HHID)*1000+self.num(a.PN))
        elif db=='MHAS' and key not in a:a.index=pd.Index(self.lookup.reindex(self.mxkey(a,'cunicah')).to_numpy(),name='person')
        else:a.index=self.pid(a[key])
        a=a.loc[a.index.notna()]
        if not a.index.is_unique:raise ValueError('duplicate native keys '+f)
        clocks=self.time(w).reindex(a.index);active=clocks.notna()
        if db=='CHARLS':
            if w==2:active &= self.num(a.db032).eq(1) # no assistance; do not treat proxy/unknown as self
            else:active &= self.num(a.proxy).eq(0) # observed CAPI self route in these releases
        else:active &= self.num(self.wide['r'+str(w)+'proxy']).reindex(a.index).eq(0)
        if db=='HRS' and s['mode']=='leave-behind':
            active &= self.num(self.wide['r'+str(w)+'lbcomp']).reindex(a.index).eq(1)&self.num(self.wide['r'+str(w)+'scproxy']).reindex(a.index).eq(0)
        if s['gate']:active &=self.num(a[s['gate']]).eq(1)
        raw=a[fs].apply(self.num).to_numpy(float);x=recode(raw,s['layout'],s['reverse']);valid=np.isfinite(x)
        # At least one actual answer demonstrates administration. Do not count a structural skip or an unknown special code as ordinary omission.
        rs=np.stack([reason(a[k],pd.Series(valid[:,i],index=a.index),f,k,offered=pd.Series(valid.any(1),index=a.index)) for i,k in enumerate(fs)],axis=1)
        if db=='HRS' and s['layout']=='yes15':
            rs[raw==8]=KIND['unknown'];rs[raw==9]=KIND['refusal']
        ok=np.isin(rs,[KIND[t] for t in ('observed','unknown','refusal','ordinary_item_blank')]).all(1)
        mask=active.to_numpy(bool)&valid.any(1)&ok
        return pd.DataFrame(x[mask],index=a.index[mask],columns=range(len(fs)))

def paired_clock(prior,now):return (now-prior).where(now.notna()&prior.notna()&(now>prior))
