"""Bounded frozen development; called in the licensed local researcher session only."""
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ANAMES=('HRS_web','HRS_can_drive','ELSA_web_use','ELSA_web_frequency')
def require(ok,msg):
    if not ok:raise ValueError(msg)

def activity(h,dev):
    from cohort_data import load_table,idstr
    from bindings import itemmap
    spec={'HRS':('F12621','hhidpn',['r13email','r13drive']),
          'ELSA':('F09171','idauniq',['scint'])}
    out=pd.DataFrame(np.nan,index=dev.index,columns=ANAMES);audit=[]
    for db,(fid,key,fields) in spec.items():
        require(all((fid,k) not in deps for k in fields for deps in itemmap(db).values()),'Direct FI overlap')
        d=load_table(fid,[key,*fields]);d.index=db+':'+idstr(d[key]);require(d.index.notna().all() and d.index.is_unique,'Activity key not unique')
        ii=dev.db.eq(db);p=dev.loc[ii,'person']
        require(p.isin(d.index).any(),'No linkage to the frozen people; unmatched records are never removed')
        z=d.reindex(p)
        if db=='HRS':
            arr=[pd.to_numeric(z[k],errors='raise').where(lambda a:a.isin([0,1])) for k in fields];names=ANAMES[:2]
        else:
            v=pd.to_numeric(z.scint,errors='raise').where(lambda a:a.isin(range(1,7)))
            arr=[(v<6).astype(float).where(v.notna()),v];names=ANAMES[2:]
        for k,a in zip(names,arr):
            out.loc[ii,k]=a.to_numpy(float,na_value=np.nan)
            for role in ('train','calibrate'):
                s=pd.DataFrame({'person':p.to_numpy(),'v':a.to_numpy(),'role':dev.loc[ii,'role'].to_numpy()})
                s=s[s.role.eq(role)].drop_duplicates('person')
                require(s.v.nunique()>=2,'No observed variation for a registered activity in '+db+' '+role)
                audit.append(dict(source=db,role=role,feature=k,eligible=len(s),observed=s.v.notna().sum()))
    return out,audit

def permute(dev,A,seed):
    anchor=pd.concat([dev[['db','person','role']],A],axis=1).drop_duplicates().set_index('person',verify_integrity=True)
    cols=list(ANAMES);old=anchor[cols].copy()
    masks=old.notna().to_numpy() @ (2**np.arange(len(cols)))
    rng=np.random.default_rng(seed)
    for (db,role,mask),g in anchor.groupby(['db','role',masks],sort=True):
        if mask:
            ids=sorted(g.index); idx=rng.permutation(len(ids))
            anchor.loc[ids,cols]=old.loc[ids].to_numpy()[idx]
    res=anchor.loc[dev.person,cols].set_axis(dev.index)
    require(np.array_equal(A.isna(),res.isna()),'Negative control moved missingness')
    return res

def four_trees(h,tr,ca,ch,y,cy,checkpoint):
    specs={}; folds=[]
    for info in ('BD','BDR'):
        for alg in ('LightGBM','XGBoost'):
            grid=h.params()[alg];scores=[]
            for i,kw in enumerate(grid):
                ab=[]
                for db in h.DEVS:
                    tag=f'cv_{alg}_{info}_{i}_{db}'
                    def one():
                        t=tr[tr.db.ne(db)];v=tr[tr.db.eq(db)]
                        require(set(t.person).isdisjoint(v.person) and set(t.household).isdisjoint(v.household),'Development fold overlap')
                        (x,xv),c,_=h.matrices(t,[v],info,False)
                        m=h.model(alg,kw,c);m.fit(x,t.person.map(y).astype(int))
                        p=h.means(v,h.predict(m,xv,False)).p2; yy=y.loc[p.index].eq(2).to_numpy(int)
                        return dict(auc=float(roc_auc_score(yy,p)),brier=float(np.mean((yy-p)**2)),params=kw)
                    v=checkpoint(tag,one);folds.append(dict(algorithm=alg,info=info,fold=db,candidate=i+1,**v))
                    ab.append((v['auc'],v['brier']))
                a,b=np.mean(ab,axis=0);scores.append(dict(params=kw,auc=a,brier=b))
            specs[alg+'_'+info]=(alg,info,h.winner(scores)['params'],None)
    return specs,folds

def fit(h,alg,info,kw,A,tr,ca,ch,y,cy):
    from core41 import factory
    tab=alg=='TabPFN';(xt,xc,xe),cats,prep=h.matrices(tr,[ca,ch],info,tab)
    if A is not None:
        at,ac=A
        require(len(at)==len(tr) and len(ac)==len(ca),'Activity alignment')
        xt=np.c_[xt,at];xc=np.c_[xc,ac];xe=np.c_[xe,np.full((len(xe),len(ANAMES)),np.nan)]
    m=factory(kw,cats) if tab else h.model(alg,kw,cats)
    m.fit(xt,tr.person.map(y).astype(int));q=h.predict(m,np.concatenate([xc,xe]),tab)
    qc=h.means(ca,q[:len(ca)]);qe=h.means(ch,q[len(ca):]);a=h.calibrator(qc,cy)
    old=ch.drop_duplicates('person').set_index('person').loc[qe.index,['household','db','MM7_scope_reviewed','MM12']]
    return old.join(qe.add_prefix('raw_')).join(pd.DataFrame(h.cal_apply(qe,a),columns=h.P,index=qe.index)).reset_index()

def stable_ids(ids,tag):
    return sorted(set(ids),key=lambda v:hashlib.sha256(('LQR-evidence|13|'+tag+'|'+str(v)).encode()).digest())
