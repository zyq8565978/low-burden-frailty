"""Frozen G18 target B, per-call journal and individual SHAP for the independent 5070 run."""
import hashlib
import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import aggregate as agg
import four
import fastengine
import fastmath as m
from vault import need,Fault,encode,digest,key,prefix

WIDTH=128
SIZE=16
VERSION="G18-A4-BDR-5070-LOCAL-FULL-58-v1"
SOURCE_ORDER=tuple(four.SOURCES)
SEVEN=[agg.NAMES.index(i) for i in agg.SEVEN]

def population(q):
    need(set(q.db)==set(agg.FORMS) and set(SOURCE_ORDER)==set(agg.FORMS) and
         tuple(agg.NAMES[11:18])==agg.SEVEN and len(agg.NAMES)==58,"ROSTER_SCHEMA")
    ix=np.flatnonzero(q.split.isin(["test","China"]) & q.family.eq(q.db.map(agg.FORMS)))
    sub=q.iloc[ix]
    need(sub.person.notna().all() and sub.person.is_unique and sub.household.notna().all() and
         (sub.split.eq("China")==sub.db.eq("CHARLS")).all(),"ROSTER_ELIGIBILITY")
    order=fastengine.frozen_order(q,ix,agg.FORMS)
    need(np.array_equal(np.sort(np.concatenate(list(order.values()))),ix),"ROSTER_COVERAGE")
    return order

def array_id(x):
    a=np.ascontiguousarray(x)
    need(a.dtype.kind in "biuf","BAD_ARRAY_TYPE")
    h=hashlib.sha256(encode([a.dtype.str,a.shape]))
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()

def bind(release,runtime,order,xt,xq,y,cats):
    # Bind unrounded bytes, including their NaN representation, for the local resume only.
    return digest(encode([VERSION,release,runtime,
        [[s,array_id(order[s])] for s in SOURCE_ORDER],array_id(xt),array_id(xq),
        array_id(y),[int(i) for i in cats],agg.NAMES,WIDTH,SIZE,m.ADD,m.TOL]))

@dataclass(frozen=True)
class Block:
    db:str
    part:int
    rows:np.ndarray
    calls:int

def plan(q,x,bg,order,control):
    need(x.shape==(len(q),58) and bg.shape==(2,58) and x.dtype==bg.dtype and
         m.TOL==1e-4 and m.ADD==1e-8 and int(fastengine.CHUNK)==SIZE,"FROZEN_GEOMETRY")
    blocks=[]
    people=q.person.to_numpy()
    # Interleave sources, retaining the precise frozen order within each of the five.
    for start in range(0,max(map(len,order.values())),SIZE):
        for db in SOURCE_ORDER:
            control.check()
            ids=order[db][start:start+SIZE]
            if len(ids)==0:continue
            cost=m.work_rows(x[ids],people[ids],bg,np.arange(58),WIDTH,scheme="packed")
            need(cost["mask_states"]==4*59*len(ids),"PLAN_PATHS")
            blocks.append(Block(db,start//SIZE+1,ids,2*len(ids)+1+int(cost["native_calls"])))
    need(sum(len(b.rows) for b in blocks)==sum(map(len,order.values())),"PLAN_COUNT")
    return blocks

def probability(p,n):
    p=np.asarray(p,dtype=float)
    need(p.shape==(n,3) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and
         np.allclose(p.sum(1),1,atol=1.e-5,rtol=0),"CLASS_PROBABILITY")
    return p

def native(x,idx,predict,db,control,notify):
    """Identical full-query deduplication and slots to bench5070.native_scores.
    Retain only eligible rows per native batch. On restart validate one saved batch again.
    """
    control.check()
    sentinel=x.dtype.type(-9.e25)
    need(not (x==sentinel).any() and not np.isinf(x).any(),"NATIVE_MATRIX")
    u,inv=np.unique(np.where(np.isnan(x),sentinel,x),axis=0,return_inverse=True)
    u[u==sentinel]=np.nan
    pos=inv.ravel()[idx]
    need(len(u)==52*1536+1379 and np.array_equal(u[pos],x[idx],equal_nan=True),"NATIVE_ORDER")
    batches=np.unique(pos//1536)
    saved=prefix(db.keys(),"native",len(batches))
    if any(s.startswith(("block","call")) or s=="complete" for s in db.keys()):
        need(saved==len(batches),"NATIVE_GAP")
    out=np.empty(len(idx))
    for j,b in enumerate(batches):
        control.check()
        sl=u[1536*b:1536*(b+1)]
        take=pos//1536==b
        offsets=pos[take]%1536
        name=key("native",j)
        fingerprint=digest(encode([int(b),array_id(sl),array_id(offsets),array_id(idx[take])]))
        if j<saved:
            v=db.read(name)
            need(v["input"]==fingerprint,"NATIVE_BINDING")
            p=probability(v["prob"],len(offsets))
            if j==0 and "complete" not in db.keys():
                again=probability(predict(sl),len(sl))[offsets]
                need(np.max(np.abs(p-again))<=m.TOL,"NATIVE_RESUME_DRIFT")
                notify("native_resume",saved,len(batches))
        else:
            p=probability(predict(sl),len(sl))[offsets]
            db.save(name,dict(input=fingerprint,prob=p.tolist()))
            notify("native",j+1,len(batches))
        out[take]=p[:,2]
        control.check()
    return out

class Journal:
    """Different calls remain independent even when their input bytes are identical."""
    def __init__(self,i,desc,db,predict,control,notify):
        self.i=i
        self.desc=desc
        self.db=db
        self.predict=predict
        self.control=control
        self.notify=notify
        self.cursor=0
        self.seconds=0.
        self.cached=prefix(db.keys(),"call",desc.calls)
        if self.cached:notify("replay",i,self.cached,desc.calls)

    def __call__(self,x):
        self.control.check()
        j=self.cursor
        need(x.shape==(WIDTH,58) and j<self.desc.calls,"BATCH_LAYOUT")
        slot=key("call",j)
        token=array_id(x)
        if j<self.cached:
            out=self.db.read(slot)
            need(out["block"]==self.i and out["ordinal"]==j and out["input"]==token,"PARTIAL_MISMATCH")
            p=probability(out["prob"],WIDTH)
            delta=out["elapsed"]
        else:
            tick=time.perf_counter()
            p=probability(self.predict(x),WIDTH)
            delta=time.perf_counter()-tick
            self.db.save(slot,dict(block=self.i,ordinal=j,input=token,prob=p.tolist(),elapsed=delta))
            self.notify("call",self.i,j+1,self.desc.calls,delta)
        need(math.isfinite(delta) and delta>0,"CLOCK")
        self.seconds+=delta
        self.cursor+=1
        if self.cursor<self.desc.calls:self.control.check()
        return p

def validate_block(d,desc,raw):
    n=len(desc.rows)
    need(d["source"]==desc.db and d["part"]==desc.part and d["rows"]==desc.rows.tolist() and
         0<n<=SIZE and d["calls"]==desc.calls and d["mask_states"]==4*59*n and
         math.isfinite(d["seconds"]) and d["seconds"]>0,"BLOCK_IDENTITY")
    def values(name,shape,low=0.,high=1.):
        x=np.asarray(d[name],float)
        need(x.shape==shape and np.isfinite(x).all() and ((x>=low)&(x<=high)).all(),"BLOCK_ARRAY")
        return x
    v=values("phi",(n,58),-1.)
    donor=values("donor7",(n,2,7),-1.)
    base=values("base",(n,))
    target=values("target",(n,))
    fixed=values("endpoint",(n,))
    need(raw.shape==(n,) and np.isfinite(raw).all() and
         np.max(np.abs(fixed-raw))<=.02,"NATIVE_VS_SHORT_MAX")
    need(0<=d["mid"]<=m.TOL and 0<=d["repeat"]<=m.TOL and
         np.max(np.abs(fixed-target))<=m.TOL,"BLOCK_REPEAT")
    need(0<=d["add"]<m.ADD and np.max(np.abs(v.sum(1)-(target-base)))<m.ADD and
         np.max(np.abs(donor.mean(1)-v[:,SEVEN]))<m.ADD,"BLOCK_ADDITIVITY")
    if n==SIZE:
        agg.block(v,donor,list(agg.SEVEN))

def block(i,desc,q,x,bg,raw,predict,db,control,notify):
    control.check()
    name=key("block",i)
    if name in db.keys():
        result=db.read(name)
        validate_block(result,desc,raw)
        return result
    ids=desc.rows
    data=x[ids]
    people=q.person.to_numpy()[ids]
    cols=np.arange(58)
    job=Journal(i,desc,db,predict,control,notify)
    endpoint=m.score_rows(job,data,WIDTH,bg,"fixed")
    mids=[m.probe_states(row,p,bg,cols) for row,p in zip(data,people)]
    need(all(len(a) for a in mids),"PROBE_STATE")
    z=np.stack([a[0] for a in mids])
    mid=float(np.max(np.abs(m.score_rows(job,z,WIDTH,bg,"fixed")-
                            m.score_rows(job,z,WIDTH,bg,"packed",reverse=True))))
    need(mid<=m.TOL,"PACKED_PROBE")
    need(np.max(np.abs(endpoint-raw))<=.02,"NATIVE_VS_SHORT_MAX")
    val=m.explain_block(job,data,people,bg,cols,endpoint,width=WIDTH,scheme="packed",anchors=bg)
    st=val["stats"]
    need(job.cursor==desc.calls==2*len(ids)+1+st["native_calls"] and
         st["mask_states"]==len(ids)*4*59,"CALL_COVERAGE")
    result=dict(source=desc.db,part=desc.part,rows=ids.tolist(),calls=job.cursor,seconds=job.seconds,
        phi=val["phi"].tolist(),donor7=val["donor_phi"][:,:,SEVEN].tolist(),
        base=val["base"].tolist(),target=val["target"].tolist(),endpoint=endpoint.tolist(),
        mask_states=st["mask_states"],repeat=max(st["endpoint_repeat_max"],st["pool_terminal_max"]),
        mid=max(mid,st.get("mid_repeat_max",0.)),add=max(st["path_add_max"],st["additivity_max"]))
    validate_block(result,desc,raw)
    db.save(name,result,retire=[key("call",j) for j in range(job.cursor)])
    notify("saved",i,desc.calls)
    control.check()
    return result
