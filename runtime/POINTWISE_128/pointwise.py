"""Fixed 128 f_B(x) for every rejected respondent, never a tolerance increase.
No prediction from a rejected packing enters any explanation. This module never opens data.
"""
from dataclasses import replace
import math,time
import numpy as np
import engine_full as eng
import fastmath as m
from vault import need,Fault,key,prefix

PROTOCOL="G18-POINTWISE-128-v2"
LIMIT=8192
COLUMNS=np.arange(58)
POST=("mid_repeat_max","endpoint_repeat_max","pool_terminal_max")

class Journal:
    """The original encrypted call schema. Match the exact matrix at every ordinal."""
    def __init__(self,i,db,predict,control,notify):
        self.i,self.db,self.predict,self.control,self.notify=i,db,predict,control,notify
        self.cached=prefix(db.keys(),"call",LIMIT)
        self.cursor=0
        self.seconds=0.
    def __call__(self,x):
        self.control.check()
        j=self.cursor
        need(x.shape==(128,58) and j<LIMIT,"BATCH_LAYOUT")
        h=eng.array_id(x)
        slot=key("call",j)
        if j<self.cached:
            item=self.db.read(slot)
            need(item["block"]==self.i and item["ordinal"]==j and item["input"]==h,"PARTIAL_MISMATCH")
            p=eng.probability(item["prob"],128)
            delta=item["elapsed"]
        else:
            tick=time.perf_counter()
            p=eng.probability(self.predict(x),128)
            delta=time.perf_counter()-tick
            self.db.save(slot,dict(block=self.i,ordinal=j,input=h,prob=p.tolist(),elapsed=delta))
            self.notify("call",self.i,j+1,delta)
        need(type(delta) in (int,float) and math.isfinite(delta) and delta>0,"CLOCK")
        self.seconds+=delta
        self.cursor+=1
        self.control.check()
        return p

class Tape:
    """Localise a failed packed guard using the exact in-memory calls that triggered it."""
    def __init__(self,job):
        self.job=job
        self.records=[]
        self.next=0
    def __call__(self,batch):
        token=eng.array_id(batch)
        val=self.job(batch)
        self.records.append((token,val))
        return val
    def replay(self,batch):
        need(self.next<len(self.records),"DIAGNOSTIC_GAP")
        token,p=self.records[self.next]
        need(token==eng.array_id(batch),"DIAGNOSTIC_LAYOUT")
        self.next+=1
        return p

def identify(error,tape,X,people,bg,end):
    # Only three known comparisons can reject a packed approximation.
    # Any missing, unexplained or nonfinite result stops the entire calculation.
    need(error.check in POST and math.isfinite(error.maximum) and error.maximum>m.TOL,"UNEXPLAINED_PARITY")
    pool,paths,mids=m._plan(X,people,bg,COLUMNS)
    values=m.score_rows(tape.replay,pool,128,bg,"packed")
    turn=None
    if len(mids):
        repeat=m.score_rows(tape.replay,pool[mids],128,bg,"packed",reverse=True)
        diffs=np.abs(repeat-values[mids])
        if error.check=="mid_repeat_max":
            owners=[]
            for i,(row,who) in enumerate(zip(X,people)):
                for _,route in m._paths(row,who,bg,COLUMNS):
                    mid=m._mid(route)
                    if mid is None:continue
                    need(len(owners)<len(mids) and pool[mids[len(owners)]].tobytes()==mid,"MIDPOINT_ORDER")
                    owners.append(i)
            need(len(owners)==len(mids),"MIDPOINT_COUNT")
            bad=np.unique(np.asarray(owners)[diffs>m.TOL])
        else:need(float(diffs.max())<=m.TOL,"EARLIER_MIDPOINT")
    if error.check!="mid_repeat_max":
        for t in range(4):
            val=m.score_rows(tape.replay,X,128,bg,"packed",reverse=bool(t%2))
            end_d=np.abs(val-end)
            if (end_d>m.TOL).any():
                need(error.check=="endpoint_repeat_max","DIAGNOSTIC_TYPE")
                turn=t
                diffs=end_d
                bad=np.flatnonzero(end_d>m.TOL)
                break
            terminal=values[[pos[-1] for _,pos in paths[t::4]]]
            gaps=np.abs(terminal-val)
            if (gaps>m.TOL).any():
                need(error.check=="pool_terminal_max","DIAGNOSTIC_TYPE")
                turn=t
                # The original guard stops on the first offending row in this turn.
                # Exclude every respondent already shown to disagree on the same call.
                bad=np.flatnonzero(gaps>m.TOL)
                diffs=gaps[bad[:1]]
                break
        else:raise Fault("UNEXPLAINED_PARITY")
    need(len(mids) and tape.next==len(tape.records) and len(bad)>0 and
         float(np.max(diffs))==error.maximum,"DIAGNOSTIC_MISMATCH")
    return bad,turn

def probes(x,people,bg):
    all_states=[m.probe_states(a,p,bg,COLUMNS) for a,p in zip(x,people)]
    need(all(len(item) for item in all_states),"PROBE_STATE")
    return np.stack([states[0] for states in all_states])

def fixed_inputs(job,X,people,bg,raw):
    end=m.score_rows(job,X,128,bg,"fixed")
    need(raw.shape==end.shape and np.isfinite(raw).all() and
         np.max(np.abs(end-raw))<=.02,"NATIVE_VS_SHORT_MAX")
    z=probes(X,people,bg)
    canon=m.score_rows(job,z,128,bg,"fixed")
    return end,z,canon

def compare(job,z,canon,bg):
    other=m.score_rows(job,z,128,bg,"packed",reverse=True)
    delta=np.abs(other-canon)
    need(np.isfinite(delta).all(),"NONFINITE_PROBE")
    return delta,np.flatnonzero(delta>m.TOL)

def verify_stopped_block(i,b,q,x,bg,raw,db,control):
    """Read only the failed block's encrypted call prefix. No GPU, signatures or loose comparisons."""
    def refuse(_):
        raise Fault("PRIOR_CALL_MISSING")
    j=Journal(i,db,refuse,control,lambda *a:None)
    need(j.cached==2*len(b.rows)+1,"PRIOR_LAYOUT")
    _,z,canon=fixed_inputs(j,x[b.rows],q.person.to_numpy()[b.rows],bg,raw)
    d,bad=compare(j,z,canon,bg)
    need(j.cursor==j.cached and len(bad) and d.max()>m.TOL,"PRIOR_FAILURE_NOT_VERIFIED")
    return bad.tolist()

def planned(X,people,bg,sel,scheme):
    return m.work_rows(X[sel],people[sel],bg,COLUMNS,128,scheme=scheme)

def validate(d,b,q,x,bg,raw):
    n=len(b.rows)
    X=x[b.rows]
    people=q.person.to_numpy()[b.rows]
    need(m.TOL==.0001 and m.ADD==1.e-8 and d["protocol"]==PROTOCOL and
         d["packed_plan"]==b.calls and len(d["rejections"])<=n,"BLOCK_PROTOCOL")
    eligible=list(range(n))
    count=2*n
    for trial in d["rejections"]:
        removed=trial["removed"]
        reason=trial["reason"]
        turn=trial["turn"]
        need(set(trial)=={"reason","turn","removed","maximum"} and reason in ("PACKED_PROBE",*POST)
             and type(removed) is list and removed and removed==sorted(set(removed)) and
             all(type(k) is int and k in eligible for k in removed) and
             m.TOL<trial["maximum"]<=1,"REJECTION_AUDIT")
        count+=1
        if reason!="PACKED_PROBE":
            steps=planned(X,people,bg,eligible,"packed")["native_calls"]
            count+=steps-4
        if reason in ("endpoint_repeat_max","pool_terminal_max"):
            need(type(turn) is int and 0<=turn<=3,"REJECTION_TURN")
            count+=turn+1
        else:need(turn is None,"REJECTION_TURN")
        eligible=[k for k in eligible if k not in removed]
    fixed=sorted(set(range(n))-set(eligible))
    need(d["fixed"]==fixed and len(fixed)+len(eligible)==n,"FIXED_ASSIGNMENT")
    if eligible:count+=1+planned(X,people,bg,eligible,"packed")["native_calls"]
    if fixed:count+=len(fixed)+planned(X,people,bg,fixed,"fixed")["native_calls"]
    need(d["calls"]==count and 0<count<=LIMIT and (fixed or count==b.calls),"ACTUAL_CALL_COUNT")
    # Check the original block schema and local tolerances against the independently computed workload.
    eng.validate_block(d,replace(b,calls=count),raw)

def block(i,b,q,x,bg,raw,predict,db,control,notify):
    control.check()
    name=key("block",i)
    if name in db.keys():
        d=db.read(name)
        validate(d,b,q,x,bg,raw)
        return d
    X=x[b.rows]
    people=q.person.to_numpy()[b.rows]
    n=len(b.rows)
    need(0<n<=16 and len(set(people))==n and m.ADD==1e-8 and m.TOL==1e-4,"FROZEN_SCOPE")
    job=Journal(i,db,predict,control,notify)
    if job.cached:notify("replay",i,job.cached)
    end,z,canon=fixed_inputs(job,X,people,bg,raw)
    eligible=np.arange(n,dtype=int)
    rejected=[]
    sets=[]
    while len(eligible):
        control.check()
        before=job.cursor
        delta,bad=compare(job,z[eligible],canon[eligible],bg)
        kind,turn,peak="PACKED_PROBE",None,float(delta.max())
        if not len(bad):
            probe=Tape(job)
            try:
                val=m.explain_block(probe,X[eligible],people[eligible],bg,COLUMNS,end[eligible],
                                    width=128,scheme="packed",anchors=bg)
            except m.ParityError as e:
                if e.check not in POST:raise
                bad,turn=identify(e,probe,X[eligible],people[eligible],bg,end[eligible])
                kind=e.check
                peak=e.maximum
            else:
                need(job.cursor-before==1+val["stats"]["native_calls"],"PACKED_COUNT")
                sets.append((eligible,val,peak))
                break
        need(len(bad)>0 and m.TOL<peak<=1,"REJECTION_REQUIRED")
        rejected.append(dict(reason=kind,turn=turn,removed=eligible[bad].tolist(),maximum=peak))
        notify("rejected",i,kind)
        eligible=np.delete(eligible,bad)
    fixed=np.setdiff1d(np.arange(n,dtype=int),eligible)
    if len(fixed):
        # Every path, midpoint, donor, no-op and fresh endpoint goes through the original
        # point function. The switched rows NEVER return to a packed subgroup.
        before=job.cursor
        workload=planned(X,people,bg,fixed,"fixed")
        notify("pointwise",i,before+len(fixed)+workload["native_calls"])
        probe=m.score_rows(job,z[fixed],128,bg,"fixed")
        err=float(np.max(np.abs(probe-canon[fixed])))
        need(err<=m.TOL,"FIXED_PROBE_REPEAT")
        val=m.explain_block(job,X[fixed],people[fixed],bg,COLUMNS,end[fixed],
                            width=128,scheme="fixed",anchors=bg)
        need(job.cursor-before==len(fixed)+val["stats"]["native_calls"]==
             len(fixed)+workload["native_calls"],"FIXED_COUNT")
        sets.append((fixed,val,err))
    need(np.array_equal(np.sort(np.concatenate([s[0] for s in sets])),np.arange(n)),"COVERAGE")
    phi=np.empty((n,58))
    donor=np.empty((n,2,7))
    base=np.empty(n)
    target=np.empty(n)
    mask=0
    repeat=mid=add=0.
    for sel,val,err in sets:
        st=val["stats"]
        need(st["mask_states"]==len(sel)*4*59,"PATHS")
        phi[sel]=val["phi"]
        donor[sel]=val["donor_phi"][:,:,eng.SEVEN]
        base[sel]=val["base"]
        target[sel]=val["target"]
        mask+=st["mask_states"]
        repeat=max(repeat,st["endpoint_repeat_max"],st["pool_terminal_max"])
        mid=max(mid,err,st.get("mid_repeat_max",0.))
        add=max(add,st["path_add_max"],st["additivity_max"])
    need(job.cursor>=job.cached,"TRAILING_PARTIAL")
    d=dict(source=b.db,part=b.part,rows=b.rows.tolist(),calls=job.cursor,seconds=job.seconds,
           protocol=PROTOCOL,packed_plan=b.calls,fixed=fixed.tolist(),rejections=rejected,
           phi=phi.tolist(),donor7=donor.tolist(),base=base.tolist(),target=target.tolist(),
           endpoint=end.tolist(),mask_states=mask,repeat=repeat,mid=mid,add=add)
    validate(d,b,q,x,bg,raw)
    control.check()
    db.save(name,d,retire=[key("call",j) for j in range(job.cursor)])
    notify("saved",i,job.cursor)
    control.check()
    return d
