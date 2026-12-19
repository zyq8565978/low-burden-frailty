"""Screen only new blocks. The original fixed inputs, checks, repeat tests and paths are retained."""
from dataclasses import replace
import numpy as np
import engine_full as eng
import fastmath as m
from vault import need,key
from pointwise import Journal,Tape,identify,fixed_inputs,compare,planned,COLUMNS,POST,LIMIT
from screen12 import route
PROTOCOL="G18-POINTWISE-128-v3-input-screen"

def validate(d,b,q,x,bg,raw):
    n=len(b.rows)
    X=x[b.rows]
    people=q.person.to_numpy()[b.rows]
    need(m.TOL==.0001 and m.ADD==1.e-8 and d["protocol"]==PROTOCOL and
         d["packed_plan"]==b.calls and len(d["rejections"])<=n,"BLOCK_PROTOCOL")
    pre=route(d["input_groups"],n)
    need(d["prescreen"]==pre and all(type(k) is int for k in d["prescreen"]),"SCREEN_DECISION")
    eligible=[j for j in range(n) if j not in pre]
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
    db.begin_screen(i,n)
    job=Journal(i,db,predict,control,notify)
    if job.cached:notify("replay",i,job.cached)
    end,z,canon=fixed_inputs(job,X,people,bg,raw)
    groups=db.decision()
    pre=route(groups,n)
    notify("screened",i,bool(pre))
    eligible=np.array([j for j in range(n) if j not in pre],dtype=int)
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
           input_groups=groups,prescreen=pre,protocol=PROTOCOL,packed_plan=b.calls,fixed=fixed.tolist(),rejections=rejected,
           phi=phi.tolist(),donor7=donor.tolist(),base=base.tolist(),target=target.tolist(),
           endpoint=end.tolist(),mask_states=mask,repeat=repeat,mid=mid,add=add)
    validate(d,b,q,x,bg,raw)
    control.check()
    db.save(name,d,retire=[key("call",j) for j in range(job.cursor)])
    notify("saved",i,job.cursor)
    control.check()
    return d
