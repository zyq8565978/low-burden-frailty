"""In-memory algorithm for the exact 16-block legacy boundary and encrypted continuation."""
import math,re
import numpy as np
import pair5070,four
import engine_full as eng
import full_flow as oldflow
import recovery_report as report
import pointwise as pw
from vault import need,encode,key,prefix

MARK="pointwisev2"
KEEP=16
PRIOR_CALLS=33

def progress(slots,n):
    completed=prefix(slots,"block",n)
    partial=prefix(slots,"call",pw.LIMIT)
    need(prefix(slots,"native",53)==53 and KEEP<=completed<=n and
         n>KEEP and (completed<n or not partial) and
         ("complete" not in slots or completed==n) and
         len(slots)==53+completed+partial+int("complete" in slots)+int(MARK in slots),
         "RECOVERY_SCOPE")
    if MARK not in slots:
        need((completed,partial)==(KEEP,PRIOR_CALLS),"PRIOR_STOP_POSITION")
    elif completed==KEEP:
        need(partial>=PRIOR_CALLS,"EARLY_PROGRESS_LOST")
    return completed,partial

def marker(db,release,slots):
    need(re.fullmatch("[0-9a-f]{64}",release),"BINDING")
    if MARK not in slots:return None
    proof=db.read(MARK)
    bad=proof["blocked"]
    need(set(proof)=={"protocol","legacy_blocks","reason","release","blocked"} and
         proof["release"]==release and proof["protocol"]==pw.PROTOCOL and
         proof["legacy_blocks"]==KEEP and proof["reason"]=="PACKED_PROBE" and
         bad and bad==sorted(set(bad)) and all(type(j) is int and 0<=j<16 for j in bad),"RECOVERY_BINDING")
    return proof

def calculate(q,x,bg,order,blocks,anchor,old,predict,db,control,notify,release,*,before_commit=None):
    control.check()
    slots=db.keys()
    saved,pending=progress(slots,len(blocks))
    proof=marker(db,release,slots)
    sources=eng.SOURCE_ORDER
    need(np.array_equal(anchor,order["CHARLS"][:32]) and
         all(np.array_equal(order[s],np.concatenate([b.rows for b in blocks if b.db==s])) for s in sources)
         and blocks[KEEP].db=="HRS" and blocks[KEEP].part==4 and len(blocks[KEEP].rows)==16,"PLAN_PARTICIPANTS")
    selected=np.concatenate([order[s] for s in sources])
    need(len(np.unique(selected))==len(selected),"DUPLICATED_PARTICIPANT")
    raw=np.full(len(q),np.nan)
    raw[selected]=eng.native(x,selected,predict,db,control,notify)
    cross="MATCH" if pair5070.probability_check(raw[anchor],old["shift"])==old else "INCONCLUSIVE"
    notify("cross",cross)
    parts={s:[] for s in sources}
    last={s:max(i for i,d in enumerate(blocks) if d.db==s) for s in sources}
    summaries={}
    calls=fixed=0
    seconds=0.
    previous=None
    for i,b in enumerate(blocks):
        control.check()
        if i==KEEP and proof is None:
            # Do not add a new marker until all old blocks, the native arrays, and every failed
            # short input/ordinal have been reconstructed under the pinned old environment.
            bad=pw.verify_stopped_block(i,b,q,x,bg,raw[b.rows],db,control)
            proof=dict(protocol=pw.PROTOCOL,release=release,legacy_blocks=KEEP,reason="PACKED_PROBE",blocked=bad)
            control.check()
            db.save(MARK,proof)
            need(marker(db,release,db.keys())==proof,"RECOVERY_MARKER")
            notify("verified")
        if i==saved:
            previous=calls+pending
            notify("progress",saved,calls,pending,seconds)
        if i<KEEP:
            item=db.read(key("block",i))
            need(set(item)=={"source","part","rows","calls","seconds","phi","donor7","base",
                             "target","endpoint","mask_states","repeat","mid","add"},"LEGACY_SCHEMA")
            eng.validate_block(item,b,raw[b.rows])
        else:
            item=pw.block(i,b,q,x,bg,raw[b.rows],predict,db,control,notify)
            if i==KEEP:
                trials=item["rejections"]
                need(trials and trials[0]["reason"]=="PACKED_PROBE" and
                     trials[0]["removed"]==proof["blocked"],"PRIOR_REJECTION")
            fixed+=len(item["fixed"])
        items=parts[b.db]
        items.append(item)
        need(b.part==len(items),"BLOCK_SEQUENCE")
        if len(items)==2:
            four.parity(b.db,[oldflow.moment(v,raw) for v in items])
        calls+=item["calls"]
        seconds+=item["seconds"]
        if i>=saved:notify("committed",i+1,calls,seconds)
        if i==last[b.db]:
            summaries[b.db]=oldflow.summarize(b.db,order[b.db],q,x,raw,items)
            notify("cohort",b.db)
            items.clear()
        control.check()
    if previous is None:
        previous=calls
        notify("progress",saved,calls,0,seconds)
    need(progress(db.keys(),len(blocks))==(len(blocks),0) and 0<fixed<=len(selected)
         and calls>=previous and set(summaries)==set(sources),"UNFINISHED")
    result=dict(summary=dict(report.FIXED,native_32_vs_old=cross,people_band=report.band(len(selected)),
                fixed_people_band=report.band(fixed),block_count=len(blocks),calls=calls,
                original_packed_calls=sum(b.calls for b in blocks),short_inference_seconds=round(seconds,6)),
                features=[v for s in sources for v in summaries[s][0]],
                seven=[v for s in sources for v in summaries[s][1]],qc=[summaries[s][2] for s in sources])
    report.validate(result)
    if before_commit is not None:before_commit(calls-previous)
    control.check()
    if "complete" not in slots:db.save("complete",result)
    need(encode(db.read("complete"))==encode(result),"COMPLETION_RECORD")
    return result
