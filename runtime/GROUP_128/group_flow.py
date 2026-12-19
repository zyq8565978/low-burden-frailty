"""Retain the original route up to the first completely new, not-yet-started block."""
import re
import numpy as np
import pair5070,four
import engine_full as eng
import full_flow as oldflow
import resume_flow as legacy_flow
import group_report as report
import group_point as grouped
import pointwise as pw
from vault import need,encode,key

MARK="inputscreenv3"
KEEP=legacy_flow.KEEP
MINIMUM=20

def progress(slots,n):
    return legacy_flow.progress(set(slots)-{MARK},n)

def commitment(start,legacy,release):
    return dict(start=start,prior=legacy,release=release,protocol=grouped.PROTOCOL)

def plan(db,n,legacy,release):
    slots=db.keys()
    complete,partial=progress(slots,n)
    need(complete>=MINIMUM-1 and legacy_flow.marker(db,legacy,slots) is not None
         and re.fullmatch("[0-9a-f]{64}",release),"LEGACY_STATE")
    if MARK not in slots:
        start=max(MINIMUM,complete+int(partial>0))
        need(start<n and "complete" not in slots,"FINISH_WITH_PREVIOUS_VERSION")
    else:
        proof=db.read(MARK)
        start=proof["start"]
        need(type(start) is int and MINIMUM<=start<=complete and start<n and
             proof==commitment(start,legacy,release),"SCREEN_RELEASE")
    return start

def calculate(q,x,bg,order,blocks,anchor,old,predict,db,control,notify,release,engine_release,*,before_commit=None):
    control.check()
    slots=db.keys()
    saved,pending=progress(slots,len(blocks))
    proof=legacy_flow.marker(db,release,slots)
    start=plan(db,len(blocks),release,engine_release)
    screened=0
    notify('boundary',start)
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
        if i==saved:
            previous=calls+pending
            notify("progress",saved,calls,pending,seconds)
        if i<KEEP:
            item=db.read(key("block",i))
            need(set(item)=={"source","part","rows","calls","seconds","phi","donor7","base",
                             "target","endpoint","mask_states","repeat","mid","add"},"LEGACY_SCHEMA")
            eng.validate_block(item,b,raw[b.rows])
        else:
            if i<start:
                item=pw.block(i,b,q,x,bg,raw[b.rows],predict,db,control,notify)
                need("prescreen" not in item and "input_groups" not in item,"OLD_SCHEME")
            else:
                if i==start:notify("baseline",start,calls)
                if i==start and MARK not in slots:
                    need(progress(db.keys(),len(blocks))==(start,0),"SCREEN_BOUNDARY")
                    control.check()
                    db.save(MARK,commitment(start,release,engine_release))
                    need(plan(db,len(blocks),release,engine_release)==start,"SCREEN_COMMIT")
                    notify("activated",start)
                item=grouped.block(i,b,q,x,bg,raw[b.rows],predict,db,control,notify)
                screened+=len(item["prescreen"])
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
    need(0<=screened<=fixed and plan(db,len(blocks),release,engine_release)==start,"SCREEN_TOTAL")
    result=dict(summary=dict(report.FIXED,first_screened_block=start+1,prescreen_fixed_band=report.band(screened),
                native_32_vs_old=cross,people_band=report.band(len(selected)),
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
