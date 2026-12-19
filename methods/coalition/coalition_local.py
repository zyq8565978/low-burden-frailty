"""Library for the approved, interactive offline operator. No participant I/O on import.

The caller owns the operator lock, DPAPI Store, disclosure review and separate export.
This file is deliberately not a standalone program. No optimiser/China-driven selection.
"""
from itertools import combinations
from pathlib import Path
from time import perf_counter
import gc
import hashlib
import json
import sys
from coalition_math import PLAYERS, MASKS, names, allocate, indices

OUTPUTS=("coalition_manifest.csv","coalition_performance.csv","source_shapley.csv",
         "source_interactions.csv","budget_and_seed_sensitivity.csv","coalition_diagnostics.csv")


def ck(x,message):
    if not x: raise ValueError(message)


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()


def sample(tr,y,budget,seed):
    grouped=tr[["db","person"]].drop_duplicates()
    ck(grouped.person.is_unique,"person crosses sources")
    grouped=grouped.assign(stage=grouped.person.map(y))
    ck(grouped.stage.isin([0,1,2]).all(),"unbound development labels")
    cells={k:g.person.tolist() for k,g in grouped.groupby(["db","stage"],sort=True)}
    counts=allocate({k:len(v) for k,v in cells.items()},budget)
    ids={p for k,people in cells.items() for p in sorted(people,key=lambda p:hashlib.sha256(
        f"fixed-k|{seed}|{k[0]}|{p}".encode()).digest())[:counts[k]]}
    ck(len(ids)==budget,"selection not K unique people")
    return tr[tr.person.isin(ids)].reset_index(drop=True)


def train(ctx,store,mark):
    import numpy as np
    import pandas as pd
    from operator_models import check
    from core41 import factory,support
    from analysis_v2 import mat
    from rules21 import band
    from resume_checks import roster,match_prediction
    from run_evidence import sha
    from local_models import torch
    # The outer review/interactive boundary must already be active.
    check(sys.stdin.isatty() and sys.stdout.isatty(),"researcher-operated local console required")
    h=ctx.h; tr=ctx.tr; ca=ctx.ca; q=ctx.cn; units=tuple(ctx.units)
    check(len(set(units))==18 and len([u for u in units if str(u).startswith("SHARE-")])==15
          and set(tr.nation)==set(units) and set(tr.db)==set(PLAYERS),"not the full frozen 18-country pool")
    for f in (tr,ca,q):
        check(not f.duplicated(["person","family"]).any() and set(f[["person","family","household"]].isna().any())=={False},"nonunique or missing record key")
    for a,b in combinations((tr,ca,q),2):
        check(set(a.person).isdisjoint(b.person) and set(a.household).isdisjoint(b.household),"role leak")
    check(tr.role.eq("train").all() and ca.role.eq("calibrate").all(),"origin roles")
    tid=["person","family","household"]; ro=roster(q)
    check(ctx.cfg["BD"]==ctx.cfg["BDR"],"BD/BDR frozen configurations differ")
    native=factory(ctx.cfg["BDR"],[]).get_params(deep=False)["random_state"]
    check(native==13,"prespecified native seed not reproduced")
    K=min(3000,int(tr.groupby("db").person.nunique().min()))
    tl=h.labels(tr.person.unique(),list(PLAYERS)); cl=h.labels(ca.person.unique(),list(PLAYERS))
    check(tl.reindex(tr.person.unique()).isin([0,1,2]).all() and cl.reindex(ca.person.unique()).isin([0,1,2]).all(),"development label coverage")
    qs=h.frame_hash(q[tid])
    keys={}; rows=[]; anchor_errors={}
    for setting,seed in (("A",native),("B",native),("C",20261208)):
        for mask in (15,*range(1,15)):
            group=names(mask)
            t=tr[tr.db.isin(group)].reset_index(drop=True)
            c=ca[ca.db.isin(group)].reset_index(drop=True)
            eligible=t.person.nunique()
            if setting=="B": t=sample(t,tl,K,seed)
            labels=t.person.map(tl).to_numpy(dtype=int)
            if set(labels)!={0,1,2}:
                ck(not (setting=="A" and mask==15),"full historical training classes unavailable")
                for info in ("BD","BDR"):
                    rows.append(dict(setting=setting,seed=seed,budget="native" if setting!="B" else "equal K: "+band(K),
                        mask=mask,coalition="+".join(group),game=info,input=info,unit="training participants and questionnaire rows",
                        eligible_people=band(eligible),selected_people=band(t.person.nunique()),selected_rows=band(len(t)),status="not estimable: missing training class"))
                continue
            roles=digest([h.frame_hash(t[tid]),h.frame_hash(c[tid]),qs,hashlib.sha256(labels.tobytes()).hexdigest()])
            prior_members=None
            for info in ("BDR","BD"):
                key=f"coal_{setting}_{mask:02}_{info}"
                spec=dict(module="coalition_v2",model_seal=ctx.seal,weight=ctx.weight,cfg=ctx.cfg[info],
                          roles=roles,setting=setting,mask=mask,seed=seed,k=K if setting=="B" else None,input=info)
                meta=store.get(key+"_audit",spec); pred=store.get(key,spec)
                if pred is not None and meta is None: raise ValueError("prediction without paired support audit")
                reused_checkpoint=pred is not None
                if pred is None:
                    start=perf_counter()
                    mark("COALITION_"+setting+"_"+str(mask)+"_"+info)
                    if info=="BDR":
                        (xt,xc,xq),cats,_=mat(h,t,[c,q],info,"T1")
                    else:
                        (xt,xc,xq),cats,_=h.matrices(t,[c,q],info,True)
                    model=factory(ctx.cfg[info],cats)
                    if setting=="C":model.set_params(random_state=seed)
                    ck(model.get_params(deep=False)["random_state"]==seed,"ignored seed")
                    model.fit(xt,labels)
                    ck(list(model.classes_)==[0,1,2],"predicted class map")
                    au=support(model,t,ctx.cfg[info],ctx.weight)
                    ih=digest([v["subsample_hash"] for v in au["members"]])
                    if prior_members is not None: ck(ih==prior_members,"BD versus BDR actual member supports differ; do not score")
                    idx=np.unique(np.concatenate([np.arange(len(t)) if s.subsample_ix is None else s.subsample_ix for s in model.executor_.ensemble_configs]))
                    used=t.iloc[idx]; nused=used.person.nunique()
                    poss={s:used[used.db.eq(s)].person.nunique() for s in group}
                    used_share={s:int(round(20*cnt/nused)*5) if cnt>=10 and nused-cnt>=10 else (100 if cnt==nused else None) for s,cnt in poss.items()}
                    can_cal=len(c)>0 and set(c.person.map(cl))=={0,1,2}
                    cp=h.predict(model,xc,True) if can_cal else None
                    out=h.predict(model,xq,True); pc=pd.Series(np.nan,index=q.person.unique(),dtype=float)
                    if can_cal:
                        try:
                            off=h.calibrator(h.means(c,cp),cl); mu=h.means(q,out)
                            pc=pd.Series(h.cal_apply(mu.to_numpy(),off)[:,2],index=mu.index)
                        except (RuntimeError,ArithmeticError,ValueError):
                            can_cal=False
                    pred=q[tid].copy().assign(raw_p2=out[:,2],person_p2=q.person.map(pc).to_numpy())
                    anchor=None
                    if setting=="A" and mask==15:
                        ref=ctx.models[info,"TabPFN"]; p=Path(ref["path"])
                        from run_evidence import SITE,read
                        ck(p.resolve().is_relative_to(SITE.resolve()) and sha(p)==ref["digest"],"sealed full model changed")
                        reference_memo=read(p.with_suffix(".json"))
                        ck(reference_memo.get("fit")==au["fitted_core_sha256"],"full fitted core differs from frozen lineage")
                        old=h.get_private(p);match_prediction(ro,old)
                        ix=["person","family"]; cols=["raw_p2","person_p2"]
                        new=pred.set_index(ix)[cols].sort_index(); og=old.set_index(ix)[cols].sort_index()
                        ck(new.index.equals(og.index) and new.notna().all().all() and og.notna().all().all(),"full replay has different roster/calibration")
                        anchor=float(np.max(np.abs(new.to_numpy()-og.to_numpy())))
                        ck(anchor<=1e-4,"full coalition misses frozen prediction parity; stop before Chinese labels")
                        # Use authoritative archived probabilities, never overwrite them.
                        pred=old.loc[:,tid+cols].copy()
                    meta=pd.DataFrame([dict(support_hash=ih,fit_hash=au["fitted_core_sha256"],source_shares=json.dumps(used_share,sort_keys=True),
                        context_rows=ctx.cfg[info]["context_rows"],actual_union_people=band(nused),actual_union_rows=band(len(used)),
                        member_people_min=band(min(a["people"] for a in au["members"])),member_people_max=band(max(a["people"] for a in au["members"])),
                        member_rows_min=band(min(a["rows"] for a in au["members"])),member_rows_max=band(max(a["rows"] for a in au["members"])),
                        full_max_abs_for_local_QC=anchor,cal_available=can_cal,seconds=round(perf_counter()-start,2))])
                    store.put(key+"_audit",meta,spec);store.put(key,pred,spec)
                    del model,xt,xc,xq; gc.collect();torch.cuda.empty_cache()
                    mark("COALITION_SAVED_"+setting+"_"+str(mask)+"_"+info+"_SECONDS_"+str(int(meta.iloc[0].seconds)))
                r=meta.iloc[0]
                if prior_members is not None: ck(r.support_hash==prior_members,"support mismatch on resume")
                prior_members=r.support_hash
                match_prediction(ro,pred)
                if setting=="A" and mask==15:anchor_errors[info]=float(r.full_max_abs_for_local_QC)
                keys[(setting,mask,info)]=(key,spec)
                rows.append(dict(setting=setting,seed=seed,budget="native" if setting!="B" else "equal K: "+band(K),
                    coalition="+".join(group),mask=mask,game=info,input=info,unit="training participants and questionnaire rows",
                    eligible_people=band(eligible),selected_people=band(t.person.nunique()),selected_rows=band(len(t)),
                    actual_support_people_union=r.actual_union_people,actual_support_rows_union=r.actual_union_rows,
                    minimum_people_per_member=r.member_people_min,maximum_people_per_member=r.member_people_max,
                    minimum_rows_per_member=r.member_rows_min,maximum_rows_per_member=r.member_rows_max,
                    union_source_percent_nearest5=r.source_shares,calibration_estimable=bool(r.cal_available),status="sealed anchor reused after parity" if setting=="A" and mask==15 else "checkpoint verified" if reused_checkpoint else "new fit completed",
                    seconds=float(r.seconds)))
                del pred
    ck(len(rows)==90 and len(anchor_errors)==2 and max(anchor_errors.values())<=1e-4,"incomplete bank")
    store.seal("coalitions", [key for key,spec in keys.values()]+[key+"_audit" for key,spec in keys.values()])
    return K,keys,rows


def run(ctx,store,mark):
    from operator_models import china_labels
    from results21 import Target
    from concurrent.futures import ThreadPoolExecutor
    K,keys,registry=train(ctx,store,mark)
    mark("COALITIONS_SEALED_EVALUATING")
    labels=china_labels(ctx.h,ctx.cn)
    with ThreadPoolExecutor(4) as pool:
        target=Target(ctx.cn,labels,pool=pool,verify_first=True)
        scores={s:target.read_scores(store.get(k,spec)) for s,(k,spec) in keys.items()}
    from gain_eval import EQ
    from metrics import summary
    from rules21 import band
    return aggregate_scores(scores,K,registry,EQ,summary,band)


def aggregate_scores(scores,K,registry,EQ,summary,band):
    """Pure computation on sealed aggregate bootstrap vectors, also exercised with math fixtures."""
    import numpy as np
    ret={n:[] for n in OUTPUTS};ret[OUTPUTS[0]]=registry
    for setting,seed in (("A",13),("B",13),("C",20261208)):
        base=dict(setting=setting,seed=seed,budget="native" if setting!="B" else "equal K: "+band(K))
        for layer in [EQ,"person_mean_raw","person_calibrated"]:
            games={"BD":{},"BDR":{},"w":{}}
            for mask in MASKS:
                v={i:(np.full(1001,.5) if not mask else scores.get((setting,mask,i),{}).get(layer)) for i in ("BD","BDR")}
                v["w"]=None if any(e is None for e in v.values()) else v["BDR"]-v["BD"]
                for game,a in v.items():
                    if a is not None: games[game][mask]=a
                    ret[OUTPUTS[1]].append(dict(**base,unit=layer,mask=mask,coalition="+".join(names(mask)) or "empty",game=game,
                        **(summary(a) if a is not None else {"estimate":None,"valid":0}),status="available" if a is not None else "calibration or source support unavailable"))
            phis={}; inters={}
            for game,v in games.items():
                if len(v)<16:
                    for n in PLAYERS: ret[OUTPUTS[2]].append(dict(**base,unit=layer,game=game,source=n,status="incomplete utilities; no attribution"))
                    for i,j in combinations(PLAYERS,2):ret[OUTPUTS[3]].append(dict(**base,unit=layer,game=game,pair=i+":"+j,status="incomplete utilities; no interaction"))
                    continue
                phis[game],inters[game]=indices(v)
                ck(np.allclose(sum(phis[game].values()),v[15]-v[0],equal_nan=True,atol=1e-10),"efficiency failed")
                for n,values in phis[game].items():ret[OUTPUTS[2]].append(dict(**base,unit=layer,game=game,source=n,status="estimated",**summary(values)))
                for n,values in inters[game].items():ret[OUTPUTS[3]].append(dict(**base,unit=layer,game=game,pair=n,status="estimated; nominal intervals",**summary(values)))
                diag={f"remove {n} (full minus reduced)":v[15]-v[15^(1<<j)] for j,n in enumerate(PLAYERS)}
                best=max((1<<j for j in range(4)),key=lambda s:v[s][0])
                diag["full minus observed best single (fixed source "+names(best)[0]+"; conditional)"]=v[15]-v[best]
                for k in range(5):diag["mean utility of size "+str(k)]=np.mean([a for m,a in v.items() if m.bit_count()==k],axis=0)
                for k,a in diag.items():ret[OUTPUTS[5]].append(dict(**base,unit=layer,game=game,diagnostic=k,**summary(a)))
            if "w" in phis:
                for bank in (phis,inters):
                    for k,u in bank["w"].items():ck(np.allclose(u,bank["BDR"][k]-bank["BD"][k],equal_nan=True,atol=1e-10),"linearity failed")
                for k,a in phis["w"].items():ret[OUTPUTS[4]].append(dict(**base,unit=layer,game="w",statistic="source phi",source_or_pair=k,**summary(a)))
                for k,a in inters["w"].items():ret[OUTPUTS[4]].append(dict(**base,unit=layer,game="w",statistic="pair SII",source_or_pair=k,**summary(a)))
    return ret
