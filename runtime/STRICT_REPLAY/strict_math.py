"""In-memory numerical replay for the researcher's two-block process only.
No direct entry point. The primary IRT gate must have returned its verified matrices.
Only anonymous response-pattern counts enter the pinned arithmetic worker.
"""
from pathlib import Path
import os
import hashlib
import json
import io
from copy import copy

from repair_core import COLS, KINDS, KEY, sha, need, audit_pair, require_all
from instruments import stage
import profiles
import numpy as np
import pandas as pd

DBS = ("HRS","ELSA","SHARE","MHAS","CHARLS")
MODE = (24,2)
MEAS = ["asinmiss","extreme","logresvar","mdistance","gnorm","lz","u3"]
STATE = dict(stage="CURRENT_SOURCE",reference_fits=0,exact_fits=0,retained_missing=0,
             all_current=False,history=False,all_eight=False)

# Source-identical IRT collector extended to the 27 existing forms and seven
# original measurement columns. No new data store and no change to any receipt.
def collect_current(site,salt):
    import numpy as np,pandas as pd,pickle
    from features import raw_ok
    from measurement import ROOT,reference_role
    from bindings import scales
    from private_cache import get,crypt
    from lqr import Battery,COLS as original
    need(ROOT==site/"lqr_fi_v3" and [original[i] for i in [1,5]]==COLS,"V3_PATH_OR_SCHEMA")
    report,local={},{}
    for db in DBS:
        print("Validating original inputs, hot-deck donors and calibration:",db,flush=True)
        rec=json.loads((site/"reconstruction_receipts"/(db+"_base.json")).read_bytes())
        need(rec["source"]==db and rec["historical_roles_and_LQR_summary_match"] is True,"BASE_NOT_VERIFIED")
        def checked(name):
            path=ROOT/"private"/(name+".dpapi")
            need(path.resolve()==path,"REDIRECTED_ASSET")
            blob=path.read_bytes()
            need(sha(blob)==rec["local_assets"][path.name],"SEALED_ASSET_CHANGED")
            return blob
        checked("analysis_"+db)
        checked("features_"+db)
        specs=scales(db)
        fields=list(dict.fromkeys(z for s in specs for z in s["items"]))
        columns=["person","household","age"]+["form_"+s["family"] for s in specs]+fields+["m_"+k for k in fields]
        a=get("analysis_"+db,columns=columns)
        a=a.set_index("person",drop=False,verify_integrity=True)
        isref=reference_role(a.household)&a.age.ge(50)
        f=get("features_"+db,columns=["person","family","db",*original])
        need(f.db.eq(db).all() and not f.duplicated(["person","family"]).any(),"DUPLICATE_FORM")
        for s in specs:
            fam,items,k=s["family"],s["items"],s["K"]
            key=db+"/"+fam
            valid=a["form_"+fam]
            ref=a.loc[isref&valid]
            R=ref[items].to_numpy(float)
            sig=sha((ROOT/"src/lqr.py").read_bytes()+(ROOT/"src/features.py").read_bytes()+repr(s).encode()
                    +pd.util.hash_pandas_object(ref[["person",*items]],index=False).values.tobytes()
                    +raw_ok(ref,s).tobytes())
            # The operator's own DPAPI parameter object only, verified before decoding.
            params=pickle.loads(crypt(checked("parameters_"+db+"_"+fam),True))
            b=params["model"]
            need(params["signature"]==sig and isinstance(b,Battery) and b.K==k and len(ref)>=10
                 and np.array_equal(b.donors,R[np.isfinite(R).all(1)]),"REFERENCE_OR_DONORS_CHANGED")
            cached=f.loc[f.family.eq(fam)].reset_index(drop=True)
            z=a.loc[cached.person]
            need(len(z)>=10 and z["form_"+fam].all() and not isref.loc[z.index].any(),"BAD_SCORING_ROSTER")
            X=z[items].to_numpy(float)
            permit=raw_ok(z,s)
            rows=z[["person",*["m_"+field for field in items]]]
            y=cached[COLS].to_numpy(float)
            report[key]=stage(salt,rows,X,permit,b,sig,y)
            local[key]=(R,k,b,X,z.person.to_numpy(),permit,cached,ref.person.to_numpy(),raw_ok(ref,s))
    need(len(report)==27,"EXPECTED_27_FORMS")
    return report,local

def original_cells(a,b):
    return (a.shape==b.shape and not np.isinf(a).any() and not np.isinf(b).any()
            and np.array_equal(np.isnan(a),np.isnan(b))
            and np.array_equal(np.round(a,7),np.round(b,7),equal_nan=True))


def calibrated(b,updates):
    out=copy(b)
    need(set(updates)=={k for k in KINDS if getattr(b,k)["ok"]},"FIT_SET")
    for k,fit in updates.items():
        prior=getattr(b,k)
        need(fit["ok"] is True and prior["ok"] and
             all(fit[n].shape==prior[n].shape for n in ("theta","logp","lw","z0","z1")),
             "FIT_STATUS")
        setattr(out,k,fit)
    return out


def current_battery(data,updates):
    import lqr
    R,k,b,X,ids,allow,cached,refids,refok=data
    need(lqr.COLS==MEAS and np.array_equal(b.donors,R[np.isfinite(R).all(1)]),"CURRENT_DONORS")
    fresh=calibrated(b,updates)
    # Battery.fit's original non-IRT operations. Preserve failed components.
    normal=lqr.fit_normal(R*10/(k-1))
    need(tuple(map(bool,normal[5:7]))==tuple(map(bool,b.normal[5:7])),"NORMAL_STATUS")
    fresh.normal=normal
    filled=lqr.hd(R,b.donors,refids,refok)
    ordered=lqr.order_stats(filled[np.isfinite(filled).all(1)],k) if len(b.donors) else None
    need((ordered is None)==(b.ordered is None),"ORDERED_STATUS")
    fresh.ordered=ordered
    values=np.vstack([fresh.transform(X[i:i+1950],ids[i:i+1950],allow[i:i+1950])[0]
                      for i in range(0,len(X),1950)])
    y=cached[MEAS].to_numpy(float)
    need(values.shape==y.shape and np.array_equal(np.isnan(values),np.isnan(y))
         and not np.isinf(values).any(),"MEASUREMENT_MASK")
    return fresh,values


def current(run,old):
    now,local=collect_current(run,old["salt"])
    expected={name for name in local if name.split("/")[0] in ("HRS","ELSA")}
    need(len(expected)==19 and set(old["forms"])==expected and len(local)==27
         and {n.split("/")[0] for n in local}==set(DBS),"CURRENT_FORMS")
    need(sum(len(audit_pair(old["forms"][n],now[n])) for n in expected)==9,"PREVIOUS_IRT")
    jobs={}
    for name,(R,k,b,*_) in local.items():
        kinds=[kind for kind in KINDS if getattr(b,kind)["ok"]]
        if kinds: jobs[name]=(R,k,kinds)
    need(sum(len(jobs[n][2]) for n in expected if n in jobs)==37,"REFERENCE_FIT_COUNT")
    STATE["stage"]="CURRENT_CPU"
    print("五库当次问卷 | 核对 27 个题组。仅匿名作答模式频数交给本机 CPU 数学进程。",flush=True)
    fits=profiles.cpu_fit(jobs,run/"lqr_fi_v3/src",MODE)
    STATE["stage"]="CURRENT_REPLAY"
    tables=[]
    for n,data in local.items():
        b,v=current_battery(data,fits.get(n,{}))
        _,_,_,X,_,allow,cached,_,_=data
        if n in expected:
            a=stage(old["salt"],cached[["person"]],X,allow,b,"unused",v[:,[1,5]])
            for kind in KINDS:
                left,right=a[kind],old["forms"][n][kind]
                need(left["ok"]==right["ok"] and left["mask"]==right["mask"],"FORM_MASK")
                if right["ok"]:
                    STATE["reference_fits"]+=1
                    if all(left[k]==right[k] for k in ("params","iterations","score7")):
                        STATE["exact_fits"]+=1
                else:
                    need(np.isnan(v[:,MEAS.index(KINDS[kind])]).all()
                         and left["score7"]==right["score7"],"ORIGINAL_MISSING")
                    STATE["retained_missing"]+=1
        frame=cached[KEY].copy()
        frame[MEAS]=v
        tables.append(frame)
    STATE["stage"]="PARAMETER_GATE"
    need(STATE["exact_fits"]==STATE["reference_fits"]==37 and STATE["retained_missing"]==1,
         "EXACT_PARAMETERS_REQUIRED")
    print("HRS / ELSA | 37/37 项参数、迭代次数及七位评分通过。原无效项保持缺失。",flush=True)
    STATE["all_current"]=True
    return pd.concat(tables,ignore_index=True).set_index(KEY,verify_integrity=True)


def history_sources(db,v,specs):
    """Revisit the authorised roster in its original order, including denominator rows."""
    import human_train as h
    from measurement import reference_role
    from private_cache import get
    from native_v2 import Reader,paired_clock
    rows=h.records(db)
    rows=rows[h.valid_scope(rows)].reset_index(drop=True)
    ref=get("analysis_"+db,columns=["person","household","age","self"])
    refs=pd.Index(ref.loc[reference_role(ref.household)&ref.age.ge(50)&ref.self,"person"])
    people=pd.Index(rows.person.drop_duplicates(),name="person")
    need(not refs.has_duplicates and not len(refs.intersection(people)),"HISTORY_REFERENCE")
    plan=[s for s in specs if s["db"]==db]
    blocks={}
    reader=Reader(db)
    try:
        for s in (item for item in plan if item["w"]==v.INDEX[db]):
            key=s["b"]
            need(key not in blocks,"HISTORY_DUPLICATE")
            base=reader.get(s)
            rr=base.loc[base.index.isin(refs)]
            k=v.ncat(s)
            bat,_=v.bat(rr,k)
            prev=[]
            for t in sorted([r for r in plan if r["b"]==key and r["w"]<s["w"]],key=lambda r:-r["w"]):
                need(t["layout"]==s["layout"] or
                     (db=="MHAS" and s["layout"]=="yes12" and t["layout"]=="yes01"),
                     "HISTORY_LAYOUT")
                a=reader.get(t)
                m=paired_clock(reader.time(t["w"]),reader.time(s["w"]))
                a=a.reindex(a.index.intersection(m.dropna().index))
                prev.append((a,m))
            x=rr.to_numpy(float)
            need(np.array_equal(bat.donors,x[np.isfinite(x).all(1)]),"HISTORY_DONORS")
            blocks[key]=(bat,x,k,base,prev)
    finally:
        Reader.table.cache_clear()
    return people,blocks


def history_values(people,blocks,replays,v):
    """Original per-form clocks, whole-visit selection and shared-history medians."""
    previous,gaps={},{}
    for key,(bat,_,_,base,prev) in blocks.items():
        model=calibrated(bat,replays.get(key,{})) if prev else bat
        obs=v.apply_bat(model,base,people)
        hist=[(v.apply_bat(model,a,people),m) for a,m in prev]
        previous[key],_,_,gaps[key],_=v.latest_values(obs,hist,None)
    cols={}
    for key,array in previous.items():
        for j,m in enumerate(MEAS):
            cols["hx_"+key+"_"+m]=array[:,j]
    for j in (0,3,4,6):
        cols["hx_shared_"+MEAS[j]]=v.nanmedian(np.stack([a[:,j] for a in previous.values()]),axis=0)
    cols["hx_gap_months"]=v.nanmedian(np.stack(list(gaps.values())),axis=0)
    cols["hx_available"]=np.any(np.isfinite(np.stack(list(gaps.values()))),axis=0).astype(float)
    return pd.DataFrame(cols,index=people)


def history(run):
    import represent_v2 as v
    need(v.MET==MEAS and set(v.INDEX)==set(DBS),"HISTORY_SCOPE")
    STATE["stage"]="HISTORY_SOURCE"
    specs=v.forms()
    groups={}
    jobs={}
    for db in DBS:
        print("原问卷历史与时间 |",db,flush=True)
        ppl,blocks=history_sources(db,v,specs)
        groups[db]=(ppl,blocks)
        for key,(bat,x,k,base,prev) in blocks.items():
            kinds=[m for m in KINDS if getattr(bat,m)["ok"]]
            if prev and kinds:
                need(k>2,"BINARY_HISTORICAL_OMISSION")
                jobs[db+"/"+key]=(x,k,kinds)
    STATE["stage"]="HISTORY_CPU"
    fits=profiles.cpu_fit(jobs,run/"lqr_fi_v3/src",MODE) if jobs else {}
    STATE["stage"]="HISTORY_REPLAY"
    frames=[]
    for db,(ppl,blocks) in groups.items():
        reps={key:fits[db+"/"+key] for key in blocks if db+"/"+key in fits}
        history_table=history_values(ppl,blocks,reps,v)
        # Same in-memory parquet round trip as history_rebuild._history.
        history_table=pd.read_parquet(io.BytesIO(history_table.reset_index().to_parquet(index=False)))
        frames.append(history_table.assign(db=db))
    STATE["history"]=True
    return pd.concat(frames,ignore_index=True).set_index(["db","person"],verify_integrity=True)


def checked_matrix(frame,x,cols,now,hist):
    import aggregate as agg
    need(tuple(cols)==tuple(agg.NAMES) and tuple(MEAS)==tuple(agg.SEVEN) and len(cols)==58,
         "MATRIX_SCHEMA")
    ix=pd.MultiIndex.from_frame(frame[KEY])
    ixh=pd.MultiIndex.from_frame(frame[["db","person"]])
    a=now.index.get_indexer(ix)
    b=hist.index.get_indexer(ixh)
    need(len(frame)==len(x) and ix.is_unique and (a>=0).all() and (b>=0).all(),"JOIN_SCOPE")
    start=len(agg.BACKGROUND)+len(agg.DISEASE)
    offset=start+len(MEAS)
    hx=list(cols[offset:])
    need(list(cols[start:offset])==MEAS and set(hx)==agg.HISTORY and set(hx)<=set(hist.columns),
         "COLUMN_LOCK")
    out=x.copy(order="K")
    out[:,start:offset]=now.iloc[a][MEAS].to_numpy(float)
    out[:,offset:]=hist.iloc[b][hx].to_numpy(float)
    need(np.array_equal(x[:,:start],out[:,:start],equal_nan=True) and original_cells(out,x),
         "ELEMENTWISE_GATE")
    return out


def stricter(pair,ref,old,site,verified):
    import lqr
    import human_train as h
    import represent_v2 as v
    run=Path.cwd()
    pair.console()
    need(os.name=="nt" and run.resolve()==run and run.parent==site and run.name.startswith("run_")
         and Path(lqr.__file__).resolve()==run/"lqr_fi_v3/src/lqr.py"
         and Path(v.__file__).resolve()==run/"lqr_fi_joint_gain_v2_representation/represent_v2.py"
         and h.ROOT==run/"lqr_fi_v4_mhas_family_r1","APPROVED_WORKSPACE")
    info=np.lib.introspect.opt_func_info(func_name="^(log|exp)$",signature="float64")
    need(all(info[k]["dd"]["current"]=="AVX2" for k in ("exp","log")),"VECTOR_POLICY")
    t,q,xt,xq,y,cats,names=verified
    require_all(ref["checks"],pair.fingerprint(t,q,xt,xq,y,cats,*pair.select(t,q)))
    with profiles.scoring_threads(MODE):
        now=current(run,old)
        hist=history(run)
        STATE["stage"]="ALL_COLUMNS"
        tx=checked_matrix(t,xt,names,now,hist)
        qx=checked_matrix(q,xq,names,now,hist)
    require_all(ref["checks"],pair.fingerprint(t,q,tx,qx,y,cats,*pair.select(t,q)))
    STATE.update(stage="STRICT_INPUTS_OK",all_eight=True)
    print("当次与历史特征 | 缺失、逐格七位及原 8 项校验通过。继续原生预测。",flush=True)
    return t,q,tx,qx,y,cats,names
