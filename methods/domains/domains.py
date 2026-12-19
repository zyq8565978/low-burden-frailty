"""Frozen domain definitions. Participant operations are called only by the original researcher's offline console."""
from pathlib import Path
from time import perf_counter
import gc, hashlib, json
import numpy as np
import pandas as pd

DOM={"adl":("dress bath eat bed toilet".split(),4),"iadl":("money medicine groceries cooking".split(),4),
     "mobility":("walk stairs stoop lift coin reach".split(),5),"mood":("depressed lonely sleep".split(),3),
     "cognition":("immediate delayed date".split(),3)}
def need(b,s):
    if not b:raise ValueError(s)
def band(n):
    n=int(n)
    if n==0:return "0"
    if n<10:return "1-9"
    if n<100:return "10-99"
    return f"{n//100*100}-{n//100*100+99}"

def scored(x):
    out=pd.DataFrame(index=x.index)
    for dom,(keys,m) in DOM.items():
        v=x[keys]
        need(not ((v.lt(0)|v.gt(1))&v.notna()).any().any(),"invalid domain component")
        out[dom+"_known"]=v.notna().sum(axis=1)
        out[dom]=v.mean(axis=1).where(out[dom+"_known"]>=m)
    return out

def targets(ctx,frames,store):
    from cohort_data import build
    from measurement import ITEMS,score
    from private_cache import get
    from bindings import scales,itemmap
    parts=[]
    for db,rows in frames.groupby("db",sort=False):
        roster=rows[["person","household"]].drop_duplicates().set_index("person",verify_integrity=True)
        key="domains_"+db+"_"+ctx.h.frame_hash(roster.reset_index())[:16];spec={"scope":ctx.seal,"key":key}
        saved=store.get(key,spec)
        if saved is not None:
            parts.append(saved.set_index("person",verify_integrity=True));continue
        a,x,_=build(db,tagged=True);del _
        need(a.person.is_unique and a.index.equals(x.index),"target roster or scorer grain")
        x=x.set_axis(pd.Index(a.person,name="person"));x=x.loc[roster.index,ITEMS]
        computed=score(x);reg=get("people_"+db,columns=["person","known","fi","stage"]).set_index("person",verify_integrity=True).loc[roster.index]
        need(computed.known.eq(reg.known).all() and computed.stage.eq(reg.stage).all() and np.allclose(computed.fi,reg.fi,atol=1e-12,rtol=0),"reconstructed items do not recover frozen FI")
        from forms_v2 import forms, INDEX
        deps={nm for keys,n in DOM.values() for k in keys for _,nm in itemmap(db)[k]}
        need(not any(deps.intersection(s["items"]) for s in scales(db)),"current FI dependency in response form")
        # Also bind native equivalents of the harmonized CES-D and cognition fields.
        from pathlib import Path
        approved=Path(__file__).resolve().parent/"lineage.json"
        check=json.loads(approved.read_text(encoding="utf8"))
        for s in forms():
            if s["db"]!=db:continue
            forbidden={v.casefold() for v in check["current_native_exclusion"][db]}
            if s["w"]==INDEX[db]:need(not forbidden.intersection(v.casefold() for v in s["items"]),"current native FI item in history construction")
            else:need(s["w"]<INDEX[db],"future history")
        v=roster.join(scored(x));v["FI"]=reg.fi;v["stage"]=reg.stage;v["db"]=db
        store.put(key,v.reset_index(),spec);parts.append(v)
        del a,x;gc.collect()
    d=pd.concat(parts);need(d.index.is_unique,"same participant across sources");return d

def add_content(frame):
    """Current original items and genuinely prior wave/block means. No dispersion or missingness summaries."""
    from native_v2 import Reader,paired_clock
    from forms_v2 import forms,INDEX,ncat
    from bindings import scales
    out=[]
    for db,g in frame.groupby("db",sort=False):
        g=g.copy();rr=Reader(db);index=INDEX[db];specs=[s for s in forms() if s["db"]==db]
        for s in scales(db):
            ids=g.family.eq(s["family"])
            if not ids.any():continue
            v=g.loc[ids,["item"+str(i+1) for i in range(len(s["items"]))]]
            need(not ((v.lt(0)|v.gt(1))&v.notna()).any().any(),"content scale")
            # Model-ready rows may have lost item columns; restore at caller if necessary.
            g.loc[ids,"ct_now_mean"]=v.mean(axis=1)
            g.loc[ids,"ct_now_"+s["family"]]=v.mean(axis=1)
        for cur in [s for s in specs if s["w"]==index]:
            b=cur["b"];hx="hx_"+b+"_mdistance"
            past=sorted([s for s in specs if s["b"]==b and s["w"]<index],key=lambda t:-t["w"])
            if not past:continue
            pp=pd.Index(g.person.unique(),name="person");older=pd.Series(np.nan,index=pp)
            for s in past:
                need(s['layout']==cur['layout'] or (db=='MHAS' and {s['layout'],cur['layout']}=={'yes12','yes01'}),"content scale changed")
                x=rr.get(s);dt=paired_clock(rr.time(s["w"]),rr.time(index)).reindex(pp)
                mean=x.mean(axis=1).reindex(pp)/(ncat(s)-1)
                older=older.fillna(mean.where(dt.gt(0)))
            g["ct_previous_"+b]=g.person.map(older)
        out.append(g)
    merged=pd.concat(out).reindex(frame.index)
    need(merged[["person","family"]].equals(frame[["person","family"]]),"content row order")
    return merged

def matrices(ctx,tr,evals,info,tab):
    from analysis_v2 import new_cols
    base="BD" if "D" in info else "B"
    if "R" in info:base+="R"
    mats,cats,_=ctx.h.matrices(tr,evals,base,tab)
    opts=list(new_cols(tr,"T1")) if "R" in info else []
    if "C" in info:opts+=sorted(k for k in tr if k.startswith("ct_"))
    opts=[k for k in opts if tr[k].nunique(dropna=True)>1 or (tr[k].isna().any() and tr[k].notna().any())]
    if opts:mats=[np.column_stack([m,z.reindex(columns=opts).to_numpy(dtype=float)]) for m,z in zip(mats,[tr,*evals])]
    return mats,cats

def oof_and_risk(ctx,store,mark):
    from sklearn.model_selection import GroupKFold
    from core41 import factory
    from predict import unique_predict
    t=ctx.tr.reset_index(drop=True);ids=t[["person","household"]].drop_duplicates().reset_index(drop=True)
    need(ids.person.is_unique,"person crosses household")
    ys=ctx.h.labels(ids.person,ctx.sources);res=[]
    for j,(tr,te) in enumerate(GroupKFold(3).split(ids,groups=ids.household)):
        a=t[t.person.isin(ids.iloc[tr].person)];b=t[t.person.isin(ids.iloc[te].person)]
        need(set(a.household).isdisjoint(b.household),"OOF family overlap")
        key="oof_"+str(j);spec={"scope":ctx.seal,"split":ctx.h.frame_hash(b[["person","household","family"]])}
        cached=store.get(key,spec)
        if cached is None:
            mark("OOF_"+str(j+1));(xt,xq),cats=matrices(ctx,a,[b],"BDR",True);m=factory(ctx.cfg["BDR"],cats)
            m.fit(xt,a.person.map(ys).to_numpy(int));need(list(m.classes_)==[0,1,2],"OOF classes")
            p=unique_predict(m,"class",xq,True)[:,2]
            cached=pd.DataFrame({"person":b.person,"risk":p}).groupby("person",sort=False).mean().reset_index()
            store.put(key,cached,spec);del m;gc.collect()
        res.append(cached)
    y=pd.concat(res).set_index("person",verify_integrity=True).risk
    need(set(y.index)==set(ids.person),"OOF coverage")
    cn=ctx.pool["BDR"].groupby("person").raw_p2.mean()
    return y,cn

def fit_domains(ctx,store,mark,dev,oof,china_risk):
    from local_models import learner,WEIGHTS
    from predict import unique_predict
    from run_evidence import OLD,read
    from xgboost import XGBRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer
    from sklearn.linear_model import Ridge
    t=ctx.tr.reset_index(drop=True);q=ctx.cn.reset_index(drop=True)
    def contentframe(f):
        if 'item1' not in f:
            keys=['person','family','household']
            orig=pd.concat([ctx.h.records(db) for db in f.db.unique()],ignore_index=True)
            f=f.merge(orig[keys+[k for k in orig if k.startswith("item") and k[4:].isdigit()]],on=keys,how='left',validate="one_to_one")
        return add_content(f)
    try:tc=contentframe(t);qc=contentframe(q);content=True;content_fault=""
    except PermissionError:raise
    except Exception as err:
        tc=qc=None;content=False;content_fault=type(err).__name__
        import traceback
        store.path("content_local_diagnostic").with_suffix(".txt").write_text(traceback.format_exc(),"utf8")
    errors=[];pred=pd.DataFrame(index=pd.Index(q.person.unique(),name="person"));sealed=[]
    previous_weight=WEIGHTS["reg"]
    distribution=[];content_coverage=[]
    for role,v in (("development household-OOF personal risk",oof),("China frozen full model personal risk",china_risk)):
        if v is None:distribution.append(dict(role=role,status="unavailable"));continue
        v=v.dropna()
        row=dict(role=role,people_band=band(len(v)))
        if len(v)>=100:row.update({"q"+str(j):round(float(v.quantile(j/100)),3) for j in (5,25,50,75,95)})
        distribution.append(row)
    if content:
        for role,f in (("development train",tc),("China",qc)):
            for (source,fam),g in f.groupby(["db","family"]):
                past=[k for k in g if k.startswith("ct_previous_")]
                good=g[past].notna().any(axis=1) if past else pd.Series(False,index=g.index)
                content_coverage.append(dict(role=role,source=source,questionnaire=fam,people_band=band(g.person.nunique()),
                    current_mean_available_band=band(g.loc[g.ct_now_mean.notna(),"person"].nunique()),
                    prior_mean_available_band=band(g.loc[good,"person"].nunique()),target_labels_used="no"))
    public=Path(__file__).resolve().parent.parent/"lqr_fi_v3/sources/tabpfn-v2-regressor.ckpt"
    # Original public checkpoint may only exist in the workspace distribution.
    lock=json.loads((Path(__file__).with_name("lineage.json")).read_text("utf8"))
    def pinned(p):
        if not p.is_file():return False
        with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()==lock["regressor_sha256"]
    regasset=Path(previous_weight) if pinned(Path(previous_weight)) else public
    valid_reg=pinned(regasset)
    tree=read(OLD/"receipts/development_choice.json")["per_algorithm"]["XGBoost"]["params"]
    for d in DOM:
        for method,info in [("TabPFN",k) for k in ("BD","BDR","BDC","BDCR")]+[("XGBoost",k) for k in ("BD","BDR")]+[("spline","risk")]:
            key="domain_"+d+"_"+method+"_"+info;spec={"scope":ctx.seal,"domain":d,"method":method,"info":info};start=perf_counter()
            try:
                old=store.get(key,spec);reuse=old is not None
                if old is None:
                    mark(key);train=(tc if "C" in info and content else t)
                    if "C" in info and not content:raise ValueError("content not verified")
                    train=train[train.person.map(dev[d]).notna()]
                    ids=train.person.drop_duplicates();labels=ids.map(dev[d])
                    need(len(ids)>=10 and labels.nunique()>1,"no development domain variation")
                    if method=="spline":
                        need(oof is not None and len(oof.reindex(ids).dropna())==len(ids),"OOF unavailable")
                        m=make_pipeline(SplineTransformer(n_knots=4,degree=3,knots="quantile",include_bias=False),Ridge(alpha=1.))
                        m.fit(oof.loc[ids].to_numpy()[:,None],labels)
                        rs=pd.Series(m.predict(china_risk.to_numpy()[:,None]),index=china_risk.index)
                    else:
                        tab=method=="TabPFN";(xt,xq),cats=matrices(ctx,train,[qc if "C" in info else q],info,tab)
                        if tab:
                            need(valid_reg,"approved original regression checkpoint not verified")
                            import local_models
                            # Only regression's public checkpoint is rebound, in memory, to the verified identical bytes.
                            local_models.WEIGHTS["reg"]=regasset
                            try:m=learner("tab","reg",cats,n_est=32)
                            finally:local_models.WEIGHTS["reg"]=previous_weight
                        else:m=XGBRegressor(**tree,learning_rate=ctx.h.CFG["learning_rate"],random_state=13,n_jobs=2,objective="reg:squarederror",tree_method="hist",verbosity=0)
                        m.fit(xt,train.person.map(dev[d]).to_numpy(float))
                        vals=unique_predict(m,"reg",xq,tab).reshape(-1)
                        rs=pd.Series(vals,index=q.person).groupby(level=0).mean()
                    need(np.isfinite(rs).all() and set(rs.index)==set(pred.index),"missing domain predictions")
                    old=pd.DataFrame({"person":rs.index,"raw":rs.values})
                    store.put(key,old,spec);del m;gc.collect()
                pred[key]=old.set_index("person",verify_integrity=True).raw.reindex(pred.index)
                sealed.append(key)
                errors.append(dict(domain=d,method=method,inputs=info,status="reused" if reuse else "fitted",fit_people_band=band(t.loc[t.person.map(dev[d]).notna(),"person"].nunique()),seconds=round(perf_counter()-start,2)))
            except PermissionError:raise
            except Exception as err:
                import traceback
                store.path(key+"_fault").with_suffix(".txt").write_text(traceback.format_exc(),"utf8")
                errors.append(dict(domain=d,method=method,inputs=info,status="not_estimable_or_failed",reason=type(err).__name__+(": "+str(err) if type(err) is ValueError and str(err) in {"content not verified","OOF unavailable","approved original regression checkpoint not verified","no development domain variation"} else "")))
                if "C" in info and not content:errors[-1]["content_failure_type"]=content_fault
    if sealed:store.seal("continuous_predictions",sealed)
    return pred,errors,distribution,content_coverage
