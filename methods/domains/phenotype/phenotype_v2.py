"""Restricted-side computations from IN-MEMORY approved frames. This module does no I/O.

Results returned are internal: even counts and small cells need operator release review.
Reference data: unique global person index; household, source, FI and DOMAINS.
No questionnaire inputs or predicted risks ever enter LPA.
"""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd

DOMAINS = ("adl", "iadl", "mobility", "mood", "cognition")
SEED = 20261208


def need(ok, message):
    if not ok:
        raise ValueError(message)


def eligible(frame):
    need(frame.index.is_unique and not frame.index.hasnans, "reference must be unique persons")
    need(frame[["source", "household"]].notna().all().all(), "source/namespaced household missing")
    v = frame.loc[:, ["FI", *DOMAINS]].to_numpy(float)
    need(np.all(np.isnan(v) | ((0 <= v) & (v <= 1))), "FI/domains must be observed 0–1 scores or NA")
    return frame[frame.FI.ge(.20) & frame.loc[:, DOMAINS].notna().all(axis=1)].copy()


def posterior(x, model):
    x = np.asarray(x, float)
    means, var, mass = model["means"], model["variance"], model["mass"]
    need(x.ndim == 2 and x.shape[1] == 5 and np.isfinite(x).all(), "unscorable reference row")
    logp = np.log(mass) - .5 * (np.log(2*np.pi*var).sum() +
              (((x[:, None, :]-means)**2)/var).sum(axis=2))
    m = logp.max(1, keepdims=True)
    denom = np.exp(logp-m).sum(1, keepdims=True)
    return np.exp(logp-m)/denom, float((m+np.log(denom)).sum())


def fit_lpa(x, k, seed, starts=6):
    """Maximum likelihood with common diagonal covariance, no hidden rescaling."""
    x = np.asarray(x, float)
    need(len(x) >= k and k in range(1,5) and np.isfinite(x).all(), "unsupported K or missing labels")
    best = None
    rng = np.random.default_rng(seed)
    for start in range(1 if k == 1 else starts):
        model = dict(means=x[rng.choice(len(x), k, replace=False)].copy(),
                     variance=x.var(0).clip(1e-4), mass=np.full(k,1/k))
        prev = -np.inf
        for step in range(400):
            pp, ll = posterior(x, model)
            if ll < prev - 1e-6*len(x):
                break
            if abs(ll-prev) <= 1e-7*len(x):
                # Label order is purely a reproducibility convention (not chosen on outcome).
                order = sorted(range(k), key=lambda j:tuple(model["means"][j]))
                candidate = dict(means=model["means"][order], variance=model["variance"].copy(),
                                 mass=model["mass"][order], ll=ll, steps=step, start=start)
                if best is None or ll > best["ll"]:
                    best = candidate
                break
            n = pp.sum(0)
            if np.min(n) < 1e-7:
                break
            mu = (pp.T@x)/n[:,None]
            # Weighted sum of squared residuals with shared, constrained variance.
            var = ((x*x).sum(0) - (n[:,None]*mu*mu).sum(0))/len(x)
            model = dict(means=mu, variance=var.clip(1e-4), mass=n/len(x))
            prev = ll
    return best


def crossed(mu):
    return any((d:=mu[i]-mu[j]).min() <= -.05 and d.max() >= .05
               for i,j in itertools.combinations(range(len(mu)),2))


def composition(frame,k):
    """Look for the same pair of profiles crossing on the same axes within a fixed FI band."""
    patterns=set()
    for band,g in frame.groupby("FI_band",observed=True):
        centers={}
        for j in range(k):
            a=g[g.profile.eq(j)]
            if len(a)>=100 and a.household.nunique()>=10:
                centers[j]=a.loc[:,DOMAINS].mean().to_numpy()
        for i,j in itertools.combinations(sorted(centers),2):
            delta=centers[i]-centers[j]
            for hi in np.flatnonzero(delta>=.05):
                for lo in np.flatnonzero(delta<=-.05):
                    patterns.add((str(band),i,j,DOMAINS[hi],DOMAINS[lo]))
    return patterns


def discover(train_frame):
    """No China argument. Caller must lock returned rule + parameters BEFORE China use."""
    need(not train_frame["source"].isin(["CHARLS", "China"]).any(), "China cannot define reference")
    tr = eligible(train_frame)
    if "role" in tr: need(tr.role.eq("train").all(), "reference includes a nontraining person")
    x = tr.loc[:, DOMAINS].to_numpy(float)
    need(len(x) >= 4 and np.all(np.ptp(x, axis=0)>0), "lacking complete five-domain support/variation")
    candidates, fits, summary = [], {}, []
    for k in range(1,5):
        model = fit_lpa(x, k, SEED+k)
        if model is None:
            candidates.append(dict(K=k, converged=False, admissible=False))
            continue
        pp, ll = posterior(x, model)
        cls = pp.argmax(1)
        shares = np.bincount(cls,minlength=k)/len(x)
        ave = [pp[cls==j,j].mean() if np.any(cls==j) else 0 for j in range(k)]
        # 5 common variances, 5 means per class, and K-1 independent weights.
        bic = -2*ll+(5+5*k+k-1)*np.log(len(x))
        ok = bool(min(shares)>=.05 and min(ave)>=.70)
        detail={}
        for j in range(k):
            detail["n_"+str(j)]=int(np.count_nonzero(cls==j))
            detail["post_"+str(j)]=float(ave[j])
        candidates.append(dict(K=k,converged=True,BIC=bic,loglik=ll,min_modal_share=min(shares),
                               min_class_posterior=min(ave),admissible=ok,crossing=crossed(model["means"]),**detail))
        fits[k]=model
    need(any(r["admissible"] for r in candidates),"no admissible candidate")
    k=min([r for r in candidates if r["admissible"]],key=lambda r:(r["BIC"],r["K"]))["K"]
    model=fits[k]
    fold_rng=np.random.default_rng(SEED+50)
    groups = [np.asarray(z) for z in tr.groupby("household",sort=True).indices.values()]
    for rep in range(20 if k>1 else 0):
        idx = np.concatenate([groups[u] for u in fold_rng.integers(len(groups),size=len(groups))])
        alt=fit_lpa(x[idx], k, SEED+100+rep)
        if alt is None:
            summary.append(dict(repeat=rep+1,converged=False,reproduced=False))
            continue
        perm=min(itertools.permutations(range(k)),key=lambda p:((alt["means"][list(p)]-model["means"])**2).sum())
        dif=np.abs(alt["means"][list(perm)]-model["means"])
        ash=np.bincount(posterior(x[idx],alt)[0].argmax(1),minlength=k)/len(idx)
        ok=bool(dif.max()<=.10 and min(ash)>=.05 and crossed(alt["means"]))
        summary.append(dict(repeat=rep+1,converged=True,max_centroid_displacement=dif.max(),
                            min_class_fraction=min(ash),crossing=crossed(alt["means"]),reproduced=ok))
    stable=k>1 and crossed(model["means"]) and sum(r["reproduced"] for r in summary)>=16
    return model, pd.DataFrame(candidates), pd.DataFrame(summary), bool(stable)


def assign(frame, model):
    sub=eligible(frame)
    pp=posterior(sub.loc[:, DOMAINS].to_numpy(float),model)[0] if len(sub) else np.empty((0,len(model["mass"])))
    return sub.assign(profile=np.argmax(pp,axis=1), posterior_max=np.max(pp,axis=1),
                      FI_band=pd.cut(sub.FI,[.2,.3,.4,np.inf],labels=[".20–<.30",".30–<.40",".40+"],right=False))


def reference_tables(frame, model):
    sub=assign(frame,model)
    coverage=[]
    for source,g in frame.groupby("source",sort=True):
        f=g.FI.ge(.20); scored=g.loc[:,DOMAINS].notna()
        coverage.append(dict(source=source, eligible_people=len(g),known_FI=g.FI.notna().sum(),
                             frail=f.sum(),frail_all5=(f&scored.all(axis=1)).sum(),
                             **{"frail_scored_"+d:(f&scored[d]).sum() for d in DOMAINS}))
    profiles=[]
    for subset,z in [("all",sub),*sub.groupby("source",sort=True)]:
        for band,u in [("all",z),*z.groupby("FI_band",observed=True)]:
            for j in range(len(model["mass"])):
                g=u[u.profile.eq(j)]
                r=dict(source=subset,FI_band=band,profile=j,n=len(g),denominator=len(u))
                if len(g):
                    r.update(g.loc[:,DOMAINS].mean().to_dict(),FI_mean=g.FI.mean(),FI_q25=g.FI.quantile(.25),
                             FI_median=g.FI.median(),FI_q75=g.FI.quantile(.75),mean_posterior=g.posterior_max.mean())
                profiles.append(r)
    return pd.DataFrame(coverage),pd.DataFrame(profiles)


def fit_risk_map(oof_risk,labels,k):
    need(oof_risk.index.is_unique and labels.index.is_unique and
         set(oof_risk.index)==set(labels.index), "P-risk must use exactly the same training labels")
    x=np.asarray(oof_risk.loc[labels.index],float); y=np.asarray(labels,int)
    need(np.isfinite(x).all() and ((x>=0)&(x<=1)).all() and set(y)==set(range(k)),"invalid OOF risk or labels")
    cuts=np.unique(np.quantile(x,np.arange(1,10)/10))
    cuts=cuts[(cuts>x.min())&(cuts<x.max())]
    b=np.searchsorted(cuts,x,side="right")
    cnt=np.bincount(b*k+y,minlength=(len(cuts)+1)*k).reshape(-1,k)+1.
    return cuts,cnt/cnt.sum(1)[:,None]


def risk_predict(risk, mapping):
    need(np.isfinite(risk).all() and ((risk>=0)&(risk<=1)).all(),"invalid frozen risk")
    cuts, table=mapping
    return pd.DataFrame(table[np.searchsorted(cuts,risk,side="right")],index=risk.index)


def fit_predict_forms(train_forms, eval_forms, labels, model_factory, cfg, matrices, predict_unique,
                      store=None, signature=None, mark=lambda stage:None):
    """Fitted with equal people/forms, frozen BDR budget for all 3 arms. No FI/China labels here.
    matrices(train,eval,input) -> xt,xe,cats,feature_names from frozen project adapters.
    predict_unique(model,x) should call existing unique_predict('class'), NOT fixed-three h.predict.
    Local caller seals predictions and train/eval row fingerprints before evaluation.
    """
    tr=train_forms[train_forms.person.isin(labels.index)].copy(); ev=eval_forms
    need(labels.index.is_unique and set(tr.person)==set(labels.index),"unmatched training labels")
    need(not tr.duplicated(["person","family"]).any() and not ev.duplicated(["person","family"]).any(),"duplicate person/form")
    need(set(tr.person).isdisjoint(ev.person) and set(tr.household).isdisjoint(ev.household),"role leak")
    y=tr.person.map(labels).to_numpy(int); ids=np.arange(labels.nunique())
    need(len(ids)>1 and set(y)==set(ids),"missing fitted class")
    preds={}; keys=[]
    for arm,inp in (("P0","BD"),("P1","BR"),("P2","BDR")):
        xt,xe,cats,names=matrices(tr,ev,inp)
        need(len(xt)==len(tr) and len(xe)==len(ev) and len(names)==xt.shape[1],"matrix mismatch")
        need(not (set(map(str.lower,names))&set(["fi","fi30","stage","profile","posterior_max",*DOMAINS])),
             "reference variable in predictor list")
        key="phenotype_"+arm; keys.append(key)
        spec=dict(signature=signature,arm=arm,config=cfg,variables=list(names),cats=list(map(int,cats)),
                  xtrain=_array_hash(xt),xeval=_array_hash(xe),labels=_array_hash(y),
                  train_rows=_frame_hash(tr[["person","household","family"]]),
                  target_rows=_frame_hash(ev[["person","household","family"]]))
        old=store.get(key,spec) if store is not None else None
        if old is not None:
            preds[arm]=old.set_index("person",verify_integrity=True)
            need(list(preds[arm].columns)==["p"+str(i) for i in ids],"cached class labels/order differ")
            preds[arm].columns=ids
            need(set(preds[arm].index)==set(ev.person),"cached prediction roster differs")
            continue
        mark("PHENOTYPE_"+arm+"_FIT")
        model=model_factory(cfg,cats)
        model.fit(xt,y)
        cols=np.asarray(model.classes_)
        need(set(cols)==set(ids) and len(cols)==len(ids),"class mapping mismatch")
        p=np.asarray(predict_unique(model,xe))[:,np.argsort(cols)]
        need(p.shape==(len(ev),len(ids)) and np.isfinite(p).all() and np.min(p)>=0 and
             np.allclose(p.sum(1),1,atol=1e-5),"invalid multiclass output")
        preds[arm]=pd.DataFrame(p,index=pd.Index(ev.person,name="person")).groupby(level=0,sort=False).mean()
        if store is not None:
            saved=preds[arm].copy()
            saved.columns=["p"+str(i) for i in ids]
            store.put(key,saved.reset_index(),spec)
        del model
    if store is not None: store.seal("phenotype_ai",keys)
    return preds


def _frame_hash(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df,index=True).values.tobytes()).hexdigest()


def _array_hash(x):
    a=np.ascontiguousarray(x); h=hashlib.sha256(str((a.shape,a.dtype)).encode())
    h.update(a.view(np.uint8));return h.hexdigest()


def metric_draws(y,p,groups,W):
    """Original household resampling weights, paired and reused for every candidate.
    Equal-cost classes; AP (noninterpolated PR area). Ties are evaluated jointly.
    """
    y=np.asarray(y,int); p=np.asarray(p,float); k=p.shape[1]; out={}
    need(np.isfinite(p).all() and np.min(p)>=0 and np.allclose(p.sum(1),1,atol=1e-5),"invalid probabilities")
    groups=np.asarray(groups,int).ravel()
    need(len(groups)==len(y)==len(p) and set(y)<=set(range(k)),"metric dimensions mismatch")
    ph=p.argmax(1); codes=y*k+ph
    sort=[np.unique(p[:,j],return_inverse=True)[1].ravel() for j in range(k)]
    for row,wh in enumerate(W):
        w=wh[groups]; cm=np.bincount(codes,weights=w,minlength=k*k).reshape(k,k)
        rsum,csum=cm.sum(1),cm.sum(0); rowvals={}
        aucs,aps=[],[]
        for j,ranks in enumerate(sort):
            pos=np.bincount(ranks,weights=w*(y==j),minlength=ranks.max()+1)
            neg=np.bincount(ranks,weights=w*(y!=j),minlength=len(pos))
            if pos.sum() and neg.sum():
                auc=(pos@(neg.cumsum()-.5*neg))/(pos.sum()*neg.sum())
                ps,ts=pos[::-1].cumsum(),(pos+neg)[::-1].cumsum()
                ap=pos[::-1]@np.divide(ps,ts,out=np.zeros_like(ps),where=ts>0)/pos.sum()
            else: auc=ap=np.nan
            aucs.append(auc);aps.append(ap);rowvals["AUC_profile_"+str(j)]=auc
        rowvals.update(macro_AUC=np.mean(aucs),macro_AP=np.mean(aps),
                       balanced_accuracy=np.mean(np.diag(cm)/rsum) if np.all(rsum>0) else np.nan,
                       macro_F1=np.mean(2*np.diag(cm)/(rsum+csum)) if np.all(rsum>0) else np.nan)
        for name,val in rowvals.items():out.setdefault(name,np.full(len(W),np.nan))[row]=val
    return out


def run(ctx,store,mark,devdomains,chinadomains,oof,china_risk):
    """Authorised *local* caller supplies data/secure checkpoint store, frozen assets,
    OOF risk from verified upstream held-out folds and a LAZY Chinese reference provider.
    Returned tables are aggregates only; caller must still apply operator review.
    """
    from core41 import factory
    from predict import unique_predict
    from analysis_v2 import mat
    from metrics import household_draws,summary,safe_cells
    from rules21 import band
    tables={f"phenotype_{n}.csv":[] for n in ("reference_mapping","lpa_selection","profiles","prediction",
                        "paired_increment","confusion_matrix","calibration","decision")}
    def put(table,**r): tables["phenotype_"+table+".csv"].append(r)
    def ref(raw,forms,role):
        need(raw.index.is_unique and not raw.index.hasnans,"duplicate reference person")
        persons=forms[["person","household","db"]].drop_duplicates().set_index("person",verify_integrity=True)
        need(persons.index.isin(raw.index).all(),"frozen roster missing from reference; include unavailable labels as NA")
        v=raw.loc[persons.index].copy();need(v.household.equals(persons.household),"household key mismatch")
        if "db" in v: need(v.db.astype(str).equals(persons.db.astype(str)),"source mismatch")
        return v.assign(source=persons.db,role=role)
    tr,ca=ref(devdomains,ctx.tr,"train"),ref(devdomains,ctx.ca,"calibrate")
    need(set(tr.index).isdisjoint(ca.index) and set(tr.household).isdisjoint(ca.household),"role overlap")
    def coverage(f,role):
        for source,g in [("all",f),*f.groupby("source",sort=True)]:
            fs=g.FI.ge(.20); s=g.loc[:,DOMAINS].notna()
            for item,mask in [("all frozen people",np.ones(len(g),bool)),("known FI",g.FI.notna()),
                ("FI >= .20",fs),("frail and complete five domains",fs&s.all(axis=1)),
                *[(d+" eligible in frail",fs&s[d]) for d in DOMAINS]]:
                put("reference_mapping",role=role,source=source,metric=item,people_band=band(int(mask.sum())))
    def tabulate(f,role,m):
        z=assign(f,m)
        for src,g in [("pooled",z),*z.groupby("source",sort=True)]:
            for fb,v in [("all",g),*g.groupby("FI_band",observed=True)]:
                for j in range(len(m["mass"])):
                    w=v[v.profile.eq(j)]; ok=len(w)>=100 and w.household.nunique()>=10
                    row=dict(role=role,source=src,FI_band=str(fb),profile=j,people_band=band(len(w)),
                             households_band=band(w.household.nunique()),status="estimated" if ok else "limited")
                    if ok:
                        row.update({d:round(float(w[d].mean()),3) for d in DOMAINS})
                        row.update(FI_mean=round(float(w.FI.mean()),3),FI_median=round(float(w.FI.median()),3),
                                   FI_q25=round(float(w.FI.quantile(.25)),3),FI_q75=round(float(w.FI.quantile(.75)),3),
                                   posterior_mean=round(float(w.posterior_max.mean()),3))
                    put("profiles",**row)
        return z
    coverage(tr,"train");coverage(ca,"calibrate")
    t=eligible(tr); scheme="shared diagonal covariance, variance floor .0001; development BIC; 6 fixed starts"
    # Even if development support fails, record Chinese COVERAGE but never use it to override the decision.
    if len(t)<4 or np.any(np.ptp(t.loc[:,DOMAINS].to_numpy(float),axis=0)==0):
        put("decision",status="NOT_ESTIMABLE",reason="insufficient dev complete five-domain support/variation")
        coverage(ref(chinadomains(),ctx.cn,"China"),"China");return tables
    sig=dict(algorithm=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),version=2,seed=SEED,scheme=scheme,
             dev=_frame_hash(tr[["household","FI",*DOMAINS]].sort_index()))
    key="phenotype_reference_lock"
    saved=store.get(key,sig)
    if saved is None:
        mark("PHENOTYPE_LPA_DEVELOPMENT")
        m,cand,boots,stable=discover(tr)
        metadata=dict(model={n:(m[n].tolist() if isinstance(m[n],np.ndarray) else m[n]) for n in m},
                      stable=stable,candidates=cand.to_json(orient="records"),replicates=boots.to_json(orient="records"))
        store.put(key,pd.DataFrame(dict(lock_json=[json.dumps(metadata)])),sig)
    else:
        metadata=json.loads(saved.lock_json.iloc[0]);m=metadata["model"]
        for n in ("means","mass","variance"):m[n]=np.array(m[n])
        stable=bool(metadata["stable"]);cand=pd.DataFrame(json.loads(metadata["candidates"]))
        boots=pd.DataFrame(json.loads(metadata["replicates"]))
    store.seal("phenotype_reference",[key])
    k=len(m["mass"])
    for r in cand.to_dict("records"):
        kk=int(r["K"]);enough=len(t)>=100 and t.household.nunique()>=10
        ok=enough and all(pd.notna(r.get("n_"+str(j))) and r["n_"+str(j)]>=100 for j in range(kk))
        row={a:r[a] for a in ("K","converged","admissible")}
        for nm in ("BIC","loglik","min_modal_share","min_class_posterior","crossing"):
            if ok and pd.notna(r.get(nm)):row[nm]=bool(r[nm]) if nm=="crossing" else round(float(r[nm]),3)
        put("lpa_selection",type="development_candidate",**row,selected=kk==k)
        for j in range(kk):
            cnt=r.get("n_"+str(j))
            if pd.isna(cnt):continue
            detail=dict(people_band=band(int(cnt)))
            if ok:
                detail.update(fraction=round(float(cnt/len(t)),3),mean_posterior=round(float(r["post_"+str(j)]),3))
            put("lpa_selection",type="development_class",K=kk,profile=j,**detail)
    # Stability diagnostics are aggregate summaries, not per-resample class sizes.
    if len(boots):
        vb=boots[boots.converged]
        put("lpa_selection",type="development_household_resampling",K=k,planned=20,converged=int(len(vb)),
            reproduced=int(boots.reproduced.sum()))
    train_ref=tabulate(tr,"train",m);tabulate(ca,"calibrate",m)
    sig["reference_parameters"]=hashlib.sha256(json.dumps({n:m[n].tolist() for n in ("means","variance","mass")},sort_keys=True).encode()).hexdigest()
    center=m["mass"]@m["means"]
    for j,v in enumerate(m["means"]):
        if sum(train_ref.profile==j)<100:continue
        standout=np.flatnonzero((v-center)>=.05)
        dominant="/".join(DOMAINS[h] for h in sorted(standout,key=lambda h:-v[h]+center[h])) or "no elevated domain"
        put("decision",status="DEVELOPMENT_PROFILE_DESCRIPTION",profile=j,description=dominant,
            basis="domains >=.05 above development mean; descriptive, not a clinical diagnosis")
    put("decision",status="FROZEN_DEVELOPMENT",K=k,distinct_stable_candidate=stable,method=scheme)
    if stable:
        def matrix(train,target,i):
            if i=="BD":
                (a,b),cats,prep=ctx.h.matrices(train,[target],i,True);return a,b,cats,prep["columns"]
            (a,b),cats,hx=mat(ctx.h,train,[target],i,"T1")
            _,_,prep=ctx.h.matrices(train,[],i,True)
            return a,b,cats,prep["columns"]+hx
        # Predict all eligible Chinese feature rows, before opening China domain labels.
        pp=fit_predict_forms(ctx.tr,ctx.cn,train_ref.profile,factory,ctx.cfg["BDR"],matrix,
                             lambda model,x:unique_predict(model,"class",x,True),store,sig,mark)
        if oof is not None and china_risk is not None:
            o=oof.reindex(train_ref.index); c=china_risk.reindex(pp["P2"].index)
            if o.notna().all() and c.notna().all():
                spec=dict(signature=sig,training=_frame_hash(pd.concat([o,train_ref.profile],axis=1)),
                          eval_risk=_frame_hash(c.to_frame()),rule="train quantile, <=10 bins; Laplace +1")
                keyrisk="phenotype_risk_mapping"
                savedrisk=store.get(keyrisk,spec)
                if savedrisk is None:
                    cuts,probs=fit_risk_map(o,train_ref.profile,k)
                    store.put(keyrisk,pd.DataFrame(dict(cuts=[json.dumps(cuts.tolist())],
                                                        probs=[json.dumps(probs.tolist())])),spec)
                else:
                    cuts=np.array(json.loads(savedrisk.cuts.iloc[0]));probs=np.array(json.loads(savedrisk.probs.iloc[0]))
                pp["P-risk"]=risk_predict(c,(cuts,probs))
                store.seal("phenotype_single_risk",[keyrisk])
            else:put("decision",status="P_RISK_NOT_ESTIMABLE",reason="OOF or China frozen risk does not cover same roster")
        else:put("decision",status="P_RISK_NOT_ESTIMABLE",reason="missing verified OOF risks")
    cn=ref(chinadomains(),ctx.cn,"China");coverage(cn,"China")
    cn_ref=tabulate(cn,"China",m)
    cross_dev=composition(train_ref,k);cross_china=composition(cn_ref,k)
    reproduced=cross_dev&cross_china
    put("decision",status="SAME_SEVERITY_CROSSING",identical_pattern_in_dev_and_China=bool(reproduced),
        replicated_patterns="; ".join(":".join(map(str,x)) for x in sorted(reproduced)),
        definition="same FI band, same class pair, same two domains crossing by >=.05, both strata supported")
    if not stable:
        put("decision",status="NO_SUPPORTED_DISCRETE_TARGET",reason="K=1, no domain crossing or inadequate development stability; no classifier fit")
        return tables
    mark("PHENOTYPE_CHINA_EVALUATION")
    target=cn.sort_index(); uniq,groups=np.unique(target.household.to_numpy(),return_inverse=True)
    gid=pd.Series(groups.ravel(),index=target.index);W=household_draws(len(uniq))
    subsets=[("all",cn_ref),("posterior >= .70",cn_ref[cn_ref.posterior_max.ge(.70)]),*cn_ref.groupby("FI_band",observed=True)]
    for sn,z in subsets:
        y=z.profile.to_numpy(int); n=len(z)
        cc=np.bincount(y,minlength=k); enough=n>=100 and z.household.nunique()>=10
        class_ok=(cc>=10)&((n-cc)>=10)
        ok=bool(enough and np.all(class_ok))
        put("decision",status="CHINA_EVALUATION_COVERAGE",subset=str(sn),people_band=band(n),all_classes_supported=ok)
        macro={}
        for arm,frame in pp.items():
            if not enough or not class_ok.any():
                put("prediction",subset=str(sn),arm=arm,metric="macro_AUC",status="unsupported or disclosure-limited")
                continue
            p=frame.loc[z.index].to_numpy(float); draws=metric_draws(y,p,gid.loc[z.index],W)
            for metric,v in draws.items():
                estimable=class_ok[int(metric.rsplit("_",1)[1])] if metric.startswith("AUC_profile_") else ok
                if estimable:put("prediction",subset=str(sn),arm=arm,metric=metric,**summary(v))
                else:put("prediction",subset=str(sn),arm=arm,metric=metric,status="unsupported class; fixed macro not redefined")
            if ok:macro[arm]=draws["macro_AUC"]
            cm=np.bincount(y*k+p.argmax(1),minlength=k*k).reshape(k,k)
            for j,crow in enumerate(cm):
                for h,count in enumerate(crow):put("confusion_matrix",subset=str(sn),arm=arm,actual=j,predicted=h,people_band=band(int(count)))
            for j in range(k):
                bi=np.minimum((p[:,j]*10).astype(int),9)
                for b in range(10):
                    keep=bi==b; obs=y[keep]==j; sufficient=keep.sum()>=100 and safe_cells(np.array([obs.sum(),len(obs)-obs.sum()]))
                    row=dict(subset=str(sn),arm=arm,profile=j,decile_of_probability_scale=b+1,people_band=band(int(keep.sum())))
                    if sufficient:row.update(predicted=round(float(p[keep,j].mean()),3),observed=round(float(obs.mean()),3))
                    put("calibration",**row)
        for other in ("P0","P-risk"):
            if "P2" in macro and other in macro:
                put("paired_increment",subset=str(sn),contrast="P2 minus "+other,metric="macro_AUC",**summary(macro["P2"]-macro[other]))
            else:put("paired_increment",subset=str(sn),contrast="P2 minus "+other,metric="macro_AUC",status="not estimable/disclosure limited")
    return tables
