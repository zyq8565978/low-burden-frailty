"""Read only the HRS and ELSA current instruments after the local researcher gate."""
from pathlib import Path
import os,sys,json
from repair_core import DBS,COLS,KINDS,sha,need,input_seal,seal7,score

def verify_src(v3,pins):
    for file,digest in pins.items():
        path=v3/"src"/file
        need(path.resolve()==path and sha(path.read_bytes())==digest,"SOURCE_MISMATCH")

def stage(salt,rows,X,allow,battery,ref_sig,old_scores):
    import numpy as np
    out={"ref":sha((salt+ref_sig).encode()),"score":input_seal(salt,rows,X,allow)}
    for j,k in enumerate(KINDS):
        fit=getattr(battery,k)
        vals=old_scores[:,j]
        need(not np.isinf(vals).any() and (fit["ok"] or np.isnan(vals).all()),"INVALID_SCORES")
        params=b"".join(np.ascontiguousarray(fit[n],dtype="<f8").tobytes() for n in ("theta","logp","lw","z0","z1"))
        out[k]=dict(ok=bool(fit["ok"]),iterations=int(fit["iterations"]),gradient=float(fit["gradient"]),
                    params=sha(salt.encode()+params),mask=sha(salt.encode()+np.isnan(vals).tobytes()),
                    score7=sha((salt+seal7(vals)).encode()))
    return out

def collect(site,salt):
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
        f=get("features_"+db,columns=["person","family","db",*COLS])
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
            local[key]=(R,k,b,X,z.person.to_numpy(),permit,cached)
    need(len(report)==19,"EXPECTED_19_FORMS")
    return report,local

def recalculate(old,now,local,cpu,src,report):
    import pandas as pd,numpy as np
    from repair_core import fit_isolated,audit_pair
    need(old["forms"].keys()==now.keys(),"FORM_SET")
    jobs={}
    for name,x in now.items():
        status=report[name]=dict()
        a=old["forms"][name]
        try:kinds=audit_pair(a,x)
        except ValueError as e:
            status["stop"]=str(e)
            raise
        status["input_equal"]=True
        for kind,col in KINDS.items():
            status[col]=dict(old_ok=a[kind]["ok"],iterations_equal=a[kind]["iterations"]==x[kind]["iterations"],
                parameters_equal=a[kind]["params"]==x[kind]["params"],score_mismatch=kind in kinds)
        if kinds:
            R,k,*_=local[name]
            jobs[name]=(R,k,kinds)
    print("Original inputs matched. Forms requiring isolated replay:",len(jobs),flush=True)
    results=fit_isolated(jobs,src,cpu) if jobs else {}
    frames=[]
    for key,fits in results.items():
        R,k,b,X,ids,allow,cached=local[key]
        a=old["forms"][key]
        for kind,fit in fits.items():
            need(fit["ok"]==a[kind]["ok"],"REPLAY_CONVERGENCE")
            setattr(b,kind,fit)
        y=score(b,X,ids,allow)
        after=stage(old["salt"],cached[["person"]],X,allow,b,"unused",y)
        fixed=cached.copy()
        for kind in fits:
            col=KINDS[kind]
            status=report[key][col]
            status["replay_parameters_equal"]=after[kind]["params"]==a[kind]["params"]
            status["replay_score7_equal"]=after[kind]["score7"]==a[kind]["score7"]
            need(after[kind]["mask"]==a[kind]["mask"],"REPLAY_MASK")
            fixed[col]=y[:,list(KINDS).index(kind)]
        frames.append(fixed)
    need(frames,"NO_AFFECTED_FORM")
    return pd.concat(frames,ignore_index=True)
