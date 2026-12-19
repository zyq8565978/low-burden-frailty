"""G18: isolate two current indicators only. No import-time access to research files."""
from pathlib import Path
import hashlib, json, os, subprocess, sys
HERE=Path(__file__).resolve().parent
DBS=("HRS","ELSA")
KINDS={"nrm":"extreme","grm":"lz"}
KEY=["db","person","family"]
COLS=["extreme","lz"]
SLOTS=[12,16]
def need(ok,why):
    if not ok:raise ValueError(why)
def sha(b):
    return hashlib.sha256(b).hexdigest()
def seal7(a):
    import numpy as np
    b=np.round(np.asarray(a,dtype="<f8"),7)
    b[b==0]=0.
    b[np.isnan(b)]=np.nan
    return sha(str(b.shape).encode()+b.tobytes(order="C"))
def input_seal(salt,frame,items,allowed):
    import numpy as np, pandas as pd
    x=np.array(items,dtype="<f8",copy=True)
    x[np.isnan(x)]=np.nan
    rows=pd.util.hash_pandas_object(frame,index=False).to_numpy("<u8")
    return sha(salt.encode()+rows.tobytes()+x.tobytes()+allowed.tobytes())
def require_inputs(a,b):
    for k in ("ref","score"):
        need(a[k]==b[k],"INPUT_"+k.upper()+"_DIFFERS")
def require_all(ref,now):
    keys={"train","query","labels","columns","train_x","query_x","blocks","background"}
    need(set(ref)==keys and now==ref,"ORIGINAL_FINGERPRINT_FAILED")
def audit_pair(old,new):
    require_inputs(old,new)
    jobs=[]
    for k in KINDS:
        a,b=old[k],new[k]
        need(a["ok"]==b["ok"],"CONVERGENCE_CHANGED")
        need(a["mask"]==b["mask"],"MISSINGNESS_CHANGED")
        if a["score7"]!=b["score7"]:
            need(a["ok"],"FAILED_FIT_HAS_NEW_SCORE")
            jobs.append(k)
    return jobs
def score(b,x,ids,allowed):
    import numpy as np
    return np.vstack([b.transform(x[i:i+1950],ids[i:i+1950],allowed[i:i+1950])[0][:,[1,5]]
                      for i in range(0,len(x),1950)])

def apply(frame,x,fixes):
    import numpy as np,pandas as pd
    need(fixes.db.isin(DBS).all() and not fixes.duplicated(KEY).any() and
         not frame.duplicated(KEY).any() and not np.isinf(fixes[COLS].to_numpy()).any(),"Bad keys or value")
    idx=fixes.set_index(KEY)
    match=idx.index.get_indexer(pd.MultiIndex.from_frame(frame[KEY]))
    scope=pd.MultiIndex.from_frame(frame[["db","family"]]).isin(pd.MultiIndex.from_frame(fixes[["db","family"]]))
    need(np.array_equal(scope,match>=0),"Incomplete key match")
    out=x.copy()
    if scope.any():
        out[np.ix_(scope,SLOTS)]=idx.iloc[match[scope]][COLS].to_numpy()
    need(np.array_equal(np.isnan(out),np.isnan(x)) and
         np.array_equal(out[~scope],x[~scope],equal_nan=True) and
         np.array_equal(np.delete(out,SLOTS,1),np.delete(x,SLOTS,1),equal_nan=True),"Out of scope")
    return out

def fit_isolated(jobs,src,cpu):
    """Local CPU math worker: only anonymous pattern frequencies, in memory, no disk."""
    import numpy as np
    inp={}
    for key,(a,k,kinds) in jobs.items():
        vals,count=np.unique(np.nan_to_num(a,nan=-1),axis=0,return_counts=True)
        inp[key]=(vals.astype(int).tolist(),count.tolist(),k,kinds)
    env=dict(os.environ,OPENBLAS_CORETYPE="Haswell",OPENBLAS_NUM_THREADS="24",ATEN_CPU_CAPABILITY="avx2",
             MKL_NUM_THREADS="2",OMP_NUM_THREADS="2",NUMEXPR_NUM_THREADS="2",TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    args=[sys.executable,"-I","-B","-X","utf8",str(HERE/"numeric_worker.py"),str(src),str(cpu or "")]
    p=subprocess.run(args,input=json.dumps(inp).encode(),capture_output=True,env=env)
    need(p.returncode==0,"CPU_REPLAY_UNAVAILABLE")
    obj=json.loads(p.stdout)
    need(set(inp)==set(obj),"Missing form")
    for key,results in obj.items():
        need(set(results)==set(jobs[key][2]),"Missing fit")
        for r in results.values():
            for name in ("theta","logp","lw","z0","z1"):
                r[name]=np.asarray(r[name],dtype=float)
                need(np.isfinite(r[name]).all(),"Nonfinite parameter")
    return obj
