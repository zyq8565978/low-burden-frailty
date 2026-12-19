"""Aggregate column diagnostics only. Never authorizes the benchmark."""
import hashlib
import json
from pathlib import Path
from importlib.metadata import version
import sys

KIT = Path(__file__).resolve().parent
MANIFEST = "4ff9108af68d8c9b004032bc2d8ce616b027eb701619350f267728892ee5ca62"
REFERENCE = "f95102c033a11b17b3b3cbff02a6fa128abe31e9845a8f6def6c67937b3368e1"
PAIR = "be4f6f757f14a5f7610acf8da3e7302cd6ed8b7a295ead16c95d2ecd68a8293c"
SOURCES = ("HRS", "ELSA", "MHAS", "SHARE")
MATRICES = ("train_x","query_x")
SCHEMA = "G18-column-diagnosis-v1"

def sha(b):
    return hashlib.sha256(b).hexdigest()

def bind(root):
    if not root.is_dir() or root.resolve()!=root or sha((root/"pair5070.py").read_bytes())!=PAIR:
        raise RuntimeError("Original G18 kit not verified.")
    sys.path.insert(0,str(root))
    import pair5070 as pair
    pair.need(pair.HERE==root,"Wrong kit path")
    return pair

def runtime():
    from threadpoolctl import threadpool_info
    return dict(python=sys.version.split()[0], packages={k:version(k) for k in
                ("torch","numpy","scipy","pandas","pyarrow","scikit-learn")},
                pools=[{k:x.get(k) for k in ("internal_api","num_threads","architecture","version")}
                       for x in threadpool_info()])

def column(v,domain,full):
    import numpy as np
    a=np.asarray(v,dtype="<f8")
    mask=np.isnan(a)
    # No small source cells, individual hashes, scalar values, counts, or raw rows.
    if not full and np.count_nonzero(~mask)<10:
        return None
    def seal(x):
        return sha(domain+b"\0"+str(x.shape).encode()+b"\0"+x.tobytes(order="C"))
    def rnd(digits):
        b=np.round(a,digits)
        b[b==0]=0.
        b[np.isnan(b)]=np.nan
        return b
    b=rnd(7)
    out={"missing":seal(mask),"r7":seal(b)}
    if full:
        out.update(sorted7=seal(np.sort(b)),r5=seal(rnd(5)),r3=seal(rnd(3)))
    return out

def signatures(matrix,frame,x,names,salt):
    import numpy as np
    from pair5070 import need
    sources=SOURCES+(("CHARLS",) if matrix=="query_x" else ())
    need(set(frame.db)==set(sources) and len(names)==len(set(names))==58 and
         x.shape==(len(frame),58) and not np.isinf(x).any(),"Unexpected feature layout")
    result={}
    for source in ("ALL",)+sources:
        take=slice(None) if source=="ALL" else frame.db.eq(source).to_numpy(bool)
        if source!="ALL" and frame.loc[take,"person"].nunique()<10:
            continue
        result[source]={}
        import pandas as pd
        groups=pd.factorize(frame.loc[take,"person"])[0]
        for j,name in enumerate(names):
            v=x[take,j]
            ok=np.isfinite(v)
            if ok.any() and np.unique(groups[ok]).size<10:
                result[source][name]=None
                continue
            key="|".join((salt,matrix,source,name)).encode("utf8")
            result[source][name]=column(v,key,source=="ALL")
    return result

def inspect_inputs(ref,t,q,xt,xq,y,cats,names,salt,original):
    from pair5070 import select,fingerprint,need
    from aggregate import NAMES
    need(tuple(names)==NAMES,"Schema changed")
    idx,pick=select(t,q)
    actual=fingerprint(t,q,xt,xq,y,cats,idx,pick)
    need(set(actual)==set(ref["checks"]),"Unexpected check keys")
    diff=[k for k in actual if actual[k]!=ref["checks"][k]]
    need(not diff if original else set(diff)<=set(MATRICES),
         "Original reference or roster check failed: "+",".join(diff))
    parts={k:signatures(k,f,x,names,salt) for k,f,x in
           zip(MATRICES,(t,q),(xt,xq))}
    return dict(schema=SCHEMA,reference=REFERENCE,salt=salt,platform=runtime(),parts=parts),diff

def compare(old,new,diff):
    from pair5070 import need
    need(all(new[k]==old[k] for k in ("schema","reference","salt")),"Unexpected receipt")
    changes=[]
    for matrix in MATRICES:
        a,b=(r["parts"][matrix] for r in (old,new))
        need(set(a)==set(b) and len(a["ALL"])==58 and set(a["ALL"])==set(b["ALL"]),"Scope differs")
        n=0
        for f,x in a["ALL"].items():
            y=b["ALL"][f]
            if x is None or y is None:
                n+=1
                changes.append([matrix,f,"SUPPRESSED","--","--","--","--"])
                continue
            if x["r7"]==y["r7"]:
                continue
            scopes=[]
            for k in sorted(set(a)-{"ALL"}):
                u,v=a[k][f],b[k][f]
                if u and v and u["r7"]!=v["r7"]:
                    scopes.append(k+(":mask" if u["missing"]!=v["missing"] else ":value"))
            flags=["equal" if x[t]==y[t] else "different" for t in ("sorted7","r5","r3")]
            changes.append([matrix,f,"MASK" if x["missing"]!=y["missing"] else "VALUE",
                            *flags,", ".join(scopes) or "unresolved"])
        found=any(row[0]==matrix and row[2]!="SUPPRESSED" for row in changes)
        need(not found or matrix in diff,"Column check inconsistent with frozen digest")
        need(found or n or matrix not in diff,"Matrix mismatch not localised")
    return dict(status="DIAGNOSTIC_ONLY_NO_BENCHMARK",matrix_mismatches=diff,
                fields=["matrix","column","type","sorted7","round5","round3","sources"],
                changes=changes,old_runtime=old["platform"],new_runtime=new["platform"])
