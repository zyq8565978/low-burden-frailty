"""CPU-only likelihood calculation on pattern frequencies. No access to the cohort store."""
import sys, os, json, socket, hashlib
from pathlib import Path
def offline(*a,**k):
    raise RuntimeError("No network")
def run():
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=offline
    src,extra=sys.argv[1:]
    src=Path(src)
    assert hashlib.sha256((src/"lqr.py").read_bytes()).hexdigest()=="f8d90f47f6e4cac10e2728c333e318b658a41555c1472eaf9c2db4d90d801f4b"
    if extra:sys.path.insert(0,extra)
    import numpy as np
    os.environ["OPENBLAS_NUM_THREADS"]="2"
    sys.path.insert(0,str(src))
    import lqr,torch
    from threadpoolctl import threadpool_info
    assert torch.__version__=="2.5.1+cpu" and torch.version.cuda is None and torch.backends.cpu.get_cpu_capability()=="AVX2"
    if extra: assert Path(torch.__file__).resolve().is_relative_to(Path(extra).resolve())
    pools=[p for p in threadpool_info() if p["internal_api"]=="openblas"]
    assert pools and all(p["architecture"]=="Haswell" for p in pools)
    payload=json.load(sys.stdin)
    out={}
    for name,(values,counts,k,kinds) in payload.items():
        x=np.repeat(np.asarray(values,dtype=float),counts,axis=0)
        x[x==-1]=np.nan
        out[name]={}
        for kind in kinds:
            assert kind in ("nrm","grm")
            fit=lqr.item_response(x,k,kind)
            out[name][kind]={key:(a.tolist() if isinstance(a,np.ndarray) else a) for key,a in fit.items()}
    print(json.dumps(out,allow_nan=False))

if __name__=="__main__":run()
