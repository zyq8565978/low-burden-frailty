"""Licensed local G18-A4 speed benchmark. Exactly two CHARLS blocks, no continuation."""
import json
import os
from pathlib import Path
import sys
import time
from pair5070 import (HERE, VERSION, ah, confirm, digest, encode, fingerprint, guarded, need,
                       probability_check, select, validate_config)


def verify():
    manifest = json.loads((HERE/"manifest.json").read_bytes())
    need("reference.json" in manifest, "Use the READY archive produced on the original computer.")
    for name,check in manifest.items():
        p = HERE/name
        need(p.resolve()==p and p.is_relative_to(HERE) and p.is_file() and digest(p.read_bytes())==check,
             "Missing or modified kit file: "+name)
    r = json.loads((HERE/"reference.json").read_bytes())
    validate_config(r)
    return r


def recover_model(path,rec,xt,y,cats):
    import numpy as np
    from tabpfn import TabPFNClassifier
    from aux_replay import getplans
    c = rec["cfg"]
    # core41.factory, with the verified local path instead of the old absolute path.
    model = TabPFNClassifier(n_estimators=c["n_estimators"], random_state=13, ignore_pretraining_limits=True,
        inference_config={"SUBSAMPLE_SAMPLES":c["context_rows"]}, model_path=path, device="cuda", n_jobs=1,
        fit_mode="fit_preprocessors", categorical_features_indices=cats,
        average_before_softmax=c["average_before_softmax"], softmax_temperature=c["softmax_temperature"],
        balance_probabilities=False)
    model.fit(xt,y)
    plans = np.stack(getplans(model,len(xt),c))
    need(list(model.classes_)==[0,1,2] and ah(plans)==rec["support"], "Ensemble support or class mismatch")
    return model


def native_scores(x,idx,predict):
    """Only replay the original deduplicated batches containing the 32 anchors."""
    import numpy as np
    sentinel = x.dtype.type(-9.e25)
    need(not (x==sentinel).any() and not np.isinf(x).any(), "Invalid predictor")
    u,inv = np.unique(np.where(np.isnan(x),sentinel,x),axis=0,return_inverse=True)
    u[u==sentinel] = np.nan
    pos = inv.ravel()[idx]
    need(len(u)==52*1536+1379 and np.array_equal(u[pos],x[idx],equal_nan=True), "Query ordering mismatch")
    out = np.empty(len(idx))
    batches = np.unique(pos//1536)
    for j,b in enumerate(batches,1):
        sl = u[1536*b:1536*(b+1)]
        p = np.asarray(predict(sl),dtype=float)
        need(p.shape==(len(sl),3) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and
             np.allclose(p.sum(axis=1),1,atol=1e-5,rtol=0), "Invalid three-class output")
        take = pos//1536==b
        out[take] = p[pos[take]%1536,2]
        print("Native batch check",j,"/",len(batches),flush=True)
    return out


def measure(native,q,x,idx,bg,anchors):
    import numpy as np
    import four
    import aggregate as agg
    results,seconds = [],[]
    for n,part in enumerate(np.split(np.arange(32),2),1):
        k = idx[part]
        print("G18 CHARLS 58 features | starting block",n,"of 2",flush=True)
        tick = time.perf_counter()
        data = four.calculate(native,x[k],q.person.to_numpy()[k],bg,anchors[part],list(agg.SEVEN),q.iloc[k])
        elapsed = time.perf_counter()-tick
        need(data["calls"]==52,"Different model-call count; not a matched timing run")
        results.append(data)
        seconds.append(elapsed)
        print("Block",n,"complete |",round(elapsed,2),"s | checks pending",flush=True)
    four.parity("CHARLS",results)
    need(native.n()==104,"Unexpected total calls")
    return seconds


def evaluate(r,path,root,skill):
    import base_rebuild as base
    import history_rebuild
    import setup5070
    import torch
    import aggregate as agg
    from fastengine import Calls
    tick = time.perf_counter()
    base.OPERATOR_CONFIRMED = True  # called only inside the fresh researcher Y branch
    base.run(root,skill)
    t,q,xt,xq,y,cats,names = history_rebuild.run(root,skill,r)
    need(tuple(names)==agg.NAMES, "Frozen feature order differs")
    idx,pick = select(t,q)
    actual = fingerprint(t,q,xt,xq,y,cats,idx,pick)
    diff = [k for k in actual if actual[k]!=r["checks"].get(k)]
    need(not diff, "Cross-machine check failed: "+", ".join(diff))
    print("ROSTER_AND_FEATURES_PASS | restoring fixed 32-member TabPFN context",flush=True)
    model = recover_model(path,r,xt,y,cats)
    ready = time.perf_counter()
    raw = native_scores(xq,idx,model.predict_proba)
    need(probability_check(raw,r["native"]["shift"])==r["native"],
         "NATIVE_DIGEST_INCONCLUSIVE: bin crossing or prediction mismatch. No SHAP started.")
    print("NATIVE_CHECK_PASS | 32 matched rows | no held-out outcome evaluation",flush=True)
    qc = time.perf_counter()
    calls = Calls(model,time.monotonic()+6*3600,torch)
    seconds = measure(calls,q,xq,idx,xt[pick],raw)
    ratio = (1047.609+1043.797)/sum(seconds)
    return dict(status="TWO_BLOCKS_VERIFIED_STOP",scope=VERSION,device=torch.cuda.get_device_name(0),
                torch=setup5070.GPU_TORCH,rebuild_seconds=round(ready-tick,2),
                native_qc_seconds=round(qc-ready,2),seconds=[round(v,3) for v in seconds],
                calls=calls.n(),peak_allocated_MiB=round(calls.peak,1),speed_ratio_vs_4060=round(ratio,3),
                full_rough_days_only=[round(10947.328/160*n/ratio/86400,2) for n in (13100,13595)],
                interpretation="A4/BDR fixed 128, not 18-country main model; no full run.")


def run():
    import msvcrt
    import shutil
    import tempfile
    import base_rebuild as base
    import history_rebuild
    import setup5070
    r = verify()
    need(r["checkpoint_sha256"]==setup5070.SHA,"Original checkpoint changed")
    need((setup5070.ENV/"G18_READY").read_text("ascii")=="GPU_SMOKE_PASS", "Run 01_SETUP first")
    path = setup5070.verify_runtime()
    skill = Path(os.environ.get("PIG_SKILL_DIR",Path.home()/".codex/skills/seven-aging-pig-skill")).resolve()
    site = Path(os.environ["LOCALAPPDATA"])/"LQR_G18_5070_TIMING"
    need(site.is_absolute() and not str(site).startswith("\\\\") and site.resolve()==site, "Local non-redirected folder required")
    base._private_dir(site)
    sys.path.insert(0,str(HERE/"algo"))
    report = site/"timing.json"
    with (site/"bench.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if not report.exists():
            need(shutil.disk_usage(site).free>3*1024**3,"Need 3 GiB free local scratch space")
            print("Approved researcher only | disconnect network; no cloud sync or automatic indexing.")
            print("HRS, ELSA, SHARE, MHAS 2012 and CHARLS; frozen A4 replay; two timing blocks only.")
            if not confirm("Confirm licensed local five-source processing including MHAS and HRS on this PC."):
                return
            root = Path(tempfile.mkdtemp(prefix="run_",dir=site))
            base._private_dir(root)
            for name in base.FILES+history_rebuild.FILES:
                if name not in base.QA:
                    dst = root/name
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(HERE/"sources"/name,dst)
            os.chdir(root)
            info = evaluate(r,path,root,skill)
            tmp = root/"verified.json"
            tmp.write_bytes(encode(info))
            tmp.rename(report)
        info = json.loads(report.read_bytes())
        need(info["scope"]==VERSION and info["status"]=="TWO_BLOCKS_VERIFIED_STOP","Wrong local report")
        print(encode(info).decode(),flush=True)
        print("STOPPED after 2 blocks. No more calculations. A new launch only repeats this review.")
        dst = HERE/"TIMING_ONLY.json"
        if not dst.exists() and confirm("Copy only the reviewed timing summary into the kit folder?"):
            with dst.open("xb") as out:
                out.write(encode(info))
        if dst.exists():
            print(dst)


if __name__=="__main__":
    raise SystemExit(guarded(run))
