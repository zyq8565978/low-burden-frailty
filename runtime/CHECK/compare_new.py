"""Researcher only. Inspect completed reconstruction; no benchmark, model or cache repair."""
from pathlib import Path
import os
import json
import sys
from column_qc import KIT, MANIFEST, REFERENCE, bind, inspect_inputs, compare, sha, SCHEMA

root=KIT.parent
pair=bind(root)
need=pair.need

def check_package():
    need(sha((root/"manifest.json").read_bytes())==MANIFEST,"Not the reviewed 5070 manifest")
    manifest=json.loads((root/"manifest.json").read_bytes())
    need(len(manifest)==69 and manifest["reference.json"]==REFERENCE,"Wrong original kit")
    for n,pin in manifest.items():
        path=root/n
        need(path.resolve()==path and sha(path.read_bytes())==pin,"Original kit changed")
    extra=json.loads((KIT/"diagnostic_manifest.json").read_bytes())
    need(set(extra)=={"column_qc.py","01_NEW_COMPARE.cmd","compare_new.py","columns.json","README_CN.txt"},
         "Wrong diagnostic kit")
    for n,pin in extra.items():
        need(sha((KIT/n).read_bytes())==pin,"Diagnostic kit changed")
    old=json.loads((KIT/"columns.json").read_bytes())
    need(old["schema"]==SCHEMA and old["reference"]==REFERENCE,"Wrong comparison package")
    import bench5070
    return bench5070.verify(),old

def reopen(site,skill,ref):
    import base_rebuild as base,history_rebuild as history
    import warnings
    import pandas as pd
    warnings.filterwarnings("ignore",category=pd.errors.PerformanceWarning)
    r1="lqr_fi_v4_mhas_family_r1"
    # No incomplete or cross-profile fallback. Use the latest run only.
    runs=[p for p in site.glob("run_*") if p.is_dir()]
    need(runs,"No prior local reconstruction. No automatic rebuild.")
    run=max(runs,key=lambda p:p.stat().st_ctime_ns)
    need(run.resolve()==run and run.parent==site,"Redirected run")
    branch=run/r1
    for n in base.FILES+history.FILES:
        if n not in base.QA:
            f=run/n
            need(f.resolve()==f and f.is_file() and f.read_bytes()==(root/"sources"/n).read_bytes(),
                 "Prior run source missing or changed")
    needed=["reconstruction_receipts/profile_probe.dpapi",r1+"/private/human_execution_gate.json",
            r1+"/dictionary/MHAS_native_roles_receipt.json",r1+"/receipts"]
    needed += ["reconstruction_receipts/"+db+"_base.json" for db in base.DBS]
    needed += ["reconstruction_receipts/"+db+"_overlay.json" for db in base.DBS if db!="MHAS"]
    needed += [r1+"/private/label_tokens_"+db+".dpapi" for db in history.SOURCES]
    for n in needed:
        p=run/n
        need(p.exists() and p.resolve()==p,"Incomplete previous run. No automatic rebuild: "+n)
    base._versions()
    os.environ["PIG_SKILL_DIR"]=str(skill)
    os.chdir(run)
    sys.path[:0]=[str(run/k) for k in (base.V3+"/src",base.V4+"/account_rebuild",base.V4+"/dictionary",base.R1)]
    import prepare as prep, revision as rev
    from cohort_data import isolate
    isolate()
    import data
    need(Path(data.__file__).resolve()==skill/"scripts/data.py","Different skill")
    prep.SITE=run
    prep.TOP=root/"sources"
    prep.validate_version=base._versions
    for db in base.DBS:
        prep.base(db) # all five _base receipts and the DPAPI probe already checked above
        if db!="MHAS":
            prep.overlays(db)

    # Use the same derived R1 files. Do not manufacture or rewrite the operator gate.
    expected={"src/human_train.py":rev.revised(run/base.V4/"src/human_train.py","human_train"),
              "src/overlap_audit.py":(run/base.V4/"mhas_family_overlap/audit.py").read_bytes(),
              "src/repair_mhas.py":(run/base.R1/"repair_mhas.py").read_bytes()}
    for n in ("src/budget.py","questionnaires/simple_summary.py"):
        expected[n]=(run/base.V4/n).read_bytes()
    for n,b in expected.items():
        need((branch/n).read_bytes()==b,"R1 code changed")
    sys.path.insert(0,str(branch/"src"))
    import repair_mhas,human_train as h
    need(h.ROOT==branch and h.V3==run/base.V3 and rev.BRANCH==r1,"Different R1 branch")
    repair_mhas.SITE,repair_mhas.V3=run,run/base.V3
    h.initialize()
    h.provision(h.DEVS) # existing tokens only; missing tokens were rejected
    for db in base.DBS:
        h.records(db)
    print("BASE_RECEIPTS_OK | reusing local current features; recomputing only history and matrices.")
    return history.run(run,skill,ref)

def run():
    import msvcrt
    import setup5070
    ref,old=check_package()
    need((setup5070.ENV/"G18_READY").read_text("ascii")=="GPU_SMOKE_PASS","Missing self-check")
    setup5070.verify_runtime()
    skill=Path(os.environ.get("PIG_SKILL_DIR",Path.home()/".codex/skills/seven-aging-pig-skill")).resolve()
    site=Path(os.environ["LOCALAPPDATA"])/"LQR_G18_5070_TIMING"
    need(site.is_dir() and site.resolve()==site and not str(site).startswith("\\\\"),
         "No existing approved local workspace")
    dst=KIT/"COLUMN_RESULT_ONLY.json"
    if dst.exists():
        print("Existing result, no repeat:",dst)
        return
    sys.path.insert(0,str(root/"algo"))
    need((site/"bench.lock").is_file(),"Prior benchmark folder missing")
    with (site/"bench.lock").open("r+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        need(not (site/"timing.json").exists(),"Timing already completed. No diagnostics started.")
        print("Offline only. Approved local files incl. MHAS 2012 and HRS. No training, SHAP or timing.")
        if not pair.confirm("Researcher: confirm offline use of the previous local reconstruction?"):
            return
        result,diff=inspect_inputs(ref,*reopen(site,skill,ref),old["salt"],False)
        report=compare(old,result,diff)
        print("DIAGNOSTIC ONLY. Columns: matrix, feature, issue, sorted7, round5, round3, source.")
        print("Original matrix digest mismatches:",diff)
        for change in report["changes"]:
            print(*change,sep=" | ")
        print("Runtime information:",report["old_runtime"],report["new_runtime"])
        print("No individual data, no column digests in this report. No SHAP started.")
        if pair.confirm("Export only the reviewed diagnostic summary COLUMN_RESULT_ONLY.json?"):
            with dst.open("xb") as f:f.write(pair.encode(report))
            print("DIAGNOSIS_EXPORTED",dst)
        else:
            print("Nothing exported.")

if __name__=="__main__":
    raise SystemExit(pair.guarded(run))
