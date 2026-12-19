"""Standalone local throughput estimate. No formal receipt and no continuation."""
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
STRICT=ROOT/"STRICT_REPLAY"
APPROVED=ROOT/"CPU_VERIFY/IRT_RESULT_ONLY.json"
EXPORT=HERE/"RUNTIME_ESTIMATE_ONLY.json"
FAIL=HERE/"STOP_ONLY.json"
FORMAL=ROOT/"TIMING_ONLY.json"
SCOPE="G18-A4-BDR-CHARLS-2x16-v1"
MODE="G18-5070-RUNTIME-ONLY-v1"
SUCCESS="ENGINEERING_TIMING_ONLY_STOP"
FIELDS={"status","mode","source_scope","device","torch","tabpfn","formal_accepted",
        "cross_machine_native","local_checks","calls","block_calls","width","seconds",
        "rebuild_seconds","native_qc_seconds","peak_allocated_MiB",
        "speed_ratio_vs_4060","full_rough_days_only","backend","full_run_started"}
PINS={'STRICT_REPLAY/06_STRICT_TWO.cmd': 'f93121b470a3ea325b7703291f14cb0baadee09a40c77324a0a53dcfdbb03c14', 'STRICT_REPLAY/gpu_policy.py': '7b624736604421c2ca5c492d45e59ad5ee3f8a90d92e2446835fd55a21ffac6c', 'STRICT_REPLAY/strict_math.py': '0ddcb31d36d9ad4e053f4242a2dfe9a52d31929bef8549307f65b07d3a26e207', 'STRICT_REPLAY/strict_two.py': 'aecf438b0ad3068884e2abb0cfd5dfb3fff413d0e10ec50b25a7fef1cc7fd70e', 'STRICT_REPLAY/launch_manifest.json': '0a8b035bdfa83e9425d83ab5def4c1af83f5b5d4b469a91c281b8fc77de158cc', 'STRICT_REPLAY/STOP_ONLY.json': '62e72521c9574131897d8f68ed5cad4a1c193f8e8c2fccd9c7e4551a2b8b4675'}
STAGE="START"
NATIVE="NOT_CHECKED"
METER=None

def software():
    if not (__debug__ and sys.flags.isolated and sys.dont_write_bytecode
            and HERE==Path(r"D:\G18\ESTIMATE_ONLY") and Path(sys.prefix).resolve()==ROOT/".venv5070"):
        raise ValueError("Original local environment required")
    local=json.loads((HERE/"launch_manifest.json").read_bytes())
    if set(local)!={"07_ESTIMATE_ONLY.cmd","estimate_only.py"}:
        raise ValueError("Engineering kit changed")
    for d,checks in ((ROOT,PINS),(HERE,local)):
        for name,digest in checks.items():
            path=d/name
            if path.resolve()!=path or not path.is_relative_to(d) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError("Changed software")
    sys.path.insert(0,str(STRICT))
    import strict_two as gate
    return gate.software()

def valid_input(pair,report):
    from strict_two import valid_input as verify
    verify(pair,report)

def valid_estimate(pair,d):
    pos=lambda x: type(x) in (float,int) and math.isfinite(x) and x>0
    pair.need(set(d)==FIELDS and d["status"]==SUCCESS and d["mode"]==MODE and
              d["source_scope"]==pair.VERSION==SCOPE and d["formal_accepted"] is False and
              d["full_run_started"] is False and d["device"]=="NVIDIA GeForce RTX 5070" and
              d["torch"]=="2.7.1+cu128" and d["tabpfn"]=="2.0.9" and d["backend"]=="RTX5070_DEFAULT" and
              d["local_checks"]=="PASS" and d["cross_machine_native"] in ("INCONCLUSIVE","MATCH"),
              "Invalid engineering receipt")
    pair.need(d["calls"]==104 and d["block_calls"]==[52,52] and d["width"]==128 and
              all(type(d[n]) is list and len(d[n])==2 and all(map(pos,d[n])) for n in ("seconds","full_rough_days_only")) and
              all(pos(d[n]) for n in ("peak_allocated_MiB","speed_ratio_vs_4060","rebuild_seconds","native_qc_seconds")),
              "Missing engineering checks")
    s=sum(d["seconds"])
    ratio=2091.406/s
    pair.need(abs(d["speed_ratio_vs_4060"]-ratio)<.00001 and
              all(abs(days-10947.328/160*n/ratio/86400)<.00001 for n,days in
                  zip((13100,13595),d["full_rough_days_only"])), "Duration arithmetic")

def measured_tail(r,path,verified,tick):
    global STAGE,NATIVE,METER
    import aggregate as agg
    import torch,setup5070
    from fastengine import Calls
    from pair5070 import need, select, fingerprint, probability_check, VERSION
    from bench5070 import recover_model,native_scores,measure
    from importlib.metadata import version
    import fastmath
    t,q,xt,xq,y,cats,names=verified
    STAGE="RESTORE"
    need(fastmath.TOL==1e-4 and fastmath.ADD==1e-8 and version("tabpfn")=="2.0.9","Local numeric checks required")
    need(tuple(names)==agg.NAMES, "Frozen feature order differs")
    idx,pick = select(t,q)
    actual = fingerprint(t,q,xt,xq,y,cats,idx,pick)
    diff = [k for k in actual if actual[k]!=r["checks"].get(k)]
    need(not diff, "Cross-machine check failed: "+", ".join(diff))
    print("ROSTER_AND_FEATURES_PASS | restoring fixed 32-member TabPFN context",flush=True)
    model = recover_model(path,r,xt,y,cats)
    ready = time.perf_counter()
    STAGE="NATIVE_1536"
    raw = native_scores(xq,idx,model.predict_proba)
    # Report the original bin comparison as observed. This is not a formal release.
    NATIVE="MATCH" if probability_check(raw,r["native"]["shift"])==r["native"] else "INCONCLUSIVE"
    print("跨机原生分箱 |",NATIVE,"| 单列报告，本次仅测本机耗时。",flush=True)
    qc=time.perf_counter()
    STAGE="LOCAL_128"
    calls=Calls(model,time.monotonic()+6*3600,torch)
    METER=calls
    seconds=measure(calls,q,xq,idx,xt[pick],raw)
    STAGE="LOCAL_RECEIPT"
    need(calls.n()==104 and calls.attempts==104 and calls.oom==0 and
         set(calls.times)=={128} and calls.rows==104*128 and len(seconds)==2,
         "Incomplete 104-call workload")
    elapsed=[round(x,6) for x in seconds]
    ratio=(1047.609+1043.797)/sum(elapsed)
    return dict(status=SUCCESS,mode=MODE,source_scope=VERSION,device=torch.cuda.get_device_name(0),
                torch=setup5070.GPU_TORCH,tabpfn=version("tabpfn"),formal_accepted=False,
                cross_machine_native=NATIVE,local_checks="PASS",calls=calls.n(),block_calls=[52,52],
                width=128,seconds=elapsed,rebuild_seconds=round(ready-tick,3),
                native_qc_seconds=round(qc-ready,3),peak_allocated_MiB=round(calls.peak,2),
                speed_ratio_vs_4060=round(ratio,6),
                full_rough_days_only=[round(10947.328/160*n/ratio/86400,6) for n in (13100,13595)],
                backend="RTX5070_DEFAULT",full_run_started=False)

def evaluate(pair, diag, ref, columns, old, path, site, skill, approved):
    global STAGE
    STAGE="INPUTS"
    import cpu_check
    from threadpoolctl import threadpool_limits
    tick = time.perf_counter()
    report = dict(status=cpu_check.STOP, stage="START", blocks=0, forms={}, attempts=[], tool=cpu_check.RELEASE)
    print("1/4  原始复核。尚未开始计时。", flush=True)
    try:
        # Includes the original new_replay.verify_local call, strict replay and all eight checks.
        verified = cpu_check.verify_local(pair, diag, ref, columns, old, site, skill, report)
    except Exception:
        print("STOP | input stage", report["stage"], flush=True)
        raise
    valid_input(pair, report)
    pair.need(report == approved, "Local CPU verification differs from the reviewed result")
    print("2/4  原 8 项校验通过。按本次许可复核全部相关问卷数值。", flush=True)
    STAGE="STRICT_MEASUREMENTS"
    import strict_math
    verified = strict_math.stricter(pair, ref, old, site, verified)
    pair.need(strict_math.STATE["all_eight"] is True,"Strict matrix check required")
    print("3/4  恢复原支持集，使用 RTX 5070 默认推理，按原生批次核对预测。", flush=True)
    print("4/4  跨机分箱结果单独报告。保留所有本机检查，只测两个 16 人块。", flush=True)
    # The sidecar has already exited. Scoring remains in the original GPU interpreter.
    gc.collect()
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="2")
    with threadpool_limits(limits=1, user_api="blas"):
        return measured_tail(ref, path, verified, tick)


def review(pair, info):
    valid_estimate(pair, info)
    print(pair.encode(info).decode("utf8"), flush=True)
    print("两块工程计时已完成，已停止。仅供工期估算。未签发正式跨机验收，未启动全量。")
    print("跨机原生分箱",info["cross_machine_native"],"| 本机检查通过。审核后按 Y 仅导出上述计时汇总。")
    if os.path.lexists(EXPORT):
        pair.need(EXPORT.resolve() == EXPORT and json.loads(EXPORT.read_bytes()) == info,
                  "Different timing export already exists")
        print("ESTIMATE_ALREADY_EXPORTED", EXPORT)
    elif pair.confirm("Review complete? Export only RUNTIME_ESTIMATE_ONLY.json?"):
        with EXPORT.open("xb") as f:
            f.write(pair.encode(info))
        pair.need(json.loads(EXPORT.read_bytes()) == info, "Export readback")
        print("ESTIMATE_EXPORTED", EXPORT, flush=True)
    else:
        print("没有导出。再次打开本入口可重新审核已完成的计时，不会重新计算。")


def run():
    global STAGE
    import msvcrt
    import cpu_check
    import integrity
    import repair_core as rc
    pair = integrity.console(ROOT)
    pair.need(pair.VERSION == SCOPE, "Unexpected G18 version")
    if os.path.lexists(EXPORT):
        pair.need(EXPORT.resolve() == EXPORT, "Redirected output")
        valid_estimate(pair, json.loads(EXPORT.read_bytes()))
        print("ESTIMATE_ALREADY_EXPORTED", EXPORT)
        return
    pair.need(not os.path.lexists(FORMAL),"A formal timing file already exists")
    pair.need(not os.path.lexists(FAIL),"This attempt has a reviewed stop. Do not repeat.")
    approved = json.loads(APPROVED.read_bytes())
    valid_input(pair, approved)
    integrity.verify_kit(ROOT)
    integrity.check(ROOT / "CHECK")
    old = integrity.verify_repair(ROOT / "IRT")
    integrity.validate_report(json.loads((ROOT / "CHECK/COLUMN_RESULT_ONLY.json").read_bytes()))
    sys.path.insert(0, str(ROOT / "CHECK"))
    import compare_new as diag, setup5070
    ref, columns = diag.check_package()
    pair.need(ref["checkpoint_sha256"] == setup5070.SHA, "Original checkpoint changed")
    pair.need((setup5070.ENV/"G18_READY").read_text("ascii") == "GPU_SMOKE_PASS", "Run setup first")
    path = setup5070.verify_runtime()
    skill = Path(os.environ.get("PIG_SKILL_DIR", Path.home()/".codex/skills/seven-aging-pig-skill")).resolve()
    site = Path(os.environ["LOCALAPPDATA"]) / "LQR_G18_5070_TIMING"
    pair.need(site.is_dir() and site.is_absolute() and site.resolve() == site and not str(site).startswith("\\\\"),
              "Prior local workspace required")
    sys.path.insert(0, str(ROOT / "algo"))
    lockfile, report = site / "bench.lock", site / "engineering_5070_2x16_v1.json"
    pair.need(lockfile.is_file() and lockfile.resolve() == lockfile, "Missing local lock")
    with lockfile.open("r+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        pair.need(not os.path.lexists(site/"timing.json"), "Do not repeat an existing formal run")
        pair.need(report.resolve() == report, "Unexpected report path")
        if not os.path.lexists(report):
            pair.need(not os.path.lexists(EXPORT), "Existing timing export")
            pair.need(shutil.disk_usage(site).free > 3 * 1024**3, "Need 3 GiB free local scratch space")
            cpu = ROOT / "IRT/cpu251"
            pair.need(cpu.resolve() == cpu and (cpu / "torch/__init__.py").is_file(), "CPU environment missing")
            rc.fit_isolated({}, ROOT / "sources/lqr_fi_v3/src", cpu)
            print("请先断网，确认当前账户、数据与缓存目录已获准，不共享、不同步且排除自动索引。")
            print("使用本机 HRS、ELSA、SHARE、MHAS 2012、CHARLS 输入，含 Intel CPU 兼容复核。")
            print("范围为 CHARLS 2015 两块，每块 16 人。完成后停止。")
            print("在原 8 项通过后，用原公式复核五库当次和历史问卷。仅在内存中进行。")
            print("本机 Intel 兼容进程只接收匿名作答模式频数。原始缺失项保持缺失。")
            print("有旧机参数凭据的 37 个有效拟合须全部匹配。其他题组按原始核验及矩阵检查。")
            print("【独立工期估算】用原权重、精度、原生批次、默认 GPU 后端。本机数值检查不变。")
            print("跨机原生分箱只记录，不阻止两块计时。即使分箱不符也只估工期。")
            print("不会签发正式验收或保存逐人结果。完成后请审核并按 Y 导出工程汇总。")
            if not pair.confirm("Approve TWO local planning blocks with cross-machine bins reported separately?"):
                return
            info = evaluate(pair, diag, ref, columns, old, path, site, skill, approved)
            valid_estimate(pair, info)
            STAGE="SAVE_SUMMARY"
            # Persist only the isolated reviewed-on-reopen aggregate, never any row results.
            with tempfile.NamedTemporaryFile(prefix="g18_estimate_", suffix=".tmp", dir=site,
                                             mode="wb", delete=False) as f:
                f.write(pair.encode(info))
                f.flush()
                os.fsync(f.fileno())
                tmp = Path(f.name)
            tmp.rename(report)  # Windows refuses an existing target
        STAGE="REVIEW"
        review(pair, json.loads(report.read_bytes()))




def main():
    try:
        run()
    except Exception as exc:
        # Clinical records, raw exception strings, single-row values and digests never leave this process.
        frames=traceback.extract_tb(exc.__traceback__)
        data=dict(mode=MODE,status="LOCAL_CHECK_STOP",stage=STAGE,error=type(exc).__name__,
                  lines=[Path(f.filename).name+":"+str(f.lineno) for f in frames[-6:]],
                  cross_machine_native=NATIVE,formal_accepted=False,local_checks="NOT_CONFIRMED")
        if METER is not None:
            samples=METER.times.get(128,[])
            if samples and all(type(s) in (int,float) and math.isfinite(s) and s>0 for s in samples):
                data["successful_calls_128"]=len(samples)
                data["inference_seconds_only"]=round(sum(samples),3)
        print("STOP | 本机检查未完成。下方仅为停止信息，不能算作两块完整实测。",flush=True)
        print(controller.encode(data).decode("utf-8"),flush=True)
        if not os.path.lexists(FAIL) and controller.confirm("Save only this reviewed stop summary?"):
            with FAIL.open("xb") as f:
                f.write(controller.encode(data))
            print("STOP_EXPORTED",FAIL,flush=True)
        raise controller.Stop("No further calculation started.") from None

if __name__=="__main__":
    try:
        controller=software()
    except Exception:
        print("STOP: SOFTWARE_OR_RELEASE_CHANGED")
        raise SystemExit(1)
    raise SystemExit(controller.guarded(main))
