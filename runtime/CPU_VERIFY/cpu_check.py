"""Researcher-only offline local replay. No GPU prediction or benchmark entry point."""
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KIT, CHECK = ROOT / "IRT", ROOT / "CHECK"
RESULT = HERE / "IRT_RESULT_ONLY.json"
STOP, SUCCESS = "IRT_CHECK_STOP", "IRT_MATRIX_MATCH_ONLY"
RELEASE = "G18-local-cpu-2"
PINS = {'IRT/repair_manifest.json': 'e8af7cff5c5def231adc489ef787475211c50c825ed00119f8d4d64e8cc50df4', 'manifest.json': '4ff9108af68d8c9b004032bc2d8ce616b027eb701619350f267728892ee5ca62', 'pair5070.py': 'be4f6f757f14a5f7610acf8da3e7302cd6ed8b7a295ead16c95d2ecd68a8293c', 'CHECK/diagnostic_manifest.json': '3e4621830477606bab5769c2d95f8fe833c210b22b57e26db974b32646edf5fc', 'IRT/IRT_RESULT_ONLY.json': '7bcd32cc0ab37e2e9683369aae108b0b895f93369505ce051af0d48fca6c5d01'}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def software():
    require(__debug__ and sys.flags.isolated and sys.dont_write_bytecode, "USE_OFFLINE_LAUNCHER")
    require(HERE == Path(r"D:\G18\CPU_VERIFY") and Path(sys.prefix).resolve() == ROOT / ".venv5070",
            "ORIGINAL_INTERPRETER_REQUIRED")
    for name, value in PINS.items():
        p = ROOT / name
        require(p.resolve() == p and hashlib.sha256(p.read_bytes()).hexdigest() == value, "BINDING_CHANGED")
    local = json.loads((HERE / "cpu_manifest.json").read_bytes())
    tools = {"profiles.py", "math_host.py", "cpu_check.py", "02_VERIFY_CPU.cmd"}
    require({k for k in local if not k.startswith("sde/")} == tools and
            len(local) == 1714 + len(tools) and "sde/sde.exe" in local, "ADDON_SET")
    for name, value in local.items():
        p = HERE / name
        require(p.resolve() == p and p.is_relative_to(HERE) and hashlib.sha256(p.read_bytes()).hexdigest() == value, "ADDON_CHANGED")
    release = json.loads((KIT / "repair_manifest.json").read_bytes())
    require(len(release) == 10, "REPAIR_SET")
    for name, value in release.items():
        p = KIT / name
        require(p.parent == KIT and p.resolve() == p and hashlib.sha256(p.read_bytes()).hexdigest() == value,
                "REPAIR_CHANGED")
    sys.path[:0] = [str(HERE), str(KIT)]
    import integrity
    return integrity.console(ROOT)


class Once:
    """Delegate to the original gate. Retain its exact, unmodified result only in RAM."""
    def __init__(self, diag):
        self.diag, self.args = diag, None

    def reopen(self, site, skill, ref):
        require(self.args is None, "REPEAT_OPEN")
        self.args = self.diag.reopen(site, skill, ref)
        return self.args


def verify_local(pair, diag, ref, columns, old, site, skill, report):
    import new_replay as released
    import repair_core as rc
    import profiles
    import instruments
    import integrity
    from column_qc import inspect_inputs, compare

    origin = Once(diag)
    report["attempts"] = []
    original_report = json.loads((KIT / "IRT_RESULT_ONLY.json").read_bytes())
    require(original_report["tool"] == "G18-local-replay-1" and original_report["blocks"] == 0
            and original_report["stage"] == "FROZEN_MATRIX_CHECK" and original_report["status"] == STOP
            and profiles.only_matrix_failure(original_report["checks"]), "PREVIOUS_REPORT")
    expected = original_report["attempts"][0]
    require(expected["profile"] == "original", "PREVIOUS_PROFILE")
    print("第一步 | 原程序复核。只使用本机最近一次合格缓存。", flush=True)
    try:
        candidate = released.verify_local(pair, origin, ref, columns, old, site, skill, report)
    except ValueError as e:
        # A protocol, source, identity, donor, missingness or fit error is always terminal.
        if not (e.args == ("ORIGINAL_FINGERPRINT_FAILED",)
                and report.get("stage") == "FROZEN_MATRIX_CHECK"
                and profiles.only_matrix_failure(report.get("checks", {}))):
            raise
        candidate = None
    report["attempts"].append(profiles.attempt_info("original", report["forms"], report["checks"]))
    if candidate is None:
        require(report["attempts"][0] == expected, "PREVIOUS_DIAGNOSTIC_CHANGED")
        print("已复现原诊断。其余六项通过。开始 Intel CPU 数值兼容核验。", flush=True)
        # Retain no fitted objects from the first pass. Re-validate the in-memory source.
        report["stage"] = "RECHECK_DIAGNOSIS"
        args = origin.args
        pre, diff = inspect_inputs(ref, *args, columns["salt"], False)
        integrity.validate_report(compare(columns, pre, diff))
        report["stage"] = "RECHECK_INPUTS_AND_DONORS"
        run = Path.cwd()
        require(run.resolve() == run and run.parent == site and run.name.startswith("run_"), "WORKSPACE_CHANGED")
        now, local = instruments.collect(run, old["salt"])
        candidate = profiles.retry(pair, ref, old, args, now, local, run / "lqr_fi_v3/src", report)
    else:
        report["matched_profile"] = "original"

    report["stage"] = "FINAL_EIGHT_CHECKS"
    t, q, tx, qx, y, cats, names = candidate
    actual = pair.fingerprint(t, q, tx, qx, y, cats, *pair.select(t, q))
    rc.require_all(ref["checks"], actual)
    require(set(report["checks"]) == profiles.CHECKS and all(x is True for x in report["checks"].values()),
            "SUMMARY_INCONSISTENT")
    require(len(report["forms"]) == 19 and all(x["input_equal"] is True for x in report["forms"].values()),
            "INCOMPLETE_FORMS")
    report["status"] = SUCCESS
    report["stage"] = "DONE"
    return candidate


def review(pair, report):
    # The only output permitted from the operator stage: a reviewed boolean summary.
    ok = report["status"] == SUCCESS
    print("\n----- 本机核验汇总（无个体资料、数值或校验指纹） -----")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    for trial in report["attempts"]:
        print(trial["profile"], "| train_x", trial["checks"]["train_x"],
              "| query_x", trial["checks"]["query_x"])
    print("\n结果", report["status"], " |  阶段", report["stage"])
    if report.get("attempts"):
        affected = report["attempts"][-1]["affected"]
        scores = [v[1] for per_form in affected.values() for v in per_form.values()]
        print("原先不一致的题组指标中，全题组七位评分吻合", sum(scores), "/", len(scores))
    if ok:
        print("输入 8/8 通过。仅本进程有效，未做预测或测速。")
    else:
        print("核验未通过。已停止计算。仍可审核并导出失败原因。")
    print("请审核上方汇总。无论是否通过，按第二次 Y 导出本次汇总，其他键放弃。", flush=True)
    if pair.confirm("Export the reviewed IRT_RESULT_ONLY.json?"):
        with RESULT.open("xb") as f:
            f.write(pair.encode(report))
        print("REVIEWED_SUMMARY", RESULT, flush=True)
    else:
        print("未导出。没有保存本次研究结果。")
    if not ok:
        raise pair.Stop("Matrix verification not completed. No benchmark.")


def run():
    import msvcrt
    import integrity
    import repair_core as rc
    pair = integrity.console(ROOT)
    if os.path.lexists(RESULT):
        print("已存在人工放行的 Intel 核验汇总。不会覆盖或重复核验。")
        return
    pair.need(not (ROOT / "TIMING_ONLY.json").exists(), "Existing timing export")
    integrity.verify_kit(ROOT)
    integrity.check(CHECK)
    old = integrity.verify_repair(KIT)
    integrity.validate_report(json.loads((CHECK / "COLUMN_RESULT_ONLY.json").read_bytes()))
    sys.path.insert(0, str(CHECK))
    import compare_new as diag, setup5070
    ref, columns = diag.check_package()
    pair.need((setup5070.ENV / "G18_READY").read_text("ascii") == "GPU_SMOKE_PASS", "GPU_CHECK")
    setup5070.verify_runtime()
    cpu = KIT / "cpu251"
    pair.need(cpu.resolve() == cpu and (cpu / "torch/__init__.py").is_file(), "RUN_SETUP_CPU_FIRST")
    rc.fit_isolated({}, ROOT / "sources/lqr_fi_v3/src", cpu)
    skill = Path(os.environ.get("PIG_SKILL_DIR", Path.home() / ".codex/skills/seven-aging-pig-skill")).resolve()
    site = Path(os.environ["LOCALAPPDATA"]) / "LQR_G18_5070_TIMING"
    pair.need(site.is_dir() and site.resolve() == site and not str(site).startswith("\\\\"), "PRIOR_SITE")
    sys.path.insert(0, str(ROOT / "algo"))
    lockfile = site / "bench.lock"
    pair.need(lockfile.is_file() and lockfile.resolve() == lockfile, "Missing original workspace lock")
    with lockfile.open("r+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        pair.need(not (site / "timing.json").exists(), "ALREADY_TIMED")
        pair.need(not os.path.lexists(RESULT), "Summary already present")
        print("请先断网。确认当前是获准的本机研究账户，工作区不共享、不同步且不自动索引。")
        print("仅核验既有五库输入（含 MHAS、HRS）。复核 HRS/ELSA 当次 extreme、lz。")
        print("仅在两矩阵差异与上次相同时，用 Intel SDE 对答题模式频数做隔离复算。")
        print("全部在内存中完成，不传输个体资料。不会测速或训练预测模型。")
        if not pair.confirm("Authorised researcher: start this offline verification?"):
            return
        report = dict(status=STOP, stage="START", blocks=0, forms={}, attempts=[], tool=RELEASE)
        try:
            verify_local(pair, diag, ref, columns, old, site, skill, report)
        except Exception as e:
            report["status"] = STOP
            report["error_type"] = type(e).__name__
            report["trace"] = [Path(f.filename).name + ":" + str(f.lineno)
                               for f in traceback.extract_tb(e.__traceback__)[-5:]]
        review(pair, report)


if __name__ == "__main__":
    try:
        controller = software()
    except Exception:
        print("STOP: LOCAL_SOFTWARE_OR_INTEGRITY_CHECK")
        raise SystemExit(1)
    raise SystemExit(controller.guarded(run))
