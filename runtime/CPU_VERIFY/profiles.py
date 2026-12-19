"""Replay only a verified input pair. No outcome, label, prediction or timing code."""
from pathlib import Path
from contextlib import contextmanager
from copy import copy, deepcopy
import hashlib
import json
import os
import subprocess
import sys

import repair_core as rc
import instruments as ir

HERE = Path(__file__).resolve().parent
GPU = HERE.parent / ".venv5070"
HOST = HERE / "math_host.py"
SDE = HERE / "sde" / "sde.exe"
PUBLIC = HERE.parent / "sources/lqr_fi_v3/src"
CPU = HERE.parent / "IRT" / "cpu251"
# Two confirmed thread contracts: intended 24/2, observed 16/2.
# Raptor Lake is a compatibility profile, not a claim about the old CPU model.
PROFILES = ((24, 2), (16, 2))
FEATURES = {"train_x", "query_x"}
CHECKS = {"train", "query", "labels", "columns", "blocks", "background"} | FEATURES
need = rc.need


def _label(profile):
    return "rpl_np%d_sp%d" % profile


def only_matrix_failure(checks):
    return (set(checks) == CHECKS and all(type(x) is bool for x in checks.values())
            and any(not checks[k] for k in FEATURES)
            and all(checks[k] for k in CHECKS - FEATURES))


def validated_jobs(old, now, local, forms):
    """All inputs, donor checks and missingness must be valid before ANY retry."""
    need(len(old["forms"]) == 19 and old["forms"].keys() == now.keys() == local.keys() == forms.keys(),
         "FORM_SET")
    jobs = {}
    for name, x in now.items():
        a = old["forms"][name]
        kinds = rc.audit_pair(a, x)
        need(forms[name]["input_equal"] is True and name.split("/")[0] in rc.DBS, "INPUT_SCOPE")
        for k, col in rc.KINDS.items():
            b = forms[name][col]
            need(b["old_ok"] is a[k]["ok"] and b["score_mismatch"] is (k in kinds)
                 and b["iterations_equal"] is (a[k]["iterations"] == x[k]["iterations"])
                 and b["parameters_equal"] is (a[k]["params"] == x[k]["params"]), "BASELINE_CHANGED")
        if kinds:
            r, K = local[name][:2]
            jobs[name] = (r, K, kinds)
    need(bool(jobs), "NO_AFFECTED_FORM")
    return jobs


def cpu_fit(jobs, src, profile):
    """Same anonymous response-pattern counts and frozen optimizer as the release."""
    import numpy as np
    need(profile in PROFILES and Path(sys.prefix).resolve() == GPU, "BAD_CPU_SETTINGS")
    need(HOST.resolve() == HOST and CPU.resolve() == CPU, "BAD_CPU_PATH")
    release = json.loads((HERE / "cpu_manifest.json").read_bytes())
    need(hashlib.sha256(HOST.read_bytes()).hexdigest() == release["math_host.py"], "WORKER_CHANGED")
    need(SDE.resolve() == SDE and hashlib.sha256(SDE.read_bytes()).hexdigest() == release["sde/sde.exe"], "SDE_CHANGED")
    need(src.resolve() == src and PUBLIC.resolve() == PUBLIC, "SOURCE_LOCATION")
    for filename in ("lqr.py", "missing_types.py"):
        need((src / filename).resolve() == src / filename and
             (src / filename).read_bytes() == (PUBLIC / filename).read_bytes(), "SOURCE_CHANGED")
    # Only opaque task numbers and response-pattern counts go through stdin.
    # Never pass the private source directory, individual keys, or subject-level data.
    names = {str(i): name for i, name in enumerate(jobs)}
    n, s = profile
    payload = {}
    for name, (a, K, kinds) in jobs.items():
        need(set(kinds) <= set(rc.KINDS) and len(kinds) == len(set(kinds)) > 0, "JOB_SCOPE")
        need(a.ndim == 2 and not np.isinf(a).any(), "ITEM_RANGE")
        vals, counts = np.unique(np.nan_to_num(a, nan=-1), axis=0, return_counts=True)
        need(np.array_equal(vals, vals.astype(int)) and (vals >= -1).all()
             and (vals < K).all() and int(counts.sum()) == len(a), "PATTERN_CHANGE")
        payload[name] = (vals.astype(int).tolist(), counts.tolist(), K, kinds)
    env = dict(os.environ, OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS=str(n),
               ATEN_CPU_CAPABILITY="avx2", MKL_NUM_THREADS="2", OMP_NUM_THREADS="2",
               NUMEXPR_NUM_THREADS="2", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
               NPY_DISABLE_CPU_FEATURES="AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL")
    command = [str(SDE), "-rpl", "--", sys.executable, "-I", "-B", "-X", "utf8", str(HOST), str(PUBLIC), str(CPU), str(n), str(s)]
    numbered = {i: payload[name] for i, name in names.items()}
    child = subprocess.run(command, env=env, cwd=HERE, capture_output=True, timeout=900,
                           input=json.dumps(numbered, allow_nan=False).encode())
    need(child.returncode == 0, "CPU_REPLAY_UNAVAILABLE")
    raw = json.loads(child.stdout)
    need(set(raw) == set(names), "WORKER_JOB_IDS")
    results = {name: raw[i] for i, name in names.items()}
    need(set(results) == set(jobs), "MISSING_FORM")
    for name, models in results.items():
        need(set(models) == set(jobs[name][2]), "MISSING_FIT")
        for fit in models.values():
            need(type(fit["ok"]) is bool and np.isfinite(fit["gradient"]), "INVALID_FIT")
            for key in ("theta", "logp", "lw", "z0", "z1"):
                fit[key] = np.asarray(fit[key], dtype=float)
                need(np.isfinite(fit[key]).all(), "NONFINITE_PARAMETER")
    return results


@contextmanager
def scoring_threads(profile):
    from threadpoolctl import ThreadpoolController
    from contextlib import ExitStack
    need(profile in PROFILES, "PROFILE")
    controller = ThreadpoolController()
    with ExitStack() as stack:
        for lib, count in zip(("numpy.libs", "scipy.libs"), profile):
            paths = [v["filepath"] for v in controller.info() if v["internal_api"] == "openblas"
                     and Path(v["filepath"]).parent.name.lower() == lib]
            need(len(paths) == 1, "MISSING_BLAS")
            ctl = controller.select(filepath=paths)
            stack.enter_context(ctl.limit(limits=count, user_api="blas"))
            info = ctl.info()[0]
            need(info["num_threads"] == count and info["architecture"] == "Haswell"
                 and info["version"] == "0.3.28", "CPU_SETTINGS_NOT_APPLIED")
        yield


def rescore(old, local, jobs, fits, forms):
    import numpy as np
    import pandas as pd
    need(set(jobs) == set(fits) and bool(jobs), "INCORRECT_JOB_SET")
    frames = []
    for key, models in fits.items():
        need(set(models) == set(jobs[key][2]), "INCOMPLETE_FIT")
        R, K, battery, X, ids, allowed, cached = local[key]
        original = old["forms"][key]
        # Fresh copy every time, without editing the original battery or cached scores.
        b = copy(battery)
        for kind, fit in models.items():
            need(fit["ok"] is True and original[kind]["ok"] is True, "REPLAY_CONVERGENCE")
            for field in ("theta", "logp", "lw", "z0", "z1"):
                need(fit[field].shape == getattr(battery, kind)[field].shape, "PARAMETER_SHAPE")
            setattr(b, kind, fit)
        y = rc.score(b, X, ids, allowed)
        after = ir.stage(old["salt"], cached[["person"]], X, allowed, b, "unused", y)
        fixed = cached.copy()
        for kind in models:
            col = rc.KINDS[kind]
            status = forms[key][col]
            need(after[kind]["mask"] == original[kind]["mask"], "REPLAY_MASK")
            status["replay_parameters_equal"] = after[kind]["params"] == original[kind]["params"]
            status["replay_iterations_equal"] = after[kind]["iterations"] == original[kind]["iterations"]
            status["replay_score7_equal"] = after[kind]["score7"] == original[kind]["score7"]
            fixed[col] = y[:, list(rc.KINDS).index(kind)]
        need(np.array_equal(np.isnan(fixed[rc.COLS].to_numpy()), np.isnan(cached[rc.COLS].to_numpy())),
             "REPLAY_MASK")
        frames.append(fixed)
    return pd.concat(frames, ignore_index=True)


def attempt_info(mode, forms, checks):
    # Only report form-level booleans, never fitted objects, digests, raw scores or inputs.
    changed = {name: {col: [s["replay_parameters_equal"], s["replay_score7_equal"]]
                       for col in rc.COLS if (s := form[col])["score_mismatch"]}
               for name, form in forms.items() if any(form[col]["score_mismatch"] for col in rc.COLS)}
    return dict(profile=mode, checks=checks.copy(), affected=changed)


def gate(pair, ref, args, fixes):
    t, q, xt, xq, y, cats, names = args
    need([names[i] for i in rc.SLOTS] == rc.COLS, "COLUMN_POSITIONS")
    tx, qx = rc.apply(t, xt, fixes), rc.apply(q, xq, fixes)
    actual = pair.fingerprint(t, q, tx, qx, y, cats, *pair.select(t, q))
    need(set(actual) == set(ref["checks"]) == CHECKS, "CHECK_SET")
    checks = {k: v == ref["checks"][k] for k, v in actual.items()}
    need(all(checks.values()) or only_matrix_failure(checks), "NON_MATRIX_CHANGE")
    return (t, q, tx, qx, y, cats, names), actual, checks


def retry(pair, ref, old, args, now, local, src, report):
    """One complete environment per attempt. No averaging or mixing across runs."""
    original_forms = report["forms"]
    jobs = validated_jobs(old, now, local, original_forms)
    need(sum(len(j[2]) for j in jobs.values()) == 9, "DIAGNOSTIC_SCOPE_CHANGED")
    print("所有输入、供者和缺失位置已复核。只重算原诊断涉及的量表。", flush=True)
    for mode in PROFILES:
        title = _label(mode)
        report["stage"] = "CPU_FIT_" + title
        print("Intel 兼容核验", title, "，预计每组约 1–3 分钟。请保留窗口。", flush=True)
        fits = cpu_fit(jobs, src, mode)
        forms = deepcopy(original_forms)
        report["stage"] = "REPLAY_SCORE_" + title
        with scoring_threads(mode):
            fixes = rescore(old, local, jobs, fits, forms)
        report["stage"] = "APPLY_BY_KEY"
        candidate, actual, checks = gate(pair, ref, args, fixes)
        report["stage"] = "FROZEN_MATRIX_CHECK"
        report["forms"], report["checks"] = forms, checks
        report["attempts"].append(attempt_info(title, forms, checks))
        print("训练矩阵", checks["train_x"], "评分矩阵", checks["query_x"], flush=True)
        if all(checks.values()):
            # Never sign off a match from rounded diagnostics alone.
            rc.require_all(ref["checks"], actual)
            report["matched_profile"] = title
            return candidate
        del candidate, fits, fixes
    raise ValueError("ORIGINAL_FINGERPRINT_FAILED")
