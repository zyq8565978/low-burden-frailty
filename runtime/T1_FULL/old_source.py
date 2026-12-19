"""Read-only T1 adapter for the original researcher's offline Windows console.

The operator owns the interactive approval and any reviewed aggregate export.
No input, model, disk or network access on import. Never invoke phase1.run().
Use frozen(phase_dir) as a context manager. native(old) is optional, explicit
and only available under the same original operator lock.
"""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys


PHASE_SHA = "2284edb98310dda7f72a095033099e464b2aced3dafc1a820af650e465b6818c"
G18_LOCK = "e220f8b23b0cd23a75ed2b16f6d08ab28bce14050d45150a386680d411c28399"
PHASE = "LQR_FI_Phase1_20261213"
KEY = ["person", "family", "household"]
SCORES = ["raw_p2", "person_p2"]
FAMILIES = ("cesd_affect_after_FI", "cesd_somatic_after_FI")
TARGET = dict(affect=.809, somatic=.825, equal=.817, person_raw=.819, person_calibrated=.819)


class AuditStop(ValueError):
    """Fixed diagnostic codes only. Never include a record or score."""


def _need(ok, code):
    if not ok:
        raise AuditStop(code)


def _sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _hex(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) is not None


def _align(cn, frame):
    """Exact one-to-one join, never rely on implicit row or index alignment."""
    import numpy as np
    import pandas as pd
    for data in (cn, frame):
        _need(data.columns.is_unique and not data[KEY].isna().any().any()
              and not data.duplicated(KEY[:2]).any(), "T1_KEYS")
    _need(set(cn.family) == set(FAMILIES)
          and cn.groupby("person").household.nunique().eq(1).all(), "T1_HOUSEHOLD")
    expected = pd.MultiIndex.from_frame(cn[KEY])
    stored = frame.set_index(KEY, verify_integrity=True)
    order = stored.index.get_indexer(expected)
    _need(len(order) == len(stored) and (order >= 0).all(), "T1_ROSTER")
    scores = stored.iloc[order][SCORES].copy()
    scores.index = cn.index
    p = scores.to_numpy(dtype=float)
    _need(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "T1_SCORES")
    _need(scores.groupby(cn.person.to_numpy()).person_p2.nunique().eq(1).all(), "T1_PERSON_P2")
    result = cn[KEY].reset_index(drop=True).copy()
    result[SCORES] = scores.reset_index(drop=True)
    return result


def _areas(cn, pred, labels):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    _need(cn[KEY].reset_index(drop=True).equals(pred[KEY])
          and labels.index.is_unique and not labels.index.hasnans
          and set(labels.index) == set(cn.person) and labels.isin([0, 1, 2]).all(), "T1_LABELS")
    p = pred[SCORES].copy()
    p.index = cn.person.to_numpy()
    group = p.groupby(level=0)
    def area(score):
        y = labels.loc[score.index].eq(2)
        _need(score.index.is_unique and y.nunique() == 2, "T1_AUC_SUPPORT")
        return float(roc_auc_score(y, score))
    a, b = (area(p.raw_p2[cn.family.eq(f).to_numpy()]) for f in FAMILIES)
    return dict(affect=a, somatic=b, equal=(a + b) / 2, person_raw=area(group.raw_p2.mean()),
                person_calibrated=area(group.person_p2.first()))


def _check_areas(values):
    _need(set(values) == set(TARGET) and all(abs(round(values[k] / .001) * .001 - val) < 1e-8
          for k, val in TARGET.items()), "T1_AUROC")


def _receipt(bound, prior, bank, sidecar, seal, digest):
    # V2.1 analysis21.Study.fit binds the encrypted prediction SHA and fit
    # together. local_t1.fit and coalition_fixed.train read this same fit.
    _need(_hex(seal) and _hex(digest) and bank["lock"] == seal
          and digest == bound["digest"] == prior["digest"] == bank["models"]["BDR|TabPFN"]
          == bank["arms"]["BDR"]["pooled"] == sidecar.get("sha")
          and prior["status"] == "ok" and sidecar.get("status", "ok") == "ok", "T1_POOLED_SEAL")
    fit = sidecar.get("fit")
    _need(_hex(fit) and bound.get("fit", fit) == fit, "T1_FIT_RECEIPT")
    return fit


def _anchor(m, h, site):
    """Trace only the A_country_matched, BDR, T1, seed 0 pooled arm."""
    import local_t1
    from external22 import prior_plans
    from run_evidence import read, sha
    from local_models import WEIGHTS
    import numpy as np
    site = site.resolve(strict=True)
    job = local_t1.JOB.resolve(strict=True)
    _need(job.is_relative_to(site), "T1_JOB")
    lock = job / "lock_alignment_r1.json"
    config = read(lock)
    up = read(local_t1.V22 / "prior_receipts.json")
    _need(sha(lock) == m.seal and config["upstream_seal"] == up["V21_seal"], "T1_SCIENCE")
    plans, eligible = prior_plans(local_t1.TOP, up)
    units = config["units"]
    cfg = config["configs"]["BDR"]
    _need(len(set(units)) == len(units) == 18 and set(units) == set(eligible) | {"HRS", "ELSA", "MHAS"}
          and cfg["n_estimators"] == 32 and cfg["context_rows"] == 3000
          and cfg["average_before_softmax"] is True and cfg["softmax_temperature"] == .8
          and _hex(config["weight"]) and sha(WEIGHTS["class"]) == config["weight"], "T1_CONFIG")
    prior = plans["A_country_matched", "BDR", "T1", 0]["pooled"]
    bound = m.models["BDR", "TabPFN"]
    path = Path(bound.get("path", prior["path"])).resolve(strict=True)
    memo = path.with_suffix(".json")
    _need(path.is_relative_to(site) and path.suffix == ".dpapi"
          and path == Path(prior["path"]).resolve(strict=True)
          and memo.resolve(strict=True) == memo, "T1_POOLED_PATH")
    digest = sha(path)
    sidecar = read(memo)
    fit = _receipt(bound, prior, read(job / "all_predictions_sealed.json"), sidecar, m.seal, digest)
    if path.stem.startswith("pred_"):
        _need(path.stem == "pred_" + str(sidecar.get("token")), "T1_POOLED_TOKEN")
    # A4 or supplemental three-class scores must not replace either vector.
    pred = _align(m.cn, h.get_private(path))
    cached = m.pool["BDR"]
    if "household" not in cached:
        # An in-memory view may already have dropped the household. Its exact
        # person/form pair must occur once in the verified encrypted source.
        cached = cached.merge(pred[KEY], how="left", on=KEY[:2], validate="one_to_one")
    loaded = _align(m.cn, cached)
    _need(np.array_equal(pred[SCORES].to_numpy(float), loaded[SCORES].to_numpy(float)), "T1_POOL_CONTENT")
    return dict(pred=pred, digest=digest, fit=fit, weight=config["weight"], seal=m.seal,
                cfg=cfg, units=tuple(units))


def _phase(folder):
    entry = folder / "phase1.py"
    _need(folder.name == PHASE and entry.is_file() and entry.resolve() == entry
          and _sha(entry) == PHASE_SHA, "PHASE1_HASH")
    _need(json.loads((folder / "lock.json").read_text("utf-8-sig")) ==
          {k: _sha(folder / k) for k in ("phase1.py", "RUN_PHASE1.cmd")}, "PHASE_LOCK")
    _need(_sha(folder.parent / "g18_repair_20261213/lock.json") == G18_LOCK, "G18_LOCK")
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("phase1", entry)
    ph = importlib.util.module_from_spec(spec)
    sys.modules["phase1"] = ph
    spec.loader.exec_module(ph)
    return ph


def _load(ph, r1, orig, night):
    _need(ph.read(orig.SITE / "lqr_fi_G18_repair_20261213/released.json") ==
          dict(lock=ph.sha(ph.G / "lock.json"), sha256=ph.sha(ph.op.TARGET)), "APPROVED_RUN")
    h, _, _, ctx, _, _ = ph.op.licensed_inputs(r1, orig, night)
    from operator_models import load_bound, china_labels
    from resume_sealed_t1 import WORK
    m = load_bound()
    cn = m.cn
    _need(m.seal == ctx.seal and cn[KEY].equals(ctx.cn[KEY]) and cn.db.eq("CHARLS").all(), "CHINA_LOCK")
    _need(ph.sha(WORK / ph.T_ZIP.name) == ph.sha(ph.T_ZIP)
          == ph.read(WORK / "complete.json")["package"], "T1_RELEASE")
    labels = china_labels(h, cn)
    ev = ph.read(WORK / "private/verified_matching.json")
    _need(ev["science"] == m.seal and ev["people"] == len(labels)
          and ev["target_rows"] == h.frame_hash(cn[KEY])
          and ev["target_labels"] == h.frame_hash(labels.rename("stage").reset_index()), "FI_LOCK")
    _need(len(labels) == 3589 and len(cn) == 7169, "T1_FULL_COUNT")
    source = _anchor(m, h, orig.SITE)
    areas = _areas(cn, source["pred"], labels)
    _check_areas(areas)
    return dict(source, cn=cn, labels=labels, auroc=areas, _m=m, _h=h, _active=True)


@contextmanager
def frozen(phase_dir):
    """Yield verified objects for in-memory use by the approved interactive caller."""
    _need(os.name == "nt" and sys.stdin.isatty() and sys.stdout.isatty(), "OPERATOR_CONSOLE")
    before, previous, bytecode = sys.path[:], sys.modules.get("phase1"), sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        ph = _phase(Path(phase_dir).resolve(strict=True))
        prior, r1, orig, night = ph.check_files()
        _need(prior.FLAGS and all(os.getenv(k) == "1" for k in prior.FLAGS), "OFFLINE_FLAGS")
        site = Path(os.environ["LOCALAPPDATA"]) / "LQR_FI_V4_Researcher_20261129"
        _need(orig.SITE.resolve(strict=True) == site.resolve(strict=True), "LICENSED_SITE")
        with night.locked(orig.SITE / "operator.lock", False):
            old = _load(ph, r1, orig, night)
            try:
                yield old
            finally:
                old.clear()
    finally:
        sys.dont_write_bytecode = bytecode
        sys.path[:] = before
        if previous is None:
            sys.modules.pop("phase1", None)
        else:
            sys.modules["phase1"] = previous


def _check_replay(original, raw, calibrated):
    import numpy as np
    actual = np.column_stack((raw, calibrated))
    target = original[SCORES].to_numpy(dtype=float)
    _need(actual.shape == target.shape and np.isfinite(actual).all()
          and ((0 <= actual) & (actual <= 1)).all()
          and np.max(np.abs(actual - target)) <= 1e-4, "T1_REPLAY")


def native(old):
    """Explicit old-machine replay. No SHAP is run and no scores are saved."""
    _need(old.get("_active") is True, "T1_LOCK_CLOSED")
    import numpy as np
    import pandas as pd
    from analysis_v2 import mat
    from core41 import factory, support
    from rules21 import SOURCES
    m, h = old["_m"], old["_h"]
    tr, ca, cn = m.tr, m.ca, old["cn"]
    cfg = old["cfg"]
    _need(set(tr.db) == set(ca.db) == set(SOURCES) and set(tr.nation) == set(old["units"])
          and tr.role.eq("train").all() and ca.role.eq("calibrate").all(), "T1_ROLES")
    for a, b in ((tr, ca), (ca, cn), (tr, cn)):
        _need(set(a.person).isdisjoint(b.person) and set(a.household).isdisjoint(b.household), "T1_OVERLAP")
    (xt, xc, xq), cats, extra = mat(h, tr, [ca, cn], "BDR", "T1")
    base, original_cats, prep = h.matrices(tr, [ca, cn], "BDR", True)
    names = list(prep["columns"]) + list(extra)
    _need(cats == original_cats and len(names) == len(set(names)) == 58, "T1_FEATURES")
    for z, v, x in zip((tr, ca, cn), base, (xt, xc, xq), strict=True):
        check = np.column_stack((v, z.reindex(columns=extra).to_numpy(float)))
        _need(x.shape == (len(z), 58) and np.array_equal(x, check, equal_nan=True), "T1_MATRIX")
    train = tr.person.map(h.labels(tr.person.unique(), SOURCES))
    cy = h.labels(ca.person.unique(), SOURCES)
    _need(set(train) == set(cy) == {0, 1, 2}, "T1_DEVELOPMENT_LABELS")
    model = factory(cfg, cats)
    model.fit(xt, train.to_numpy(dtype=int))
    _need(list(model.classes_) == [0, 1, 2]
          and support(model, tr, cfg, old["weight"])["fitted_core_sha256"] == old["fit"], "T1_CORE")

    def predict(x):
        _need(old.get("_active") is True, "T1_LOCK_CLOSED")
        p = np.asarray(h.predict(model, x, True))
        _need(p.shape == (len(x), 3) and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
              and np.allclose(p.sum(1), 1, atol=1e-5, rtol=0), "T1_PROBABILITIES")
        return p

    cp, out = predict(xc), predict(xq)
    offset = h.calibrator(h.means(ca, cp), cy)
    mu = h.means(cn, out)
    pc = pd.Series(h.cal_apply(mu.to_numpy(), offset)[:, 2], index=mu.index)
    _check_replay(old["pred"], out[:, 2], cn.person.map(pc).to_numpy())
    return tr, xt, xq, names, offset, predict
