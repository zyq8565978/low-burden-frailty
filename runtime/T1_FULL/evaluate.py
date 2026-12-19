"""T1/CHARLS only. In-memory AUROC evaluation, with no model, disk or network access.

Reference: results21.Target.read_scores, metrics.household_draws/summary,
gain_eval.auc, phase1.full_auc/interval and strata._masks. Weights are generated
once for the full external roster, then subset rather than redrawn by stratum.
"""
import csv
import io
import math

import numpy as np
import pandas as pd
from scipy.special import softmax


FORMS = {"affect": "cesd_affect_after_FI", "somatic": "cesd_somatic_after_FI"}
EXPECTED = {"affect": .809, "somatic": .825, "equal": .817,
            "person_raw": .819, "person_calibrated": .819}
PANELS = ("affect", "somatic", "person_calibrated")
AGE_GROUPS = ("50-64", "65-74", "75-84", "85+")
REPS = 1000
SEED = 130021


def _require(ok, code):
    if not ok:
        raise ValueError(code)


def _round_main(x):
    # Keep the same rounding rule as the frozen metrics.summary(step=.001).
    return round(round(float(x) / .001) * .001, 5)


def check_metrics(metrics):
    """Check against the disclosed AUROC precision, not an individual score hash."""
    _require(isinstance(metrics, dict) and set(metrics) == set(EXPECTED), "T1_METRIC_KEYS")
    for key, expected in EXPECTED.items():
        val = metrics[key]
        _require(isinstance(val, (float, np.floating)) and math.isfinite(val)
                 and _round_main(val) == expected, "T1_AUROC_MISMATCH_" + key.upper())
    _require(abs(metrics["equal"] - (metrics["affect"] + metrics["somatic"]) / 2)
             <= 1e-12, "T1_PAIRED_MEAN_MISMATCH")


def _draws(n):
    # First row is the observed population. Sample households, not people.
    rng = np.random.default_rng(SEED)
    w = np.empty((REPS + 1, n), dtype=np.int32)
    w[0] = 1
    for i in range(1, REPS + 1):
        w[i] = np.bincount(rng.integers(n, size=n), minlength=n)
    return w


def _auc(y, p, g, W):
    """Weighted positive-negative concordance, with half credit for ties."""
    ranks = np.unique(p, return_inverse=True)[1].ravel()
    values = np.full(len(W), np.nan)
    for i, w in enumerate(W):
        weights = w[g]
        pos = np.bincount(ranks, weights=weights * y)
        neg = np.bincount(ranks, weights=weights * (1 - y))
        pairs = pos.sum() * neg.sum()
        if pairs:
            values[i] = np.sum(pos * (np.cumsum(neg) - .5 * neg)) / pairs
    return values


def _supported(y, g):
    return (len(y) >= 100 and np.bincount(y, minlength=2).min() >= 10
            and np.unique(g).size >= 10)


def _masks(frame):
    age = pd.cut(frame.age, [49, 64, 74, 84, np.inf], labels=AGE_GROUPS)
    for level in AGE_GROUPS:
        yield ("age", level), age.eq(level).to_numpy(dtype=bool)
    for axis, levels in (("sex", (1, 2)), ("education", (1, 2, 3))):
        for level in levels:
            yield (axis, str(level)), frame[axis].eq(level).fillna(False).to_numpy(dtype=bool)


def _summary(values, n, main=False):
    # Never output a count or an estimate for a suppressed stratum.
    blank = dict(people_band="", estimate="", lower95="", upper95="", valid="",
                 status="insufficient_support")
    if values is None or not np.isfinite(values[0]):
        return blank
    v = values[1:][np.isfinite(values[1:])]
    if len(v) < 900:
        return blank
    lo, hi = np.quantile(v, [.025, .975])
    def fmt(x):
        return f"{_round_main(x):.3f}" if main else f"{round(float(x), 4):.4f}"
    return dict(people_band=f"{n//100*100}-{n//100*100+99}" if n is not None else "",
                estimate=fmt(values[0]), lower95=fmt(lo), upper95=fmt(hi),
                valid=len(v), status="estimated")


def _csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def _population(cn, raw, offset, labels):
    key = ["person", "family"]
    cols = ["person", "household", "age", "sex", "education"]
    _require(isinstance(cn, pd.DataFrame) and cn.columns.is_unique and
             set(cols + ["family"]).issubset(cn.columns), "T1_COLUMNS")
    frame = cn[cols + ["family"]].reset_index(drop=True).copy()
    _require(not frame[key + ["household", "age"]].isna().any().any()
             and not frame.duplicated(key).any(), "T1_ROSTER_KEYS")
    _require(set(frame.family) == set(FORMS.values()), "T1_FORM_SET")
    if "db" in cn:
        _require(cn.db.isin(["CHARLS"]).all(), "T1_SOURCE")
    for axis, allowed in (("age", None), ("sex", [1, 2]), ("education", [1, 2, 3])):
        val = pd.to_numeric(frame[axis], errors="coerce")
        _require(val.isna().equals(frame[axis].isna()), "T1_COVARIATE_PARSE")
        if allowed is not None:
            _require(val.dropna().isin(allowed).all(), "T1_COVARIATE_CODES")
        else:
            _require(val.ge(50).all() and np.isfinite(val).all(), "T1_AGE")
        frame[axis] = val
    people = frame[cols].drop_duplicates()
    _require(people.person.is_unique, "T1_PERSON_CONFLICT")
    people = people.set_index("person").sort_index()
    _require(isinstance(labels, pd.Series) and labels.index.is_unique
             and not labels.index.hasnans and len(labels) == len(people)
             and people.index.isin(labels.index).all() and labels.isin([0, 1, 2]).all(),
             "T1_STAGE_ALIGNMENT")
    y = labels.reindex(people.index).eq(2).to_numpy(dtype=int)
    g = np.unique(people.household.to_numpy(), return_inverse=True)[1].ravel()

    prob = np.asarray(raw)
    off = np.asarray(offset)
    _require(prob.shape == (len(frame), 3) and prob.dtype.kind in "iuf"
             and np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all()
             and np.allclose(prob.sum(axis=1), 1, rtol=0, atol=1e-5), "T1_PROBABILITY")
    _require(off.shape == (2,) and off.dtype.kind in "iuf"
             and np.isfinite(off).all(), "T1_OFFSET")
    ids = np.arange(len(people))
    per_row = people.index.get_indexer(frame.person)
    groups = {}
    for name, family in FORMS.items():
        mask = frame.family.eq(family).to_numpy(dtype=bool)
        groups[name] = per_row[mask], prob[mask, 2]
    # Personal probability is the mean over the person's available questionnaires.
    # Apply the two development offsets after averaging all three probabilities.
    mu = pd.DataFrame(prob, index=per_row).groupby(level=0, sort=True).mean().to_numpy()
    calibrated = softmax(np.log(np.clip(mu, 1e-8, 1)) + np.r_[0., off], axis=1)
    groups["person_raw"] = ids, mu[:, 2]
    groups["person_calibrated"] = ids, calibrated[:, 2]
    return people, y, g, groups


def assess(cn, raw, offset, labels):
    """Return unrounded metrics, two review-only CSV byte strings, panel point estimates.

    The rows of raw must follow cn exactly; labels must be indexed by person.
    Call check_metrics before treating any output as matching the rounded references.
    """
    people, y, g, groups = _population(cn, raw, offset, labels)
    for idx, p in groups.values():
        _require(_supported(y[idx], g[idx]) and np.isfinite(p).all(), "T1_MAIN_SUPPORT")
    W = _draws(int(g.max()) + 1)
    draws = {name: _auc(y[idx], p, g[idx], W) for name, (idx, p) in groups.items()}
    # Compute the paired average on every draw, including the observed pair.
    draws["equal"] = (draws["affect"] + draws["somatic"]) / 2
    metrics = {name: float(draws[name][0]) for name in EXPECTED}
    main_rows, strata_rows = [], []
    for name in EXPECTED:
        n = len(groups[name][0]) if name in groups else None
        row = _summary(draws[name], n, main=True)
        _require(row["status"] == "estimated", "T1_MAIN_DRAWS")
        main_rows.append(dict(model="T1_BDR", source="CHARLS", layer=name, **row))

    masks = list(_masks(people))
    panel_auc = {name: {} for name in PANELS}
    for name in PANELS:
        ix, scores = groups[name]
        for (axis, level), mask in masks:
            keep = mask[ix]
            idx = ix[keep]
            vals = None
            if _supported(y[idx], g[idx]):
                vals = _auc(y[idx], scores[keep], g[idx], W)
            row = _summary(vals, len(idx))
            panel_auc[name][axis, level] = (
                float(vals[0]) if row["status"] == "estimated" else None)
            strata_rows.append(dict(model="T1_BDR", source="CHARLS",
                                    layer=name, stratum=axis, level=level, **row))
    tables = {"T1_auroc.csv": _csv(main_rows), "T1_subgroups.csv": _csv(strata_rows)}
    return metrics, tables, panel_auc
