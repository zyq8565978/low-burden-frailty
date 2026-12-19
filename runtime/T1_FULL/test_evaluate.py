"""Offline synthetic tests. No project data are read."""
import csv
import io
import unittest

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

from evaluate import (assess, check_metrics, FORMS, EXPECTED, _draws, _auc,
                      _supported, _summary)


def fixture():
    rng = np.random.default_rng(52)
    n = 620
    ids = np.array([f"dummy_{i:04d}" for i in range(n)])
    stage = rng.integers(0, 3, n)
    labels = pd.Series(stage, index=ids)
    people = pd.DataFrame(dict(person=ids, household=np.arange(n)//2,
                               sex=1 + np.arange(n) % 2, db="CHARLS",
                               education=np.where(np.arange(n)<80, 3, 1+np.arange(n)%2),
                               age=np.repeat([64, 74, 84, 85], [200, 200, 150, 70])))
    frames = [people.assign(family=fam) for fam in FORMS.values()]
    # A few people have no somatic row. The original estimands keep them in the other layers.
    frames[1] = frames[1].iloc[12:]
    frame = pd.concat(frames, ignore_index=True)
    y = labels.reindex(frame.person).to_numpy()
    prob = softmax(rng.normal(size=(len(frame), 3)) + np.eye(3)[y] * .7, axis=1)
    return frame, prob, np.array([.4, -.3]), labels


def rows(b):
    return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))


class TestAUROC(unittest.TestCase):
    def test_exact_metrics_and_intervals(self):
        cn, raw, off, stage = fixture()
        m, t, panels = assess(cn, raw, off, stage)
        self.assertEqual(set(m), set(EXPECTED))
        self.assertEqual(set(t), {"T1_auroc.csv", "T1_subgroups.csv"})
        self.assertEqual(len(rows(t["T1_subgroups.csv"])), 27)
        for b in t.values():
            self.assertNotIn(b"dummy_", b)
        y = (stage.to_numpy() == 2).astype(int)
        fp = pd.DataFrame(raw, index=cn.person)
        mu = fp.groupby(level=0).mean().loc[stage.index].to_numpy()
        c = softmax(np.log(mu) + np.r_[0., off], axis=1)[:, 2]
        self.assertAlmostEqual(m["person_raw"], roc_auc_score(y, mu[:, 2]))
        self.assertAlmostEqual(m["person_calibrated"], roc_auc_score(y, c))
        for key, form in FORMS.items():
            sel = cn.family.eq(form)
            self.assertAlmostEqual(m[key], roc_auc_score(
                stage.loc[cn.loc[sel, "person"]].eq(2), raw[sel, 2]))
        self.assertEqual(m["equal"], (m["affect"] + m["somatic"]) / 2)
        self.assertNotEqual(m["equal"], m["person_raw"])
        self.assertNotEqual(m["person_calibrated"], m["person_raw"])
        self.assertAlmostEqual(panels["person_calibrated"]["age", "50-64"],
                               roc_auc_score(y[:200], c[:200]))
        for p in panels.values():
            self.assertIsNone(p["age", "85+"])
            self.assertIsNone(p["education", "3"])
            self.assertIsNotNone(p["sex", "1"])
        for r in rows(t["T1_subgroups.csv"]):
            if r["status"] != "estimated":
                for k in ("estimate", "lower95", "upper95", "valid", "people_band"):
                    self.assertEqual(r[k], "")
        # Independent vectorised household-weighted rank calculation for untied scores.
        rng = np.random.default_rng(130021)
        W = np.stack([np.bincount(rng.integers(310, size=310), minlength=310)
                      for _ in range(1000)])
        def ref_ci(p, truth, g):
            order = np.argsort(p)
            rank = W[:, g[order]]
            case = rank * truth[order]
            ctrl = rank - case
            return ((case * np.cumsum(ctrl, axis=1)).sum(axis=1)
                    / (case.sum(axis=1) * ctrl.sum(axis=1)))
        w = np.arange(620)//2
        aff = ref_ci(raw[:620, 2], y, w)
        som = ref_ci(raw[620:, 2], y[12:], w[12:])
        vals = {"equal": (aff + som) / 2, "affect": aff, "somatic": som,
                "person_calibrated": ref_ci(c, y, w), "person_raw": ref_ci(mu[:, 2], y, w)}
        for r in rows(t["T1_auroc.csv"]):
            lo, hi = np.percentile(vals[r["layer"]], [2.5, 97.5])
            self.assertEqual(r["lower95"], f"{lo:.3f}")
            self.assertEqual(r["upper95"], f"{hi:.3f}")
            self.assertEqual(r["valid"], "1000")
        perm = np.random.default_rng(22).permutation(len(cn))
        self.assertEqual((m, t, panels), assess(cn.iloc[perm], raw[perm], off, stage.iloc[::-1]))

    def test_ties_and_empty_draws(self):
        y = np.array([1, 0, 1, 0, 1, 0])
        g = np.array([0, 1, 2, 3, 3, 3])
        p = np.array([.3, .1, .1, .3, .2, .1])
        W = _draws(4)
        v = _auc(y, p, g, W)
        for i in range(25):
            weights = W[i, g]
            if np.unique(y[weights > 0]).size == 2:
                self.assertAlmostEqual(v[i], roc_auc_score(y, p, sample_weight=weights))
            else:
                self.assertTrue(np.isnan(v[i]))
        a = np.r_[np.full(901, .5), np.full(100, np.nan)]
        self.assertEqual(_summary(a, 100)["status"], "estimated")
        a[1] = np.nan
        self.assertEqual(_summary(a, 100)["status"], "insufficient_support")

    def test_support_and_lock(self):
        yes = np.r_[np.ones(10, int), np.zeros(90, int)]
        self.assertTrue(_supported(yes, np.arange(100) % 10))
        self.assertFalse(_supported(yes, np.arange(100) % 9))
        self.assertFalse(_supported(yes[:-1], np.arange(99)))
        self.assertFalse(_supported(np.roll(yes, 1) + 0, np.zeros(100, int)))
        yes[0] = 0
        self.assertFalse(_supported(yes, np.arange(100)))
        check_metrics(EXPECTED)
        check_metrics({k: v + .00049 for k, v in EXPECTED.items()})
        for bad in ({}, dict(EXPECTED, equal=.8172), dict(EXPECTED, person_raw=.818),
                    dict(EXPECTED, somatic=np.nan), dict(EXPECTED, extra=1)):
            with self.assertRaises(ValueError):
                check_metrics(bad)

    def test_invalid_inputs(self):
        cn, raw, off, labels = fixture()
        def reject(**kw):
            with self.assertRaises(ValueError):
                assess(kw.get("cn", cn), kw.get("raw", raw), kw.get("offset", off),
                       kw.get("labels", labels))
        reject(raw=raw[:-1])
        reject(raw=raw[:, :2])
        reject(offset=[np.nan, 1])
        reject(labels=labels.iloc[1:])
        reject(labels=pd.concat([labels, labels.iloc[:1]]))
        reject(labels=labels * 2)
        reject(cn=cn.assign(db="HRS"))
        reject(cn=cn.assign(family="unknown"))
        reject(cn=cn.assign(sex=4))
        reject(cn=cn.assign(age=36))
        reject(cn=cn.assign(education="invalid"))
        reject(cn=pd.concat([cn, cn.iloc[:1]]), raw=np.vstack([raw, raw[0]]))
        mutated = cn.copy()
        mutated.loc[len(cn)-1, "household"] = -123
        reject(cn=mutated)
        for value in (np.nan, -1, .000001):
            p = raw.copy()
            p[0, 0] = value
            reject(raw=p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
