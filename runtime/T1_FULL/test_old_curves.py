"""Offline synthetic curve checks. No access to project inputs or Windows stores."""
from collections import Counter
import csv
from io import StringIO
import struct
import unittest

import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

import old_curves as c
import old_source as src
from test_old_source import synthetic


def _fixture():
    cn, source, labels = synthetic()
    pred = src._align(cn, source)
    return dict(cn=cn, pred=pred, labels=labels,
                auroc=src._areas(cn, pred, labels), _active=True)


def _read(blob):
    return list(csv.DictReader(StringIO(blob.decode("utf-8-sig"))))


class CurveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = _fixture()
        cls.private, cls.review = c.build(cls.old)

    def test_all_ties_endpoints_and_continuous(self):
        rng = np.random.default_rng(86)
        y = rng.integers(2, size=850)
        for p in (rng.uniform(size=len(y)), rng.integers(6, size=len(y)) / 5,
                  np.full(len(y), .5), y.astype(float), 1. - y):
            out = c._curves(y, p)
            fx, ty, _ = roc_curve(y, p, drop_intermediate=False)
            py, rx, _ = precision_recall_curve(y, p)
            self.assertEqual(len(out["fpr"]), len(np.unique(p)) + 1)
            np.testing.assert_array_equal(out["fpr"], fx)
            np.testing.assert_array_equal(out["tpr"], ty)
            np.testing.assert_array_equal(out["precision"], py[::-1])
            np.testing.assert_array_equal(out["recall"], rx[::-1])
            self.assertAlmostEqual(out["auroc"], roc_auc_score(y, p), places=14)
            self.assertAlmostEqual(out["ap"], average_precision_score(y, p), places=14)

    def test_all_four_private_sequences(self):
        self.assertEqual(set(self.private), {"T1_frozen_roc_pr_points.csv"})
        rows = _read(self.private["T1_frozen_roc_pr_points.csv"])
        self.assertEqual(list(rows[0]), ["layer", "fpr", "tpr", "recall", "precision"])
        counts = Counter(r["layer"] for r in rows)
        self.assertEqual(list(counts), ["affect", "somatic", "person_raw", "person_calibrated"])
        # Assemble independent score vectors from wide arrays to exercise
        # people with one available form and the two different personal scores.
        p = self.old["pred"]
        scores = p.pivot(index="person", columns="family", values="raw_p2")
        vectors = [scores[name].dropna() for name in src.FAMILIES]
        vectors.extend([scores.mean(axis=1), p.groupby("person").person_p2.first()])
        self.assertEqual([len(v) for v in vectors], [3583, 3586, 3589, 3589])
        report = _read(self.review["T1_frozen_roc_pr_summary.csv"])
        self.assertEqual(list(report[0]), ["model", "source", "layer", "auroc", "ap"])
        self.assertEqual([r["layer"] for r in report], list(counts))
        for v, r in zip(vectors, report):
            y = self.old["labels"].loc[v.index].eq(2)
            k = r["layer"]
            self.assertEqual((r["model"], r["source"]), ("T1_BDR", "CHARLS"))
            self.assertEqual(counts[k], v.nunique() + 1)
            self.assertEqual(r["auroc"], f"{roc_auc_score(y, v):.3f}")
            self.assertEqual(r["ap"], f"{average_precision_score(y, v):.3f}")
            fx, ty, _ = roc_curve(y, v, drop_intermediate=False)
            py, rx, _ = precision_recall_curve(y, v)
            actual = np.array([[float(row[field]) for field in ("fpr", "tpr", "recall", "precision")]
                               for row in rows if row["layer"] == k])
            np.testing.assert_array_equal(actual, np.column_stack([fx, ty, rx[::-1], py[::-1]]))
        self.assertEqual([r["auroc"] for r in report], ["0.809", "0.825", "0.819", "0.819"])

    def test_vector_pdf_png_and_no_identifiers(self):
        self.assertEqual(set(self.review), {"T1_frozen_roc_pr_summary.csv",
                                           "T1_frozen_roc_pr.pdf", "T1_frozen_roc_pr.png"})
        for data in (self.private, self.review):
            for blob in data.values():
                self.assertIsInstance(blob, bytes)
                self.assertNotIn(b"test00007", blob)
                self.assertNotIn(b"threshold", blob)
                self.assertNotIn(b"household", blob)
        pdf = self.review["T1_frozen_roc_pr.pdf"]
        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertIn(b"/FontFile2", pdf)
        self.assertNotIn(b"/Subtype /Image", pdf)
        png = self.review["T1_frozen_roc_pr.png"]
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        width, height = struct.unpack(">II", png[16:24])
        self.assertGreater(width, 3200)
        self.assertGreater(height, 2700)
        # Editable paths use only display-resolution coordinates.
        x = np.array([0, .001, .002, .003, .005, .71, 1])
        xy = c._display(x, x)
        np.testing.assert_array_equal(xy[0], [0., .005, .71, 1.])
        np.testing.assert_array_equal(xy[0], xy[1])

    def test_reordered_and_rejected_data(self):
        old = self.old
        permuted = dict(old, labels=old["labels"].iloc[::-1],
                        pred=old["pred"].iloc[::-1], cn=old["cn"].iloc[::-1])
        self.assertEqual(c._points(c._collect(permuted)), self.private["T1_frozen_roc_pr_points.csv"])
        broken = old["pred"].copy()
        broken["raw_p2"] = .5
        for bad in (dict(old, _active=False), dict(old, labels=old["labels"].iloc[:-1]),
                    dict(old, pred=old["pred"].iloc[:-1]), dict(old, pred=broken),
                    dict(old, auroc=dict(old["auroc"], equal=.890)),
                    dict(old, cn=old["cn"].assign(db="HRS"))):
            with self.assertRaises(src.AuditStop):
                c.build(bad)
        for y, p in (([0, 0], [.1, .2]), ([0, 1], [.3, np.nan]),
                     ([1, 0], [-.1, .5]), ([0, 1], [1]), ([0, 2], [.5, .6])):
            with self.assertRaises(src.AuditStop):
                c._curves(y, p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
