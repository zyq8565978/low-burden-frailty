"""Synthetic-only tests. No opening of research files or licensed applications."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import os
import sys
import unittest

import numpy as np
import pandas as pd

import old_source as src


def synthetic():
    # With 1,000 controls, positive scores beat 809 and 825 controls.
    # Reassigning four control ranks gives the person mean its own AUROC.
    people = np.arange(3589)
    ids = np.array([f"test{i:05}" for i in people])
    labels = pd.Series(np.where(people < 1000, people % 2, 2), index=ids)
    a = np.where(people < 1000, people / 1000, .8085)
    b = np.where(people < 1000, people / 1000, .8245)
    b[[807, 808, 817, 818]] = b[[817, 818, 807, 808]]
    pc = np.where(people < 1000, people / 1000, .8185)
    data = []
    for form, raw, start, end in ((src.FAMILIES[0], a, 3583, 3589),
                                  (src.FAMILIES[1], b, 3580, 3583)):
        f = pd.DataFrame(dict(person=ids, family=form, household=ids, raw_p2=raw, person_p2=pc))
        data.append(f.drop(index=range(start, end)))
    tab = pd.concat(data, ignore_index=True).sample(frac=1, random_state=20)
    return tab[src.KEY].assign(db="CHARLS"), tab.sample(frac=1, random_state=93), labels


class OldSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cn, cls.stored, cls.lab = synthetic()
        cls.p = src._align(cls.cn, cls.stored)

    def test_complete_population_and_all_metrics(self):
        self.assertEqual(self.p.columns.tolist(), src.KEY + src.SCORES)
        self.assertTrue(self.p[src.KEY].equals(self.cn[src.KEY].reset_index(drop=True)))
        self.assertEqual(len(self.p), 7169)
        self.assertEqual(self.p.person.nunique(), 3589)
        expected = self.stored.loc[self.cn.index, src.SCORES].to_numpy()
        np.testing.assert_array_equal(self.p[src.SCORES].to_numpy(), expected)
        areas = src._areas(self.cn, self.p, self.lab.sample(frac=1, random_state=22))
        src._check_areas(areas)
        for key in areas:
            with self.assertRaisesRegex(src.AuditStop, "T1_AUROC"):
                src._check_areas(dict(areas, **{key: .123}))

    def test_reject_unmatched_keys_labels_and_scores(self):
        for field, value in (("household", "foreign"), ("person", None), ("raw_p2", np.inf),
                             ("person_p2", -1.0), ("person_p2", .25)):
            bad = self.stored.copy()
            bad.loc[bad.person.eq("test00007") & bad.family.eq(src.FAMILIES[0]), field] = value
            with self.assertRaises(src.AuditStop):
                src._align(self.cn, bad)
        for bad in (self.stored.iloc[1:], pd.concat([self.stored, self.stored.iloc[:1]])):
            with self.assertRaises(src.AuditStop):
                src._align(self.cn, bad)
        with self.assertRaisesRegex(src.AuditStop, "T1_LABELS"):
            src._areas(self.cn, self.p, self.lab.iloc[1:])
        with self.assertRaisesRegex(src.AuditStop, "T1_LABELS"):
            src._areas(self.cn, self.p.iloc[::-1].reset_index(drop=True), self.lab)

    def test_sealed_fingerprint_and_model_mismatch(self):
        seal, digest, fit = "1" * 64, "2" * 64, "3" * 64
        bank = dict(lock=seal, models={"BDR|TabPFN": digest}, arms={"BDR": {"pooled": digest}})
        memo = dict(sha=digest, status="ok", fit=fit)
        def receipt(b, m):
            return src._receipt(dict(digest=digest), dict(digest=digest, status="ok"),
                                b, m, seal, digest)
        self.assertEqual(receipt(bank, memo), fit)
        for bad in (dict(sha=digest), dict(memo, fit="invalid"), dict(memo, status="failed"),
                    dict(memo, sha=seal)):
            with self.assertRaises(src.AuditStop):
                receipt(bank, bad)
        with self.assertRaises(src.AuditStop):
            receipt(dict(bank, models={"BDR|TabPFN": seal}), memo)

    def test_every_probability_is_required(self):
        p = self.p[src.SCORES].to_numpy()
        src._check_replay(self.p, *p.T)
        for col in range(2):
            q = p.copy()
            q[-1, col] += .00010001
            with self.assertRaisesRegex(src.AuditStop, "T1_REPLAY"):
                src._check_replay(self.p, *q.T)
        with self.assertRaisesRegex(src.AuditStop, "T1_LOCK_CLOSED"):
            src.native({})

    def test_operator_context_no_io(self):
        folder = Path(__file__).resolve().parent
        prior = NS(FLAGS=("T1_SYNTHETIC",))
        site = folder / "LQR_FI_V4_Researcher_20261129"
        night = NS(locked=lambda p, f: nullcontext())
        phase = NS(check_files=lambda: (prior, None, NS(SITE=site), night))
        # No real phase, source, local account or lock is touched.
        with patch.object(src, "_phase", return_value=phase), \
             patch.object(src, "_load", side_effect=lambda *a: {"_active": True}), \
             patch.object(Path, "resolve", lambda p, strict=False: p), \
             patch.object(sys.stdin, "isatty", return_value=True), \
             patch.object(sys.stdout, "isatty", return_value=True), \
             patch.dict(os.environ, LOCALAPPDATA=str(folder), T1_SYNTHETIC="1"):
            with src.frozen(folder) as old:
                self.assertTrue(old["_active"])
            self.assertEqual(old, {})
            os.environ["T1_SYNTHETIC"] = "0"
            with self.assertRaisesRegex(src.AuditStop, "OFFLINE_FLAGS"):
                with src.frozen(folder):
                    self.fail()


if __name__ == "__main__":
    unittest.main(verbosity=2)
