"""Two-site bridge checks using a synthetic 3,589-person roster only."""
from copy import deepcopy
from hashlib import sha256, shake_256
import json
import math
import struct
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import bridge as b


def packed(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def fingerprint(data):
    return sha256(data).hexdigest()


def example():
    rng = np.random.default_rng(821)
    people = [f"synthetic_人_{j:05d}" for j in range(3589)]
    homes = [f"synthetic_home_{j//2:05d}" for j in range(3589)]
    people_idx = np.r_[0:3583, 3:3589]
    cn = pd.DataFrame(dict(person=np.array(people)[people_idx],
                           household=np.array(homes)[people_idx],
                           family=["cesd_affect_after_FI"] * 3583
                                  + ["cesd_somatic_after_FI"] * 3586,
                           extra="not_for_transfer"))
    labels = pd.Series(rng.integers(0, 3, len(people)), index=people)
    prob = rng.dirichlet([2., 2., 2.], size=len(cn))
    # Calibrate the three-class mean after grouping available questionnaire rows.
    total = np.zeros((3589, 3))
    np.add.at(total, people_idx, prob)
    shifted = np.exp([0., .17, -.22]) * total / np.bincount(people_idx)[:, None]
    pc = shifted[:, 2] / shifted.sum(axis=1)
    pred = cn.assign(raw_p2=prob[:, 2], person_p2=pc[people_idx])
    return dict(cn=cn, labels=labels, pred=pred, weight=fingerprint(b"weights"),
                fit=fingerprint(b"fit"))


class TestBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = example()
        cls.cn, cls.pred = cls.src["cn"], cls.src["pred"]
        cls.labels = cls.src["labels"]
        cls.ref = b.make(cls.src)

    def verify(self, cn, pred, lab):
        b.verify_fit(self.ref, cn, self.src["fit"], self.src["weight"])
        b.verify_values(self.ref, cn, pred)
        b.verify_labels(self.ref, cn, lab)

    def reject(self, fn, *args):
        with self.assertRaises(b.Stop) as caught:
            fn(*args)
        self.assertRegex(str(caught.exception), r"^[A-Z][0-9_A-Z]+$")

    def test_roundtrip_and_order(self):
        self.verify(self.cn, self.pred, self.labels)
        order = np.random.default_rng(77).permutation(7169)
        cn, pred = self.cn.iloc[order], self.pred.iloc[order].reset_index(drop=True)
        self.verify(cn, pred, self.labels.iloc[::-1])
        self.reject(b.verify_values, self.ref, self.cn, pred)
        self.reject(b.verify_values, self.ref, cn, self.pred)
        self.reject(b.make, dict(self.src, pred=pred))

    def test_transfer_shape_and_hashes(self):
        obj = self.ref
        self.assertEqual(set(obj), {"version", "salt", "roster", "fit", "weight",
                                    "labels", "checksum", "groups"})
        self.assertEqual(obj["version"], "T1-BDR-18-CHARLS-v2")
        payload = packed(obj)
        self.assertEqual(json.loads(payload), obj)
        for text in ("synthetic", "after_FI", "not_for_transfer", "household",
                     "raw_p2", "person_p2", repr(float(self.pred.raw_p2[0])),
                     repr(float(self.pred.person_p2[0]))):
            self.assertNotIn(text.encode(), payload)
        for field in ("salt", "roster", "fit", "weight", "labels", "checksum"):
            self.assertRegex(obj[field], r"^[0-9a-f]{64}$")
        salt = bytes.fromhex(obj["salt"])
        keys = ["person", "family", "household"]
        roster = sorted(self.cn[keys].itertuples(index=False, name=None))
        self.assertEqual(obj["roster"], fingerprint(salt + packed(roster)))
        ordered = sorted((person, int(y)) for person, y in self.labels.items())
        self.assertEqual(obj["labels"], fingerprint(salt + packed(ordered)))
        unsigned = {k: v for k, v in obj.items() if k != "checksum"}
        self.assertEqual(obj["checksum"], fingerprint(packed(unsigned)))

        # Independent scalar implementation of all 41,472 group hashes.
        # The channels are sorted independently, so coverage includes people
        # with only one form, without imputing a missing score.
        groups = obj["groups"]
        self.assertEqual(len(groups), 324)
        affect, somatic, personal = {}, {}, {}
        for row in self.pred.itertuples():
            form = affect if row.family == "cesd_affect_after_FI" else somatic
            form[row.person] = row.raw_p2
            personal[row.person] = row.person_p2
        self.assertEqual(tuple(map(len, (affect, somatic, personal))), (3583, 3586, 3589))
        for c, scores in enumerate((affect, somatic, personal)):
            names = sorted(scores)
            pos = 0
            for i in range(108):
                k = 108*c + i
                block = groups[k]
                count = 33 + int(i < (19, 22, 25)[c])
                members = names[pos:pos+count]
                self.assertEqual(len(members), count)
                pos += count
                values = [scores[p] for p in members]
                self.assertEqual(len(block), 128)
                stream = shake_256(salt + packed([obj["version"], "shift", k]))
                words = struct.iter_unpack("<Q", stream.digest(8 * count * 128))
                prefix = salt + packed([obj["version"], "digest", k])
                for j, digest in enumerate(block):
                    offsets = [math.ldexp(next(words)[0] >> 11, -53) for _ in members]
                    bins = [math.floor(p*10001+s) for p, s in zip(values, offsets)]
                    blob = struct.pack(f"<{len(values)}i", *bins)
                    self.assertEqual(digest, fingerprint(prefix + struct.pack("<H", j) + blob))
            self.assertEqual(pos, len(scores))
        fresh = b.make(self.src)
        for key in ("salt", "roster", "labels", "groups", "checksum"):
            self.assertNotEqual(obj[key], fresh[key])

    def test_raw_and_calibrated_tolerance(self):
        for index in (0, 3, 3583, 7168):
            pred = self.pred.copy()
            pred.loc[index, "raw_p2"] += 1.001e-4
            self.reject(b.verify_values, self.ref, self.cn, pred)
        for index in (0, 3, 7168):
            pred = self.pred.copy()
            chosen = pred.person.eq(pred.person.iloc[index])
            pred.loc[chosen, "person_p2"] += 1.001e-4
            self.reject(b.verify_values, self.ref, self.cn, pred)
        pred = self.pred.copy()
        pred.loc[3, "raw_p2"] += 1e-9
        b.verify_values(self.ref, self.cn, pred)
        # Unchanged row scores do not suffice if the personal calibration changed.
        pred = self.pred.copy()
        pred["person_p2"] = pred.groupby("person").raw_p2.transform("mean")
        self.reject(b.verify_values, self.ref, self.cn, pred)

    def test_repeatable_simultaneous_perturbation(self):
        # Fixed salt only in this synthetic test. Production uses a fresh one.
        salt = bytes(range(32))
        with patch.object(b.secrets, "token_bytes", return_value=salt):
            ref = b.make(self.src)
        rng = np.random.default_rng(0)
        raw_noise = rng.uniform(-1, 1, 7169)
        person_noise = rng.uniform(-1, 1, 3589)[np.r_[0:3583, 3:3589]]
        def shifted(amp):
            return self.pred.assign(raw_p2=self.pred.raw_p2 + amp * raw_noise,
                                    person_p2=self.pred.person_p2 + amp * person_noise)
        b.verify_values(ref, self.cn, shifted(1e-5))
        # A conservative nonmatch is possible even when all changes are small.
        self.reject(b.verify_values, ref, self.cn, shifted(5e-5))
        # A single out-of-bounds score still fails amid the benign noise.
        pred = shifted(1e-5)
        pred.loc[7168, "raw_p2"] = self.pred.raw_p2.iloc[7168] + 1.001e-4
        self.reject(b.verify_values, ref, self.cn, pred)

    def test_scope_and_missingness(self):
        self.reject(b.roster, self.cn.iloc[:-1], b"x")
        self.reject(b.roster, pd.concat([self.cn.iloc[:-1], self.cn.iloc[:1]]), b"x")
        bad = self.cn.copy()
        bad.loc[3, "household"] = "wrong"
        self.reject(b.roster, bad, b"x")
        bad = self.cn.copy()
        bad.loc[0, "family"] = "cesd_somatic_after_FI"
        self.reject(b.roster, bad, b"x")
        for p in (self.pred.iloc[:-1], pd.concat([self.pred, self.pred.iloc[:1]]),
                  self.pred.drop(columns="family"), self.pred[["raw_p2", "person_p2"]],
                  self.pred.drop(columns="person_p2")):
            self.reject(b.make, dict(self.src, pred=p))
            self.reject(b.verify_values, self.ref, self.cn, p)
        for idx, col, value in ((3583, "person_p2", np.nan),
                                (3583, "person_p2", .83),
                                (0, "person_p2", 1.01),
                                (0, "raw_p2", np.nan),
                                (33, "raw_p2", -.001)):
            p = self.pred.copy()
            p.loc[idx, col] = value
            self.reject(b.make, dict(self.src, pred=p))
            self.reject(b.verify_values, self.ref, self.cn, p)

    def test_fit_and_labels(self):
        fit, weight = self.src["fit"], self.src["weight"]
        self.reject(b.verify_fit, self.ref, self.cn, "0" * 64, weight)
        self.reject(b.verify_fit, self.ref, self.cn, fit, "0" * 64)
        cn = self.cn.copy()
        cn.loc[0, "household"] = "changed"
        self.reject(b.verify_fit, self.ref, cn, fit, weight)
        for lab in (self.labels.iloc[1:], self.labels.rename(index={self.labels.index[0]: "new"}),
                    pd.concat([self.labels.iloc[:-1], self.labels.iloc[:1]])):
            self.reject(b.verify_labels, self.ref, self.cn, lab)
        for x in ((self.labels.iloc[0] + 1) % 3, 9, np.nan):
            changed = self.labels.copy()
            changed.iloc[0] = x
            self.reject(b.verify_labels, self.ref, self.cn, changed)

    def test_tampering(self):
        for ref in (dict(self.ref, version="other"), dict(self.ref, fit="invalid"),
                    dict(self.ref, extra="not_for_transfer"),
                    dict(self.ref, salt="0" * 64), dict(self.ref, weight="1" * 64)):
            self.reject(b.validate, ref)
        ref = deepcopy(self.ref)
        ref["groups"][2][3] = "0" * 64
        self.reject(b.validate, ref)
        # Even with a recomputed unkeyed checksum, malformed blocks must fail.
        ref["groups"][2].pop()
        ref["checksum"] = fingerprint(packed({k: v for k, v in ref.items() if k != "checksum"}))
        self.reject(b.validate, ref)


if __name__ == "__main__":
    unittest.main(verbosity=2)
