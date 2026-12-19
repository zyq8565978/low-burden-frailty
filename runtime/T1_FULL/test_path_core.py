"""Synthetic tests only. Run with python -B test_path_core.py."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import softmax

from path_core import compute, make_plan, native_predict


ORIGINAL = (Path(__file__).resolve().parents[2] / "methods/T1/dependencies/lqr_fi_v41_evidence")


def original(name):
    spec = importlib.util.spec_from_file_location(name, ORIGINAL / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def probabilities(rows):
    v = np.nan_to_num(rows, nan=-0.4)
    return softmax(np.stack((v[:, :9].mean(1), v[:, 9:25].mean(1),
                             v[:, 25:].mean(1)), axis=1), axis=1)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.flows = original("flows")
        with patch.dict(sys.modules, {"flows": cls.flows}):
            cls.explain = original("explain")
        rng = np.random.default_rng(553)
        cls.tr = pd.DataFrame([(f"dev{i}", f"db{i % 4}", f"form{(i // 4) % 3}")
                               for i in range(128)], columns=["person", "db", "family"])
        cls.cn = pd.DataFrame([(f"cn{i}", k) for k in ("form1", "form2")
                               for i in range(131) if k == "form1" or i % 5],
                              columns=["person", "family"]).sample(frac=1, random_state=1)
        cls.xt = rng.normal(size=(len(cls.tr), 58))
        cls.xq = rng.normal(size=(len(cls.cn), 58))
        cls.xt[::3, 4:8] = cls.xq[::5, 4:8] = np.nan
        cls.offset = np.array([0.124, -0.08])
        cls.bg, cls.blocks = make_plan(cls.tr, cls.xt, cls.cn, cls.xq)

    def test_released_order_background_and_every_path(self):
        ids = self.flows.stable_ids(self.cn.person, "people:CHARLS")
        reference_bg = self.explain.backgrounds(self.tr, self.xt)
        np.testing.assert_array_equal(self.bg, reference_bg)
        self.assertEqual([len(block) for block in self.blocks], [4] * 32 + [3])
        self.assertEqual([p for block in self.blocks for p, _ in block], ids)
        indices = self.cn.groupby("person", sort=False).indices
        for number, block in enumerate(self.blocks):
            examples = [(pid, self.xq[indices[pid]]) for pid in ids[4 * number:4 * number + 4]]
            queries = []

            def predict(rows):
                queries.append(rows)
                return probabilities(rows)

            expected = self.explain.paths(predict, examples, reference_bg, self.offset, 13, donors=2)
            actual = compute(block, self.xq, self.bg, self.offset, predict)
            self.assertEqual(len(queries), 2)
            np.testing.assert_array_equal(queries[0], queries[1])
            self.assertEqual(list(actual), list(expected))
            for pid in expected:
                self.assertEqual(len(actual[pid]), 6)
                for result, want in zip(actual[pid], expected[pid]):
                    np.testing.assert_array_equal(result, want)

    def test_native_sort_inverse_and_tail(self):
        x = np.zeros((1540, 58))
        x[:, 0] = np.arange(1540)[::-1]
        x[-1, 0] = np.nan
        x[::3, 4] = np.nan
        query = np.vstack((x, x[[0, 3, -1]]))
        calls = []

        class Model:
            def predict_proba(self, rows):
                calls.append(rows.copy())
                return probabilities(rows)

        result = native_predict(Model(), query)
        self.assertEqual([len(part) for part in calls], [1536, 4])
        np.testing.assert_array_equal(np.concatenate(calls), x[::-1])
        np.testing.assert_array_equal(result, probabilities(query))

    def test_reject_invalid(self):
        block = self.blocks[0]
        for bad in (lambda x: np.ones((len(x), 3)), lambda x: np.zeros((len(x), 2)),
                    lambda x: np.full((len(x), 3), np.nan),
                    lambda x: np.tile([-0.5, 1, 0.5], (len(x), 1))):
            with self.assertRaisesRegex(ValueError, "T1_PROBABILITIES"):
                compute(block, self.xq, self.bg, self.offset, bad)
        with self.assertRaisesRegex(ValueError, "T1_POSITIONS"):
            compute([("p", [0]), ("q", [0])], self.xq, self.bg, self.offset, probabilities)
        with self.assertRaisesRegex(ValueError, "T1_ROSTER"):
            make_plan(self.tr, self.xt, pd.concat([self.cn, self.cn.iloc[:1]]),
                      np.vstack([self.xq, self.xq[:1]]))
        with self.assertRaisesRegex(ValueError, "T1_SENTINEL"):
            native_predict(None, np.full((1, 58), -9.e25))

    def test_no_batch_retry(self):
        calls = []

        class Model:
            def predict_proba(self, rows):
                calls.append(len(rows))
                raise MemoryError("synthetic only")

        with self.assertRaises(MemoryError):
            native_predict(Model(), np.arange(1540 * 58, dtype=float).reshape(1540, 58))
        self.assertEqual(calls, [1536])


if __name__ == "__main__":
    unittest.main(verbosity=2)
