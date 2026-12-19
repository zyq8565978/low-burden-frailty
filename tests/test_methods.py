"""Small construction tests for the four-player game and label allocation."""
import unittest
import pandas as pd

from coalition_math import PLAYERS, indices, allocate
from design import GRID, SOURCES, prepare_people


class SyntheticDesign(unittest.TestCase):
    def test_additive(self):
        weights = (0.01, -0.03, 0.04, 0.02)
        values = {m: 0.4 + sum(w for i, w in enumerate(weights) if m & (1 << i))
                  for m in range(16)}
        attribution, interaction = indices(values)
        for source, w in zip(PLAYERS, weights):
            self.assertAlmostEqual(attribution[source], w)
        self.assertAlmostEqual(sum(attribution.values()), values[15] - values[0])
        self.assertEqual(len(interaction), 6)
        for value in interaction.values():
            self.assertAlmostEqual(value, 0.0)

    def test_interaction(self):
        result, pairs = indices({m: float(m & 3 == 3) for m in range(16)})
        self.assertAlmostEqual(result[PLAYERS[0]], 0.5)
        self.assertAlmostEqual(result[PLAYERS[1]], 0.5)
        self.assertAlmostEqual(pairs[":".join(PLAYERS[:2])], 1.0)
        with self.assertRaises(ValueError):
            indices({m: 0.5 for m in range(1,16)})

    def test_budget(self):
        self.assertEqual(tuple(GRID), (20, 40, 60, 80, 100))
        sizes = dict(zip(PLAYERS, (43, 24, 17, 16)))
        for k in GRID:
            quotas = allocate(sizes, k)
            self.assertEqual(sum(quotas.values()), k)
            self.assertTrue(all(1 <= quotas[p] <= sizes[p] for p in PLAYERS))
        with self.assertRaises(ValueError):
            allocate(sizes, 3)

    def test_identity(self):
        rows = pd.DataFrame([(s, "mock", "unit") for s in SOURCES],
                            columns=["source", "person", "household"])
        self.assertEqual(len(prepare_people(rows)), 4)
        with self.assertRaises(ValueError):
            prepare_people(pd.concat([rows, rows.iloc[:1]], ignore_index=True))
