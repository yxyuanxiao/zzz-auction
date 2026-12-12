"""Exact Z constraints independent of the shape and auction models."""
import unittest
from types import SimpleNamespace

import numpy as np

from auction import red
from auction.catalog import A, MASK, PAD, Q, V, prior
from auction.evidence import Evidence
from auction.sampling import sample


def example(facts, pools=(), hidden=None, known=None):
    e = SimpleNamespace(groups={"Z": dict(facts)}, pools=list(pools), allowed=A > 0,
                        hidden=A > 0 if hidden is None else hidden, hi=120,
                        known=known or {}, deductions=[])
    e.red = red.prepare(e)
    return e


def draw(e, board):
    logw = np.zeros(len(board))
    red.condition(e, board, logw, prior(100000)[1], np.random.default_rng(34))
    return logw


class RedTests(unittest.TestCase):
    def test_full_sampler_respects_intersection(self):
        e = Evidence({"known": {"8105": 22, "8305": 7000000}})
        board, _, _ = sample(e, 100000, np.random.default_rng(34), size=512)
        mask = Q[board] == 4
        self.assertTrue(np.all((mask * V[board]).sum(axis=1) == 7000000))
        self.assertTrue(np.all((mask * A[board]).sum(axis=1) == 22))

    def test_total_implies_unique_count_and_area(self):
        e = example({"total": 400000})
        self.assertEqual(e.groups["Z"], {"total": 400000, "area": 4, "count": 2})
        self.assertEqual(e.red.counts, [2])
        self.assertTrue(e.deductions)
        self.assertNotIn(2, example({"total": 4000000}).red.counts)

    def test_unreachable(self):
        for facts in ({"total": 900000}, {"count": 5, "total": 1000050},
                      {"count": 1, "area": 9}, {"count": 1, "avg": 200000, "area": 1},
                      {"total": 0, "count": 1}):
            with self.subTest(facts=facts), self.assertRaises(ValueError):
                example(facts)
        with self.assertRaises(ValueError):
            example({"total": 400000}, [MASK["Z"] & (A == 1)])
        with self.assertRaises(ValueError):
            example({"total": 400000}, hidden=V != 200000)
        with self.assertRaises(ValueError):
            example({"area": 9}, known={8201: 2})

    def test_zero_and_rounding(self):
        self.assertEqual(example({"avg": 0}).red.counts, [0])
        e = example({"count": 3, "avg": 416666.67})
        self.assertEqual(e.groups["Z"]["total"], 1250000)
        self.assertEqual(example({"area": 9}).red.counts, list(range(3, 10)))

    def test_conditional_assignment(self):
        z, s = np.flatnonzero(MASK["Z"])[0], np.flatnonzero(MASK["S"])[0]
        e = example({"total": 1050000, "count": 2, "area": 3}, [MASK["Z"] & (A == 1)])
        board = np.tile([z, s, z, PAD], (400, 1))
        grades = Q[board].copy()
        weights = draw(e, board)
        self.assertTrue(np.all(np.isfinite(weights)))
        self.assertTrue(np.all(weights <= 1e-12))
        np.testing.assert_array_equal(Q[board], grades)
        self.assertTrue(np.all(board[:, 1] == s))
        self.assertTrue(np.all(V[board[:, 0]] == 850000))
        self.assertTrue(np.all(V[board[:, 2]] == 200000))
        self.assertTrue(np.all(A[board[:, 0]] == 1))
        self.assertTrue(np.all(A[board[:, 2]] == 2))

    def test_optional_visible_slot_and_zero_mass(self):
        z = np.flatnonzero(MASK["Z"] & (A == 1))[0]
        s = np.flatnonzero(MASK["S"] & (A == 1))[0]
        e = example({"total": 400000}, [A == 1])
        board = np.array([[z, z, PAD], [s, z, z], [s, z, PAD]])
        w = draw(e, board)
        self.assertTrue(np.isneginf(w[0]) and np.isneginf(w[2]))
        self.assertTrue(np.isfinite(w[1]))
        self.assertEqual(V[board[1, 1:]].sum(), 400000)
