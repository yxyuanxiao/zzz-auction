from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from auction import joint
from auction.catalog import MASK, PAD, V
from auction.geometry import Grid


class MathOptimizationTests(TestCase):
    def test_capacity_histogram_matches_per_item_cuts_with_padding(self):
        grid = Grid(dict(items=[dict(x=4, y=2, w=3, h=3)]), [MASK["全箱"].copy()], [])
        rng = np.random.default_rng(209)
        board = rng.integers(0, PAD, size=(135, 68), dtype=np.int16)
        board[0, 1:] = PAD
        board[1::2, 32:] = PAD
        expected = np.maximum.reduce([cost[board[:, 1:]].sum(1) - cap for cost, cap in grid.cuts])
        weights = np.zeros(len(board))
        grid.weight(board, weights)
        np.testing.assert_array_equal(weights, -1.5 * np.maximum(0, expected))
        self.assertTrue(np.any(weights < 0))
        self.assertEqual(weights[0], 0)

    def test_price_intersections_stay_aligned_after_row_filter(self):
        # An early count rejection precedes both a valid and a bad total.
        ids = np.flatnonzero(MASK["A"])
        cheap = ids[V[ids].argmin()]
        expensive = ids[V[ids].argmax()]
        c = np.flatnonzero(MASK["C"])[0]
        board = np.array([[cheap, PAD], [cheap, c], [expensive, c], [c, c]])
        evidence = SimpleNamespace(groups={"C": {"count": 1}, "A": {"total": V[cheap]}},
                                   counts={"C": [1]}, areas_by_count={}, domains={},
                                   cell_domains={}, pools=[np.arange(PAD+1) == cheap])
        np.testing.assert_array_equal(joint.compatible(evidence, board), [False, True, False, False])
        evidence.counts["C"] = [5]
        self.assertFalse(joint.compatible(evidence, board).any())
