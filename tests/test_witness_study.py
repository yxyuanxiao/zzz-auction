"""Offline-only feasibility and proposal checks. No player data required."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

from auction.catalog import A, MASK, PAD, V, prior
from auction.evidence import Evidence
from studies.witness_study import _area_table, _condition, _witness, evaluate, forced


def scenario():
    return dict(room=50000, round=5, known={'8401': 360000, '8104': 31},
                items=[dict(q='S', w=1, h=1, cat='珠宝饰品')])


class WitnessStudyTests(unittest.TestCase):
    def test_area_table_sums_over_ordered_outcomes(self):
        sizes = (1, 2, 4)
        chances = (.4, .5, .1)
        table = _area_table(sizes, chances, 5, 12)
        for count, row in enumerate(table):
            expected = np.zeros(13)
            for path in product(range(3), repeat=count):
                cells = sum(sizes[j] for j in path)
                if cells <= 12:
                    expected[cells] += np.prod([chances[j] for j in path])
            np.testing.assert_allclose(row, expected)

    def test_only_unambiguous_hidden_witnesses(self):
        a = scenario()
        self.assertIsNone(evaluate({}))
        self.assertIsNone(evaluate(dict(a, known={8401: 360000})))
        self.assertIsNone(evaluate(dict(a, known={8401: 145000, 8104: 31})))
        self.assertIsNone(evaluate(dict(a, items=[dict(q='S', w=1, h=2, cat='收藏纪念')])))
        self.assertIsNone(evaluate(dict(a, items=[dict(w=1, h=1)])))

    def test_multiplicity_and_hidden_witness_probability(self):
        a = scenario()
        a['known']['8104'] = 5
        e = Evidence(a)
        witness = _witness(e)
        # A second copy may supply the other two cells. Keep the visible
        # item fixed, and discard rows with insufficient hidden slots.
        e.hidden &= (V == 360000)
        visible = np.flatnonzero(e.pools[0])[0]
        item = witness.ids[0]
        board = np.array([[visible, item, item], [visible, item, PAD], [visible, PAD, PAD]])
        logw = np.zeros(3)
        _condition(e, witness, board, logw, prior(50000)[1], np.random.default_rng(7))
        self.assertAlmostEqual(np.exp(logw[0]), 2/3)
        self.assertTrue(np.isneginf(logw[1:]).all())
        self.assertTrue((board[:, 0] == visible).all())
        self.assertEqual((A[board[0]] * MASK['S'][board[0]]).sum(), 5)

    def test_preserves_inputs_and_checks_both_constraints(self):
        state = scenario()
        saved = deepcopy(state)
        result = evaluate(state, seed=341, samples=128)
        self.assertEqual(result['witness'], ['天青杵'])
        self.assertEqual(result['remaining_area'], 28)
        self.assertEqual(result['violation'], 0.)
        self.assertGreater(result['ess'], 0.)
        self.assertEqual(evaluate(state, seed=341, samples=128), result)
        self.assertEqual(state, saved)

    def test_max_area_respects_previous_rectangles_and_unknown_identity(self):
        state = dict(known={8402:980000}, items=[dict(q='A',w=3,h=3,cat='工业物资')])
        plan, = forced(Evidence(state))
        self.assertEqual((plan.key, plan.grade), (8402, 'S'))
        self.assertEqual(set(A[list(plan.ids)]), {9,12})
        self.assertEqual(evaluate(state, samples=256, all_keys=True)['violation'], 0)
        # An unlabelled 3x3 could itself have supplied the price.
        self.assertEqual(forced(Evidence(dict(state, items=[dict(w=3,h=3)]))), [])

    def test_independent_grades_can_supply_separate_clues(self):
        state = dict(known={8001:'S', 8106:4, 8402:1350, 8205:4},
                     items=[dict(q='A',w=2,h=3,cat='工业物资')])
        draws = forced(Evidence(state))
        self.assertEqual([(p.key,p.grade) for p in draws], [(8402,'B'),(8106,'S')])
        self.assertEqual(evaluate(state, samples=256, all_keys=True)['violation'], 0)


if __name__ == '__main__':
    unittest.main()
