from itertools import product
import random
import unittest

import numpy as np

from auction.catalog import MASK, V
from auction.evidence import Evidence
from auction.price_support import _support, deduce
from studies.constraint_study import grade_bounds


class PriceSupportTests(unittest.TestCase):
    def test_bitsets_match_exhaustive_search_and_budget_never_overprunes(self):
        rng = random.Random(41)
        for _ in range(120):
            options = [tuple(sorted(rng.sample(range(1, 14), rng.randint(1, 4))))
                       for _ in range(rng.randint(1, 5))]
            total = rng.randint(1, 55) if rng.randrange(2) else sum(map(rng.choice, options))
            valid = [p for p in product(*options) if sum(p) == total]
            result = _support(options, total)
            if not valid:
                self.assertIsNone(result)
                continue
            kept, sums, exact = result
            self.assertTrue(exact)
            self.assertEqual(kept, [tuple(sorted(set(col))) for col in zip(*valid)])
            for n in range(len(options) + 1):
                possible = {sum(row[:n]) for row in valid}
                self.assertEqual(n in sums, len(possible) == 1)
                if n in sums:
                    self.assertIn(sums[n], possible)
            relaxed, _, _ = _support(options, total, budget=0)
            for choices, allowed in zip(kept, relaxed):
                self.assertTrue(set(choices) <= set(allowed))

    def test_hidden_six_cell_slot_preserves_all_three_equal_price_items(self):
        items = [dict(w=2, h=3, cat='工业物资')] * 2 + [dict(w=3, h=2, cat='战术装备', q='S')] * 2
        e = Evidence({'known': {8519: 60010, 8201: 5}, 'items': items}, refine=False)
        old = [p.copy() for p in e.pools]
        result = deduce(e)
        row, = result.branches[6]
        self.assertEqual((row.count, row.total, row.extra), (5, 300050, (500,)))
        self.assertEqual(row.visible[0], (1550, 3000))
        self.assertEqual(row.visible[2], (140000, 155000))
        self.assertEqual((result.hidden & MASK[6]).sum(), 3)
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(e.pools, old)))

    def test_propagate_closed_category_subtotal_to_grade(self):
        items = [dict(q='B', w=2, h=3, cat='工业物资')] * 2
        items += [dict(q='A', w=1, h=h, cat='工业物资') for h in (1, 2)]
        items += [dict(q='C', w=1, h=1, cat='工业物资')] * 3
        items.append(dict(q='A', w=1, h=1, cat='珠宝饰品'))
        e = Evidence({'known': {8311: 448650, 8502: 84000}, 'items': items,
                      'complete_cats': ['工业物资']})
        result = deduce(e)
        row, = result.branches['工业物资']
        self.assertEqual({q: value for q, (_, value) in row.subtotals.items()},
                         {'A': 440000, 'B': 6500, 'C': 2150})
        self.assertEqual(min(r.count for r in result.branches['A']), 7)

    def test_union_across_counts_and_preserve_nonmembers(self):
        e = Evidence({'known': {8515: 23567.86, 8201: 42},
                      'items': [dict(w=1, h=1, cat='珠宝饰品')]})
        result = deduce(e)
        self.assertEqual([r.count for r in result.branches[1]], [14, 28, 42])
        self.assertFalse((result.pools[0] & MASK['Z']).any())
        self.assertTrue((result.hidden & MASK[1] & (V == 850000)).any())
        self.assertTrue((result.hidden & MASK[2] & MASK['Z']).any())

    def test_grade_total_restricts_only_eligible_candidates(self):
        e = Evidence({'known': {8301: 2500}, 'items': [dict(w=2, h=1, cat='战术装备', q='C'),
                                                       dict(w=1, h=1, cat='工业物资')]})
        result = deduce(e)
        self.assertEqual(set(V[result.pools[0]]), {500})
        self.assertFalse((result.hidden & MASK['C'] & (V == 1150)).any())
        self.assertNotIn(1150, V[result.pools[1] & MASK['C']])
        self.assertTrue((result.pools[1] & MASK['A']).any())

    def test_cell_mean(self):
        e = Evidence({'group_facts': {'C': {'per_cell': 250, 'area': 2}},
                      'items': [dict(q='C', cat='战术装备', w=2, h=1)]})
        result = deduce(e)
        self.assertEqual(set(V[result.pools[0]]), {500})
        self.assertFalse((result.hidden & MASK['C']).any())

    def test_shared_dashes_and_overlapping_solid_do_not_count_twice(self):
        state = {'partial': [dict(x=x, y=y, q='S') for x, y in ((1, 1), (2, 1), (12, 10))]}
        self.assertEqual(grade_bounds(Evidence(state))['S'], (0, 2, 0))
        state['items'] = [dict(x=1, y=1, w=2, h=1, q='S')]
        self.assertEqual(grade_bounds(Evidence(state))['S'], (1, 1, 0))
