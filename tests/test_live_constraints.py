"""Regression cases for constraints between reading and simulated boards."""
import copy
import unittest

import numpy as np

from auction.catalog import A, MASK, SHAPE, V
from auction.evidence import Evidence
from auction.packing import prepare
from auction.redundancy import Redundancy
from auction.sampling import sample


def boards(e):
    return sample(e, 50000, np.random.default_rng(341), 512)[0]


def witness(item, kind='price', clue=16002):
    return dict(kind=kind, clue=clue, **{k: item[k] for k in ('x', 'y', 'w', 'h')})


class LiveConstraints(unittest.TestCase):
    def test_hidden_is_reserved_once_without_inventing_a_location(self):
        items = [dict(w=2, h=3, cat='工业物资')] * 2 + [dict(w=3, h=2, cat='战术装备', q='S')] * 2
        state = {'known': {8519: 60010, 8201: 5}, 'items': items}
        old = copy.deepcopy(state)
        e = Evidence(state)
        prepare(e)
        self.assertEqual(state, old)
        self.assertEqual(len(e.pools), 5)
        self.assertEqual(e.pools[4].sum(), 3)
        self.assertNotIn(4, e.grid.placed)
        self.assertFalse((e.hidden & MASK[6]).any())
        self.assertFalse(Redundancy(state, e).reason(1001))
        b = boards(e)
        self.assertTrue(np.all(SHAPE[b[:, 4]] == 32))
        self.assertTrue(np.all(V[b[:, 4]] == 500))
        self.assertTrue(np.all(V[b].sum(1) == 300050))
        self.assertGreater(len(np.unique(b[:, 4])), 1)

    def test_industrial_subtotal_propagates_and_conditions_draws(self):
        items = [dict(q='B', w=2, h=3, cat='工业物资')] * 2
        items += [dict(q='A', w=1, h=h, cat='工业物资') for h in (1, 2)]
        items += [dict(q='C', w=1, h=1, cat='工业物资')] * 3
        items.append(dict(q='A', w=1, h=1, cat='珠宝饰品'))
        e = Evidence({'known': {8311: 448650, 8502: 84000}, 'items': items,
                      'complete_cats': ['工业物资']})
        self.assertEqual(min(e.counts['A']), 7)
        self.assertEqual(min(e.domains['A']), 7)
        self.assertEqual(min(e.areas_by_count['A']), 7)
        b = boards(e)
        self.assertTrue((MASK['A'][b].sum(1) >= 7).all())
        self.assertTrue((V[b[:, :7]].sum(1) == 448650).all())
        self.assertTrue((V[b[:, 2:4]].sum(1) == 440000).all())
        self.assertTrue((V[b[:, 4:7]].sum(1) == 2150).all())

    def test_total_parity(self):
        for total in (14500, 14550):
            e = Evidence({'known': {8301: total}})
            b = boards(e)
            c = (V[b] * MASK['C'][b]).sum(1)
            self.assertTrue(np.all(c % 100 == total % 100))

    def test_max_area_caps_other_items_and_keeps_ties(self):
        a = dict(x=1, y=1, w=2, h=3)
        b = dict(x=4, y=1, w=3, h=2)
        cards = [witness(obj, 'area', 15001) for obj in (a, b)]
        e = Evidence({'items': [a, b], 'extremes': cards})
        self.assertEqual(A[e.hidden].max(), 6)
        self.assertEqual(e.max_area_at, [0, 1])
        self.assertTrue(np.all(A[boards(e)] <= 6))
        with self.assertRaises(ValueError):
            Evidence({'items': [a, dict(b, h=3)], 'extremes': cards})

    def test_max_price_checked_against_each_draw_not_only_global_cap(self):
        item = dict(x=1, y=1, w=1, h=1, q='Z', cat='珠宝饰品')
        e = Evidence({'items': [item], 'extremes': [witness(item, clue=16006)]})
        self.assertLessEqual(V[e.hidden].max(), 1500000)
        b = boards(e)
        self.assertTrue(np.all(V[b[:, 0]] == V[b].max(1)))
        self.assertEqual(set(V[b[:, 0]]), {1100000, 1500000})

    def test_unlocated_or_non_outline_card_cannot_create_maximum(self):
        item = dict(x=1, y=1, w=2, h=1, q='C')
        cards = [witness(item, clue=16005), witness(dict(item, y=5)), witness(item, 'area', 15002)]
        e = Evidence({'items': [item], 'extremes': cards})
        self.assertFalse(e.max_area_at or e.max_price_at)
        self.assertTrue((e.hidden & MASK['Z']).any())

    def test_tied_max_prices_intersect_their_catalogue_values(self):
        item = dict(x=1, y=1, w=1, h=1, q='Z', cat='珠宝饰品')
        other = dict(item, x=2, price=1100000)
        e = Evidence({'items': [item, other], 'extremes': [witness(item), witness(other)]})
        self.assertEqual(set(V[e.pools[0]]), {1100000})
        self.assertLessEqual(V[e.hidden].max(), 1100000)
