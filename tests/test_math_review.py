import unittest

import numpy as np

from studies.math_review import (apparent_groups, calibration, corrected, earlier_attributes,
                         preview_rush, rush_curve, weighted)


class OfflineReview(unittest.TestCase):
    def test_rush_requires_notice_and_payment_check(self):
        state = dict(room=50000, round=5, spent=12000)
        self.assertTrue(preview_rush(state, [1, 2], 'notice'))
        for turns in ([2], [1, 2, 3], [1, 3], []):
            self.assertFalse(preview_rush(state, turns, 'notice'))
        for change in (dict(room=100000), dict(round=2), dict(spent=150000), dict(spent=None)):
            self.assertFalse(preview_rush(dict(state, **change), [1, 2], 'notice'))
        self.assertFalse(preview_rush(state, [1,2], None))
        self.assertFalse(preview_rush(state, [1,2], 'possible_payment'))

    def test_rush_smoothing_and_weighted_median(self):
        curve = rush_curve([(1100000, 5), (7100000, 2)])
        self.assertLess(curve[1], 1)
        self.assertGreater(curve[-1], 1)
        self.assertEqual(curve[4], 1)
        values = np.array([400., 200., 100., 300.])
        self.assertEqual(weighted(values, np.ones(4)), 250)
        self.assertEqual(weighted(values, np.array([4., 1., 0., 1.])), 400)

    def test_import_only_consistent_attributes_of_existing_rectangles(self):
        one = dict(x=1, y=1, w=1, h=2, q='A')
        other = dict(one, x=4, cat='收藏纪念')
        full = dict(one, cat='收藏纪念', price=340000, id=4360001)
        state = {'items':[one]}
        trial, changes = earlier_attributes(state, [{'items':[full,other]}])
        self.assertEqual(trial['items'], [full])
        self.assertEqual(len(changes), 1)
        self.assertNotIn('price', one)
        for mismatch in (dict(full, w=2), dict(full, price=300), dict(full, q='B')):
            self.assertEqual(earlier_attributes(state, [{'items':[mismatch]}])[0], state)
        self.assertEqual(earlier_attributes(state, [{'items':[full]},
                                                   {'items':[dict(full, cat='工业物资')]}])[0], state)

    def test_category_is_only_a_scenario_without_contrary_marks(self):
        row = dict(q='A', cat='工业物资')
        state = dict(items=[row] * 4)
        self.assertEqual(apparent_groups(state), ['工业物资'])
        self.assertFalse(apparent_groups(dict(state, partial=[row])))
        self.assertFalse(apparent_groups(dict(state, complete_cats=['工业物资'])))
        self.assertFalse(apparent_groups(dict(items=[row] * 3)))
        self.assertFalse(apparent_groups(dict(items=[row] * 3 + [dict(cat='工业物资')])))

    def test_held_out_interval_does_not_change_exact_results(self):
        rows = [dict(base_low=200, base_high=400, actual=400+n, exact=False) for n in range(23)]
        self.assertEqual(calibration(rows), 19)
        later = dict(base_low=200, base_high=400, floor=190, ceiling=410, exact=False)
        self.assertEqual(corrected(later, 19), (190, 410))
        fixed = dict(later, base_high=200, exact=True)
        self.assertEqual(corrected(fixed, 19), (200, 200))
