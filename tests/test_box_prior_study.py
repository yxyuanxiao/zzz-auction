import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from auction import packing, predict
from auction.catalog import DATA
from auction.evidence import Evidence
from studies.box_prior_study import LEVELS, adjusted, load_finals, replay, summarize


class PrefixMinimumTests(unittest.TestCase):
    def test_separate_holes_and_bottom_suffix(self):
        # A tall item can fill both holes, even with a partly empty final row.
        fixed = ((1 << 12) - 1) ^ 1
        self.assertEqual(packing.prefix_minimum(fixed, 13, 14), 1)
        self.assertEqual(packing.prefix_minimum(fixed, 14, 14), 2)
        self.assertEqual(packing.prefix_minimum(0b10101010, 8, 8), 4)
        self.assertEqual(packing.prefix_minimum(0b1111, 4, 120), 0)
        self.assertIsNone(packing.prefix_minimum(0, 50, 120, budget=1))

    def test_can_extend_beyond_lower_bound(self):
        # First four cells of a 2x3 block and its lower-left corner are
        # required. With a free sixth cell, a single rectangle suffices.
        fixed = ((1 << 24) - 1) ^ (3 | 3 << 12)
        self.assertEqual(packing.prefix_minimum(fixed, 25, 25), 2)
        self.assertEqual(packing.prefix_minimum(fixed, 25, 26), 1)

    def test_exhaustive_tiny_board(self):
        # Independent enumeration of non-overlapping catalogue rectangles.
        from auction.geometry import rectangles
        region = 7 | (7 << 12)
        pieces = [m for code in packing.CODES for m in rectangles(code) if m & region == m]
        costs = {0: 0}
        for piece in pieces:
            for covered, cost in list(costs.items()):
                if not covered & piece:
                    union = covered | piece
                    costs[union] = min(costs.get(union, 99), cost + 1)
        self.assertEqual(len(costs), 64)
        for empty, optimum in costs.items():
            used = ((1 << 15) - 1) ^ empty
            self.assertEqual(packing.prefix_minimum(used, 15, 15), optimum)

    def test_deduction_is_conditional_and_display_only(self):
        state = dict(items=[dict(x=x, y=1, w=1, h=1, q='C') for x in (2, 4, 6, 8)],
                     known={8202: 4, 8203: 0, 8204: 0, 8205: 0})
        e = Evidence(state)
        packing.prepare(e)
        self.assertIn('Z 至少 4 件', e.deductions[-1])
        self.assertNotIn('Z', e.counts)
        self.assertNotIn(8201, e.known)
        with patch.object(packing, 'prefix_minimum', return_value=None):
            before = predict(state, samples=128)
        after = predict(state, samples=128)
        self.assertNotEqual(before.pop('deductions'), after.pop('deductions'))
        self.assertEqual(before, after)

    def test_never_count_dashed_marks_or_unlocated_items_twice(self):
        e = Evidence(dict(items=[dict(x=3, y=1, w=1, h=1, q='C'), dict(w=2, h=1)],
                          partial=[dict(x=1, y=1, q='Z'), dict(x=2, y=1, q='Z')],
                          known={8202: 1, 8203: 0, 8204: 0, 8205: 0}))
        packing.prepare(e)
        self.assertFalse(any('连续铺放' in note for note in e.deductions))


class BoxPriorTests(unittest.TestCase):
    def test_flat_curve_and_exact_price(self):
        values = np.array([30., 10., 50., 30., 20.])
        flat = ([10, 50], [0., 0.])
        np.testing.assert_allclose(adjusted(values, flat), np.quantile(values, LEVELS))
        np.testing.assert_array_equal(values, [30., 10., 50., 30., 20.])
        skew = ([10, 50], [-2., 2.])
        self.assertGreater(adjusted(values, skew)[3], 30)
        result = replay(dict(room=50000, round=5, known={8002: 50000, 'cells': 100}), skew, 341)
        self.assertEqual(result['base'], [5_000_000] * 5)
        self.assertEqual(result['base'], result['trial'])

    def test_one_unit_of_evidence_per_match(self):
        rows = [dict(actual=10, runs=[dict(base=[12]*5, trial=[11]*5, caps=[12, 11]),
                                      dict(base=[12]*5, trial=[15]*5, caps=[12, 15])])]
        out = summarize(rows)
        self.assertEqual(out['matches'], 1)
        self.assertEqual(out['gain'], -1)
        self.assertEqual(out['ci95'], [-1, -1])

    def test_duplicate_final_rejected(self):
        item = dict(match_id='fake', version=DATA['version'], room=50000, agent='叶瞬光',
                    round=5, settled_at='2026-12-13T19:00:00+08:00')
        item['observation'] = dict(stage='最终拍卖', state=dict(item))
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'samples.jsonl'
            path.write_text((json.dumps(item) + '\n') * 2, encoding='utf8')
            with self.assertRaisesRegex(ValueError, '多次终拍'):
                load_finals(path)
