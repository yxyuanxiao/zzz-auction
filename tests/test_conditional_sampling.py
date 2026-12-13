import unittest
from unittest.mock import patch

import numpy as np

from auction import predict, witness
from auction.bidding import final_policy
from auction.catalog import A, MASK, PAD, Q, V
from auction.evidence import Evidence
from auction.sampling import _score, _weight_skill, sample


def index(mask):
    return int(np.flatnonzero(mask)[0])


class ConditionalSamplingTests(unittest.TestCase):
    def test_top_grade_random_price_and_area_agree(self):
        e = Evidence(dict(known={8401:360000, 8104:31},
                          items=[dict(w=1, h=1, q='S', cat='珠宝饰品')]))
        parts = {}
        board, values, _ = sample(e, 50000, np.random.default_rng(21), 512, parts=parts)
        self.assertTrue(((A[board]*MASK['S'][board]).sum(1)==31).all())
        self.assertTrue(((V[board]==360000) & MASK['S'][board]).any(1).all())
        self.assertTrue((parts['hidden_value'] >= 360000).all())
        np.testing.assert_allclose(values - parts['hidden_value'], V[board[:,0]])
        self.assertTrue(any('28 格' in note for note in e.deductions))

    def test_tie_probability_and_only_one_protected_price(self):
        a = index(MASK['S'] & (V == 360000))
        b = index(MASK['S'] & (V != 360000))
        board = np.array([[a,b], [a,a], [b,b]])
        locked = np.zeros_like(board,dtype=bool)
        w = np.zeros(3)
        witness.score(Evidence(dict(known={8401:360000})), board, w, A[board], V[board],
                      locked, (), False)
        np.testing.assert_allclose(np.exp(w), [.5,1,0])
        np.testing.assert_array_equal(locked.sum(1), [1,1,0])

    def test_price_match_at_a_lower_grade_must_not_pass(self):
        e = Evidence(dict(known={8001:'Z',8401:1300000}))
        s = index(MASK['S'] & (V==1300000))
        z = index(MASK['Z'] & (V==1300000))
        board = np.array([[s,s], [s,z]])
        w = np.zeros(2)
        _score(e, board, w)
        self.assertTrue(np.isneginf(w[0]))
        self.assertTrue(np.isfinite(w[1]))

    def test_exact_total_still_requires_largest_area_witness(self):
        items = [dict(id=4360026),dict(id=4223021)]
        with self.assertRaises(ValueError):
            predict(dict(items=items,known={8201:2,8402:980000}))
        ok = predict(dict(items=items,known={8201:2,8402:120000}))
        self.assertEqual(ok['mode'], '算术锁价')

    def test_failed_conditioning_cannot_trigger_p50_payment(self):
        state = dict(round=5, known={8401:360000,8104:31})
        with patch('auction.witness.condition', side_effect=witness.Miss) as attempt:
            result = predict(state, samples=4)
        self.assertEqual(attempt.call_count, 2)
        self.assertTrue(any('放宽单件条件' in note for note in result['warnings']))
        self.assertNotIn('low_sample_caps', result)
        self.assertEqual(final_policy(result, 'p50')['bid_cap'], 0)

    def test_skill_does_not_exclude_slots_or_multiply_by_item_count(self):
        cat = '音像文件'
        a, b = index(MASK[cat]), index(~MASK[cat] & (A>0))
        board = np.array([[a,a,b,PAD], [a,a,a,PAD], [a,a,a,a]])
        state = dict(items=[dict(cat=cat),dict(cat=cat)],likely_complete_cats=[cat,cat])
        e = Evidence(state)
        before = e.hidden.copy()
        w = np.zeros(3)
        _weight_skill(e,board,w)
        np.testing.assert_allclose(np.exp(w), [1,2/3,2/3])
        np.testing.assert_array_equal(e.hidden,before)
        self.assertNotIn(cat,e.complete)
        for known in (dict(category_counts={cat:3}),dict(complete_cats=[cat])):
            other = np.zeros(3)
            _weight_skill(Evidence(dict(state,**known)),board,other)
            np.testing.assert_array_equal(other,0)

    def test_opponent_rush_cannot_change_valuation_or_clue_ranking(self):
        state = dict(round=5, known={8401:360000,8104:31}, options=[8002,8205])
        fake = dict(state, rush_closed=True, rush={'opponent':'卡夫卡'}, early=True)
        self.assertEqual(predict(state,samples=128), predict(fake,samples=128))
