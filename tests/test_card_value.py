"""Counterfactual cards. No settlement data or saved models required."""
import unittest

import numpy as np

from auction import predict
from auction.card_value import Draws, projected_total
from auction.catalog import A, MASK, Q, PAD, V
from auction.evidence import Evidence
from auction.information import reveal_gain
from auction.sampling import sample


class CardValueTests(unittest.TestCase):
    def test_subtotal_makes_mean_and_count_equivalent(self):
        for total, value, count, mean in [(8304,6000000,8205,8503),(8303,1280000,8204,8502)]:
            for cheap, costly in [(count,mean),(mean,count)]:
                state = dict(known={total:value},options=[costly,cheap],
                             costs={str(costly):4000,str(cheap):1000})
                a,b = predict(state,samples=1024)['ranking']
                self.assertEqual((a['id'],b['id']),(cheap,costly))
                self.assertEqual(a['gain'],b['gain'])
                self.assertEqual(a['score']-b['score'],3000)
                self.assertFalse(a['redundant'] or b['redundant'])

    def test_known_count_or_average_and_overlapping_pricing(self):
        for known, cards in [({8205:6,8309:600000},[8304,8503]),
                             ({8503:250000},[8205,8304])]:
            state = dict(known=known,options=cards)
            result = predict(state, samples=1024)
            a,b = result['ranking']
            self.assertEqual(a['gain'],b['gain'])
            self.assertTrue(a.get('basis') or b.get('basis'))
            self.assertEqual(dict(result,ranking=[]),predict(dict(state,options=[]), samples=1024))

    def test_displayed_decimals_filter_counts_without_seeing_hidden_count(self):
        # 26,091.67 can come from six or twelve items. Neither answer
        # reveals which. Five items yield the integral mean of 26,090.
        mass = np.array([.2,.3,.5])
        count = np.array([6,12,5])
        signal = projected_total(np.array([156550,313100,130450]),count,'工业物资',mass)
        self.assertAlmostEqual(signal[0],signal[1])
        self.assertAlmostEqual(signal[0],(156550*.2+313100*.3)/.5)
        self.assertGreater(signal[0], signal[2])
        only = projected_total(np.array([156550,313100,130450]),count,'工业物资',mass,[5,6])
        self.assertAlmostEqual(only[0],156550)

    def test_subtotal_uses_fitted_prices_and_selection_does_not_touch_beta(self):
        state = dict(known={8304:1600000},options=[8304,8515])
        def run(data,parts):
            return sample(Evidence(state),50000,np.random.default_rng(99),512,
                          parts=parts,scoring=data)
        a,b,info = {},{},{}
        original = run(None,a)
        updated = run(info,b)
        for x,y in zip(original,updated):
            np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(a['hidden_value'],b['hidden_value'])
        self.assertEqual(set(info['subtotals']),{'S',1})
        np.testing.assert_allclose(info['subtotals']['S'],1600000)

    def test_resampling_copies_do_not_create_extra_support(self):
        src = np.arange(60)
        y = (src>=30)*1000000
        def evaluate(copies):
            d = Draws(np.repeat(y,copies), np.repeat(src,copies))
            self.assertEqual(len(d.y),len(src))
            return d.gain(d.y)
        self.assertGreater(evaluate(1),0)
        self.assertEqual(evaluate(1),evaluate(20))
        d = Draws(np.repeat([10,1000000],200),np.repeat([1,2],200))
        self.assertEqual(d.gain(d.y),0)

    def test_expected_reduction_accounts_for_answer_probability_and_support(self):
        # Overall median is 10. Half the items on the expensive boards are
        # indistinguishable from cheap items, so only a sixth of all
        # draws change the median. Four independent sources support that hit.
        d = Draws(np.repeat([10, 3210],[8,4]))
        response = np.tile([0,1],(12,1))
        chance = np.array([[1.,0.]]*8 + [[.5,.5]]*4)
        self.assertEqual(d.gain(response,chance),round(3200/6*3/16))
        self.assertEqual(d.gain(response,np.full((12,2),.5)),0)

    def test_already_read_slot_consumes_one_of_the_random_draws(self):
        known = dict(x=1,y=1,w=1,h=1,q='S')
        e = Evidence(dict(items=[known]))
        seen = np.flatnonzero(e.pools[0])[0]
        a = np.flatnonzero(MASK['C'])[0]
        b = np.flatnonzero(MASK['Z'])[0]
        board = np.array([[seen,a,PAD]]*20 + [[seen,b,PAD]]*20)
        draws = Draws(np.repeat([100,6500],20))
        single = reveal_gain(2101,50000,board,draws,e)
        both = reveal_gain(2102,50000,board,draws,e)
        self.assertEqual(single,950)
        self.assertEqual(both,2*single)

    def test_equal_chance_ties_cannot_reveal_board_order_or_padding(self):
        expensive = np.flatnonzero(MASK['S'] & (V==360000))[0]
        other = np.flatnonzero((Q==Q[expensive]) & (V!=360000) & (A==A[expensive]))[0]
        board = np.array([[expensive,other,PAD]]*50 + [[other,expensive,PAD]]*50)
        draws = Draws(np.repeat([1e6,4e6],50))
        for key in (8401,8402,14002,2001):
            self.assertEqual(reveal_gain(key,50000,board,draws,Evidence({})),0)

    def test_richer_same_draw_cannot_score_less_at_same_price(self):
        cards = [2404,2405,2705,5001,5002,15001,15004]
        result = predict(dict(options=cards),samples=512)
        ordered = [r['id'] for r in result['ranking']]
        for less,more in [(2404,2405),(2405,2705),(5001,5002),(15001,15004)]:
            self.assertLess(ordered.index(more),ordered.index(less))
        self.assertEqual(result,predict(dict(options=cards[::-1]),samples=512))

    def test_second_random_numeric_result_is_unsupported_not_a_proved_duplicate(self):
        row, = predict(dict(known={8401:360000},options=[8401]),samples=512)['ranking']
        self.assertFalse(row['redundant'])
        self.assertIn('首次',row['basis'])
        self.assertEqual(row['gain'],0)
