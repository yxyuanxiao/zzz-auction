"""Counterfactual auction payouts, read-only advice and receipt boundaries."""
import json
from unittest import TestCase
from unittest.mock import patch

from auction.collection import Collector, classify, snapshot
from auction.dividends import break_even_bid, received, share
from auction.opponent_beta import predict
from auction.rush import RushModel, _elite, advice
from tests.test_rush import example


class DividendTests(TestCase):
    def test_winner_expenses_and_rounding(self):
        self.assertEqual(share(2_812_000, 2_095_950), 179_012)
        self.assertEqual(share(3_121_200, 1_918_600), 300_650)
        self.assertEqual(share(1_500_000, 1_600_000), 0)
        for room, value, costs, expected in [(50000, 1_626_000, 106000, 2_000_000),
                                             (50000, 1_626_001, 106000, 2_250_000),
                                             (100000, 2_000_000, 310000, 3_600_000)]:
            self.assertEqual(break_even_bid(value, room, costs), expected)
            self.assertGreaterEqual(share(expected+room, value), costs)

    def test_avoid_counting_a_rivals_rush_fee_when_we_initiate(self):
        s = dict(rounds=2, value=1_500_000, rush_fee=150000, rush_seat=2,
                 rival_bids=[750000, 2000000, 1250000], own_final_bid=1500000,
                 winner_cost=2212000, winner_net=-712000, phase_trace=[[2, "线索购买"]])
        def game(**overrides):
            return next(_elite([dict(sample=dict(s, **overrides))]))
        self.assertEqual((game().wait_cost, game().rush_cost), (2212000, 2062000))
        self.assertEqual(game(rush_seat=3, winner_cost=2062000, winner_net=-562000).rush_cost, 2062000)
        # Even a real invoice for our own seat cannot stand in for a rival's.
        winner = game(own_final_bid=2250000, winner_cost=2306000, winner_net=-806000)
        self.assertEqual((winner.wait_cost, winner.rush_cost), (2200000, 2050000))

    @staticmethod
    def market(now, later):
        # Nobody else will rush after the public clue in this test market.
        return RushModel(50000, [(1500000, 2, now, {(2, "线索购买")}),
                                 (1500000, 5, later, {(2, "公共线索")})]*30)

    def test_wait_also_receives_dividend_and_past_costs_cancel(self):
        model = self.market(3000000, 3000000)
        args = 1500000, 2, "公共线索", 1500000, 150000, 1000000, 1000000
        a = model.compare(*args, spent=6000)
        self.assertEqual((a["rush_dividend"], a["wait_dividend"]), (387500, 387500))
        self.assertEqual((a["rush_net"], a["wait_net"], a["delta"]), (181500, 331500, -150000))
        self.assertEqual(model.compare(*args, spent=12000)["delta"], a["delta"])
        self.assertEqual(a["one_tick_delta"], -87500)
        self.assertNotIn("response_threshold", a)
        json.dumps(a, allow_nan=False)

    def test_dividend_can_drive_advice_only_with_upside_after_stress(self):
        s, r, f = example(1500000)
        with patch("auction.rush.market", return_value=self.market(3500000, 1500000)):
            for high in (None, 3100000):
                self.assertEqual(advice(s, dict(r, high=high), f)["decision"], "wait")
            positive = advice(s, dict(r, high=2000000), f)
            self.assertEqual(positive["decision"], "consider")
            self.assertIn("分红", positive["reason"])
            self.assertLess(positive["bid_delta"], 0)
            self.assertEqual(positive["recovery_rate"], 1)
            self.assertEqual(positive["break_even_bid"], 2500000)
            self.assertEqual(advice(s, dict(r, high=2000000, warnings=["冲突"]), f)["decision"], "wait")
            self.assertEqual(advice(s, r, dict(f, wallet=0))["decision"], "pending")

    def test_one_tick_sensitivity_is_never_an_assumed_uplift(self):
        from tools.rush_check import response_cases
        with patch("auction.rush.market", return_value=self.market(2500000, 2000000)):
            s, r, f = example(1500000)
            a = advice(s, dict(r, high=1500000), f)
            row = dict(event="snapshot", stage=f["stage"], state=s, result=r, rush=a)
            self.assertEqual(response_cases([row, row]), (True, {2}))
            self.assertEqual(response_cases([dict(row, event="action")]), (False, set()))
        self.assertEqual((a["delta"], a["one_tick_delta"]), (-25000, 37500))
        self.assertEqual(a["response_threshold"], .4)
        self.assertEqual(a["decision"], "wait")

    def test_no_dividend_on_a_win_or_without_a_rival(self):
        for price in (0, 500000):
            m = self.market(price, price)
            d = m.compare(1500000, 2, "公共线索", 1500000, 150000, 1000000, 1000000)
            self.assertEqual((d["rush_dividend"], d["wait_dividend"]), (0, 0))
            self.assertEqual(d["one_tick_delta"], d["delta"])

    def test_live_round_coverage_and_leader_guard(self):
        model = self.market(3000000, 2000000)
        state = dict(room=50000, round=5, spent=6000)
        r = dict(median=1500000, bid_cap=1250000)
        top = dict(highest=1250000, leading=False)
        with patch("auction.opponent_beta.market", return_value=model):
            early = predict(state, r, final=top, last_round=2, closed="notice")
            late = predict(state, r, final=top, last_round=4)
            held = predict(state, r, final=dict(top, leading=True), last_round=4)
            unknown = predict(state, r, final=dict(top, leading=None), last_round=4)
        self.assertEqual((early["rival_bid"], early["pass_dividend"]), (3000000, 387500))
        self.assertEqual((late["rival_bid"], late["pass_dividend"]), (2000000, 137500))
        self.assertEqual(late["pass_recovery"], 1.)
        for result in (held, unknown):
            self.assertNotIn("pass_dividend", result)

    def test_receipt_labels_do_not_enter_observations(self):
        writer = Collector(persist=False)
        s = dict(room=50000, round=5, agent="叶瞬光", spent=18400)
        r = dict(mean=2200000, median=2200000, low=1600000, high=2600000)
        first = writer("test", s, r, winner_cost=3121200, stage="最终拍卖")
        last = writer("test", s, r, actual=1918600, won=False, net=232250, winner_cost=3121200)
        audit, games, _ = classify("test", [first, last])
        self.assertEqual(audit["received_dividend"], 300650)
        self.assertEqual(audit["winner_cost"], 3121200)
        self.assertNotIn("winner_cost", first)
        self.assertEqual(games[0]["observation"], snapshot(first))
        self.assertNotIn("received_dividend", str(games[0]))
        self.assertIsNone(last["bid"])
        for changes in [dict(won=True), dict(net=None), dict(winner_cost=3000000),
                        dict(state=dict(s, round=4)), dict(net=-90000)]:
            self.assertIsNone(received(dict(last, **changes)))
        self.assertEqual(received(dict(last, net=-68400, winner_cost=1500000)), 0)
