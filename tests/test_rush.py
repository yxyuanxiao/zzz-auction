"""Conditional market predictions, fee accounting and conservative advice."""
from unittest import TestCase
from unittest.mock import patch

from auction.bidding import ceiling
from auction.rush import PHASES, RushModel, _elite, _rich, advice, market, references


def example(value=6_800_000, room=50000, turn=2):
    state = dict(room=room, round=turn, spent=6000)
    result = dict(low=value, p25=value, median=value, bid_cap=ceiling(value, room, 6000))
    frame = dict(stage="公共线索", spent=6000, wallet=20_000_000,
                 fee=room*(5-turn), rush_available=True)
    return state, result, frame


class MarketTests(TestCase):
    def test_compare_only_with_surviving_games_and_charge_losers(self):
        # In the shop half the games end now. In the public phase all
        # surviving games wait. Winning costs a full tick above the rival.
        start = {(2, "线索购买")}
        full = start | {(2, "公共线索")}
        rows = [(3_000_000, 2, 1_000_000, start), (3_000_000, 5, 2_000_000, full)] * 25
        m = RushModel(50000, rows)
        args = 3_000_000, 150_000, 2_500_000, 2_500_000
        shop = m.compare(3_000_000, 2, "线索购买", *args)
        public = m.compare(3_000_000, 2, "公共线索", *args)
        self.assertEqual((shop["rate"], shop["delta"]), (.5, 350_000))
        self.assertEqual((public["rate"], public["delta"]), (0., 850_000))
        tied = m.compare(3_000_000, 2, "公共线索", 3_000_000, 150_000, 1_000_000, 1_000_000)
        self.assertEqual(tied["delta"], -150_000)
        self.assertIsNone(m.compare(3_000_000, 3, "线索购买", *args))
        self.assertIsNone(m.compare(55_000_000, 2, "线索购买", *args))

    def test_one_sided_or_sparse_analogues_do_not_drive_advice(self):
        rows = [(4_000_000, 2, 1_000_000, None)]*4 + [(4_000_000, 4, 1_500_000, None)]*80
        self.assertIsNone(RushModel(50000, rows).weights(4_000_000, 2, PHASES[0]))

    def test_opponent_quote_filter_and_initiator(self):
        rich = dict(entry_fee=100000, character="叶瞬光", match_id="sample",
                    ended_round=3, early_final=True, final_highest_bid=3_100_000,
                    opponent_max_bid=3_112_000, won=False, box_value=4_500_000,
                    winner_total_cost=3_212_000)
        accepted = list(_rich([rich, dict(rich, won=True, opponent_max_bid=2_600_000),
                               dict(rich, early_final=False), dict(rich, won=None),
                               dict(rich, winner_total_cost=3_700_000)]))
        self.assertEqual([row[2] for row in accepted], [3_100_000, 2_600_000])
        elite = dict(rounds=2, rush_fee=150000, rival_bids=[0, 0, 250000], value=3000000,
                     rush_seat=0, phase_trace=[[2, "线索购买"]])
        self.assertFalse(list(_elite([dict(sample=elite)])))
        self.assertTrue(list(_elite([dict(sample=dict(elite, rush_seat=3))])))

    def test_reference_models_are_separate_and_stage_aware(self):
        self.assertGreater(len(references(100000)), 300)
        self.assertGreater(len(references(50000)), 800)
        self.assertIsNot(market(100000), market(50000))
        a, b = [market(50000).weights(3_000_000, 2, p)[2] for p in PHASES[:2]]
        self.assertGreater(a, b)
        a, b = [market(100000).weights(6_000_000, 2, p)[2] for p in PHASES[:2]]
        self.assertEqual(a, b)

    def test_costs_round_down_once_and_respect_auto_cap(self):
        s, r, f = example(3_410_000)
        self.assertEqual(advice(s, r, f)["cap"], 3_000_000)
        self.assertEqual(advice(s, r, f, limit=2_490_000)["cap"], 2_250_000)
        self.assertEqual(advice(s, r, f, limit=0)["decision"], "wait")
        s, r, f = example(7_100_000, room=100000)
        hint = advice(s, r, f, limit=6_590_000)
        self.assertEqual((hint["cap"], hint["fee"], hint["scope"]), (6_100_000, 300000, "round"))

    def test_unverified_state_never_suggests_rush(self):
        s, r, f = example()
        self.assertEqual(advice(s, r, f)["decision"], "consider")
        self.assertEqual(advice(*example(2_400_000))["decision"], "wait")
        for change in (dict(fee=100000), dict(rush_available=False), dict(rush_available=None),
                       dict(wallet=500000), dict(spent=None), dict(stage="线索拍卖", shop_seconds=1)):
            self.assertEqual(advice(s, r, dict(f, **change))["decision"], "pending")
        for change in (dict(warnings=["有效样本不足"]), dict(low=1000000),
                       dict(p25=3_000_000, low=2_500_000)):
            self.assertEqual(advice(s, dict(r, **change), f)["decision"], "wait")
        self.assertIsNone(advice(s, r, dict(f, stage="最终拍卖")))
        self.assertIsNone(advice(*example(turn=1)))
        self.assertEqual(advice(s, r, f, closed="notice")["decision"], "closed")
        with patch("auction.rush.market", return_value=None):
            self.assertEqual(advice(s, r, f)["decision"], "pending")

    def test_final_bid_preference_does_not_change_the_p25_rush_comparison(self):
        s, r, f = example()
        r.update(low=4_800_000, p25=5_000_000, bid_cap=4_750_000)
        self.assertEqual(advice(s,r,f), advice(s,dict(r,normal_bid="p50",bid_cap=6_500_000),f))

    def test_cautious_scenario_can_reverse_estimated_advantage(self):
        s, r, f = example()
        r.update(low=4_800_000, p25=5_000_000, bid_cap=4_750_000)
        hint = advice(s, r, f)
        self.assertGreater(hint["delta"], 0)
        self.assertLess(hint["conservative_delta"], 0)
        self.assertEqual(hint["decision"], "wait")
