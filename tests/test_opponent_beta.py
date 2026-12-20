"""Pure market diagnostics. Never read or write the player's match history."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from auction.opponent_beta import predict
from auction.rush import RushModel, market


class OpponentBetaTests(TestCase):
    def setUp(self):
        shop = {(2, "线索购买")}
        public = shop | {(2, "公共线索")}
        # Identical box values make expected kernel fractions exact.
        self.rows = [(3_000_000, 2, 1_000_000, shop),
                     (3_000_000, 2, 2_000_000, public),
                     (3_000_000, 5, 3_000_000, public)] * 20
        self.model = RushModel(50000, self.rows)
        self.s = dict(room=50000, round=2)
        self.r = dict(median=3_000_000, bid_cap=2_000_000)

    def test_early_stage_restricts_to_games_still_in_play(self):
        with patch("auction.opponent_beta.market", return_value=self.model):
            opening = predict(dict(self.s, round=1), self.r)
            shop = predict(self.s, self.r, "线索购买")
            public = predict(self.s, self.r, "公共线索")
            later = predict(dict(self.s, round=3), self.r)
        self.assertEqual((opening["status"], opening["support"], opening["rival_bid"]),
                         ("ok", 60, 2_000_000))
        self.assertIsNone(opening["rate"])
        self.assertEqual((shop["scope"], shop["rate"], shop["pressure"]),
                         ("phase", .667, .667))
        self.assertEqual((public["support"], public["rate"], public["pressure"], public["rival_bid"]),
                         (40, .5, 1.0, 2_500_000))
        self.assertEqual((later["rate"], later["rival_bid"]), (0., 3_000_000))
        json.dumps(public, allow_nan=False)

    def test_final_includes_early_closes_but_not_our_leading_price(self):
        s = dict(self.s, round=5)
        top = dict(step=250000, highest=2_000_000, leading=True)
        with patch("auction.opponent_beta.market", return_value=self.model):
            opening = predict(s, self.r, final=dict(top, highest=0, leading=False))
            lead = predict(s, self.r, final=top, own_bid=2_000_000)
            behind = predict(s, self.r, final=dict(top, leading=False), own_bid=1_000_000)
            unknown = predict(s, self.r, final=dict(top, leading=None))
            conflict = predict(s, self.r, final=dict(top, leading=False), own_bid=2_000_000)
        self.assertIsNone(opening["rate"])
        self.assertEqual(opening["support"], 60)
        self.assertEqual((lead["pressure"], lead["rival_floor"], lead["support"]), (.5, None, 40))
        self.assertEqual((behind["pressure"], behind["rival_floor"], behind["rival_bid"]),
                         (1., 2_000_000, 2_500_000))
        for row in (unknown, conflict):
            self.assertEqual(row["status"], "limited")
            self.assertIsNone(row["rival_floor"])
            self.assertEqual(row["support"], 60)

    def test_highest_observed_is_not_a_forecast_without_support(self):
        s = dict(self.s, round=5)
        f = dict(step=250000, highest=4_000_000, leading=False)
        with patch("auction.opponent_beta.market", return_value=self.model):
            over = predict(s, self.r, final=f)
            disabled = predict(s, dict(self.r, bid_cap=0), final=f)
            bad = predict(s, self.r, final=dict(f, step=500000))
        self.assertEqual((over["status"], over["rival_floor"], over["pressure"]),
                         ("limited", 4_000_000, 1.))
        self.assertIsNone(over["rival_bid"])
        self.assertIsNone(disabled["pressure"])
        self.assertIsNone(bad["rival_floor"])
        self.assertEqual(bad["status"], "limited")

    def test_future_fields_and_unconfirmed_preview_do_not_affect_result(self):
        s = dict(self.s, round=5)
        f = dict(step=250000, highest=1_000_000, leading=False)
        changed = dict(f, preview=4_000_000, submitted_bid=4_000_000, winner_cost=4_000_000)
        saved = deepcopy((s, self.r, changed))
        with patch("auction.opponent_beta.market", return_value=self.model):
            plain = predict(s, self.r, final=f)
            noisy = predict(dict(s, actual=9_000_000), dict(self.r, won=False), final=changed)
            inactive = predict(self.s, self.r, "线索购买", changed)
            before = predict(self.s, self.r, "线索购买")
        self.assertEqual(plain, noisy)
        self.assertEqual(inactive, before)
        self.assertEqual((s, self.r, changed), saved)

    def test_unavailable_invalid_or_weak_results(self):
        tiny = RushModel(50000, self.rows[:5])
        with patch("auction.opponent_beta.market", return_value=tiny):
            self.assertEqual(predict(self.s, self.r)["status"], "unavailable")
        with patch("auction.opponent_beta.market", side_effect=OSError()):
            self.assertIsNone(predict(self.s, self.r)["rival_bid"])
        with patch("auction.opponent_beta.market", return_value=self.model):
            for mid in [None, 0, float("nan"), 6_000_000]:
                result = predict(self.s, dict(self.r, median=mid))
                self.assertEqual(result["status"], "unavailable")
                json.dumps(result, allow_nan=False)
            flagged = predict(self.s, dict(self.r, bid_cap=0, warnings=["有效样本不足"]))
            self.assertEqual(flagged["status"], "limited")
            self.assertIsNone(flagged["pressure"])
            self.assertEqual(predict(dict(self.s, room=100000), self.r)["status"], "unavailable")
        self.assertEqual(predict(dict(self.s, room=0), self.r)["status"], "unavailable")

    def test_price_scenario_is_separate_from_a_forecast_or_our_own_quote(self):
        s = dict(self.s, round=5, spent=10000)
        f = dict(step=250000, highest=4000000, leading=False)
        r = dict(self.r, high=4200000)
        with patch("auction.opponent_beta.market", return_value=self.model):
            o = predict(s, r, final=f)
            self.assertIsNone(o["rival_bid"])
            self.assertNotIn("pass_dividend", o)
            self.assertEqual(o["at_quote"], dict(net=202500, high_net=-60000, break_even_bid=3250000))
            for change in [dict(leading=True), dict(leading=None), dict(step=500000)]:
                self.assertNotIn("at_quote", predict(s, r, final=dict(f, **change)))
            self.assertNotIn("at_quote", predict(s, dict(r, warnings=["线索冲突"]), final=f))
            self.assertNotIn("at_quote", predict(dict(s, spent=None), r, final=f))

    def test_reference_models_separate_rooms_and_match_rush_rates(self):
        for room, value, cap, scope in ((50000, 3_000_000, 2_000_000, "phase"),
                                        (100000, 6_000_000, 4_600_000, "round")):
            r = dict(median=value, bid_cap=cap)
            s = dict(room=room, round=2)
            phase = "线索购买"
            pred = predict(s, r, phase)
            self.assertEqual((pred["status"], pred["scope"]), ("ok", scope))
            self.assertEqual(pred["rate"], round(market(room).weights(value, 2, phase)[2], 3))
            self.assertLessEqual(0, pred["pressure"])
            self.assertLessEqual(pred["pressure"], 1)
