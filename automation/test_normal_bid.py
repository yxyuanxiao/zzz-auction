"""Verify the normal final auction ceiling with simulated frames only."""
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from auction import predict
from auction.bidding import SAMPLE_WARNING, normal_policy
from .session import Match
from .test_final_rebid import frame
from .test_low_sample_bid import estimate
from .test_session import final, stable


# The eighths are deliberately uneven. The middle tier must use the sample's
# 37.5th percentile, not the arithmetic mean of the other two tiers.
SAMPLES = (600000, 800000, 1090000, 1840000, 2740000, 3000000, 3250000, 4000000, 5000000)


def match(result, normal, **options):
    return Match(Mock(return_value=result), Mock(), normal_bid=normal, play=True,
                 **dict({"max_bid": 5000000}, **options))


class NormalBidTests(TestCase):
    def test_percentiles_are_from_one_distribution_and_match_both_room_grids(self):
        raw = estimate(SAMPLES, eff=100)
        self.assertEqual((raw["p25"], raw["p37_5"], raw["median"]), (1090000, 1840000, 2740000))
        for key, elite, rich in (("p25",1000000,600000), ("p37.5",1750000,1600000), ("p50",2500000,2600000)):
            with self.subTest(strategy=key):
                m = match(raw, key)
                at_cap = frame(elite-250000, elite)
                self.assertEqual(stable(m, at_cap).cost, elite)
                self.assertEqual((m.result["normal_bid"], m.result["bid_cap"]), (key, elite))
                self.assertIn(key.upper(), m.status)
                self.assertIsNone(stable(m, frame(elite, elite+250000)))
                self.assertIn("超出", m.decision_note)
                m.predict.assert_called_once()
                rich_raw = dict(raw, bid_cap=600000)
                self.assertEqual(normal_policy(rich_raw, key, 100000, 3000)["bid_cap"], rich)
        self.assertEqual((raw["normal_bid"], raw["bid_cap"]), ("p25", 1000000))

    def test_minimum_and_fixed_use_the_selected_cap_wallet_and_user_limit(self):
        raw = estimate(SAMPLES, eff=100)
        f = frame(1250000, 1500000, 1000000, 4, seconds=5, minimum_enabled=True)
        for key, name in (("p25",None), ("p37.5","确认出价"), ("p50","最低出价")):
            m = match(raw, key, final_bid_mode="minimum")
            action = stable(m, f)
            self.assertEqual(action and action.name, name)
            if action:
                self.assertEqual(action.cost, 1500000)
                if name == "最低出价":
                    self.assertEqual(action.bid_limit, 2500000)
        for mode in ("minimum", "step"):
            self.assertIsNone(stable(match(raw,"p50",final_bid_mode=mode,max_bid=1499999), f))
            self.assertIsNone(stable(match(raw,"p50",final_bid_mode=mode), dict(f, wallet=1499999)))

    def test_low_sample_override_is_independent_and_conflicts_still_pause(self):
        raw = estimate(SAMPLES, eff=6)
        for normal in ("p25", "p37.5", "p50"):
            for low, amount in (("pause",0), ("p25",1000000), ("p50",2500000)):
                m = match(raw, normal, low_sample_bid=low)
                self.assertEqual(bool(stable(m, final())), amount >= 1500000)
                self.assertEqual((m.result["normal_bid"], m.result["low_sample_bid"]), (normal, low))
                self.assertEqual(m.result["bid_cap"], amount)
            conflict = dict(raw, warnings=[SAMPLE_WARNING, "线索冲突"])
            m = match(conflict, normal)
            self.assertIsNone(stable(m, final()))
            self.assertEqual(m.result["bid_cap"], 0)

    def test_fees_are_deducted_before_rounding_and_missing_estimates_do_not_raise_cap(self):
        raw = estimate(SAMPLES, eff=100)
        m = Match(predict, Mock(), normal_bid="p37.5", max_bid=5000000)
        with patch("auction.sampling.sample", return_value=(None, np.array(SAMPLES), 100)):
            for spent, cap in ((40000,1750000), (40001,1500000)):
                stable(m, dict(final(), spent=spent))
                self.assertEqual(m.result["bid_cap"], cap)
        for change in (dict(p37_5=None), dict(p37_5=3000000), dict(bid_cap=0),
                       dict(packing={"feasible": 0}), dict(warnings=["复核线索"])):
            m = match(dict(raw, **change), "p37.5")
            self.assertIsNone(stable(m, final()))
            self.assertEqual(m.result["bid_cap"], 0)
        for key in (None, False, "p10", "p75", "median"):
            with self.assertRaises(ValueError):
                match(raw, key)
