"""Exercise the exception for a final quote without using the desktop."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from auction import predict
from auction.bidding import SAMPLE_WARNING, ceiling, next_quote, selected_quantile
from .session import Match
from .test_session import final, purchase, stable


def estimate(samples=(800000, 1200000, 1750000, 2200000, 3000000), eff=5.2, turn=5):
    with patch("auction.sampling.sample", return_value=(None, np.array(samples), eff)) as sample:
        result = predict(dict(round=turn, room=50000, spent=3000))
        assert sample.call_count == (2 if eff < 40 else 1)
    return result


class LowSampleTests(unittest.TestCase):
    def match(self, result, **kw):
        return Match(Mock(return_value=result), Mock(), **dict({"max_bid":4000000}, **kw))

    def test_only_eligible_after_retry_and_only_nonconstant_final_sample(self):
        result = estimate()
        self.assertEqual(result["warnings"], [SAMPLE_WARNING])
        self.assertEqual(result["bid_cap"], 0)  # Standalone estimate is unchanged.
        self.assertEqual(result["low_sample_caps"], dict(p10=750000, p25=1000000, p50=1500000))
        for res in (estimate(turn=4), estimate((2100000,)*3), estimate((2100000,)*3, eff=81)):
            self.assertNotIn("low_sample_caps", res)
            self.assertIsNone(stable(self.match(res), final()))
        normal = estimate(eff=40)
        self.assertEqual(normal["bid_cap"], 1000000)
        self.assertIsNone(stable(self.match(normal), final()))

    def test_next_step_not_ceiling_and_follow_only_after_receipt(self):
        result = estimate()
        m = self.match(result)
        opening = final()
        opening["final"].update(highest=0, preview=250000)
        action = stable(m, opening)
        self.assertEqual((action.name, action.cost), ("确认出价", 250000))
        self.assertEqual(selected_quantile(m.result), "P50")
        self.assertEqual(m.result["bid_cap"], 1500000)
        self.assertEqual(m.result["warnings"], [SAMPLE_WARNING])
        self.assertEqual(result["bid_cap"], 0)
        m.acknowledge(action)
        self.assertIsNone(stable(m, final()))
        self.assertIn("不重复", m.decision_note)
        follow = final()
        follow["final"].update(seats=[1], bids=[250000], left=action.bid_left-1)
        self.assertEqual(stable(m, follow).cost, 1500000)
        follow["final"].update(highest=1500000, preview=1750000)
        self.assertIsNone(stable(m, follow))
        self.assertIn("超出", m.decision_note)

    def test_other_strategies_and_controls(self):
        result = estimate()
        for key, amount in (("pause",0), ("p10",750000), ("p25",1000000)):
            m = self.match(result, low_sample_bid=key)
            self.assertIsNone(stable(m, final()))
            self.assertEqual(m.result["bid_cap"], amount)
        for cap in (0, 1250000):
            self.assertIsNone(stable(self.match(result, max_bid=cap), final()))
        for change in ({"wallet":1456789}, {"spent":None}, {"confirm_bid":False}):
            m = self.match(result)
            self.assertIsNone(stable(m, dict(final(), **change)))
            self.assertNotIn("1,456,789", m.decision_note)
        for change in ({"seconds":2}, {"step":500000}, {"left":0}, {"leading":True},
                       {"preview":1750000}, {"highest":1500000, "preview":1750000}):
            f = final()
            f["final"].update(change)
            self.assertIsNone(stable(self.match(result), f))

    def test_conflicts_and_nonfinal_payments_remain_blocked(self):
        result = estimate()
        for change in (dict(warnings=[SAMPLE_WARNING,"品质轮廓冲突"]),dict(packing={"feasible":0}),
                       dict(low_sample_caps=None),dict(warnings=["未知警告"])):
            m = self.match(dict(result, **change))
            self.assertIsNone(stable(m, final()))
            self.assertIsNone(selected_quantile(m.result))
        result["ranking"] = [dict(id=8002,score=50000,cost=3000)]
        m = self.match(result, public_bid_cap=10000)
        self.assertIsNone(stable(m, purchase()))
        self.assertIsNone(stable(m, dict(purchase(),stage="线索拍卖")))
        self.assertIsNotNone(stable(m, final()))
        self.assertIsNone(stable(m, dict(final(),stage="表格")))
        self.assertIsNone(selected_quantile(m.result))
        self.assertIsNotNone(stable(m, final()))

    def test_fees_and_two_room_grids(self):
        self.assertEqual(ceiling(2174880, 50000, 14200), 2000000)
        self.assertEqual(ceiling(699999, 100000, 0), 0)
        self.assertEqual(ceiling(1299999, 100000, 100000), 600000)
        self.assertEqual(ceiling(1300000, 100000, 100000), 1100000)
        self.assertEqual(next_quote(100000, dict(highest=0, step=500000)),600000)
        self.assertEqual(next_quote(100000, dict(highest=600000, step=500000)),1100000)
