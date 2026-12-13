"""Live integration with simulated frames. No real input or game log."""
import json
from unittest import TestCase
from unittest.mock import Mock

from auction.collection import Collector, snapshot
from .__main__ import describe, live
from .session import Match
from .test_session import final, purchase, stable


def frame():
    return dict(purchase(2), stage="公共线索", fee=150000, rush_available=True,
                wallet=12_345_678, spent=6000, offers=[])


def estimate(_):
    return dict(median=6_800_000, p25=6_800_000, low=6_800_000, high=6_800_000,
                mean=6_800_000, warnings=[], bid_cap=6_500_000, ranking=[])


class RushSessionTests(TestCase):
    def setUp(self):
        self.data = []
        writer = Collector(persist=False)

        def save(*args, **kwargs):
            self.data.append(writer(*args, **kwargs))

        self.match = Match(estimate, save)

    def test_advice_never_returns_a_click_or_mutates_costs(self):
        m = self.match
        self.assertIsNone(m.observe(frame()))
        self.assertIsNone(m.rush)
        self.assertIsNone(m.observe(frame()))
        self.assertEqual(m.rush["decision"], "consider")
        self.assertIn("可考虑抢拍", describe(m, None))
        self.assertEqual((m.actions, m.spent, m.reserved), (set(), 6000, 0))
        self.assertEqual(snapshot(self.data[-1])["rush"], m.rush)
        self.assertEqual(snapshot(self.data[-1])["result"]["p25"], 6_800_000)
        self.assertNotIn("12345678", json.dumps(self.data))
        self.assertNotIn("wallet", json.dumps(self.data))
        m.observe(frame())
        self.assertEqual(len(self.data), 1)
        locked = Match(estimate, Mock(), play=True, max_bid=0)
        self.assertIsNone(stable(locked, frame()))
        self.assertEqual(locked.rush["decision"], "wait")

    def test_require_stable_lit_button_and_refresh_on_timer(self):
        m = self.match
        off = dict(frame(), rush_available=False)
        stable(m, off)
        self.assertEqual(m.rush["decision"], "pending")
        m.observe(frame())
        self.assertEqual(m.rush["decision"], "pending")
        m.observe(frame())
        self.assertEqual(m.rush["decision"], "consider")
        auction = dict(frame(), stage="线索拍卖")
        stable(m, auction)
        self.assertEqual(m.rush["decision"], "consider")
        m.observe(dict(auction, shop_seconds=2))
        self.assertEqual(m.rush["decision"], "pending")
        m.observe(dict(auction, shop_seconds=1))
        self.assertEqual(len([r for r in self.data if r["stage"] == "线索拍卖"]), 2)

    def test_notice_even_for_one_frame_and_counter_jump_disarm_repeat(self):
        for notice in (True, False):
            m = Match(estimate, Mock())
            stable(m, frame())
            if notice:
                m.observe(dict(stage="抢拍公示"))
                self.assertIsNone(m.rush)
            updated = dict(frame(), spent=6000 if notice else 156000)
            stable(m, updated)
            self.assertEqual(m.rush["decision"], "closed")
            self.assertEqual(m.spent, updated["spent"])
            stable(m, dict(final(), spent=updated["spent"]))
            self.assertIsNone(m.rush)
            self.assertEqual(m.writer.call_args.kwargs["rush_closed"],
                             "notice" if notice else "possible_payment")

    def test_live_invalidates_then_restores_identical_advice_even_when_log_deduplicates(self):
        m = self.match
        desk, monitor = Mock(), Mock()
        desk.foreground.return_value = (110, 112)
        desk.abort.wait.return_value = False
        end = dict(stage="结算", final_ready=True, total=6_800_000)
        desk.capture.side_effect = [frame(), frame(), None, frame(), frame(), end, end]
        live(None, m, False, desk=desk, monitor=monitor)
        signals = [c.args[1] for c in monitor.emit.call_args_list if c.args[0] == "rush"]
        self.assertEqual([d and d["decision"] for d in signals], ["consider", None, "consider", None])
        self.assertEqual([r["event"] for r in self.data], ["snapshot", "settlement"])
        desk.click.assert_not_called()
