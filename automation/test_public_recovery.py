"""Public clue collisions and verified switches. No desktop input."""
from unittest import TestCase
from unittest.mock import Mock, patch

from .__main__ import live
from .public_bids import PublicBids
from .session import Match
from .status import Monitor
from .test_public_bids import auction, listing, ranking
from .test_session import purchase, stable


POPUP = dict(stage="线索出价过低", reject_ack=True)


def estimate(state):
    result = dict(ranking(state["costs"].get("8205", 3000)), median=2000000, bid_cap=1500000)
    result["ranking"].append(dict(id=14001, score=100, cost=2200))
    return result


def started(play=True):
    m = Match(estimate, Mock(), play=play, public_bid_cap=8000, clue_budget=0)
    stable(m, purchase())
    m.acknowledge(stable(m, auction()))
    return m


class PublicRecoveryTests(TestCase):
    def test_only_fresh_unconfirmed_public_attempt_allows_one_dismissal(self):
        m = started()
        self.assertIsNone(stable(m, dict(POPUP, reject_ack=False)))
        with patch("automation.session.monotonic", return_value=m.public_submitted_at+11):
            self.assertIsNone(stable(m, POPUP))
        ack = stable(m, POPUP)
        self.assertEqual(ack.name, "关闭撞价提示")
        m.acknowledge(ack)
        self.assertEqual(m.writer.call_args.kwargs["rejected_bid"], 2600)
        self.assertIsNone(stable(m, POPUP))
        self.assertIsNone(stable(started(False), POPUP))
        leading = auction()
        leading["offers"][0].update(who=1, bid=2600, cost=5200)
        m = started()
        stable(m, leading)
        self.assertIsNone(stable(m, POPUP))
        m = started()
        stable(m, purchase(2))
        self.assertIsNone(stable(m, POPUP))

    def test_tie_needs_explicit_rejection_and_fresh_higher_quote(self):
        m = started()
        tied = auction()
        tied["offers"][0].update(bid=2600, cost=5200)
        self.assertIsNone(stable(m, tied))
        m.acknowledge(stable(m, POPUP))
        self.assertIsNone(stable(m, auction()))
        self.assertIsNone(stable(m, dict(tied, shop_seconds=2)))
        higher = stable(m, tied)
        self.assertEqual((higher.slot,higher.cost), (1,5200))
        m.acknowledge(higher)
        self.assertIsNone(stable(m, tied))
        m.acknowledge(stable(m, POPUP))
        tied["offers"][0].update(bid=5200, cost=7800)
        last = stable(m, tied)
        self.assertEqual((last.slot,last.cost), (1,7800))
        m.acknowledge(last)
        m.acknowledge(stable(m, POPUP))
        tied["offers"][0].update(bid=7800, cost=10400)
        switch = stable(m, tied)
        self.assertEqual((switch.slot,switch.cost), (2,2200))

    def test_rival_evidence_authorizes_only_an_affordable_verified_replacement(self):
        # Current 6,600 is above our 4,400. The old card's
        # 8,800 button is unavailable, but card one is independently safe.
        b = PublicBids(8000, 50000)
        b.acknowledge(1, 3, 16002, 4400)
        f = auction()
        a, c, old = f["offers"] = [listing(1,2503,2200), listing(2,2501,1400), listing(3,16002,8800)]
        old.update(quote_verified=False, bid_enabled=False, rival_verified=True, bid=6600)
        result = dict(ranking=[dict(id=16002,cost=8800,score=101107),
                               dict(id=2503,cost=2200,score=10335),
                               dict(id=2501,cost=1400,score=2529)])
        self.assertEqual(b.choose(f,result,1), (1,2503,2200))
        for changes in (dict(rival_verified=False), dict(bid=4400), dict(who=1),
                        dict(cost=6600), dict(id=2501), dict(bid=None)):
            f["offers"][2] = dict(old, **changes)
            other = PublicBids(8000, 50000)
            other.acknowledge(1, 3, 16002, 4400)
            self.assertIsNone(other.choose(f,result,1))
        f["offers"][2] = dict(old, cost=None)
        a["quote_verified"] = False
        self.assertEqual(b.choose(f,result,1), (2,2501,1400))
        c["quote_verified"] = False
        self.assertIsNone(b.choose(f,result,1))
        self.assertIn("跳过",b.note)

    def test_live_rechecks_popup_and_never_reuses_an_old_quote(self):
        for disappears in (False, True):
            m = Match(estimate, Mock(), play=True, public_bid_cap=8000, clue_budget=0)
            desk = Mock()
            desk.abort.is_set.return_value = desk.abort.wait.return_value = False
            desk.foreground.return_value = (1, 1, (0,0,1280,720))
            desk.click.return_value = True
            tied = auction()
            tied["offers"][0].update(bid=2600, cost=5200)
            end = dict(stage="结算", final_ready=True, total=3200000)
            desk.capture.side_effect = ([purchase()]*2 + [auction()]*3 + [POPUP]*(2 if disappears else 5)
                                        + [tied]*4 + [end]*2)
            monitor = Monitor(True, False)
            monitor.emit = Mock()
            live(None, m, True, desk=desk, monitor=monitor)
            clicks = [(c.args[1].name, c.args[1].cost) for c in desk.click.call_args_list]
            expected = [("线索竞价",2600)]
            if not disappears:
                expected += [("关闭撞价提示",0), ("线索竞价",5200)]
            self.assertEqual(clicks,expected)
