"""Synthetic final-auction frames. No game window, inputs or real archive."""
from unittest import TestCase
from unittest.mock import Mock, patch

from auction.collection import Collector
from .__main__ import live
from .session import Match
from .status import Monitor
from .test_session import final, stable


def frame(top=0, preview=250000, own=0, left=5, step=250000, **changes):
    data = final()
    data.update(wallet=6000000, spent=9600)
    data["final"] = dict(highest=top, preview=preview, step=step, seconds=19,
                         left=left, leading=bool(own and top == own),
                         seats=[1], bids=[own], raise_enabled=True)
    data["final"].update(changes)
    data["confirm_bid"] = preview > top
    return data


def match(limit=4000000, ceiling=2750000, **kwargs):
    estimate = Mock(return_value=dict(median=3500000, bid_cap=ceiling, warnings=[], ranking=[]))
    return Match(estimate, Mock(), max_bid=limit, **kwargs)


class RebidTests(TestCase):
    def setUp(self):
        self.m = match()
        self.first = stable(self.m, frame())
        self.m.acknowledge(self.first)

    def test_outbid_can_raise_through_multiple_ticks_then_submit(self):
        # Opening 25万 was accepted, but another bidder already reached 125万.
        m = self.m
        # Personal purchases, navigation and public bids cannot block the preview.
        m.actions.update((2, ("线索竞价", 1, i*2200)) for i in range(25))
        for preview in range(250000, 1500000, 250000):
            f = frame(1250000, preview, 250000, 4)
            self.assertFalse(f["confirm_bid"])
            a = stable(m, f)
            self.assertEqual((a.name, a.cost), ("上调一档", preview+250000))
            m.acknowledge(a)
            self.assertIsNone(stable(m, f))  # delayed preview, no second click
        second = stable(m, frame(1250000,1500000,250000,4))
        self.assertEqual((second.name, second.cost, second.bid_left), ("确认出价", 1500000, 4))
        m.acknowledge(second)
        self.assertIsNone(stable(m, frame(1500000,1500000,1500000,3)))
        third = stable(m, frame(2000000,2250000,1500000,3))
        self.assertEqual((third.name, third.cost), ("确认出价", 2250000))
        m.acknowledge(third)
        self.assertIsNone(stable(m, frame(2750000,2250000,2250000,2)))
        self.assertIn("超出", m.decision_note)

    def test_unconfirmed_leading_mismatched_or_manual_bid_does_not_rearm(self):
        for own, left, changes in (
                (0, 4, {}), (250000, 5, {}), (250000, 3, {}), (250000, 0, {}),
                (250000, None, {}), (500000, 4, {}), (750000, 3, {}),
                (250000, 4, {"leading":True}), (250000, 4, {"leading":None}),
                (250000, 4, {"seats":[2]}), (250000, 4, {"seats":[1,1],"bids":[250000]*2}),
                (250000, 4, {"seconds":2}), (250000, 4, {"seconds":None}),
                (250000, 4, {"highest":250000}), (250000, 4, {"highest":0}),
                (250000, 4, {"highest":None}), (250000,4,{"raise_enabled":False})):
            with self.subTest(own=own,left=left,changes=changes):
                self.assertIsNone(stable(self.m, frame(1250000,250000,own,left,**changes)))
        self.assertIsNone(stable(self.m, frame(1200000,1450000,250000,4)))
        self.assertIsNone(stable(self.m, frame(1250000,1750000,250000,4)))
        f = frame(1250000,1500000,250000,4)
        self.assertIsNone(stable(self.m, dict(f, confirm_bid=False)))
        self.assertIsNone(stable(self.m, dict(f, spent=None)))
        self.assertIsNone(stable(self.m, dict(f, wallet=1499999)))
        self.assertEqual(stable(self.m, f).cost, 1500000)

    def test_recompute_target_when_competitor_changes_quote(self):
        m = self.m
        m.acknowledge(stable(m, frame(500000,250000,250000,4)))
        m.acknowledge(stable(m, frame(500000,500000,250000,4)))
        self.assertEqual(stable(m, frame(500000,750000,250000,4)).name, "确认出价")
        # The previous preview wasn't submitted. A new top now requires a raise.
        a = stable(m, frame(1000000,750000,250000,4))
        self.assertEqual((a.name, a.cost), ("上调一档",1000000))
        self.assertIsNone(stable(m, frame(3000000,1000000,250000,4)))

    def test_user_limit_and_math_limit_each_stop_following(self):
        for user, math in ((1250000,4000000), (4000000,1250000)):
            m = match(user, math)
            m.acknowledge(stable(m, frame()))
            self.assertIsNone(stable(m, frame(1250000,250000,250000,4)))
            self.assertIn("超出", m.decision_note)
            self.assertIsNone(stable(m, frame(1250000,1500000,250000,4)))
        self.assertIsNone(stable(match(limit=0), frame()))

    def test_five_confirmed_prices_and_no_sixth(self):
        m = self.m
        for i in range(1,5):
            a = stable(m, frame(i*500000,i*500000+250000,i*500000-250000,5-i))
            self.assertEqual((a.name, a.cost), ("确认出价",i*500000+250000))
            m.acknowledge(a)
        self.assertIsNone(stable(m, frame(2500000,2750000,2250000,0)))
        self.assertIn("用完", m.decision_note)
        self.assertIsNone(stable(m, frame(2500000,2750000,2250000,5)))

    def test_rich_room_opening_and_next_step(self):
        m = match(room="富豪场")
        first = stable(m, frame(0,600000,step=500000))
        self.assertEqual(first.cost,600000)
        m.acknowledge(first)
        self.assertEqual(stable(m,frame(1100000,600000,600000,4,500000)).cost,1100000)
        self.assertEqual(stable(m,frame(1100000,1600000,600000,4,500000)).cost,1600000)

    def test_live_third_frame_cancel_and_in_memory_receipts(self):
        desk = Mock()
        desk.abort.is_set.return_value = desk.abort.wait.return_value = False
        desk.foreground.return_value = (1,1,(0,0,1280,720))
        desk.click.return_value = True
        # The third frame before 75万 shows a higher quote. That bid must
        # disappear and a higher preview must be verified from scratch.
        stale = frame(500000,750000,250000,4)
        moved = frame(750000,750000,250000,4)
        end = dict(stage="结算", final_ready=True,total=3000000)
        desk.capture.side_effect = ([frame()]*3 + [stale]*2 + [moved]*4
            + [frame(750000,1000000,250000,4)]*3 + [frame(1000000,1000000,1000000,3)]*2 + [end]*2)
        m = match()
        writer = Collector(play=True, persist=False)
        rows = []
        m.writer = lambda *args, **kw: rows.append(writer(*args, **kw))
        monitor = Monitor(True,False)
        monitor.emit = Mock()
        live(None,m,True,desk=desk,monitor=monitor)
        self.assertTrue(m.settled)
        self.assertEqual([(c.args[1].name,c.args[1].cost) for c in desk.click.call_args_list],
                         [("确认出价",250000),("上调一档",1000000),("确认出价",1000000)])
        self.assertEqual([(r["submitted_bid"],r["bid_left_before"]) for r in rows if "submitted_bid" in r],
                         [(250000,5),(1000000,4)])
        self.assertEqual([r["next_preview"] for r in rows if "next_preview" in r],[1000000])
        self.assertTrue(any(r.get("confirmed_bid")==1000000 for r in rows))
        self.assertFalse(any("wallet" in str(r) for r in rows))


class CollisionTests(TestCase):
    def setUp(self):
        clock = patch("automation.session.monotonic", return_value=0)
        self.now = clock.start()
        self.addCleanup(clock.stop)

    def opening(self, m, opening=None):
        self.now.return_value = 0
        m.acknowledge(stable(m, opening or frame()))
        self.now.return_value = 2

    def test_replay_325_collision_then_375_and_manual_takeover(self):
        # The first frame lacks a counter, the next one lacks the countdown.
        m = match(ceiling=5250000)
        m.acknowledge(stable(m, frame(250000,500000)))
        quote = stable(m, frame(3000000,3250000,500000,4,seconds=11))
        self.assertEqual((quote.bid_before,quote.bid_left),(500000,4))
        m.acknowledge(quote)
        self.now.return_value = .98
        self.assertIsNone(stable(m,frame(3250000,3250000,500000,None,seconds=10)))
        self.now.return_value = 4.06
        self.assertIsNone(stable(m,frame(3250000,3250000,500000,4,seconds=None)))
        self.now.return_value = 7.33
        move = stable(m,frame(3500000,3500000,500000,4,seconds=4))
        self.assertEqual((move.name,move.cost),("上调一档",3750000))
        self.assertIn("撞价", m.decision_note)
        m.acknowledge(move)
        self.assertIsNone(stable(m,frame(3500000,3750000,500000,4,seconds=2)))
        # A manual 375万 appears. Never treat it as a failed 325万 attempt.
        self.assertIsNone(stable(m,frame(3750000,3750000,3750000,3,seconds=5)))
        self.assertIsNone(stable(m,frame(4000000,4250000,3750000,3,seconds=4)))
        self.assertNotIn("撞价", m.decision_note)

    def test_first_bid_tie_or_higher_waits_and_only_submits_strictly_higher(self):
        for top in (250000,500000):
            m = match()
            self.opening(m)
            outbid = frame(top,250000)
            self.now.return_value = 1
            self.assertIsNone(stable(m,outbid))
            self.now.return_value = 2
            for preview in range(250000,top+1,250000):
                a = stable(m,frame(top,preview))
                self.assertEqual((a.name,a.cost),("上调一档",preview+250000))
                m.acknowledge(a)
                self.assertIsNone(stable(m,frame(top,preview)))
            # The old submission remains locked even after seeing a collision.
            self.assertIsNone(stable(m,frame()))
            candidate = frame(top,top+250000)
            action = stable(m,candidate)
            self.assertEqual((action.name,action.cost,action.bid_left),("确认出价",top+250000,5))
            self.assertIn("撞价",m.decision_note)
            m.acknowledge(action)
            self.assertIsNone(stable(m,candidate))
            # A subsequent proper receipt returns to the normal rebid path.
            a = stable(m,frame(top+500000,top+750000,top+250000,4))
            self.assertEqual((a.name,a.cost),("确认出价",top+750000))
            self.assertNotIn("撞价",m.decision_note)

    def test_missing_or_contradictory_1p_evidence_cannot_rearm(self):
        for changes in ({"bids":[None]}, {"seats":[],"bids":[]}, {"seats":[2]}, {"bids":[False]}, {"seats":1},
                        {"seats":[1,1],"bids":[0,0]}, {"seats":[1,1],"bids":[0]}):
            with self.subTest(changes=changes):
                m = match()
                self.opening(m,frame(**changes))
                self.assertIsNone(stable(m,frame(250000,500000)))
                m = match()
                self.opening(m)
                self.assertIsNone(stable(m,frame(250000,500000,**changes)))
        for changes in ({"left":4}, {"leading":True}, {"bids":[250000]}, {"bids":[500000],"left":4}):
            with self.subTest(changes=changes):
                m = match()
                self.opening(m)
                self.assertIsNone(stable(m,frame(500000,750000,**changes)))
                # Don't re-arm if the display then reverts to a lagging frame.
                self.assertIsNone(stable(m,frame(500000,750000)))

    def test_repeated_collisions_each_need_a_new_wait_and_a_higher_price(self):
        m = match()
        self.opening(m)
        m.acknowledge(stable(m,frame(500000,750000,250000,4)))
        for top in (750000,1000000):
            candidate = frame(top,top+250000,250000,4)
            self.assertIsNone(stable(m,candidate))
            self.now.return_value += 2
            higher = stable(m,candidate)
            self.assertEqual((higher.cost,higher.bid_before,higher.bid_left),(top+250000,250000,4))
            m.acknowledge(higher)
        self.now.return_value += 2
        self.assertIsNone(stable(m,frame(1250000,1250000,1250000,3)))
        self.assertEqual(stable(m,frame(1500000,1750000,1250000,3)).cost,1750000)

    def test_collision_obeys_caps_quote_grid_and_freshness(self):
        for m in (match(limit=400000), match(ceiling=250000)):
            self.opening(m)
            self.assertIsNone(stable(m,frame(250000,500000)))
            self.assertIn("超出",m.decision_note)
        m = match()
        self.opening(m)
        for f in (frame(250000,500000,left=None), frame(250000,500000,leading=None),
                  frame(250000,500000,seconds=2),
                  frame(250000,750000), frame(240000,490000), frame(250000,250000,raise_enabled=False),
                  dict(frame(250000,500000),wallet=499999),dict(frame(250000,500000),spent=None),
                  dict(frame(250000,500000),confirm_bid=False)):
            self.assertIsNone(stable(m,f))
        self.assertEqual(stable(m,frame(250000,500000)).cost,500000)
        self.assertIsNone(stable(m,frame(250000,500000,step=500000)))
        self.assertTrue(m.done)  # A room change must end the match.

    def test_late_receipt_before_third_frame_suppresses_collision_rebid(self):
        desk = Mock()
        desk.abort.is_set.return_value = desk.abort.wait.return_value = False
        desk.foreground.return_value = (1,1,(0,0,1280,720))
        desk.click.return_value = True
        late = frame(250000,250000,250000,4)
        end = dict(stage="结算", final_ready=True,total=3000000)
        frames = iter([frame()]*3 + [frame(250000,500000)]*2 + [late]*3 + [end]*2)
        def capture(*args):
            self.now.return_value += 1
            return next(frames)
        desk.capture.side_effect = capture
        monitor = Monitor(True,False)
        monitor.emit = Mock()
        m = match()
        live(None,m,True,desk=desk,monitor=monitor)
        desk.click.assert_called_once()
        self.assertEqual(desk.click.call_args.args[1].cost,250000)
        self.assertTrue(any("撞价" in str(c) for c in monitor.emit.call_args_list))
