"""Receipt boundaries using synthetic frames and an in-memory collector."""
from unittest import TestCase
from unittest.mock import Mock

from auction.collection import Collector
from .__main__ import live
from .session import Match
from .status import Monitor, _stop_reason
from .test_session import final, stable


PENDING = dict(stage="结算", final_ready=False, reveal_pending=True, total=196400)
END = dict(stage="结算", final_ready=True, total=3000000)


def board(count):
    return dict(rows=10, cols=12, status="partial", occupied_cells=count,
                items=[dict(x=i % 12 + 1, y=i // 12 + 1, w=1, h=1) for i in range(count)],
                grid=[[i + 1 if i < count else 0 for i in range(y*12, y*12+12)] for y in range(10)])


class SettlementSkipTests(TestCase):
    def make(self, play):
        self.rows = []
        writer = Collector(play=play, persist=False)
        return Match(Mock(return_value=dict(median=2600000, bid_cap=1750000, ranking=[])),
                     lambda *a, **kw: self.rows.append(writer(*a, **kw)), play=play)

    def run_live(self, play, pending):
        desk = Mock()
        desk.abort.is_set.return_value = desk.abort.wait.return_value = False
        desk.foreground.return_value = (1, 1, (0, 0, 1280, 720))
        desk.click.return_value = True
        desk.capture.side_effect = [final()]*2 + pending + [END]*3
        m = self.make(play)
        monitor = Monitor(play, False)
        monitor.emit = Mock()
        live(None, m, play, desk=desk, monitor=monitor)
        self.assertTrue(m.settled)
        self.assertEqual([r["event"] for r in self.rows], ["snapshot", "settlement"])
        self.assertEqual(self.rows[-1]["actual"], END["total"])
        return [c.args[1] for c in desk.click.call_args_list]

    def test_automatic_skip_once_even_if_running_total_changes(self):
        frames = [dict(PENDING, total=n*50) for n in range(1, 9)]
        click, = self.run_live(True, frames)
        self.assertEqual((click.name, click.x, click.y), ("跳过结算动画", 400, 200))

    def test_game_finishes_before_mouse_down_and_read_only_mode(self):
        self.assertEqual(self.run_live(True, [PENDING]*2), [])
        self.assertEqual(self.run_live(False, [PENDING]*6), [])
        self.assertEqual(self.run_live(True, [dict(PENDING, reveal_pending=False)]*6), [])
        self.assertIsNone(stable(self.make(True), PENDING))

    def test_confirmed_1p_bid_survives_moving_top_and_lost_final_read(self):
        m = self.make(False)
        stable(m, final())
        for price, top in ((500000, 750000), (500000, 1000000), (1000000, 1250000), (1000000, 1500000)):
            f = final()
            f["final"].update(seats=[2, 1], bids=[top, price], highest=top)
            m.observe(f)
        stable(m, final())
        stable(m, dict(END, own_won=False))
        self.assertEqual(self.rows[-1]["confirmed_bid"], 1000000)
        self.assertEqual(self.rows[-1]["confirmed_bids"], [500000, 1000000])
        self.assertFalse(any("confirmed_bids" in row for row in self.rows[:-1]))
        self.assertIsNone(self.rows[-1]["bid"])
        self.assertIsNone(self.rows[0]["confirmed_bid"])

    def test_submitted_bid_without_receipt_is_not_saved_as_accepted(self):
        m = self.make(True)
        m.max_bid = 1750000
        m.acknowledge(stable(m, final()))
        stable(m, END)
        self.assertEqual(self.rows[-2]["submitted_bid"], 1500000)
        self.assertIsNone(self.rows[-1]["confirmed_bid"])

    def test_dont_close_on_moving_layout_or_missing_previously_known_items(self):
        m = self.make(False)
        f = final()
        f["marks"] = [dict(x=x, y=7, w=1, h=1, q="S") for x in (1, 2)]
        stable(m, f)
        early = dict(END, total=196400, settlement_board=board(31))
        for _ in range(5):
            m.observe(early)
        self.assertFalse(m.done)
        m.observe(dict(END, settlement_board=board(90)))
        complete = dict(END, settlement_board=board(92))
        m.observe(complete)
        self.assertFalse(m.done)
        m.observe(complete)
        self.assertTrue(m.settled)
        self.assertEqual(self.rows[-1]["actual"], END["total"])
        self.assertEqual(self.rows[-1]["settlement_board"]["occupied_cells"], 92)

    def test_changed_value_is_not_a_missing_snapshot(self):
        reason = "结算箱值变化，停止以免串局"
        self.assertEqual(_stop_reason(reason), reason)
