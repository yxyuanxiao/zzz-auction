"""Offline tests for timed minimum bids, price races and rejection recovery."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

from auction.collection import Collector
from .__main__ import live, main
from .status import Monitor
from .test_final_rebid import frame, match
from .test_session import stable
from .vision import ROOT, ScreenReader


REJECT = dict(stage="终拍出价过低", reject_ack=True)
END = dict(stage="结算", final_ready=True, total=3200000)


def timed(top=1750000, preview=1500000, own=1500000, left=4, seconds=8, **kwargs):
    return frame(top, preview, own, left, seconds=seconds, minimum_enabled=True, **kwargs)


def minimum(limit=4000000, ceiling=4000000, **kw):
    return match(limit, ceiling, play=True, final_bid_mode="minimum", **kw)


class TimedMinimumTests(TestCase):
    def test_only_in_configured_window_including_after_extension(self):
        m = minimum(minimum_bid_seconds=6)
        for seconds in (None, True, 9, 7, 2, 0):
            self.assertIsNone(stable(m, timed(seconds=seconds)))
        a = stable(m, timed(seconds=6))
        self.assertEqual((a.name, a.cost, a.bid_left, a.bid_before), ("最低出价", 2000000, 4, 1500000))
        m.acknowledge(a)
        self.assertIsNone(stable(m, timed(seconds=6)))
        self.assertIsNone(stable(m, timed(2250000, 1500000, 2000000, 3, 10)))
        self.assertIn("剩余 6 秒", m.decision_note)
        b = stable(m, timed(2250000, 1500000, 2000000, 3, 5))
        self.assertEqual((b.name, b.cost), ("最低出价", 2500000))

    def test_submission_price_is_only_expected_and_higher_actual_requires_receipt(self):
        m = minimum()
        writer = Collector(True, persist=False)
        events = []
        m.writer = lambda *a, **k: events.append(writer(*a, **k))
        a = stable(m, timed())
        m.acknowledge(a)
        self.assertEqual(events[-1]["expected_bid"], 2000000)
        self.assertNotIn("submitted_bid", events[-1])
        self.assertIsNone(stable(m, timed(2250000, 1500000, 2250000, 3)))
        self.assertIsNone(stable(m, timed(2500000, 1500000, 2250000, 4)))
        self.assertEqual(stable(m, timed(2500000, 1500000, 2250000, 3)).cost, 2750000)
        stable(m, END)
        self.assertEqual(events[-1]["confirmed_bids"], [1500000, 2250000])

    def test_overshoot_locks_further_payment_but_keeps_receipt(self):
        m = minimum(3000000)
        m.acknowledge(stable(m, timed()))
        self.assertIsNone(stable(m, timed(3250000, 1500000, 3250000, 3)))
        self.assertIn("停止自动跟价", m.decision_note)
        self.assertIsNone(stable(m, timed(2500000, 1500000, 2250000, 3)))
        stable(m, END)
        self.assertTrue(m.settled)

    def test_dynamic_receipt_can_leave_old_preview_when_switching_to_fixed(self):
        m = minimum(3000000)
        m.acknowledge(stable(m, timed()))
        move = stable(m, timed(2250000, 1500000, 2000000, 3))
        self.assertEqual((move.name, move.cost), ("上调一档", 1750000))
        a = stable(m, timed(2250000, 2500000, 2000000, 3))
        self.assertEqual((a.name, a.cost), ("确认出价", 2500000))

    def test_first_bid_and_limited_headroom_only_submit_after_timer(self):
        m = minimum()
        self.assertIsNone(stable(m, timed(0, 250000, 0, 5, 9)))
        self.assertEqual(stable(m, timed(0, 250000, 0, 5)).name, "确认出价")
        for user, math, wallet in ((2750000,4000000,4000000),
                                   (4000000,2750000,4000000),(4000000,4000000,2750000)):
            m = minimum(user, math)
            early = stable(m, dict(timed(seconds=10), wallet=wallet))
            self.assertEqual((early.name, early.cost), ("上调一档", 1750000))
            self.assertIsNone(stable(m, dict(timed(seconds=10,preview=2000000), wallet=wallet)))
            a = stable(m, dict(timed(), wallet=wallet))
            self.assertEqual((a.name, a.cost), ("上调一档", 1750000))
            b = stable(m, dict(timed(preview=2000000), wallet=wallet))
            self.assertEqual((b.name, b.cost), ("确认出价", 2000000))
        self.assertEqual(stable(match(), timed(seconds=25)).name, "上调一档")

    def test_check_limits_evidence_and_button(self):
        for user, ceiling in ((0, 4000000), (1750000, 4000000), (4000000, 1750000)):
            self.assertIsNone(stable(minimum(user, ceiling), timed()))
        for changes in (dict(minimum_enabled=False), dict(leading=True), dict(leading=None),
                        dict(left=None), dict(left=0), dict(left=5), dict(bids=[None]),
                        dict(seats=[2]), dict(highest=1740000), dict(step=None)):
            f = timed()
            f["final"].update(changes)
            self.assertIsNone(stable(minimum(), f))
        for changes in (dict(wallet=1999999), dict(wallet=None), dict(spent=None)):
            self.assertIsNone(stable(minimum(), dict(timed(), **changes)))
        m = minimum()
        m.predict.return_value.update(warnings=["读数冲突"])
        self.assertIsNone(stable(m, timed()))

    def test_rich_room_uses_600k_start_and_500k_ticks(self):
        f = timed(1100000, 600000, 600000, 4, step=500000)
        self.assertEqual(stable(minimum(3500000, room="富豪场"), f).name, "上调一档")
        a = stable(minimum(3600000, room="富豪场"), f)
        self.assertEqual((a.name, a.cost), ("最低出价", 1600000))


class RejectionFlowTests(TestCase):
    def setup_match(self, play=True):
        m = match(play=play)
        first = stable(m, frame())
        m.acknowledge(first)
        return m

    def run_live(self, m, frames, monitor=None):
        desk = Mock()
        desk.abort.is_set.return_value = desk.abort.wait.return_value = False
        desk.click.return_value = True
        desk.foreground.return_value = (1, 1, (0, 0, 1280, 720))
        desk.capture.side_effect = frames + [END]*3
        if monitor is None:
            monitor = Monitor(True, False)
        monitor.emit = Mock()
        live(None, m, True, desk=desk, monitor=monitor)
        self.assertTrue(m.settled)
        return [(c.args[1].name, c.args[1].cost) for c in desk.click.call_args_list]

    def test_wallet_limit_stops_rebids_without_recording_the_balance(self):
        wallet = 3_123_457
        m = minimum()
        opening = dict(timed(), wallet=wallet)
        # A rival pushed the actual price above the original balance but
        # below both policy caps. A later frame would allow another bid.
        receipt = timed(3250000, 1500000, 3250000, 3)
        next_bid = timed(3500000, 3750000, 3250000, 3)
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            log = folder / "matches.jsonl"
            m.writer = Collector(True, log)
            monitor = Monitor(True, True, folder / "collector_status.json")
            clicks = self.run_live(m, [opening]*3 + [receipt]*2 + [next_bid]*3, monitor)
            self.assertEqual(clicks, [("最低出价", 2000000)])
            self.assertEqual(m.last_submission.bid_limit, wallet)
            self.assertIn("停止自动跟价", m.bid_lock)
            archive = log.read_text(encoding="utf8")
            events = [json.loads(line) for line in archive.splitlines()]
            action, = [row for row in events if row["event"] == "action"]
            self.assertEqual(action["expected_bid"], 2000000)
            self.assertNotIn("bid_limit", action)
            diagnostics = (folder / "automation_diagnostics.jsonl").read_text(encoding="utf8")
            self.assertIn("已尝试点击", diagnostics)
            self.assertIn("停止自动跟价", diagnostics)
            for text in (archive, diagnostics, str(monitor.emit.call_args_list), repr(m.last_submission)):
                self.assertNotIn(str(wallet), text.replace(",", ""))

    def test_explicit_rejection_once_fresh_prices_and_second_rejection(self):
        m = self.setup_match()
        for price in (250000, 500000):
            ack = stable(m, REJECT)
            self.assertEqual((ack.name, ack.x, ack.y), ("关闭撞价提示", 640, 458))
            m.acknowledge(ack)
            self.assertIsNone(stable(m, REJECT))
            self.assertIsNone(stable(m, frame()))
            self.assertIsNone(stable(m, frame(price, price, left=None)))
            self.assertIsNone(stable(m, frame(price, price, seconds=2)))
            action = stable(m, frame(price, price+250000))
            self.assertEqual((action.name, action.cost), ("确认出价", price+250000))
            m.acknowledge(action)

    def test_manual_unverified_stale_and_without_pending_submission_never_dismiss(self):
        m = match(play=True)
        stable(m, frame())
        self.assertIsNone(stable(m, REJECT))
        self.assertIsNone(stable(self.setup_match(False), REJECT))
        m = self.setup_match()
        self.assertIsNone(stable(m, dict(REJECT, reject_ack=False)))
        self.assertIsNone(stable(m, dict(REJECT, reject_ack=None)))
        with patch("automation.session.monotonic", return_value=m.submitted_at+12):
            self.assertIsNone(stable(m, REJECT))
        stable(m, frame(250000, 250000, 250000, 4))
        self.assertIsNone(stable(m, REJECT))

    def test_popup_third_frame_disappears_and_fresh_bid_changes(self):
        self.assertEqual(self.run_live(match(play=True), [frame()]*3 + [REJECT]*2),
                         [("确认出价", 250000)])
        for last in (timed(seconds=10), timed(seconds=2), timed(2000000), dict(timed(), wallet=1000000)):
            self.assertEqual(self.run_live(minimum(), [timed()]*2 + [last]), [])

    def test_live_recovery_from_rejected_fixed_bid_uses_new_amount_only(self):
        m = match(play=True)
        frames = [frame()]*3 + [REJECT]*5 + [frame(250000,250000)]*3 + [frame(250000,500000)]*3
        self.assertEqual(self.run_live(m, frames),
                         [("确认出价", 250000), ("关闭撞价提示", 0), ("上调一档", 500000), ("确认出价", 500000)])

    def test_reference_dialog_with_real_ocr_and_simulated_mouse(self):
        folder = ROOT.parent / "zzz-auction-tycoon/图片"
        positive, negative = folder / "new_bug_1207-2.png", folder / "new_bug_1207.png"
        if (not (ROOT / "reader.onnx").is_file()
                or not all(p.is_file() and p.stat().st_size > 256 for p in (positive, negative))):
            self.skipTest("未安装公开弹窗截图及视觉库")
        reader = ScreenReader()
        self.addCleanup(reader.close)
        with Image.open(positive) as source:
            frames = [reader.read(source.convert("RGB")) for _ in range(3)]
        self.assertEqual(frames, [REJECT]*3)
        reader._last_market = "线索拍卖"
        with Image.open(positive) as source:
            self.assertEqual(reader.read(source.convert("RGB")), dict(stage="线索出价过低", reject_ack=True))
        with Image.open(negative) as source:
            room_error = reader.read(source.convert("RGB"))
        self.assertNotIn("reject_ack", room_error)
        flow = [frame()]*3 + [room_error]*3 + frames + [frame(250000,500000)]*3
        self.assertEqual(self.run_live(match(play=True), flow),
                         [("确认出价", 250000), ("关闭撞价提示", 0), ("确认出价", 500000)])

    def test_rejected_minimum_respects_reset_timer_and_rechecks_budget(self):
        m = minimum()
        m.acknowledge(stable(m, timed()))
        m.acknowledge(stable(m, REJECT))
        self.assertIsNone(stable(m, timed(2250000, seconds=10)))
        self.assertIsNone(stable(m, timed(4000000)))
        self.assertEqual(stable(m, timed(2250000)).cost, 2500000)


class OptionTests(TestCase):
    def test_console_cli_and_invalid_values(self):
        import start_collect
        with patch("builtins.print"), patch("start_collect.collect") as run, patch(
                "builtins.input", side_effect=["2", "", "", "", "", "4000000", "2", "2", "6", "2", "", ""]):
            start_collect.main()
            args = run.call_args.args[0]
            self.assertEqual(args.normal_bid, "p37.5")
            self.assertEqual((args.final_bid_mode, args.minimum_bid_seconds), ("minimum", 6))
            self.assertEqual(args.final_stop_seconds, 2)
        with patch.object(sys, "argv", ["automation", "--play", "--max-bid", "4000000",
                                       "--final-bid-mode", "minimum", "--minimum-bid-seconds", "9",
                                       "--final-stop-seconds", "1", "--normal-bid", "p50"]), \
                patch.object(sys, "platform", "win32"), patch("automation.__main__.collect") as run:
            main()
            args = run.call_args.args[0]
            self.assertEqual(args.normal_bid, "p50")
            self.assertEqual((args.final_bid_mode, args.minimum_bid_seconds), ("minimum", 9))
            self.assertEqual(args.final_stop_seconds, 1)
        for seconds in (0, 2, 61, "8", True):
            with self.assertRaises(ValueError):
                minimum(minimum_bid_seconds=seconds)
