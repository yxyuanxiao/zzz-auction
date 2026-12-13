"""In-process panel lifecycle using synthetic frames, never a desktop or live archive."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch

from auction.collection import Collector
from automation.desktop import Desktop
from automation.status import Monitor
from automation.test_session import purchase, final
from automation.vision import ScreenReader
from panel_runner import Runner


class FastAbort(Event):
    def wait(self, timeout=None):
        return self.is_set()


class RunnerTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(TemporaryDirectory()))
        self.log = self.folder / "matches.jsonl"
        self.args = argparse.Namespace(room="新贵场", games=1, play=False, record=False,
                                       max_bid=0, clue_budget=12000, foreground_only=True)
        self.desk = Mock(abort=FastAbort())
        self.desk.foreground.return_value = (20, 88, (0, 0, 1280, 720))
        self.desk.click.return_value = True
        self.monitor = Monitor(False, False, self.folder / "status.json")
        self.monitor.api, self.monitor._lock = Mock(), Mock()
        self.result = dict(low=1800000, median=2100000, high=2400000, mean=2100000,
                           bid_cap=1750000, warnings=[], ranking=[dict(id=8002, score=50000, cost=3000)])
        self.runner = Runner()
        self.end = dict(stage="结算", final_ready=True, total=2100000, own_won=False)
        self.desktop = stack.enter_context(patch("automation.desktop.Desktop", return_value=self.desk))
        self.reader = stack.enter_context(patch("automation.__main__.ScreenReader"))
        self.predict = stack.enter_context(patch("auction.predict", return_value=self.result))
        stack.enter_context(patch("automation.status.Monitor", return_value=self.monitor))
        stack.enter_context(patch("auction.collection.LOG", self.log))
        stack.enter_context(patch.object(sys, "stdout", None))  # pythonw
        self.addCleanup(self.stop)

    def stop(self):
        self.runner.stop()
        self.finish()

    def finish(self):
        deadline = time.monotonic() + 5
        while self.runner.running and time.monotonic() < deadline:
            time.sleep(.005)
        self.assertFalse(self.runner.running)
        return self.runner.poll()

    def simulate(self, frames):
        self.desk.capture.side_effect = frames
        self.monitor.play, self.monitor.recording = self.args.play, self.args.record
        self.runner.start(self.args)
        events = self.finish()
        self.assertEqual(events[-1][0], "done")
        self.assertNotIn("error", dict(events))
        self.assertEqual(self.runner.poll(), [])
        return events

    def test_read_only_shows_recommendation_without_writing(self):
        events = self.simulate([purchase()]*2 + [self.end]*2)
        self.assertIn("已配对", events[-1][1])
        rows = [row for kind, row in events if kind == "row"]
        self.assertEqual([r["event"] for r in rows], ["snapshot", "settlement"])
        self.assertEqual(rows[0]["result"]["ranking"][0]["id"], 8002)
        self.assertEqual(rows[-1]["actual"], 2100000)
        self.assertNotIn("wallet", str(rows))
        rows[0]["result"]["ranking"].clear()
        self.assertTrue(self.result["ranking"])
        self.assertIn("购买 2 号", " ".join(s for kind, s in events if kind == "log"))
        advice = [s for kind, s in events if kind == "advice"]
        self.assertIn("购买 2 号（8002） 3,000 币", advice)
        self.assertEqual(advice[-1], "")
        self.assertIn("估价中", " ".join(s for kind, s in events if kind == "status"))
        self.assertFalse(self.predict.call_args.kwargs["use_ai"])
        self.assertFalse(self.reader.return_value.collect_boards)
        self.assertEqual(list(self.folder.iterdir()), [])
        self.desk.click.assert_not_called()

    def test_configured_normal_quantile_reaches_live_click_and_panel_row(self):
        from panel_settings import Settings
        self.args = Settings(play=True, record=False, max_bid=4000000, normal_bid="p37.5").to_args()
        self.args.foreground_only = True
        self.result.update(p25=1350000, p37_5=1650000, bid_cap=1250000)
        events = self.simulate([final()]*4 + [self.end]*2)
        self.desk.click.assert_called_once()
        self.assertEqual(self.desk.click.call_args.args[1].cost, 1500000)
        row = next(v for k,v in events if k == "row")
        self.assertEqual((row["result"]["normal_bid"], row["result"]["bid_cap"]), ("p37.5", 1500000))
        self.assertEqual(self.result["bid_cap"], 1250000)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_low_sample_final_preserves_warning_but_no_false_payment_pause(self):
        from auction.bidding import SAMPLE_WARNING
        self.result.update(warnings=[SAMPLE_WARNING], bid_cap=0, effective_samples=5,
                           low_sample_caps=dict(p10=750000,p25=1250000,p50=1750000))
        self.args.play = True
        self.args.max_bid = 4000000
        events = self.simulate([final()]*4 + [self.end]*2)
        self.desk.click.assert_called_once()
        self.assertEqual(self.desk.click.call_args.args[1].cost, 1500000)
        statuses = " ".join(v for k,v in events if k == "status")
        self.assertIn("低样本终拍 P50", statuses)
        self.assertNotIn("暂停自动付款", statuses)
        row = next(v for k,v in events if k == "row")
        self.assertEqual(row["result"]["low_sample_bid"], "p50")
        self.assertEqual(row["result"]["warnings"], [SAMPLE_WARNING])
        self.assertEqual(row["result"]["bid_cap"], 1750000)

    def test_progress_precedes_logs_and_advice_resets_between_games(self):
        self.args.games = 2
        self.args.clue_budget = 0
        game = [purchase()]*2 + [self.end]*2
        events = self.simulate(game + [dict(stage="选场")]*2 + game)
        self.assertEqual([s for k, s in events if k == "game"], ["1/2", "2/2"])
        for index, (kind, progress) in enumerate(events):
            if kind == "game":
                self.assertEqual(events[index+1][0], "log")
                self.assertIn(f"第 {progress} 局", events[index+1][1])
        advice = [s for k, s in events if k == "advice" and s]
        self.assertEqual(advice, ["个人线索预算余 0，不足 3,000"]*2)
        self.assertEqual(len({r["match_id"] for k, r in events if k == "row"}), 2)
        self.reader.return_value.reset_match.assert_called_once()
        self.reader.return_value.close.assert_called_once()
        self.desk.click.assert_not_called()

    def test_auto_attempts_and_reasons_visible_without_archive(self):
        self.args.play = True
        events = self.simulate([purchase()]*4 + [self.end]*2)
        rows = [row for kind, row in events if kind == "row"]
        self.assertEqual([r["event"] for r in rows], ["snapshot", "action", "settlement"])
        self.assertEqual(rows[1]["selected_clue"], 8002)
        self.assertIn("已尝试点击", " ".join(s for kind, s in events if kind == "decision"))
        self.assertEqual(list(self.folder.iterdir()), [])
        self.desk.click.assert_called_once()
        self.desk.close_capture.assert_called_once()

    def test_unsupported_capture_warning_stays_in_status_and_log(self):
        self.args.play = True
        self.args.foreground_only = False
        def unsupported(report):
            fake = Desktop.__new__(Desktop)
            fake.abort = self.desk.abort
            with patch("automation.desktop.BoundGame") as backend:
                backend.return_value.identity = None
                backend.return_value.bind.side_effect = ImportError()
                fake.enable_game_capture(report)
                fake._bind_foreground(self.desk.foreground.return_value)
            self.assertIsNone(fake._game_capture)
        self.desk.enable_game_capture.side_effect = unsupported
        events = self.simulate([purchase()]*3 + [self.end]*2)
        self.assertTrue(any("请移开置顶窗口" in s for k, s in events if k == "log"))
        self.assertTrue(any("前台截图" in s and "第 1 轮" in s for k, s in events if k == "status"))
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_live_rows_match_archive_exactly_and_export_finishes_before_done(self):
        self.args.record = True
        events = self.simulate([purchase()]*2 + [self.end]*2)
        rows = [row for kind, row in events if kind == "row"]
        self.assertEqual(rows, list(map(json.loads, self.log.read_bytes().splitlines())))
        self.assertEqual(json.loads((self.folder / "dataset/summary.json").read_bytes())["complete"], 1)
        self.assertFalse(json.loads(self.monitor.path.read_bytes())["active"])
        self.monitor.api.CloseHandle.assert_called_once()
        self.desk.click.assert_not_called()

    def test_never_save_a_crop_in_memory_mode(self):
        writer = Collector(path=self.log, persist=False)
        with patch("auction.collection.save_crop") as crop, patch("auction.collection.rebuild") as rebuild:
            row = writer("sample", {}, {}, actual=2100000, settlement_board=dict(status="partial"),
                         _board_png=b"image", wallet=12, arbitrary_text="secret")
            writer.close()
        self.assertNotIn("_board_png", row)
        self.assertNotIn("wallet", row)
        self.assertNotIn("secret", str(row))
        crop.assert_not_called()
        rebuild.assert_not_called()
        self.assertFalse(self.log.exists())

    def test_stop_while_creating_desktop_and_reject_double_start(self):
        entered, release = Event(), Event()
        def create():
            entered.set()
            release.wait(3)
            return self.desk
        self.desktop.side_effect = create
        self.args.play = True
        self.runner.start(self.args)
        try:
            self.assertTrue(entered.wait(2))
            self.runner.stop()
            self.assertTrue(self.runner.running)
            with self.assertRaises(RuntimeError):
                self.runner.start(self.args)
        finally:
            release.set()
        self.assertEqual(self.finish()[-1], ("done", "已停止"))
        self.assertTrue(self.desk.abort.is_set())
        self.reader.assert_not_called()
        self.desk.check_input_access.assert_not_called()
        self.desk.click.assert_not_called()

    def test_stop_during_ocr_sets_f8_flag_and_releases_capture_before_restart(self):
        entered, release = Event(), Event()
        def load():
            entered.set()
            release.wait(3)
            return Mock()
        self.reader.side_effect = load
        self.runner.start(self.args)
        try:
            self.assertTrue(entered.wait(2))
            self.runner.stop()
            self.assertTrue(self.desk.abort.is_set())
        finally:
            release.set()
        self.assertEqual(self.finish()[-1], ("done", "已停止"))
        self.desk.capture.assert_not_called()
        self.reader.side_effect = None
        self.desk.abort = FastAbort()
        def f8(*unused):
            self.desk.abort.set()
            return {}
        self.assertEqual(self.simulate(f8)[-1], ("done", "F8 已停止"))
        self.desk.click.assert_not_called()

    def test_mutex_conflict_and_startup_failure_are_reported(self):
        self.monitor._lock.side_effect = ValueError("已有采集脚本运行")
        self.runner.start(self.args)
        events = self.finish()
        self.assertIn("已有采集脚本运行", dict(events)["error"])
        self.assertEqual(events[-1][0], "done")
        self.desktop.assert_not_called()
        self.monitor._lock.side_effect = None
        self.reader.side_effect = OSError("模型不可用")
        self.runner.start(self.args)
        events = self.finish()
        self.assertIn("模型不可用", dict(events)["error"])
        self.assertEqual(events[-1][0], "done")
        self.monitor.api.CloseHandle.assert_called_once()
        self.assertTrue(self.desk.abort.is_set())
        self.desk.click.assert_not_called()

    def test_failed_capture_releases_reader_and_its_template_caches(self):
        holder = ScreenReader.__new__(ScreenReader)
        holder.reader = vision = Mock()
        self.reader.return_value = holder
        self.desk.capture.side_effect = RuntimeError("测试中断")
        self.runner.start(self.args)
        self.assertIn("测试中断", dict(self.finish())["error"])
        self.assertIsNone(holder.reader)
        holder.close()
        vision.evidence.clue.cache_clear.assert_called_once()
        art = vision.gold_art
        for method in (art.sprite_points, art.variants, art.sprite_silhouette, art.red_icon_category):
            method.cache_clear.assert_called_once()
