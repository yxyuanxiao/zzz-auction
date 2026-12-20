"""First-shop timing and separation of menu previews from real observations."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch
from zipfile import is_zipfile

from auction import predict
from auction.collection import Collector
from auction.confidence_beta import load
from .__main__ import live
from .opening import OpeningPreview
from .preload import LiveModels
from .session import Match
from .status import Monitor
from .test_session import purchase
from .test_skill import POSITIVE
from .vision import ScreenReader


def estimate(state):
    key = 8205 if state["items"] else 8002
    return dict(median=2200000, bid_cap=1750000, warnings=[],
                ranking=[dict(id=key, cost=3000, gain=4000, score=1000)])


class OpeningTests(TestCase):
    def run_frames(self, frames, play):
        self.predict = Mock(side_effect=estimate)
        self.match = Match(self.predict, Mock(), play=play)
        self.desk = Mock()
        self.desk.foreground.return_value = (1, 1, (0, 0, 1280, 720))
        self.desk.abort.wait.side_effect = lambda _: self.desk.capture.call_count >= len(frames)
        self.desk.capture.side_effect = frames
        self.desk.note = ""
        self.desk.click.return_value = True
        monitor = Monitor(play, False)
        events = []
        monitor.emit = lambda k,v: events.append((k,v))
        live(None, self.match, play, desk=self.desk, monitor=monitor)
        return [v for k,v in events if k == "opening"]

    def test_preview_cannot_arm_a_purchase_or_add_training_rows(self):
        menu = dict(purchase(), opening_only=True, shop_seconds=28)
        full = dict(purchase(), shop_seconds=24)
        for play in (True, False):
            entries = self.run_frames([menu, menu, full], play)
            self.assertIn("初排  2 号", entries[0])
            self.assertFalse(self.match.started)
            self.assertFalse(self.match.snapshot_ready)
            self.assertEqual(self.predict.call_count, 1)
            self.assertFalse(self.predict.call_args.args[0]["items"])
            self.match.writer.assert_not_called()
            self.desk.click.assert_not_called()
        entries = self.run_frames([menu]*2 + [full]*3, True)
        self.assertEqual(entries[-1], "")
        self.desk.click.assert_called_once()
        self.assertEqual(self.desk.click.call_args.args[1].clue, 8205)
        self.assertEqual([c.kwargs["event"] for c in self.match.writer.call_args_list], ["snapshot", "action"])
        self.assertEqual(self.match.writer.call_args_list[0].args[2]["ranking"][0]["id"], 8205)

    def test_animated_board_is_advisory_until_24_seconds_and_banner_clear(self):
        early = dict(purchase(), shop_seconds=28, own_category_banner=True)
        moving = dict(early, marks=[])
        hints = self.run_frames([moving, early, early, dict(early, shop_seconds=24)], True)
        self.assertIn("初排  2 号", hints[0])
        self.assertIn("参考顺序  1 号", hints[1])
        self.desk.click.assert_not_called()
        self.assertEqual(self.match.writer.call_count, 1)
        self.assertEqual(self.desk.abort.wait.call_args_list[1].args, (.05,))

    def test_identity_menu_and_receipt_changes_invalidate_immediately(self):
        for changed in (dict(stage="抢拍公示"), dict(turn=2), dict(spent=3000), dict(roles=[""]),
                        dict(shop_seconds=None), dict(revealed_ids=[8205])):
            f = dict(purchase(), opening_only=True, shop_seconds=28)
            hints = self.run_frames([f, f, dict(f, **changed)], False)
            self.assertEqual(hints[-1], "")
        f = purchase()
        for bad in (dict(id=8002), dict(cost=6000), dict(slot=3), dict(remaining_purchases=0),
                    dict(obtained=True), dict(locked=True), dict(id=None)):
            altered = purchase()
            altered["offers"][0].update(bad)
            self.assertFalse(self.run_frames([f, altered], False))
            self.predict.assert_not_called()

    def test_no_positive_menu_is_explicit_and_does_not_use_a_partial_frame(self):
        frame = dict(purchase(), opening_only=True, shop_seconds=28)
        result = dict(ranking=[dict(id=o["id"], cost=3000, score=-3000) for o in frame["offers"]])
        m = Match(Mock(return_value=result), Mock(), play=True)
        preview = OpeningPreview()
        for _ in range(2):
            self.assertIsNone(m.observe(frame))
            hint = preview.observe(m, frame, False)
        self.assertIn("暂无正分卡", hint)
        self.assertNotIn("号", hint)
        self.assertFalse(m.started or m.room_ok or m.role_ok)
        self.assertIsNone(m.last_key)
        m.writer.assert_not_called()

    @skipUnless(is_zipfile(POSITIVE), "需要本地回放 ZIP")
    def test_real_opening_can_read_cards_before_any_board_work(self):
        from .check_replays import frames
        reader = ScreenReader()
        self.addCleanup(reader.close)
        match = Match(predict, Mock(), room="富豪场")
        preview = OpeningPreview()
        reader.opening_probe = lambda *args: preview.probe(*args, match=match)
        replay = frames(POSITIVE)
        self.addCleanup(replay.close)
        im = next(replay)[0]
        with patch.object(reader.reader, "inspect", side_effect=AssertionError("full OCR")):
            first, second = reader.read(im), reader.read(im)
        self.assertFalse(preview.observe(match, first, False))
        self.assertIn("开局初排", preview.observe(match, second, False))
        self.assertFalse({"marks", "wallet", "text"} & first.keys())
        self.assertTrue(all("text" not in o for o in first["offers"]))
        self.assertFalse(match.role_ok or match.room_ok or match.started)


class PreloadTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "matches.jsonl"
        self.models = LiveModels(50000, "叶瞬光")
        self.addCleanup(self.models.close)

    def game(self, name, writer=None):
        writer = writer or Collector(path=self.path)
        state = dict(agent="叶瞬光", room=50000, round=2)
        result = dict(mean=2000000, low=1500000, median=2000000, high=3000000)
        writer(name, state, result, stage="公共线索")
        state["round"] = 5
        writer(name, state, result, stage="最终拍卖")
        writer(name, state, result, actual=2200000)

    def test_slow_calibration_never_delays_math_or_reads_new_rows(self):
        self.game("old")
        started, release = Event(), Event()
        def slow(path, **options):
            started.set()
            release.wait(10)
            return load(path, **options)
        with patch("auction.confidence_beta.load", side_effect=slow):
            beta = self.models.begin(Collector(path=self.path), self.path)
            try:
                self.assertTrue(started.wait(8))
                state = dict(round=1, room=50000, agent="叶瞬光", options=[8205], costs={"8205": 3000})
                result = predict(state, beta=beta, samples=512)
                self.assertFalse(beta.history_future.done())
                self.assertEqual(result["ranking"], predict(state, samples=512)["ranking"])
                self.game("new")
            finally:
                release.set()
            history = beta.history_future.result(timeout=5)
            beta.refresh(state, result, result["beta"])
            self.assertIs(beta.history, history)
            self.assertEqual(set(history[50000, "叶瞬光", 2]), {"old"})

    def test_export_reuse_matches_full_reload_including_terminal_and_pool(self):
        for i in range(20):
            self.game(str(i))
        writer = Collector(path=self.path)
        self.models.begin(writer, self.path).history_future.result(timeout=10)
        self.game("latest", writer)
        writer.close()
        self.models.exported(writer)
        with patch("auction.confidence_beta.load", side_effect=AssertionError("second archive scan")):
            cached = self.models.begin(Collector(path=self.path), self.path).history_future.result(timeout=5)
        expected = load(self.path)
        self.assertTrue(expected.pools and expected.terminal)
        self.assertEqual(cached, expected)
        self.assertEqual(cached.pools, expected.pools)
        self.assertEqual(cached.terminal, expected.terminal)

    def test_disabled_collection_never_loads_live_history(self):
        with patch("auction.confidence_beta.load", side_effect=AssertionError("archive read")):
            model = self.models.begin(Collector(persist=False), None)
            self.assertIsNone(model.history_future.result(timeout=8))
