"""Revisiting a verified screen updates only the panel. All frames are synthetic."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from auction.collection import Collector
from .__main__ import run_batch
from .status import Monitor
from .test_final_rebid import frame
from .test_session import purchase


class PanelRefreshTests(TestCase):
    def simulate(self, frames, recording):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "matches.jsonl"
            args = SimpleNamespace(play=False, record=recording, games=1, room="新贵场",
                                   max_bid=None, clue_budget=12000)
            desk = Mock()
            desk.abort.wait.return_value = desk.abort.is_set.return_value = False
            desk.foreground.return_value = (1, 1, (0,0,1280,720))
            desk.capture.side_effect = frames + [dict(stage="结算", final_ready=True, total=2300000)]*2
            predict = Mock(return_value=dict(mean=2100000, median=2100000, low=1700000, high=2500000,
                                            bid_cap=1750000, warnings=[], private_text="private",
                                            ranking=[dict(id=8002,cost=3000,score=20000)]))
            events = []
            monitor = Monitor(False, recording, Path(tmp) / "status.json")
            monitor.emit = lambda kind, data: events.append((kind, data))
            with patch("automation.__main__.ScreenReader"), patch("auction.collection.LOG", log):
                run_batch(args, predict, lambda play: Collector(play, log), desk,
                          monitor=monitor, emit=monitor.emit)
            desk.click.assert_not_called()
            self.signals = [v for k,v in events if k == "ready"]
            rows = [v for k,v in events if k == "row"]
            self.assertEqual([r["event"] for r in rows], ["snapshot"]*3 + ["settlement"])
            self.assertEqual([r.get("seq") for r in rows], [0, 1, None, 2])
            self.assertEqual(len({r["match_id"] for r in rows}), 1)
            for sensitive in ("wallet", "private", "12345678", "raw_ocr"):
                self.assertNotIn(sensitive, json.dumps(rows))
            if recording:
                archived = list(map(json.loads, log.read_bytes().splitlines()))
                self.assertEqual(archived, [rows[0], rows[1], rows[-1]])
                summary = json.loads((Path(tmp)/"dataset"/"summary.json").read_bytes())
                self.assertEqual((summary["complete"], summary["samples"]), (1, 1))
            else:
                self.assertEqual(list(Path(tmp).iterdir()), [])
            return rows, predict.call_count

    def test_reenter_purchase_after_table_without_duplicate_training_event(self):
        a = dict(purchase(), wallet=12345678, raw_ocr="private")
        b = dict(a, stage="表格", offers=[])
        for recording in (False, True):
            with self.subTest(recording=recording):
                rows, _ = self.simulate([a]*2 + [b]*2 + [a]*6, recording)
                self.assertEqual([r["stage"] for r in rows[:3]], ["线索购买", "表格", "线索购买"])
                self.assertEqual(rows[2]["offers"], rows[0]["offers"])

    def test_quote_restored_after_second_read_without_resampling_or_timer_spam(self):
        a = frame(1250000, 1500000, seconds=10)
        b = frame(1250000, 1750000, seconds=9)
        # The first return to A is not confirmed. Only the later pair may
        # restore it, using the current clock rather than A's archived time.
        frames = [a]*2 + [b]*2 + [a] + [b]*2 + [frame(1250000, 1500000, seconds=i)
                                               for i in range(8, 0, -1)]
        for recording in (False, True):
            with self.subTest(recording=recording):
                rows, calls = self.simulate(frames, recording)
                self.assertEqual(calls, 1)
                self.assertEqual([r["final"]["preview"] for r in rows[:3]], [1500000,1750000,1500000])
                self.assertEqual(rows[2]["final"]["seconds"], 7)
                # A single changed quote revokes advice until the previous
                # quote or its replacement has been read twice.
                self.assertEqual(self.signals, [True, False]*4)
