"""Exercise the Tk viewer with a private archive and no visible windows."""
import json
import subprocess
import sys
import time
import tkinter as tk
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import panel


class PanelImportTests(unittest.TestCase):
    def test_history_view_does_not_load_math_or_ocr(self):
        probe = ("import sys, panel; "
                 "print(sorted({'numpy','scipy','cv2','onnxruntime'} & sys.modules.keys()))")
        loaded = subprocess.check_output([sys.executable,'-X','utf8','-c',probe],
                                         cwd=Path(panel.__file__).parent,text=True)
        self.assertEqual(loaded.strip(),'[]')


class PanelTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.log = Path(temp.name) / "matches.jsonl"
        for target in ("panel.LOG", "auction.LOG", "auction.catalog.LOG"):
            override = patch(target, self.log)
            override.start()
            self.addCleanup(override.stop)
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk 不可用，无法测试隐藏面板 ({exc})")
        root.withdraw()
        self.root = root
        self.addCleanup(root.destroy)
        # Drive the polling loop manually. Suppress topmost and delayed callbacks.
        for method in ("attributes", "after"):
            override = patch.object(root, method)
            override.start()
            self.addCleanup(override.stop)
        self.errors = []
        root.report_callback_exception = lambda kind, err, tb: self.errors.append(err)

    def viewer(self):
        view = panel.Panel(self.root)
        self.addCleanup(view.pool.shutdown, wait=False)
        self.root.update_idletasks()
        return view

    def tearDown(self):
        self.assertEqual(self.root.state(), "withdrawn")
        self.assertEqual(self.errors, [])

    def heartbeat(self, match_id):
        status = dict(ts=time.time(), pid=123, active=bool(match_id), play=False,
                      recording=True, match_id=match_id, status="记录中" if match_id else "已结束")
        self.log.with_name("collector_status.json").write_text(json.dumps(status), encoding="utf8")

    def append(self, mid, seq, turn, mean, card=None, actual=None):
        state = dict(room=50000, agent="叶瞬光", round=turn, items=[], known={},
                     spent=0, options=[card] if card else [])
        ranking = ([dict(id=card, cost=3000, score=47000, gain=50000, redundant=False)]
                   if card else [])
        result = dict(mean=mean, median=mean, low=mean-200000, high=mean+200000,
                      bid_cap=mean-300000, ranking=ranking, warnings=[], mode="约束采样")
        event = dict(match_id=mid, seq=seq, source="screen", schema=1, play=False,
                     ts=datetime.now().astimezone().isoformat(), state=state, result=result,
                     stage="线索购买" if card else "最终拍卖", actual=actual,
                     event="settlement" if actual is not None else "snapshot")
        with self.log.open("a", encoding="utf8") as out:
            out.write(json.dumps(event, ensure_ascii=False) + "\n")

    def test_starts_on_live_tab_before_first_snapshot(self):
        view = self.viewer()
        self.assertEqual(view.tab, 4)
        self.assertFalse(view.live_record)
        self.append("screen-a", 0, 1, 3200000, 8002)
        self.heartbeat("screen-a")
        view.poll_log()
        self.assertTrue(view.live_record)
        self.assertEqual(view.price["text"], "3,200,000")
        self.assertIn(panel.title(8002), view.log_ranks.get(0))
        self.assertIn(panel.title(8002), view.pick["text"])

    def test_manual_calibrated_interval_keeps_original_quantiles_and_deductions(self):
        view = self.viewer()
        view.show(0)
        view.result = dict(mean=2100000, median=2000000, low=1700000, high=2600000, bid_cap=1500000,
                           deductions=["已有推断"], mode="约束采样",
                           calibrated_interval=dict(low=1300000, high=3000000, margin=400000, matches=42))
        view.render()
        self.assertIn("实战校准  1,300,000 – 3,000,000", view.band["text"])
        self.assertIn("模拟 P10 – P90  1,700,000 – 2,600,000", view.band["text"])
        self.assertIn("参考 42 局", view.notes.get("1.0", "end"))
        self.assertEqual(view.result["deductions"], ["已有推断"])
        self.assertEqual(view.cap["text"], "1,500,000")
        del view.result["calibrated_interval"]
        view.render()
        self.assertNotIn("实战校准", view.band["text"])
        self.assertEqual(view.deductions, ["已有推断"])

    def test_receipt_image_only_for_settlement(self):
        from auction.boards import save_crop
        from tests.test_boards import png
        self.append("a",0,5,1700000)
        self.append("a",1,5,1700000,actual=1800000)
        saved = self.log.read_bytes().splitlines()
        end = json.loads(saved[-1])
        end["settlement_board"] = dict(status="partial",image=save_crop(self.log.parent,png()))
        self.log.write_bytes(saved[0]+b"\n"+json.dumps(end).encode()+b"\n")
        view = self.viewer()
        self.assertEqual(str(view.board_image["state"]),"normal")
        with patch.object(tk.Toplevel,"deiconify"), patch.object(tk.Toplevel,"transient",
                autospec=True,side_effect=lambda popup,parent: popup.withdraw()):
            view.show_receipt()
            popup, = [w for w in self.root.winfo_children() if isinstance(w,tk.Toplevel)]
            self.assertEqual((popup.image.width(),popup.image.height()),(416,348))
            popup.destroy()
        view.review.current(1)
        view.select_view()
        self.assertEqual(str(view.board_image["state"]),"disabled")

    def test_incoming_snapshot_preserves_manual_input(self):
        view = self.viewer()
        view.show(0)
        view.red.set("2")
        view.value.insert(0, "23890.55")
        self.append("screen-a", 0, 1, 3300000, 8202)
        self.heartbeat("screen-a")
        view.poll_log()
        self.assertEqual(view.tab, 0)
        self.assertEqual(view.red.get(), "2")
        self.assertEqual(view.value.get(), "23890.55")
        self.assertNotEqual(view.price["text"], "3,300,000")
        view.show(4)
        self.assertEqual(view.price["text"], "3,300,000")

    def test_review_past_round_and_return_to_new_live_auction(self):
        self.append("screen-a", 0, 1, 3400000, 8002)
        self.append("screen-a", 1, 5, 2500000)
        self.append("screen-a", 2, 5, 2500000, actual=2600000)
        self.heartbeat(None)
        view = self.viewer()
        self.assertEqual(view.tab, 4)
        self.assertEqual(view.review.current(), 0)
        self.assertFalse(view.live_record)
        # The history may list rounds oldest or newest first.
        for index in range(1, len(view.review["values"])):
            view.review.current(index)
            view.review.event_generate("<<ComboboxSelected>>")
            self.root.update()
            if view.price["text"] == "3,400,000":
                break
        else:
            self.fail("未能回看第一轮拍前快照")
        self.assertFalse(view.live_record)
        self.assertRegex(view.mode["text"], "历史|回看")
        self.assertIn(panel.title(8002), view.log_ranks.get(0))
        self.assertNotEqual(view.log_ranks.itemcget(0, "fg"), panel.LIME)
        self.assertNotIn("优先", view.pick["text"])
        view.poll_log()
        self.assertEqual(view.price["text"], "3,400,000")
        self.append("screen-b", 0, 1, 4200000, 8202)
        self.heartbeat("screen-b")
        view.poll_log()
        self.assertEqual(view.review.current(), 0)
        self.assertTrue(view.live_record)
        self.assertEqual(view.price["text"], "4,200,000")
        self.assertIn(panel.title(8202), view.log_ranks.get(0))
        self.assertNotIn(panel.title(8002), view.pick["text"])
