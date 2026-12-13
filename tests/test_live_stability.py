"""Exercise the real Qt event consumer without a game, clicks or an archive."""
import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from assistant_ui import Assistant
from panel_board import Board
from panel_settings import Settings, save_settings
from tests.test_assistant_ui import FakeRunner, snap


STATUS = "记录中 · 第 3 轮 · 线索拍卖"
HINT = dict(decision="consider", reason="测试抢拍信号", fee=100000,
            rate=.31, rival_bid=1560000, cap=1750000, delta=56789)


def market():
    f = snap()
    f.update(stage="线索拍卖", offers=[dict(id=8002, cost=3000, slot=2)])
    f["result"].update(warnings=[], bid_cap=1750000, effective_samples=88,
                       layout=dict(cells=1, rects=[dict(x=1, y=1, w=1, h=1)]))
    return f


class LiveStabilityTests(TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        save_settings(base/"panel_settings.json", Settings(play=True, max_bid=4000000,
                                                         public_bid_cap=8000, record=False))
        self.runner = FakeRunner()
        self.w = Assistant(base/"matches.jsonl", self.runner)
        self.addCleanup(self.w.close)
        self.addCleanup(setattr, self.runner, "running", False)
        self.w.show()
        self.w.resize(414, 700)
        self.w.start()
        self.send(("game","1"), ("row",market()), ("status",STATUS), ("rush",HINT), ("advice","测试购卡建议"))

    def send(self, *events):
        self.runner.pending.extend(events)
        self.w.poll()
        for _ in range(3):
            self.app.processEvents()

    def text(self):
        return " ".join(w.text() for w in self.w.page.findChildren(QLabel))

    def test_volatile_events_leave_geometry_scroll_and_expanded_sections_intact(self):
        page, stop = self.w.page, self.w.run_button
        page.rush.toggle.click()
        next(b for b in page.findChildren(QPushButton) if "排布示例" in b.text()).click()
        self.send()
        boards = page.findChildren(Board)
        self.assertEqual(len(boards), 2)
        self.assertTrue(boards[-1].isVisible())
        scroll = page.verticalScrollBar()
        scroll.setValue(317)
        controls = [page.advice, page.estimate[1], page.cap[1], page.rush, page.clues, page.forecast, *boards]

        def geometry():
            return [(w.mapTo(page, QPoint()), w.size()) for w in controls]

        positions = geometry()
        for events in [
            [("log","写入日志"), ("row",dict(event="action"))],
            [("decision","已尝试点击 · 线索竞价"), ("advice","本轮换卡"*32)],
            [("rush",None), ("advice",""), ("ready",False)],
            [("status","等待拍卖界面")],
            [("status",STATUS), ("ready",True), ("rush",HINT)],
            [("row",dict(market(),offers=[])), ("rush",dict(decision="pending"))],
            [("row",market()), ("rush",HINT)],
        ]:
            self.send(*events)
            self.assertIs(self.w.page, page)
            self.assertIs(self.w.run_button, stop)
            self.assertTrue(page.rush.details.isVisible())
            self.assertEqual(page.findChildren(Board), boards)
            self.assertTrue(boards[-1].isVisible())
            self.assertEqual(scroll.value(), 317)
            self.assertEqual(geometry(), positions)
        self.assertNotIn("测试购卡建议", self.text())
        self.assertIn("+56,789", self.text())
        rush = page.rush
        for stage in ("公共线索", "线索拍卖"):
            self.send(("row",dict(market(),stage=stage)), ("status",f"记录中 · 第 3 轮 · {stage}"))
            self.assertIs(page.rush, rush)
            self.assertTrue(rush.details.isVisible())
            self.assertNotIn("+56,789", self.text())
            self.assertEqual(page.clues is None, stage == "公共线索")
        updated = market()
        updated["result"]["layout"]["rects"][0]["x"] = 3
        self.send(("row",updated))
        replacement = page.findChildren(Board)[-1]
        self.assertTrue(replacement.isVisible())
        self.assertEqual(replacement.example, [(3,1,1,1)])

    def test_final_quote_and_advice_are_not_reused_after_interruption(self):
        page = self.w.page
        f = market()
        f["state"]["round"] = 5
        f.update(stage="最终拍卖", final=dict(highest=1250000, step=250000, preview=1500000, left=4))
        status = "记录中 · 第 5 轮 · 最终拍卖"
        self.send(("row",f), ("status",status), ("advice","确认出价 1,500,000 币"))
        self.assertIs(self.w.page, page)
        self.assertNotIn("测试抢拍信号", self.text())
        card = page.final
        position = page.forecast.y()
        self.assertIn("下一档 1,500,000 在上限内", self.text())
        self.send(("ready",False))
        self.assertNotIn("确认出价", self.text())
        self.assertNotIn("在上限内", self.text())
        self.assertIn("上次最高价", self.text())
        self.assertIn("上次本人报价", self.text())
        self.assertIn("上次数学上限", self.text())
        self.assertIn("上次估价", self.text())
        for price in (1750000, 2000000, 1500000):
            changed = deepcopy(f)
            changed["final"].update(highest=price-250000, preview=price)
            self.send(("row",changed), ("ready",True))
            self.assertEqual(page.forecast.y(), position)
            self.assertIs(page.final, card)
            self.assertIn(f"预览价  {price:,}", self.text())
            self.assertNotIn("上次数学上限", self.text())
            self.assertNotIn("上次本人报价", self.text())
        self.send(("status","出价过低，请按最新价格重新出价"))
        self.assertNotIn("1,500,000", self.text())
        self.assertNotIn("在上限内", self.text())
        self.send(("row",dict(f,final={})), ("status",status))
        self.assertEqual(page.forecast.y(), position)
        self.assertIn("预览价  —", self.text())

    def test_augmented_estimate_does_not_approve_a_quote_before_screen_recheck(self):
        for field, value in (("likely_complete_cats", ["收藏纪念"]),
                             ("item_memory", [dict(x=1, y=1, w=1, h=1, q="S")])):
            with self.subTest(field=field):
                f = market()
                f["state"].update(round=5, items=[dict(x=1, y=1, w=1, h=1, q="S")])
                f["state"][field] = value
                f.update(stage="最终拍卖", final=dict(highest=1000000, step=250000, preview=1250000, left=4))
                self.send(("row", f), ("status", "记录中 · 第 5 轮 · 最终拍卖"),
                          ("advice", "下一档 1,250,000 超出可用上限 1,000,000，不跟价"))
                self.assertIn("原始盘面复核", self.text())
                self.assertIn("不跟价", self.text())
                self.assertNotIn("在上限内", self.text())

    def test_compact_keeps_last_estimate_without_live_advice_until_next_match(self):
        self.w.toggle_compact()
        self.send()
        page = self.w.page
        y = page.estimate[1].mapTo(page, QPoint())
        for _ in range(3):
            self.send(("status","有人抢拍，暂停点击"))
            self.assertIn("非实时建议", self.text())
            self.assertIn("2,300,000", self.text())
            self.assertNotIn("测试抢拍信号", self.text())
            self.assertNotIn("测试购卡建议", self.text())
            self.assertIs(page, self.w.page)
            self.assertEqual(y, page.estimate[1].mapTo(page, QPoint()))
            self.send(("status",STATUS))
            self.assertNotIn("可考虑抢拍", self.text())
            self.send(("rush",HINT), ("advice","测试购卡建议"))
            self.assertEqual(y, page.estimate[1].mapTo(page, QPoint()))
        self.send(("game","2"))
        self.assertNotIn("2,300,000", self.text())
