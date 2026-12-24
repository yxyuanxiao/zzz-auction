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
from panel_distribution import ValueDistribution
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
        self.w.timer.stop()  # send() advances exactly one UI tick.
        self.send(("game","1"), ("row",market()), ("status",STATUS), ("rush",HINT), ("advice","测试购卡建议"))

    def send(self, *events):
        self.runner.pending.extend(events)
        self.w.poll()
        for _ in range(3):
            self.app.processEvents()

    def text(self):
        return " ".join(w.text() for w in self.w.page.findChildren(QLabel))

    def test_distribution_refreshes_on_new_counts_and_labels_unverified_frames(self):
        f = market()
        f["stage"] = "线索购买"
        f["result"]["distribution"] = dict(start=1500000, step=500000, counts=[2, 6, 2])
        self.send(("row", f), ("status", "记录中 · 第 3 轮 · 线索购买"), ("ready", True))
        chart = self.w.page.findChild(ValueDistribution)
        self.assertEqual(chart.counts, [2, 6, 2])
        self.assertNotIn("上次估价分布", self.text())
        self.send(("ready", False))
        self.assertIn("上次估价分布", self.text())
        self.assertIs(self.w.page.findChild(ValueDistribution), chart)
        fresh = deepcopy(f)
        fresh["result"]["distribution"]["counts"] = [1, 7, 2]
        self.send(("row", fresh), ("ready", True))
        self.assertEqual(self.w.page.findChild(ValueDistribution).counts, [1, 7, 2])
        self.assertNotIn("上次估价分布", self.text())
        self.send(("game", "2"))
        self.assertIsNone(self.w.page.findChild(ValueDistribution))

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

    def test_public_cards_change_independently_while_payment_and_rush_stay_paused(self):
        page = self.w.page
        first = dict(slot=1, id=8205, gain=13000, score=7800, estimate=True)
        second = dict(slot=2, id=14001, gain=10000, score=7800, cost=2200)
        preview = dict(match_id="one", turn=3, cards=[second, first], order=[2, 1], initial=False)
        card = page.clues
        rect = card.geometry()
        self.send(("ready", False), ("public_preview", preview))
        self.assertEqual(self.w.timer.interval(), 150)
        self.assertIn("2 号  ›  1 号", page.advice.text())
        self.assertIn("≈+7,800", self.text())
        self.assertNotIn("5,200", self.text())
        self.assertEqual([row[0].text() for row in card.rows], ["1 号", "2 号", "3 号"])
        self.assertEqual([row[0].property("tone") for row in card.rows], ["muted"] * 3)
        self.assertEqual([row[2]._tone for row in card.rows], ["blue", "good", "muted"])
        self.assertEqual([pick.text() for pick in card.picks], ["", "首选", ""])
        self.assertNotIn("测试购卡建议", self.text())
        self.assertNotIn("+56,789", self.text())
        self.assertIn("上次数学上限", self.text())
        updated = dict(preview, cards=[first, dict(second, cost=4400, score=5600)], order=[1, 2])
        self.send(("public_preview", updated))
        self.assertEqual(card.rows[0][0].text(), "1 号")
        self.assertEqual(card.rows[1][2].text(), "+5,600")
        self.assertEqual([pick.text() for pick in card.picks], ["首选", "", ""])
        self.assertIn("1 号  ›  2 号", page.advice.text())
        self.assertIs(self.w.page.clues, card)
        self.assertEqual(rect, card.geometry())
        self.w.toggle_compact()
        self.send()
        self.assertIn("1 号  ›  2 号", self.text())
        self.send(("public_preview", None))
        self.assertNotIn("参考顺序", self.text())
        leading = dict(slot=2, id=14001, leading=True)
        self.send(("public_preview", dict(preview, cards=[leading], order=[])))
        self.assertIn("2 号暂时领先", self.text())
        self.assertNotIn("参考顺序", self.text())
        self.send(("public_preview", dict(preview, match_id="previous")))
        self.assertNotIn("参考顺序", self.text())
        self.send(("public_preview", dict(preview, turn=2)))
        self.assertNotIn("参考顺序", self.text())
        self.send(("public_preview", preview), ("status","出价过低，请核对"))
        self.assertEqual(self.w.timer.interval(), 100)
        self.assertNotIn("参考顺序", self.text())

    def test_public_bursts_paint_only_the_latest_prices_and_keep_rows_fixed(self):
        page, clues = self.w.page, self.w.page.clues
        a = dict(slot=1, id=8205, gain=13000, score=10400, cost=2600)
        b = dict(slot=2, id=14001, gain=10000, score=7800, cost=2200)
        first = dict(match_id="one", turn=3, cards=[a, b], order=[1, 2], initial=False)
        self.send(("public_preview", first))
        widgets = [w for row in clues.rows for w in row] + clues.picks
        positions = [w.geometry() for w in widgets]
        tiles = [(w.text(), w._tone) for w in (*page.estimate[:2], *page.cap[:2])]
        last = dict(first, cards=[b, dict(a, cost=10400, score=2600)], order=[2, 1])
        with patch.object(clues, "refresh", wraps=clues.refresh) as paint:
            self.send(("ready", False), ("public_preview", dict(first, cards=[b], order=[2])),
                      ("public_preview", first), ("public_preview", last))
            paint.assert_called_once()
        self.assertEqual([w.geometry() for w in widgets], positions)
        self.assertEqual([row[2].text() for row in clues.rows], ["+2,600", "+7,800", "—"])
        self.assertEqual([pick.text() for pick in clues.picks], ["", "首选", ""])
        self.assertEqual([(w.text(), w._tone) for w in (*page.estimate[:2], *page.cap[:2])], tiles)
        order = page.advice.text()
        self.send(("ready", True), ("public_preview", last), ("rush", HINT), ("advice", "竞价核验"))
        self.assertEqual(page.advice.text(), order)
        self.assertNotIn("+56,789", self.text())
        self.send(("ready", False), ("public_preview", dict(first, cards=[b], order=[2])))
        self.assertNotIn("+56,789", self.text())
        self.assertNotIn("10,400", clues.rows[0][3].toolTip())
        self.assertEqual(clues.rows[1][2].text(), "+7,800")
        self.assertEqual([w.geometry() for w in widgets], positions)
        self.send(("ready", True), ("public_preview", last), ("rush", HINT))
        self.assertNotIn("+56,789", self.text())
        self.send()
        self.assertIn("+56,789", self.text())

    def test_no_positive_public_choice_does_not_flip_header_or_hide_warnings(self):
        for compact in (False, True):
            if compact:
                self.w.toggle_compact()
            option = dict(slot=3, id=8001, gain=1000, score=-400, cost=1400)
            p = dict(match_id="one", turn=3, cards=[option], order=[], initial=False)
            self.send(("row", market()), ("public_preview", p), ("advice", "无正分线索"))
            page = self.w.page
            self.assertEqual(page.advice.text(), "当前暂无推荐的公共线索")
            self.assertIn("无正分线索", page.info.text())
            self.send(("ready", False), ("public_preview", p))
            self.assertEqual(page.advice.text(), "当前暂无推荐的公共线索")
            self.assertNotIn("无正分线索", page.info.text())
            warned = market()
            warned["result"]["warnings"] = ["请核对线索"]
            self.send(("row", warned), ("public_preview", p))
            self.assertIn("请核对线索", page.advice.text())
            self.assertEqual(page.info.text(), "当前暂无推荐的公共线索")

    def test_moving_public_auction_can_open_before_first_stable_quote(self):
        self.send(("row", dict(market(), stage="公共线索")), ("status","记录中 · 第 3 轮 · 公共线索"))
        self.assertIsNone(self.w.page.clues)
        option = dict(slot=1, id=8205, gain=12000, score=6800, estimate=True)
        preview = dict(match_id="one", turn=3, cards=[option], order=[1], initial=True)
        self.send(("ready", False), ("status", STATUS), ("public_preview", preview))
        clues = self.w.page.clues
        self.assertIn("按上次盘面", self.text())
        self.assertIn("≈+6,800", self.text())
        self.assertFalse(self.w.is_current())
        self.send(("public_preview", None))
        self.assertIs(self.w.page.clues, clues)
        self.assertNotIn("≈+6,800", self.text())
        self.send(("row", market()), ("ready", True))
        self.assertIs(self.w.page.clues, clues)
        self.assertNotIn("按上次盘面", self.text())

    def test_opening_order_before_first_snapshot_and_during_skill_reveal(self):
        for compact in (False, True):
            if compact:
                self.w.toggle_compact()
            status = "第 1 轮 · 线索购买 · 正在核实盘面"
            self.send(("game", "2"), ("status", status),
                      ("opening", "开局初排  3 号  ·  未计盘面"))
            self.assertIn("开局初排  3 号", self.text())
            self.assertIsNone(self.w.snap)
            self.assertEqual(self.w.timer.interval(), 40)
            row = snap()
            row["state"]["round"] = 1
            row["result"]["warnings"] = []
            self.send(("row", row), ("status", "估价中 · 第 1 轮 · 线索购买"),
                      ("opening", "参考顺序  2 号  ·  盘面复核中"), ("advice", "等待技能揭示"))
            self.assertIn("参考顺序  2 号", self.text())
            self.assertIn("等待技能揭示", self.text())
            self.assertNotIn("开局初排", self.text())
            self.send(("opening", ""), ("advice", "购买 2 号"))
            self.assertIn("购买 2 号", self.text())
            self.assertNotIn("参考顺序", self.text())
            self.send(("game", "3"))
            self.assertNotIn("购买 2 号", self.text())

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
