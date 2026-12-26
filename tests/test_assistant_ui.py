"""Exercise the unified window offscreen, with a fake runner and a private log."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QLabel

from ui.window import Assistant
from ui.board import Board
from ui.settings import Settings, load_settings, save_settings


class LauncherTests(unittest.TestCase):
    def test_single_desktop_launcher(self):
        root = Path(__file__).resolve().parents[1]
        launchers = [p for p in root.glob("*.cmd") if "panel.py" in p.read_text(encoding="utf8")]
        self.assertEqual([p.name for p in launchers], ["启动拍卖助手.cmd"])
        script = launchers[0].read_text(encoding="utf8")
        self.assertIn(r'"%~dp0.venv\Scripts\pythonw.exe" -X utf8 "%~dp0panel.py"', script)

    def test_entrypoint_owns_event_loop_and_releases_lock(self):
        root = Path(__file__).resolve().parents[1]
        executable = Path(sys.executable).with_name("pythonw.exe")
        code = """
import runpy, sys
from pathlib import Path
from PySide6.QtCore import QTimer
import ui.window as ui
folder = Path(sys.argv[1])
sys.stderr = (folder/'start.log').open('w', encoding='utf8')
class TestDir:
    @staticmethod
    def tempPath():
        return str(folder)
ui.QDir = TestDir
class TestWindow(ui.Assistant):
    def __init__(self):
        super().__init__(folder/'matches.jsonl')
    def show(self):
        super().show()
        assert not self.runner.running
        assert (folder/'zzz-auction-panel.lock').exists()
        self.go(1)
        self.go(2)
        self.go(0)
        QTimer.singleShot(50, self.close)
    def closeEvent(self, event):
        super().closeEvent(event)
        (folder/'closed').touch()
ui.Assistant = TestWindow
sys.argv = ['panel.py']
runpy.run_path('panel.py', run_name='__main__')
"""
        with TemporaryDirectory() as tmp:
            result = subprocess.run([str(executable if executable.exists() else sys.executable),
                                     "-X", "utf8", "-c", code, tmp], cwd=root, timeout=20,
                                    env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))
            folder = Path(tmp)
            self.assertEqual(result.returncode, 0, (folder/"start.log").read_text(encoding="utf8"))
            self.assertTrue((folder/"closed").exists())
            self.assertFalse((folder/"zzz-auction-panel.lock").exists())
            self.assertFalse((folder/"matches.jsonl").exists())


class FakeRunner:
    def __init__(self):
        self.starts, self.pending = [], []
        self.running = False
        self.stops = 0

    def start(self, args):
        self.starts.append(args)
        self.running = True

    def stop(self):
        self.stops += 1

    def poll(self):
        events, self.pending = self.pending, []
        return events


def snap():
    return dict(source="screen", event="snapshot", match_id="one", stage="线索购买",
                ts="2026-12-12T10:00:00", state=dict(round=3, room=50000, spent=9000),
                offers=[dict(id=8002, slot=2)],
                result=dict(mean=2310000, median=2300000, low=1900000, high=2500000,
                            bid_cap=0, effective_samples=38, warnings=["有效样本不足"],
                            ranking=[dict(id=8002, cost=3000, gain=3500, score=500),
                                     dict(id=8301, redundant=True, reason="已知总价", score=-3000)]))


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name)/"matches.jsonl"
        self.path = self.log.with_name("panel_settings.json")
        self.runner = FakeRunner()

    def open(self):
        self.w = Assistant(self.log, self.runner)
        self.w.show()
        self.app.processEvents()
        self.addCleanup(self.w.close)
        self.addCleanup(setattr, self.runner, "running", False)
        return self.w

    def display(self):
        self.app.processEvents()
        return "\n".join(x.text() for x in self.w.page.findChildren(QLabel))

    def send(self, *events):
        self.runner.pending.extend(events)
        self.w.poll()

    def test_agent_picker_visible_in_both_views_and_locked_during_run(self):
        from auction.metadata import AGENTS
        w = self.open()
        for tab in (0, 2):
            w.go(tab)
            picker = w.page.findChild(QComboBox)
            self.assertEqual(picker.accessibleName(), "代理人")
            self.assertEqual(picker.currentData(), "叶瞬光")
            self.assertEqual({picker.itemData(i) for i in range(picker.count())}, set(AGENTS))
            self.assertEqual([picker.itemData(i) for i in range(picker.count())
                              if picker.model().item(i).isEnabled()], ["叶瞬光"])
            self.assertIn("品类揭示", self.display())
            QTest.keyClick(picker, Qt.Key_Down)
            self.assertEqual(picker.currentData(), "叶瞬光")
        w.page.fields["games"].setText("2")
        w.start()
        self.assertEqual(self.runner.starts[0].agent, "叶瞬光")
        self.assertEqual(json.loads(self.path.read_bytes())["agent"], "叶瞬光")
        self.assertFalse(w.page.findChild(QComboBox).isEnabled())
        w.go(2)
        self.assertFalse(w.page.fields["agent"].isEnabled())

    def test_persist_full_form_and_never_start_on_open(self):
        w = self.open()
        w.tabs[2].click()
        fields = w.page.fields
        fields["play"].click()
        fields["record"].click()
        fields["room"].button(1).click()
        fields["flow"].button(2).click()
        for key, val in dict(games="0", max_bid="4,000,000", public_bid_cap="5,000",
                             clue_budget="24,000").items():
            fields[key].setText(val)
        w.page.slider.setValue(85)
        w.toggle_dark()
        w.toggle_pin()
        w.close()
        w = self.open()
        expected = Settings(True, False, "富豪场", 0, 24000, 4000000, 5000, 2, False, 85, True)
        self.assertEqual(load_settings(self.path), expected)
        self.assertEqual(w.settings, expected)
        self.assertEqual(self.runner.starts, [])
        self.assertIn("4,000,000", self.display())
        w.run_button.click()
        self.assertEqual(self.runner.starts, [expected.to_args()])
        self.assertFalse(self.log.exists())
        w.go(2)
        self.assertFalse(w.page.fields["play"].isEnabled())
        self.assertFalse(w.page.fields["games"].isEnabled())
        w.run_button.click()
        self.assertEqual(self.runner.stops, 1)
        self.assertTrue(w.stopping)
        self.runner.running = False
        self.send(("done","已停止"))
        self.assertFalse(w.busy)

    def test_invalid_numbers_block_start_and_leave_saved_settings(self):
        save_settings(self.path, Settings(games=4))
        w = self.open()
        w.go(2)
        field = w.page.fields["games"]
        field.setText("1000")
        self.assertIn("运行局数", w.invalid)
        w.run_button.click()
        self.assertFalse(self.runner.starts)
        self.assertEqual(load_settings(self.path).games, 4)
        field.setText("0")
        self.assertFalse(w.invalid)
        QTest.mouseClick(w.run_button, Qt.LeftButton)
        self.assertEqual(self.runner.starts[0].games, 0)
        self.assertEqual(load_settings(self.path).games, 0)

    def test_bid_mode_timer_persist_and_lock_during_play(self):
        w = self.open()
        w.go(2)
        fields = w.page.fields
        step, minimum = fields["final_bid_mode"].buttons()
        timer = fields["minimum_bid_seconds"]
        stop = fields["final_stop_seconds"]
        self.assertTrue(step.isChecked())
        self.assertFalse(minimum.isEnabled())
        self.assertFalse(timer.isEnabled())
        self.assertFalse(stop.isEnabled())
        fields["play"].click()
        fields["max_bid"].setText("4,000,000")
        self.assertTrue(minimum.isEnabled())
        self.assertFalse(timer.isEnabled())
        self.assertTrue(stop.isEnabled())
        stop.setText("2")
        minimum.click()
        self.assertTrue(timer.isEnabled())
        self.assertTrue(stop.isEnabled())
        self.assertFalse(w.page.mode_risk.isHidden())
        self.assertIn("直接提交", w.page.mode_risk.text())
        timer.setText("6")
        fields["play"].click()
        self.assertFalse(timer.isEnabled())
        self.assertFalse(stop.isEnabled())
        self.assertEqual(w.settings.to_args().max_bid, 0)
        self.assertEqual((w.settings.final_bid_mode, w.settings.minimum_bid_seconds), ("minimum", 6))
        self.assertEqual(w.settings.final_stop_seconds, 2)
        fields["play"].click()
        self.assertTrue(timer.isEnabled())
        timer.clear()
        self.assertIn("最低出价", w.invalid)
        self.assertFalse(w.run_button.isEnabled())
        step.click()
        self.assertFalse(w.invalid)
        self.assertEqual(timer.text(), "6")
        self.assertFalse(timer.isEnabled())
        self.assertTrue(w.page.mode_risk.isHidden())
        minimum.click()
        w.close()
        w = self.open()
        expected = Settings(play=True, max_bid=4_000_000, final_bid_mode="minimum", minimum_bid_seconds=6,
                            final_stop_seconds=2)
        self.assertEqual(load_settings(self.path), expected)
        self.assertIn("优先最低出价  ·  剩余 6 秒起，低于 2 秒停", self.display())
        w.start()
        self.assertEqual(self.runner.starts, [expected.to_args()])
        w.go(2)
        self.assertFalse(w.page.fields["minimum_bid_seconds"].isEnabled())
        self.assertFalse(w.page.fields["final_stop_seconds"].isEnabled())
        self.assertFalse(any(b.isEnabled() for b in w.page.fields["final_bid_mode"].buttons()))

    def test_timer_conflict_does_not_block_switching_to_manual_or_step(self):
        save_settings(self.path, Settings(play=True, max_bid=4_000_000, final_stop_seconds=10))
        w = self.open()
        self.assertIn("逐档加价  ·  低于 10 秒停", self.display())
        w.go(2)
        fields = w.page.fields
        step, minimum = fields["final_bid_mode"].buttons()
        minimum.click()
        self.assertIn("停止出价", w.invalid)
        self.assertFalse(w.run_button.isEnabled())
        fields["play"].click()
        self.assertFalse(w.invalid)
        self.assertTrue(step.isChecked())
        self.assertFalse(w.settings.play)
        fields["play"].click()
        minimum.click()
        fields["minimum_bid_seconds"].setText("10")
        self.assertFalse(w.invalid)
        fields["final_stop_seconds"].setText("11")
        self.assertIn("停止出价", w.invalid)
        step.click()
        self.assertFalse(w.invalid)
        self.assertEqual(w.settings.final_stop_seconds, 11)
        fields["final_stop_seconds"].clear()
        self.assertFalse(w.run_button.isEnabled())
        fields["play"].click()
        self.assertFalse(w.invalid)
        self.assertEqual(fields["final_stop_seconds"].text(), "11")
        self.assertTrue(w.run_button.isEnabled())
        w.start()
        self.assertEqual(self.runner.starts[0].max_bid, 0)

    def test_final_mode_visible_only_for_active_auction_and_current_preferences(self):
        save_settings(self.path, Settings(play=True, max_bid=4_000_000, final_bid_mode="minimum"))
        frame = snap()
        frame.update(stage="最终拍卖", final=dict(highest=2250000, step=250000, preview=2000000, left=3))
        frame["state"]["round"] = 5
        frame["result"].update(warnings=[], bid_cap=3000000)
        self.log.write_text(json.dumps(frame)+"\n", encoding="utf8")
        w = self.open()
        w.go(1)
        w.review(w.matches[0])
        self.assertNotIn("优先最低出价", self.display())
        w.start()
        self.send(("game", "1"), ("row", frame), ("status", "记录中 · 第 5 轮 · 最终拍卖"))
        self.assertIn("优先最低出价  ·  剩余 8 秒起", self.display())
        self.assertIn("下一档 2,500,000 在上限内", self.display())
        w.toggle_compact()
        self.assertIn("优先最低出价  ·  剩余 8 秒起", self.display())

    def test_normal_bid_selector_is_saved_independently_and_locks_during_play(self):
        w = self.open()
        w.go(2)
        fields = w.page.fields
        choices = fields["normal_bid"]
        self.assertEqual([b.text() for b in choices.buttons()], ["P25", "P37.5", "P50"])
        self.assertEqual(choices.checkedButton().text(), "P25")
        choices.button(2).click()
        self.assertEqual((w.settings.normal_bid, w.settings.low_sample_bid), ("p50", "p50"))
        self.assertEqual(w.settings.to_args().max_bid, 0)
        fields["low_sample_bid"].button(1).click()
        choices.button(1).click()
        fields["play"].click()
        fields["max_bid"].setText("4,000,000")
        w.close()
        w = self.open()
        expected = Settings(play=True, max_bid=4_000_000, normal_bid="p37.5", low_sample_bid="p10")
        self.assertEqual(load_settings(self.path), expected)
        self.assertIn("常规 P37.5   ·   低样本 P10", self.display())
        w.start()
        self.assertEqual(self.runner.starts, [expected.to_args()])
        w.go(2)
        self.assertFalse(any(b.isEnabled() for b in w.page.fields["normal_bid"].buttons()))

    def test_cap_uses_snapshot_quantile_in_live_compact_and_archive(self):
        save_settings(self.path, Settings(normal_bid="p37.5"))
        frame = snap()
        frame.update(stage="最终拍卖", final=dict(highest=2000000, step=250000, preview=2000000, left=3))
        frame["state"]["round"] = 5
        frame["result"].update(warnings=[], p25=1950000, bid_cap=1750000)
        self.log.write_text(json.dumps(frame)+"\n", encoding="utf8")
        w = self.open()
        w.go(1)
        w.review(w.matches[0])
        self.assertIn("数学上限  ·  P25", self.display())
        self.assertIn("常规上限取 P25（1,950,000 币）", self.display())
        w.start()
        frame["result"].update(normal_bid="p37.5", p37_5=2130000, bid_cap=2000000)
        self.send(("game", "1"), ("row", frame), ("status", "记录中 · 第 5 轮 · 最终拍卖"))
        values = self.display()
        self.assertIn("数学上限  ·  P37.5", values)
        self.assertIn("常规上限取 P37.5（2,130,000 币）", values)
        self.assertIn("下一档 2,250,000 超过上限 2,000,000", values)
        self.assertIn("整箱估价  ·  P50", values)
        w.toggle_compact()
        self.assertIn("数学上限  ·  P37.5", self.display())
        self.assertIn("2,300,000", self.display())

    def test_calibration_shows_both_intervals_without_changing_forecast_or_bid(self):
        frame = snap()
        frame["result"].update(warnings=[], p25=1950000, bid_cap=1750000,
                               calibrated_interval=dict(low=1650000, high=2750000, margin=250000, matches=47))
        saved = json.dumps(frame)
        self.log.write_text(saved+"\n", encoding="utf8")
        w = self.open()
        w.go(1)
        w.review(w.matches[0])
        for phrase in ("校准 165.0 – 275.0 万", "实战校准区间", "1,650,000  –  2,750,000",
                       "模拟 P10 – P90", "1,900,000  –  2,500,000", "参考 47 局", "250,000 币",
                       "不改变出价上限", "常规上限取 P25（1,950,000 币）"):
            self.assertIn(phrase, self.display())
        w.start()
        self.send(("game", "1"), ("row", frame), ("status", "记录中 · 第 3 轮 · 线索购买"))
        self.assertIn("实战校准区间", self.display())
        w.toggle_compact()
        for phrase in ("实战校准 · 47 局", "1,650,000  –  2,750,000", "1,900,000  –  2,500,000",
                       "2,300,000", "1,750,000"):
            self.assertIn(phrase, self.display())
        self.assertEqual(frame["result"], json.loads(saved)["result"])
        self.send(("game", "2"), ("row", snap()), ("status", "记录中 · 第 3 轮 · 线索购买"))
        self.assertNotIn("实战校准", self.display())
        self.assertIn("1,900,000  –  2,500,000", self.display())

    def test_missing_or_invalid_calibration_falls_back_to_simulation_except_locked_price(self):
        frame = snap()
        self.log.write_text(json.dumps(frame)+"\n", encoding="utf8")
        w = self.open()
        w.go(1)
        w.review(w.matches[0])
        self.assertIn("模拟 190.0 – 250.0 万", self.display())
        self.assertNotIn("实战校准", self.display())
        w.start()
        for invalid in (None, [], dict(low=0, high=4000000),
                        dict(low=2100000, high=2200000, margin=0, matches=55),
                        dict(low=0, high=4000000, margin=2000000, matches=False)):
            frame = snap()
            frame["result"]["calibrated_interval"] = invalid
            self.send(("row", frame), ("status", "记录中 · 第 3 轮 · 线索购买"))
            self.assertNotIn("实战校准", self.display())
            self.assertIn("模拟 190.0 – 250.0 万", self.display())
        frame = snap()
        frame["result"].update(mode="算术锁价", low=2300000, high=2300000, mean=2300000, warnings=[],
                               calibrated_interval=dict(low=2000000, high=2600000, margin=300000, matches=55))
        self.send(("row", frame))
        self.assertNotIn("实战校准", self.display())
        self.assertIn("算术锁价", self.display())
        self.assertNotIn("模拟 P10", self.display())

    def test_public_stop_can_change_without_affecting_final_or_manual_mode(self):
        w = self.open()
        w.go(2)
        fields = w.page.fields
        public = fields["public_stop_seconds"]
        self.assertFalse(public.isEnabled())
        self.assertNotIn("预留一档", self.display())
        self.assertIn("同时涨价可能超限", self.display())
        fields["play"].click()
        fields["public_bid_cap"].setText("5,000")
        fields["final_stop_seconds"].setText("6")
        public.setText("2")
        self.assertEqual((w.settings.public_stop_seconds, w.settings.final_stop_seconds), (2, 6))
        public.clear()
        self.assertIn("公共线索", w.invalid)
        self.assertFalse(w.run_button.isEnabled())
        fields["play"].click()
        self.assertFalse(w.invalid)
        self.assertFalse(public.isEnabled())
        self.assertEqual(public.text(), "2")
        self.assertEqual(w.settings.to_args().public_bid_cap, 0)
        fields["play"].click()
        w.go(0)
        self.assertEqual(load_settings(self.path).public_stop_seconds, 2)
        self.assertIn("5,000 / 张  ·  低于 2 秒停", self.display())
        w.start()
        self.assertEqual(self.runner.starts[0].public_stop_seconds, 2)
        self.assertEqual(self.runner.starts[0].final_stop_seconds, 6)
        frame = dict(snap(), stage="线索拍卖")
        self.send(("game", "1"), ("row", frame), ("status", "记录中 · 第 3 轮 · 线索拍卖"))
        self.assertIn("公共线索竞价  5,000 / 张  ·  低于 2 秒停", self.display())
        w.toggle_compact()
        self.assertIn("公共线索竞价  5,000 / 张  ·  低于 2 秒停", self.display())
        w.go(2)
        self.assertFalse(w.page.fields["public_stop_seconds"].isEnabled())

    def test_bad_config_falls_back_without_auto_clicking(self):
        self.path.write_text('{"play":"yes"}', encoding="utf8")
        w = self.open()
        self.assertIn("无法读取", w.notice)
        self.assertFalse(w.settings.play)
        self.assertFalse(self.runner.starts)

    def test_manual_live_advice_without_writing_or_reading_an_archive(self):
        save_settings(self.path, Settings(record=False, games=0))
        with patch("ui.window.recent_matches", side_effect=AssertionError("unexpected read")):
            w = self.open()
            w.start()
            self.send(("game","1"), ("row",snap()), ("status","估价中 · 第 3 轮 · 线索购买"),
                      ("advice","等待核实购买按钮和剩余次数"))
            values = self.display()
            for token in ("2,300,000", "38，低于 40", "线索优先级", "2 号", "等待核实购买", "已知总价"):
                self.assertIn(token, values)
            self.send(("status","等待拍卖界面"))
            self.assertNotIn("线索优先级", self.display())
            self.assertNotIn("等待核实购买", self.display())
            self.send(("game","2"))
            self.assertNotIn("2,300,000", self.display())
            self.assertFalse(self.log.exists())

    def test_beta_cards_use_only_the_forecast_that_was_available_then(self):
        row = snap()
        row["result"]["beta"] = dict(
            hidden_count=dict(estimate=13, base=15, support=14),
            hidden_value=dict(estimate=891000, base=992000, support=14),
            opponent=dict(rival_bid=2462000, pressure=.61, support=38),
            confidence=dict(rate=.45, support=14, error=.28))
        end = dict(row, event="settlement", actual=2210000, result={})
        self.log.write_text("".join(json.dumps(x)+"\n" for x in (row, end)), encoding="utf8")
        w = self.open()
        w.go(1)
        w.review(w.matches[0])
        for phrase in ("拍前 AI 预测", "Beta", "13 件", "891,000", "2,462,000", "61%", "45%"):
            self.assertIn(phrase, self.display())
        self.assertNotIn("分项合计", self.display())
        self.assertNotIn("992,000", self.display())
        self.assertTrue(any("数学初估 992,000" in x.toolTip() for x in w.page.findChildren(QLabel)))
        w.start()
        self.send(("game", "1"), ("row", row), ("status", "记录中 · 第 3 轮 · 线索购买"))
        self.assertIn("估价可信度", self.display())
        w.toggle_compact()
        for phrase in ("AI Beta", "13 件", "891,000", "2,462,000", "45%"):
            self.assertIn(phrase, self.display())
        self.send(("game", "2"), ("row", snap()), ("status", "记录中 · 第 3 轮 · 线索购买"))
        self.assertNotIn("891,000", self.display())

    def test_multitask_cnn_on_live_compact_and_replay(self):
        row = snap()
        row["result"]["beta"] = dict(
            hidden_count=dict(base=16, estimate=14, support=36, before_cnn=15),
            hidden_value=dict(estimate=948500, base=969500, support=33),
            breakdown=dict(priced_count=2, priced_value=170000, unpriced_count=4,
                           unpriced_value=54000, total=1172500, locked=False),
            opponent={}, confidence={},
            board_cnn=dict(cells=32, empty=12, A=4, S=2, Z=0, p_z=.21, p_high=.12,
                           threshold=2000000, used=["count", "cells", "A", "p_high"]))
        self.log.write_text(json.dumps(row)+"\n", encoding="utf8")
        w = self.open()
        w.go(1)
        w.review(w.matches[0])
        self.assertIn("隐藏 32 格", self.display())
        w.start()
        self.send(("game", "1"), ("row", row), ("status", "记录中"))
        for token in ("整箱 P50 已含隐藏价值", "已见 · 已定价", "170,000", "已见 · 未定价",
                      "≈ 54,000", "预计 14 件", "≈ 948,500", "分项合计", "≈ 1,172,500",
                      "A 4  S 2  Z 0", "空余 12 格", "至少 1 件隐藏 Z", "21%", "≥ 200 万", "12%"):
            self.assertIn(token, self.display())
        self.assertNotIn("CNN", self.display())
        self.assertNotIn("数学 16 件", self.display())
        self.assertTrue(any("CNN 校正前 15 件" in x.toolTip() for x in w.page.findChildren(QLabel)))
        w.toggle_compact()
        self.assertIn("隐藏 32 格", self.display())
        self.assertIn("1,172,500", self.display())
        self.assertIn("无需加到 P50", self.display())
        self.send(("game", "2"), ("row", snap()), ("status", "新局"))
        self.assertNotIn("隐藏 32 格", self.display())
        self.assertNotIn("1,172,500", self.display())

    def test_beta_uses_price_scenario_only_when_forecast_is_missing(self):
        row = snap()
        row["state"]["round"] = 5
        row["stage"] = "最终拍卖"
        row["result"].update(warnings=[], bid_cap=1750000)
        row["result"]["beta"] = dict(
            hidden_count=dict(estimate=12), hidden_value=dict(estimate=710000, math_warning=True),
            opponent=dict(rival_bid=None, rival_floor=3500000, at_quote=dict(net=168000, high_net=-60000)),
            confidence=dict(rate=.5, support=23, pool_support=58),
            terminal=dict(estimate=2500000, last_round=2, consistent=24, support=35, direction="低估"))
        w = self.open()
        w.start()
        self.send(("game", "1"), ("row", row), ("status", "第 5 轮 · 最终拍卖"))
        for phrase in ("终拍整箱参考 2,500,000", "≥ 3,500,000", "按现价落拍", "+168,000", "-60,000"):
            self.assertIn(phrase, self.display())
        w.toggle_compact()
        self.assertIn("≥ 3,500,000", self.display())
        self.assertIn("终拍整箱参考 2,500,000", self.display())

    def test_rush_full_compact_and_history_do_not_reuse_stale_advice(self):
        hint = dict(decision="consider", fee=100000, cap=2000000, rate=.21, scope="phase",
                    reason="抢拍优势通过复核", rival_bid=1512000, delta=56000)
        row = dict(snap(), rush=hint)
        row["result"].update(warnings=[], bid_cap=2000000)
        end = dict(row, event="settlement", actual=2210000)
        self.log.write_text("".join(json.dumps(x)+"\n" for x in (row, end)), encoding="utf8")
        w = self.open()
        w.go(1)
        w.review(w.matches[0])
        self.assertIn("AI 抢拍回顾", self.display())
        w.start()
        self.send(("game", "1"), ("row", row), ("status", "记录中 · 第 3 轮 · 线索购买"),
                  ("rush", hint))
        for token in ("AI 抢拍建议", "21%", "1,512,000", "+56,000", "不会自动抢拍"):
            self.assertIn(token, self.display())
        w.toggle_compact()
        self.assertIn("可考虑抢拍", self.display())
        self.send(("rush", None))
        self.assertNotIn("可考虑抢拍", self.display())
        w.toggle_compact()
        self.assertNotIn("AI 抢拍建议", self.display())
        self.send(("rush", hint), ("status", "有人抢拍，暂停点击"))
        self.assertNotIn("可考虑抢拍", self.display())
        self.send(("game", "2"))
        self.assertIsNone(w.live_rush)

    def test_rush_dividend_sensitivity_is_visible_without_changing_the_advice(self):
        from auction.rush import advice
        from tests.test_rush import example
        s, r, f = example(1900000, turn=4)
        r.update(high=2200000, warnings=[])
        hint = advice(s, r, f)
        row = dict(snap(), state=s, result=r, stage=f["stage"], rush=hint)
        w = self.open()
        w.start()
        self.send(("game", "1"), ("row", row), ("status", "第 4 轮 · 公共线索"), ("rush", hint))
        for token in ("抢拍预计净收益", "等待预计净收益", "含分红", "多加一档",
                      "靠分红回本", "仅作试算", "先不抢"):
            self.assertIn(token, self.display())
        w.toggle_compact()
        self.assertIn("比等待", self.display())

    def test_replay_not_mixed_with_new_session(self):
        end = dict(snap(), event="settlement", actual=2210000, net=-35000, won=False)
        self.log.write_text("".join(json.dumps(x)+"\n" for x in (snap(), end)),encoding="utf8")
        w = self.open()
        self.assertIn("上局回顾", self.display())
        w.go(1)
        self.assertIn("-35,000", self.display())
        w.review(w.matches[0])
        self.assertIn("历史线索评分", self.display())
        self.assertIn("2,210,000", self.display())
        w.start()
        self.assertIsNone(w.snap)
        self.assertNotIn("2,210,000", self.display())

    def test_legacy_bid_visible_despite_partial_settlement_animation(self):
        row = dict(snap(), stage="最终拍卖", confirmed_bid=2500000,
                   final=dict(highest=2750000, step=250000, left=1))
        row["state"].update(round=5, known={"min_cells": 91},
                            items=[dict(x=x, y=8, w=1, h=1) for x in (1, 2)])
        last = dict(row, confirmed_bid=None)
        board = dict(items=[dict(x=1, y=1, w=1, h=1)], occupied_cells=1, status="complete",
                     grid=[[0] * 12 for _ in range(10)])
        board["grid"][0][0] = 1
        end = dict(last, event="settlement", actual=196400, settlement_board=board)
        first = dict(row, confirmed_bid=1500000)
        self.log.write_text("".join(json.dumps(x)+"\n" for x in (first, row, last, end)), encoding="utf8")
        w = self.open()
        for page in ("上局回顾", "对局历史", "本局结算"):
            if page == "对局历史":
                w.go(1)
            elif page == "本局结算":
                w.review(w.matches[0])
            values = self.display()
            for token in (page, "本人最高确认出价  2,500,000", "箱值未核实", "结算棋盘"):
                self.assertIn(token, values)
            self.assertNotIn("196,400", values)
        self.assertIn("空白处表示未知", values)
        self.assertIn("已确认的本人报价  1,500,000 · 2,500,000", values)
        self.assertNotIn("轮廓完整", values)
        self.assertFalse(w.page.findChildren(Board)[-1].empty)

    def test_live_settlement_shows_highest_confirmed_bid(self):
        w = self.open()
        w.start()
        end = dict(snap(), event="settlement", actual=2210000, confirmed_bid=1750000)
        self.send(("game", "1"), ("row", snap()), ("row", end))
        self.assertIn("本人最高确认出价  1,750,000", self.display())
        self.assertIn("2,210,000", self.display())

    def test_compact_preserves_live_view_and_returns_to_full_size_for_settings(self):
        w = self.open()
        width = w.width()
        w.toggle_compact()
        self.assertLess(w.width(), width)
        w.go(2)
        self.assertEqual(w.width(), width)
        self.assertTrue(load_settings(self.path).compact)
        w.start()
        self.send(("game", "1"), ("row", snap()), ("status", "记录中 · 第 3 轮 · 线索购买"))
        self.assertTrue(w.small)
        self.assertIn("2,300,000", self.display())
        self.assertIn("暂停付款", self.display())
        w.toggle_compact()
        self.assertFalse(w.small)
        self.assertIn("线索优先级", self.display())
        self.assertEqual(len(self.runner.starts), 1)

    def test_low_sample_final_displays_cap_and_distinguishes_next_step(self):
        from auction.bidding import SAMPLE_WARNING
        w = self.open()
        w.start()
        frame = snap()
        frame.update(stage="最终拍卖", confirmed_bid=2000000,
                     final=dict(highest=2250000,step=250000,preview=2000000,left=3))
        frame["state"]["round"] = 5
        frame["result"].update(normal_bid="p37.5", low_sample_bid="p50", bid_cap=2000000, warnings=[SAMPLE_WARNING],
                               low_sample_caps=dict(p10=1750000, p25=2000000, p50=2000000))
        self.send(("game", "1"), ("row", frame), ("status", "记录中 · 第 5 轮 · 最终拍卖"))
        self.assertIn("低样本上限  ·  P50", self.display())
        self.assertNotIn("常规上限取", self.display())
        self.assertIn("下一档 2,500,000 超过上限 2,000,000", self.display())
        self.assertIn("本人已报  2,000,000", self.display())
        self.assertIn("剩余次数  3", self.display())
        self.assertNotIn("暂停付款", self.display())
        w.toggle_compact()
        self.assertIn("低样本上限  ·  P50", self.display())
        self.assertNotIn("暂停付款", self.display())

    def test_close_requests_stop_and_waits_for_cleanup(self):
        w = self.open()
        w.start()
        w.close()
        self.assertTrue(w.isVisible())
        self.assertEqual(self.runner.stops, 1)
        self.runner.running = False
        self.send(("done","已停止"))
        self.assertFalse(w.isVisible())
