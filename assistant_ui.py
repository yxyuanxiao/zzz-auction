"""Unified Windows launcher for estimates, screen reading, collection and play."""
from collections import deque
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import subprocess
import sys

from PySide6.QtCore import Qt, QTimer, QSize, QLockFile, QDir
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QFrame, QMessageBox, QSizeGrip, QVBoxLayout,
                               QWidget)

from auction.metadata import LOG
from auction.bidding import selected_quantile
from auction.rush import VERDICTS
from panel_form import Preferences
from panel_history import recent_matches
from panel_runner import Runner
from panel_settings import FLOWS, Settings, load_settings, save_settings
from panel_views import Views, bid_cap_label, bid_mode_summary, bid_summary, money, public_bid_summary
from panel_widgets import DARK, LIGHT, Page, box, button, icon, label, line, row, style


class Handle(QFrame):
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.window().windowHandle().startSystemMove()


class Assistant(QWidget, Views):
    def __init__(self, log=LOG, runner=None):
        super().__init__()
        self.log = Path(log)
        self.path = self.log.with_name("panel_settings.json")
        self.notice = self.invalid = self.disk_error = ""
        try:
            self.settings = load_settings(self.path)
        except ValueError as exc:
            self.settings = Settings()
            self.notice = str(exc)
        self.runner = runner or Runner()
        self.busy = self.stopping = self.closing = self.dirty = False
        self.save_timer = QTimer(self, singleShot=True, interval=400)
        self.save_timer.timeout.connect(self.flush)
        self.messages = deque(maxlen=150)
        self.matches = []
        self.replay = self.page = self.last_game = None
        self.tab = 0
        self.failure = False
        self.reset_view()
        self.manual_process = None
        self.setWindowTitle("拍卖助手  ·  数学估价")
        self.setObjectName("shell")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint | Qt.WindowMinimizeButtonHint)
        self.setWindowFlag(Qt.WindowStaysOnTopHint, self.settings.topmost)
        self.setWindowOpacity(self.settings.opacity / 100)
        self.setMinimumSize(414, 490)
        self.setMaximumWidth(620)
        desktop = self.screen().availableGeometry()
        self.resize(464, min(906, desktop.height()-32))
        self.small = False
        self.full_size = self.size()
        self.move(desktop.left()+18, desktop.top()+max(0,(desktop.height()-self.height())//2))
        self.layout_main = QVBoxLayout(self)
        self.layout_main.setContentsMargins(1,1,1,1)
        self.layout_main.setSpacing(0)
        self.header()
        self.layout_main.addWidget(line())
        self.body = QVBoxLayout()
        self.layout_main.addLayout(self.body, 1)
        foot, self.bottom = box("bar", 11, 5)
        self.layout_main.addWidget(foot)
        self.theme()
        self.reload_latest()
        self.render()
        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self.poll)
        self.timer.start()
        self.f8 = QShortcut(QKeySequence("F8"), self)
        self.f8.activated.connect(self.stop)

    def reset_view(self):
        self.snap = self.end = self.live_rush = None
        self.status = self.advice = self.decision = self.game = ""

    def header(self):
        h = Handle()
        head = QVBoxLayout(h)
        head.setContentsMargins(13, 9, 10, 4)
        self.logo = label("", "#ffffff")
        self.logo.setFixedSize(31, 31)
        self.logo.setAlignment(Qt.AlignCenter)
        self.logo.setStyleSheet("background:#c68413;border-radius:9px")
        self.logo.setPixmap(icon("layers","#ffffff",21).pixmap(QSize(21,21)))
        self.wordmark = label("拍卖助手", "#222")
        self.mode_text = label("数学估价", "#888")
        tools = row(self.logo, self.wordmark, self.mode_text, None, gap=7)
        self.tools = []
        for name, action, hint in (
            ("moon", self.toggle_dark, "切换浅色 / 深色"),
            ("pin", self.toggle_pin, "切换窗口置顶"),
            ("log", lambda: self.go(3), "查看本次运行日志"),
            ("shrink", self.toggle_compact, "精简对局 / 展开完整面板"),
            ("min", self.showMinimized, "最小化"),
            ("close", self.close, "关闭助手并停止运行"),
        ):
            b = button("", action, "tool")
            b.setFixedSize(32, 32)
            b.setToolTip(hint)
            b.setAccessibleName(hint)
            self.tools.append((name, b))
            tools.addWidget(b)
        self.tools[1][1].setCheckable(True)
        head.addLayout(tools)
        self.layout_main.addWidget(h)
        self.tabs = []
        bar = row(gap=6)
        bar.setContentsMargins(12, 0, 12, 0)
        for i, title in enumerate(("对局", "战绩", "设置")):
            b = button("  " + title, lambda j=i: self.go(j), "nav")
            b.setCheckable(True)
            self.tabs.append(b)
            bar.addWidget(b, 1)
        self.layout_main.addLayout(bar)

    def theme(self):
        self.c = DARK if self.settings.dark else LIGHT
        self.setStyleSheet(style(self.c))
        self.wordmark.setStyleSheet(f"font-size:16px;font-weight:700;color:{self.c['ink']}")
        self.mode_text.setStyleSheet(f"font-size:12px;color:{self.c['muted']}")
        self.setWindowIcon(icon("layers", self.c["accent"], 32))
        for name, b in self.tools:
            if name == "moon" and self.settings.dark:
                name = "sun"
            on = name == "pin" and self.settings.topmost
            b.setChecked(on)
            b.setIcon(icon(name, self.c["accent" if on else "muted"]))

    def toggle_dark(self):
        if not self.invalid:
            self.update_settings(replace(self.settings, dark=not self.settings.dark))
            self.theme()
            self.render(keep_scroll=True)

    def toggle_pin(self):
        if self.invalid:
            self.tools[1][1].setChecked(self.settings.topmost)
            return
        self.update_settings(replace(self.settings, topmost=not self.settings.topmost))
        self.setWindowFlag(Qt.WindowStaysOnTopHint, self.settings.topmost)
        self.show()
        self.theme()
        self.fit_window()

    def toggle_compact(self):
        if self.invalid:
            return
        self.update_settings(replace(self.settings, compact=not self.small))
        self.go(0)

    def fit_window(self):
        small = self.settings.compact and self.tab == 0
        self.tools[3][1].setIcon(icon("expand" if small else "shrink", self.c["accent"]))
        if small == self.small:
            return
        self.small = small
        self.mode_text.setHidden(small)
        self.tools[2][1].setHidden(small)
        if small:
            self.full_size = self.size()
            self.setMinimumSize(352, 300)
            self.resize(358, 468)
        else:
            self.setMinimumSize(414, 490)
            self.resize(self.full_size)
        screen = self.screen().availableGeometry()
        self.move(max(screen.left(), min(self.x(), screen.right()-self.width()+1)),
                  max(screen.top(), min(self.y(), screen.bottom()-self.height()+1)))

    def update_settings(self, value):
        if self.settings.record != value.record:
            self.last_game = None
        self.settings = value
        self.setWindowOpacity(value.opacity / 100)
        self.dirty = True
        self.notice = ""
        self.save_timer.start()
        self.footer()

    def flush(self):
        if self.invalid:
            return False
        if self.dirty:
            self.save_timer.stop()
            try:
                save_settings(self.path, self.settings)
            except (ValueError, OSError) as exc:
                self.disk_error = f"无法保存设置，请检查本地目录权限。{exc}"
            else:
                self.dirty = False
                self.disk_error = ""
            self.footer()
        return not self.disk_error

    def reload_latest(self):
        if not self.settings.record:
            return
        try:
            self.last_game = next(iter(recent_matches(self.log, 1)), None)
        except OSError as exc:
            self.notice = f"无法读取上局记录。{exc}"

    def go(self, index):
        if not self.flush():
            self.nav()
            return
        self.tab = index
        self.replay = None
        if index == 1:
            self.refresh_archive()
            return
        if index == 0 and not self.busy and not self.snap:
            self.reload_latest()
        self.render()

    def refresh_archive(self):
        try:
            self.matches = recent_matches(self.log)
        except OSError as exc:
            self.matches = []
            self.notice = f"无法读取战绩。{exc}"
        self.render()

    def review(self, game):
        self.tab = 1
        self.replay = game
        self.frame_index = len(game["snapshots"])-1
        self.render()

    def back(self):
        self.replay = None
        self.refresh_archive()

    def change_frame(self, index):
        self.frame_index = index
        self.render(keep_scroll=True)

    def nav(self):
        for i, b in enumerate(self.tabs):
            active = i == (0 if self.tab == 3 else self.tab)
            b.setChecked(active)
            b.setIcon(icon(("live","stats","settings")[i], self.c["accent" if active else "muted"]))

    def render(self, keep_scroll=False):
        self.fit_window()
        self.nav()
        old = self.page
        y = old.verticalScrollBar().value() if keep_scroll and old else 0
        try:
            if self.tab == 2:
                self.page = Preferences(self)
            elif self.tab == 1:
                self.page = self.replay_page() if self.replay else self.archive_page()
            elif self.tab == 3:
                self.page = self.log_page()
            else:
                self.page = self.live_page()
        except (TypeError, ValueError, KeyError, AttributeError, IndexError, OverflowError) as exc:
            self.page = Page()
            self.page.stack.addWidget(self.text(f"当前记录缺少可显示的字段，请检查运行日志。{exc}", "bad"))
        if old:
            self.body.removeWidget(old)
            old.hide()
            old.deleteLater()
        self.body.addWidget(self.page)
        if y:
            QTimer.singleShot(0, self.page, lambda: self.page.verticalScrollBar().setValue(y))
        self.footer()

    def footer(self):
        if self.bottom.count():
            old = self.bottom.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        root, stack = box(gap=6)
        self.bottom.addWidget(root)
        s = self.settings
        error = self.invalid or self.disk_error or self.notice
        if error:
            stack.addWidget(self.text(error, "bad", 12))
        mode = "自动操作" if s.play else "手动操作"
        games = f"{s.games} 局" if s.games else "不限局数"
        if s.play:
            risk = FLOWS[s.flow][0]
            if s.flow != 1:
                risk += "  ·  入场 " + ("5 万" if s.room == "新贵场" else "10 万") + "/局"
            if s.flow == 2:
                risk += "  ·  转币不可撤销"
            stack.addWidget(self.text(risk, "bad" if s.flow == 2 else "accent", 12, True))
        text, labels = box(gap=2)
        labels.addWidget(self.text(f"{mode}   ·   {'采集开' if s.record else '采集关'}", bold=True))
        hint = f"{s.room}  ·  {games}  ·  F8 停止"
        if self.tab == 2 and not error:
            hint = ("正在保存…" if self.dirty else "设置已保存" if self.path.exists() else "使用默认设置") + "  ·  " + hint
        labels.addWidget(self.tip(hint))
        if self.busy:
            b = button("正在停止…" if self.stopping else " 停止  F8", self.stop, "halt", "stop", self.c["bad"])
            b.setDisabled(self.stopping)
        else:
            b = button(" 启动自动操作" if s.play else " 开始读屏", self.start, "start", "play", self.c["button"])
            b.setDisabled(bool(self.invalid))
        b.setFixedSize(145, 43)
        self.run_button = b
        grip = QSizeGrip(self)
        grip.setFixedSize(12, 12)
        stack.addLayout(row((text, 1), b, grip, gap=4))

    def configuration(self, page):
        s = self.settings
        stack = page.card(self.title("本局配置"), button("调整设置", lambda: self.go(2), glyph="settings", color=self.c["muted"]))
        price = "3,000" if s.room == "新贵场" else "6,000"
        stack.addLayout(row(self.tip("个人线索预算"), None,
                            self.text(f"{money(s.clue_budget)} / 局   ·   {price} / 张", bold=True, wrap=False)))
        choice = "暂停" if s.low_sample_bid == "pause" else s.low_sample_bid.upper()
        stack.addLayout(row(self.tip("终拍策略"), None,
                            self.text(f"常规 {s.normal_bid.upper()}   ·   低样本 {choice}", bold=True, wrap=False)))
        stack.addLayout(row(self.badge("AI 预测  Beta", "blue", "sky"),
                            self.tip("隐藏件数与价值、对手报价、估价可信度")))
        if s.play:
            stack.addLayout(row(self.tip("公共线索上限"), None, self.text(public_bid_summary(s), bold=True, wrap=False)))
            stack.addLayout(row(self.tip("终拍上限"), None,
                                self.text(f"{money(s.max_bid)} / 局" if s.max_bid else "关闭", bold=True)))
            if s.max_bid:
                stack.addLayout(row(self.tip("出价方式"), None, self.text(bid_mode_summary(s), bold=True, wrap=False)))
            stack.addWidget(self.tip("自动点击可能花费竞拍硬币。请保持游戏前台，面板不要遮挡点击区域。", "accent"))
        else:
            stack.addWidget(self.tip("手动模式只给建议，不点击。"
                                     + ("结算时请将鼠标移出棋盘。" if s.record else "本次读数仅在内存显示。")))

    def live_page(self):
        page = Page()
        s = self.settings
        stage = "待启动"
        if self.busy:
            stage = "正在停止" if self.stopping else f"第 {self.game} 局" if self.game else "正在启动"
        elif self.status:
            stage = "运行中断" if self.failure else "已结束"
        tag = self.badge(stage, "good", "mild") if self.busy and not self.stopping else self.badge(stage)
        stack = page.card(self.badge(stage, "bad", "warn") if self.failure else tag,
                          self.tip(f"叶瞬光   /   {s.room}"))
        if self.status:
            stack.addWidget(self.text(self.status, "bad" if self.failure else "ink", 14 if self.small else 16, True))
        elif self.busy:
            stack.addWidget(self.title("等待核验游戏画面"))
        else:
            stack.addWidget(self.text("准备好后，启动自动操作" if s.play else "准备好后，点击「开始读屏」", "ink", 19, True))
            stack.addWidget(self.text("请在选场页选好叶瞬光和场次，启动后切回游戏。" if s.play and s.flow != 1
                                      else "选好叶瞬光后手动匹配。进入对局，估价与线索推荐会自动更新。", "muted"))
        current = (self.snap and self.busy and not self.end and not self.stopping
                   and self.snap.get("stage") and self.snap["stage"] in self.status
                   and f"第 {self.snap['state'].get('round')} 轮" in self.status)
        if self.small:
            if self.end and self.snap:
                stack.addWidget(self.title("结算箱值   " + money(self.end.get("actual"))))
                stack.addWidget(self.text(bid_summary(self.end.get("confirmed_bid"))))
                stack.addWidget(self.text("本局净收益   " + money(self.end.get("net"), True)))
            elif current:
                result = self.snap["result"]
                quantile = selected_quantile(result)
                paused = [] if quantile else result.get("warnings") or []
                cap = "暂停付款" if paused else money(result.get("bid_cap"))
                stack.addWidget(line())
                stack.addLayout(row(self.tip("箱值 P50"), None, self.text(money(result.get("median")), "ink", 18, True, False)))
                title = bid_cap_label(result, quantile)
                stack.addLayout(row(self.text(title, "muted", 12, wrap=False), None,
                                    self.text(cap, "bad" if paused else "accent" if quantile else "good", 17, True, False)))
                if s.play and s.max_bid and self.snap.get("stage") == "最终拍卖":
                    stack.addWidget(self.tip(bid_mode_summary(s), "blue"))
                elif s.play and self.snap.get("stage") == "线索拍卖":
                    stack.addWidget(self.tip("公共线索竞价  " + public_bid_summary(s), "blue"))
                if self.live_rush:
                    hint = self.live_rush
                    verdict = VERDICTS.get(hint["decision"], "待核实")
                    color = "good" if hint["decision"] == "consider" else "blue"
                    detail = ("比等待 " + money(hint["delta"], True) if "rush_dividend" in hint
                              else "费用 " + money(hint.get("fee")))
                    stack.addWidget(self.text(f"AI 抢拍  ·  {verdict}    {detail}", color, 13, True))
                    stack.addWidget(self.tip(hint["reason"]))
                if paused:
                    stack.addWidget(self.tip(str(paused[0]), "bad"))
                elif self.advice or self.decision:
                    stack.addWidget(self.text(self.advice or self.decision, "accent", 13, True))
                self.interval_lines(stack, result, compact=True)
                self.compact_beta(stack, result.get("beta"))
            elif not self.busy and s.play:
                stack.addWidget(self.tip(f"个人线索 {money(s.clue_budget)} / 局"))
                stack.addWidget(self.tip("公共线索竞价  " + public_bid_summary(s)))
                stack.addWidget(self.tip(f"终拍上限 {money(s.max_bid)} / 局"))
                if s.max_bid:
                    stack.addWidget(self.tip(bid_mode_summary(s), "blue"))
            elif self.busy and not self.stopping:
                stack.addWidget(self.tip("自动操作需保持游戏前台。" if s.play else "手动模式仅提供建议。"))
            return page
        if self.busy and not self.stopping:
            if not self.snap:
                stack.addWidget(self.tip("请切回游戏并保持前台，F8 停止。" if s.play else "可切换窗口，游戏请勿最小化。"))
            if self.advice and current:
                stack.addWidget(self.text(("核验  " if s.play else "建议  ") + self.advice, "accent", 14, True))
            if self.decision and current and (not self.advice or self.advice not in self.decision):
                stack.addWidget(self.tip("最近操作记录  " + self.decision, "muted"))
        if self.end and self.snap:
            self.settlement(page, self.end, self.snap, self.end.get("confirmed_bids", ()))
        if self.snap:
            if not current:
                page.stack.addWidget(self.tip("上次拍前快照  ·  非实时建议"))
            self.snapshot(page, self.snap, not current, self.live_rush if current else None)
            if self.end:
                self.final_board(page, self.end)
        if not self.busy or not self.snap:
            self.configuration(page)
        tools = row()
        for name, glyph, action in (("手填估价", "edit", self.open_manual), ("运行日志", "log", lambda: self.go(3))):
            b = button(" " + name, action, "segment", glyph, self.c["muted"])
            b.setDisabled(self.busy and glyph == "edit")
            tools.addWidget(b, 1)
        page.stack.addLayout(tools)
        if not self.busy and not self.snap and self.last_game:
            self.recent_card(page, self.last_game)
        elif not self.snap:
            stack = page.card(self.title("怎样看懂估价"))
            for title, note in (("整箱估价", "取模拟价值的中位数，P10 到 P90 表示模拟结果的中间八成。"),
                                ("实战校准", "有足够对局时，根据历史误差扩展模拟区间，仅供参考。"),
                                ("线索优先级", "按减少的估价误差扣除成本排序，跳过重复线索。"),
                                ("上限为 0", "模拟估值完全相同、排布无法核实或扣费后低于起拍价时，建议暂不出价。")):
                stack.addLayout(row(self.text(title, "blue", 13, True, False), (self.text(note), 1)))
        return page

    def log_page(self):
        page = Page()
        page.stack.addLayout(row(button("返回对局", lambda: self.go(0), glyph="back", color=self.c["muted"]),
                                  None, self.tip("最近 150 条  ·  新消息在前")))
        stack = page.card(self.title("运行日志"))
        if not self.messages:
            stack.addWidget(self.tip("启动读屏后，这里会显示核验、建议和停止原因。"))
        for timestamp, text in reversed(self.messages):
            stack.addLayout(row(self.tip(timestamp), (self.text(text), 1)))
        return page

    def open_manual(self):
        if self.busy:
            return
        if self.manual_process is not None and self.manual_process.poll() is None:
            self.notice = "手填估价窗口已打开。"
            self.footer()
            return
        exe = Path(sys.executable).with_name("pythonw.exe")
        try:
            self.manual_process = subprocess.Popen([str(exe if exe.exists() else sys.executable),
                                                   "-X", "utf8", str(Path(__file__).with_name("panel.py")), "--manual"])
        except OSError as exc:
            self.notice = f"无法打开手填工具。{exc}"
            self.footer()

    def start(self):
        if self.busy or self.runner.running or not self.flush():
            return
        self.notice = ""
        self.reset_view()
        self.failure = False
        self.status = "正在加载读屏组件"
        self.tab = 0
        self.replay = None
        self.matches.clear()
        self.last_game = None
        self.messages.clear()
        try:
            self.runner.start(self.settings.to_args())
            self.busy = True
        except (RuntimeError, OSError, ValueError) as exc:
            self.status = str(exc)
            self.failure = True
        self.render()

    def stop(self):
        if self.busy and not self.stopping:
            self.runner.stop()
            self.stopping = True
            self.status = "停止中，正在释放窗口并完成收尾"
            self.render()

    def poll(self):
        events = self.runner.poll()
        if not events:
            return
        reset = False
        for kind, value in events:
            if kind == "game":
                self.reset_view()
                self.game = value
                reset = True
            elif kind == "status":
                if not self.stopping:
                    self.status = value
            elif kind == "row":
                event = value.get("event")
                if event == "snapshot":
                    old = self.snap or {}
                    if (value.get("match_id"), value.get("stage"), value["state"].get("round")) != (
                            old.get("match_id"),old.get("stage"),old.get("state",{}).get("round")):
                        self.decision = self.advice = ""
                        reset = True
                    self.snap, self.end = value, None
                elif event == "settlement":
                    if self.snap and value.get("match_id") == self.snap.get("match_id"):
                        self.end = value
                        self.advice = self.decision = ""
                        reset = True
            elif kind == "decision":
                self.decision = value
            elif kind == "rush":
                self.live_rush = value
            elif kind == "advice":
                self.advice = value
            elif kind == "error":
                self.failure = True
            elif kind == "done":
                self.busy = self.stopping = False
                self.status = value
                self.tab = 0
                reset = True
            if kind in ("log", "decision", "error", "done") and value:
                if not self.messages or self.messages[-1][1] != value:
                    self.messages.append((datetime.now().strftime("%H:%M:%S"), value))
        if self.closing and not self.runner.running:
            self.close()
        elif self.tab in (0,3) or not self.busy:
            self.render(keep_scroll=not reset)
        else:
            self.footer()

    def closeEvent(self, event):
        if self.runner.running:
            self.closing = True
            self.stop()
            event.ignore()
            return
        self.flush()
        self.timer.stop()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI", 10))
    lock = QLockFile(QDir.tempPath() + "/zzz-auction-panel.lock")
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        QMessageBox.information(None, "拍卖助手", "助手已打开或无法取得窗口锁，请检查任务栏。")
        return
    window = Assistant()
    window.show()
    try:
        app.exec()
    finally:
        window.runner.stop()
        lock.unlock()


if __name__ == "__main__":
    main()
