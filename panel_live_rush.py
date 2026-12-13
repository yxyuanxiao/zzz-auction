"""The rush readout keeps its geometry when a fresh screen revokes advice."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QSizePolicy, QVBoxLayout

from auction.rush import VERDICTS
from panel_widgets import LiveLabel, box, button, line, row


class LiveRush(QFrame):
    def __init__(self, ui, *, compact=False):
        super().__init__()
        self.compact = compact
        self.colors = ui.c
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        stack = QVBoxLayout(self)
        edge = 0 if compact else 14
        stack.setContentsMargins(edge, edge, edge, edge)
        stack.setSpacing(3 if compact else 7)
        self.title = ui.text("", "ink", 13 if compact else 15, True, False)
        self.verdict = ui.badge("待核实", "muted", "field")
        self.verdict.setAlignment(Qt.AlignCenter)
        fm = self.verdict.fontMetrics()
        self.verdict.setFixedWidth(max(fm.horizontalAdvance(v) for v in VERDICTS.values()) + 18)
        self.delta = LiveLabel(ui, bold=True, align=Qt.AlignRight)
        stack.addLayout(row(self.title, self.verdict, (self.delta, 1), gap=6))
        self.reason = LiveLabel(ui, size=12 if compact else 13, color="muted" if compact else "ink")
        stack.addWidget(self.reason)
        if not compact:
            self.setObjectName("card")
            self.fee = LiveLabel(ui, color="muted", size=12)
            self.cap = LiveLabel(ui, color="muted", size=12)
            self.toggle = button("展开试算", self._toggle)
            self.toggle.setCheckable(True)
            stack.addLayout(row((self.fee, 11), (self.cap, 15), self.toggle))
            self._build_details(ui)
            self.details.hide()
            stack.addWidget(self.details)
        self.refresh(None)

    def _toggle(self):
        opened = self.toggle.isChecked()
        self.details.setVisible(opened)
        self.toggle.setText("收起试算" if opened else "展开试算")

    def _build_details(self, ui):
        self.details, stack = box(gap=7)
        stack.addWidget(line())
        self.rate = LiveLabel(ui, size=12, color="muted")
        self.rival = LiveLabel(ui, size=12, color="muted", align=Qt.AlignRight)
        stack.addLayout(row((self.rate, 4), (self.rival, 6)))
        pair = row()
        self.earnings = {}
        for key, name in (("rush", "抢拍预计净收益"), ("wait", "等待预计净收益")):
            tile, layout = box("soft", 10, 4)
            layout.addWidget(ui.text(name, "muted", 12, wrap=False))
            amount = LiveLabel(ui, size=17, bold=True)
            dividend = LiveLabel(ui, size=12, color="muted")
            layout.addWidget(amount)
            layout.addWidget(dividend)
            self.earnings[key] = amount, dividend
            pair.addWidget(tile, 1)
        stack.addLayout(pair)
        self.figures = {}
        for key, title in (("conservative_delta", "按 P25 复算抢拍与等待的差额"),
                           ("recovery_rate", "抢拍后靠分红回本的概率"),
                           ("break_even_bid", "靠分红回本所需的对手报价"),
                           ("one_tick_delta", "假如落拍时对手多加一档"),
                           ("response_threshold", "回本并胜过等待所需的额外加价比例")):
            value = ui.text("", "blue", 13, True, False)
            self.figures[key] = value
            caption = LiveLabel(ui, size=12, color="muted")
            caption.set_value(title)
            stack.addLayout(row((caption, 1), value))
        stack.addWidget(ui.tip("按 P50 估算分红，回本门槛只计对手入场费。多加一档仅作试算，"
                               "不计入建议。收益为估算值，助手不会自动抢拍。"))

    def refresh(self, hint):
        from panel_views import money, percent

        hint = hint or {}
        decision = hint.get("decision")
        # Clear the entire calculation, including collapsed rows, on loss of
        # evidence. A pending read may still identify a fee or budget.
        calc = hint if decision in ("wait", "consider") else {}
        self.title.setText("AI 抢拍" if self.compact else "AI 抢拍建议" if calc else "AI 抢拍状态")
        self.verdict.setText(VERDICTS.get(decision, "待核实"))
        tone, fill = {"consider": ("good", "mild"), "wait": ("blue", "sky")}.get(decision, ("muted", "field"))
        css = (f"color:{self.colors[tone]};background:{self.colors[fill]};"
               "font-size:12px;font-weight:700;border-radius:6px;padding:3px 7px;")
        if self.verdict.styleSheet() != css:
            self.verdict.setStyleSheet(css)
        self.reason.set_value(hint.get("reason") or "正在核实抢拍条件")
        if self.compact and calc.get("delta") is None and hint.get("fee"):
            self.delta.set_value("抢拍费  " + money(hint["fee"]))
        else:
            self.delta.set_value("比等待  " + money(calc.get("delta"), True))
        if self.compact:
            return

        self.fee.set_value("抢拍费  " + money(hint.get("fee")))
        self.cap.set_value("抢后上限  " + money(hint.get("cap")))
        scope = "全场本轮提前率" if calc.get("scope") == "round" else "对手本轮抢拍率"
        self.rate.set_value(scope + "  " + percent(calc.get("rate")))
        self.rival.set_value("抢拍局对手均价  " + money(calc.get("rival_bid")))
        for key, (amount, dividend) in self.earnings.items():
            net = calc.get(key + "_net")
            tone = "muted" if net is None else "good" if net >= 0 else "bad"
            amount.set_value(money(net, True), tone)
            dividend.set_value("含分红期望  " + money(calc.get(key + "_dividend")))
        self.figures["conservative_delta"].setText(money(calc.get("conservative_delta"), True))
        self.figures["recovery_rate"].setText(percent(calc.get("recovery_rate")))
        self.figures["break_even_bid"].setText(money(calc.get("break_even_bid")))
        self.figures["one_tick_delta"].setText("比等待  " + money(calc.get("one_tick_delta"), True))
        self.figures["response_threshold"].setText(percent(calc.get("response_threshold")))
