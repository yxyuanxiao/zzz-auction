"""Persistent widgets for a running auction. History stays on the snapshot view."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout

from auction.bidding import selected_quantile
from auction.receipts import verified_bid
from auction.rush import PHASES
from auction.tail_signal import note as tail_note
from panel_history import calibrated_interval
from panel_live_clues import LiveClues, public_hint
from panel_live_rush import LiveRush
from panel_views import (bid_cap_label, bid_mode_summary, estimate_band, final_hint, money,
                         percent, public_bid_summary, rival_figure, terminal_note, warning_lines)
from panel_widgets import CardGroup, LiveLabel, Page, box, line, row


def _field(ui, stack, **style):
    label = LiveLabel(ui, **style)
    stack.addWidget(label)
    return label


class FinalReadout(CardGroup):
    def __init__(self, ui):
        super().__init__()
        stack = self.card(ui.title("终拍读数"), ui.tip("以游戏实时画面为准"))
        stack.setSpacing(6)
        if ui.settings.play and ui.settings.max_bid:
            stack.addWidget(ui.text(bid_mode_summary(ui.settings), "blue", bold=True, wrap=False))
        self.quote = _field(ui, stack, size=15, bold=True)
        self.own = _field(ui, stack)
        self.hint = _field(ui, stack, size=12, lines=2)
        self.basis = _field(ui, stack, size=12, color="muted")

    def refresh(self, ui, current):
        snap = ui.snap
        f = (snap.get("final") or {}) if current else {}
        checking = current and not ui.reading_ready
        prefix = "上次" if checking else ""
        self.quote.set_value(f"{prefix}最高价  {money(f.get('highest'))}      预览价  {money(f.get('preview'))}",
                             "muted" if checking else "ink")
        price = verified_bid(snap) if current else None
        own_label = "上次本人报价" if checking else "本人已报"
        self.own.set_value(f"{own_label}  {money(price) if price else '未读到'}      剩余次数  {money(f.get('left'))}",
                           "muted" if checking else "ink")
        hint = final_hint(snap, ui.settings) if current and ui.reading_ready else None
        self.hint.set_value(*(hint or ("等待读取并核实最新报价", "muted")))
        caps = snap["result"].get("low_sample_caps")
        if caps:
            self.basis.set_value("扣费后  " + "   ".join(f"{k.upper()} {money(v)}" for k,v in caps.items()))
        else:
            self.basis.set_value("局内累计投入  " + money(snap["state"].get("spent")) + " 币")


class Forecast(CardGroup):
    def __init__(self, ui):
        super().__init__()
        stack = self.card(ui.title("AI 预测"), ui.badge("Beta  ·  仅供参考", "blue", "sky"))
        stack.setSpacing(5)
        self.fields = []
        for i in range(4):
            if i == 2:
                stack.addWidget(line())
            name = ui.text("", wrap=False)
            name.setFixedWidth(92)
            note = LiveLabel(ui, size=12, color="muted")
            value = LiveLabel(ui, size=15, bold=True, align=Qt.AlignRight)
            stack.addLayout(row(name, (note, 3), (value, 2)))
            self.fields.append((name, note, value))
        self.terminal = _field(ui, stack, size=12, color="blue", bold=True)
        self.notes = _field(ui, stack, lines=2, size=12, color="muted")

    def refresh(self, ui, beta):
        entries, notes = ui.beta_info(beta)
        for (name, note, amount), (title, text, figure, tooltip) in zip(self.fields, entries):
            name.setText(title)
            name.setToolTip(tooltip)
            note.set_value(text, tooltip=tooltip)
            amount.set_value(figure, "muted" if figure == "—" else "blue", tooltip)
        ref = terminal_note(beta.get("terminal"))
        self.terminal.setVisible(bool(ref))
        self.terminal.set_value(ref)
        self.notes.set_value(" ".join(text for text, _ in notes) or "仅供参考，不参与出价。")


class LivePage(Page):
    """Hold the viewport, controls and readouts for the duration of one game."""
    def __init__(self, ui):
        super().__init__()
        self.small = ui.small
        self.match_id = ui.snap.get("match_id")
        self._estimate_key = self._board_key = self._forecast_key = None
        self._last_snap = self._current = self._hint = self._preview = None
        self._phase = None
        self.rush = self.clues = self.final = None
        stage = f"第 {ui.game} 局" if ui.game else "对局中"
        badge = ui.badge(stage, "good", "mild")
        if self.small:
            self.stack.setContentsMargins(8, 5, 7, 5)
            head = self.card()
            head.setContentsMargins(10, 8, 10, 8)
            head.setSpacing(3)
            self.status = LiveLabel(ui, size=13, bold=True)
            head.addLayout(row(badge, (self.status, 1)))
        else:
            head = self.card(badge, ui.tip(f"{ui.settings.agent}   /   {ui.settings.room}"))
            head.setSpacing(6)
            self.status = _field(ui, head, size=15, bold=True)
        self.advice = _field(ui, head, size=13, bold=True, lines=2, elide=Qt.ElideMiddle)
        self.info = _field(ui, head, size=12, color="muted", elide=Qt.ElideMiddle)
        self.tail = _field(ui, head, size=12, color="blue", bold=True, lines=2)
        if self.small:
            head.addWidget(line())
            for name in ("estimate", "cap"):
                caption = LiveLabel(ui, size=12, color="muted")
                figure = LiveLabel(ui, size=17, bold=True, align=Qt.AlignRight)
                head.addLayout(row((caption, 6), (figure, 5)))
                setattr(self, name, (caption, figure))
            self.phase_layout = head
            self.calibrated = _field(ui, head, size=12, color="blue")
            self.band = _field(ui, head, size=12, color="muted")
            self.hidden = _field(ui, head, size=12, color="blue", bold=True)
            self.rival = _field(ui, head, size=12, color="muted")
            self.terminal = _field(ui, head, size=12, color="blue")
        else:
            tiles = row(gap=9)
            for name in ("estimate", "cap"):
                card, stack = box("card", 12, 3)
                caption = _field(ui, stack, size=13, color="muted")
                figure = _field(ui, stack, size=21, bold=True)
                detail = _field(ui, stack, size=12, color="muted")
                tiles.addWidget(card, 1)
                setattr(self, name, (caption, figure, detail))
            self.stack.addLayout(tiles)
            self.phase_layout = self.stack
            self.forecast = Forecast(ui)
            self.stack.addWidget(self.forecast)
            self.basis, self.board = QVBoxLayout(), QVBoxLayout()
            self.stack.addLayout(self.basis)
            self.stack.addLayout(self.board)
            ui.live_tools(self)
        self.refresh(ui)

    def _set_phase(self, ui, phase):
        # Only verified phase transitions can change the card list. Never
        # switch layout because the reader is between two matching frames.
        if phase == self._phase:
            return
        self._phase = phase
        stage, turn = phase
        # Keep an expanded comparison open across the three clue phases.
        anchor = self.calibrated if self.small else self.forecast
        for name, enabled, factory in (
            ("final", not self.small and stage == "最终拍卖", FinalReadout),
            ("clues", not self.small and stage in ("线索购买", "线索拍卖"), LiveClues),
            ("rush", stage in PHASES and turn in (2, 3, 4), lambda ui: LiveRush(ui, compact=self.small)),
        ):
            widget = getattr(self, name)
            if enabled:
                if widget is None:
                    widget = factory(ui)
                    self.phase_layout.insertWidget(self.phase_layout.indexOf(anchor), widget)
                    setattr(self, name, widget)
                anchor = widget
            elif widget is not None:
                self.phase_layout.removeWidget(widget)
                widget.setParent(None)
                widget.deleteLater()
                setattr(self, name, None)

    def refresh(self, ui):
        snap = ui.snap
        phase = snap.get("stage"), snap["state"].get("round")
        current = ui.is_current()
        ready = current and ui.reading_ready
        preview = ui.public_preview
        if (preview and (preview["match_id"] != self.match_id or preview["turn"] != phase[1]
                         or "线索拍卖" not in ui.status or f"第 {phase[1]} 轮" not in ui.status)):
            preview = None
        # Stable card identities can arrive before the first stable prices.
        # Leave their space in place through brief interruptions.
        if preview or (not ready and self._phase == ("线索拍卖", phase[1]) and self._last_snap is snap):
            phase = "线索拍卖", phase[1]
        self._set_phase(ui, phase)
        result = snap["result"]
        quantile = selected_quantile(result)
        paused = bool(result.get("warnings") and not quantile)
        self._read_status(ui, current, paused, preview)
        hint_text = tail_note(snap) if ready else ""
        self.tail.setVisible(bool(hint_text))
        self.tail.set_value(hint_text, tooltip=hint_text + "。P75 是模拟箱值的第 75 百分位。仅在最后读到第 2 轮线索且高价模拟占比至少两成时显示该情景。")
        changed = self._last_snap is not snap or (current, ready) != self._current
        hint = ui.live_rush if ready and not ui.public_settling else None
        if self.rush and hint != self._hint:
            self.rush.refresh(hint)
        self._hint = hint
        if self.clues and (changed or self._preview != preview):
            self.clues.refresh(snap, ready, preview)
        self._preview = preview
        if not changed:
            return
        self._last_snap, self._current = snap, (current, ready)
        if self.final:
            self.final.refresh(ui, current)
        # A new card price doesn't change the most recently verified board.
        # Keep the two tiles labelled as references throughout the auction.
        public = current and phase[0] == "线索拍卖"
        estimate = "箱值 P50" if self.small else "整箱估价  ·  P50"
        limit_label = bid_cap_label(result, quantile)
        if public:
            limit_label = "上次" + limit_label
        self.estimate[0].set_value(estimate if ready and not public else "上次估价  ·  P50")
        self.estimate[1].set_value(money(result.get("median")), "ink" if ready or public else "muted")
        self.cap[0].set_value(limit_label if ready or public else "上次数学上限")
        cap = result.get("bid_cap")
        self.cap[1].set_value("暂停付款" if paused else "暂不出价" if cap == 0 else money(cap),
                              "bad" if paused and (ready or public) else "muted" if public or not ready
                              else "accent" if quantile else "good")
        beta = result.get("beta") or {}
        if self.small:
            self._compact_data(result, beta)
            return
        self.estimate[2].set_value(estimate_band(result))
        detail = "已扣入场费和局内投入"
        if ui.settings.play and current and not paused:
            limit = ui.settings.max_bid
            detail = f"终拍另限 {money(limit)}" if limit else "自动终拍已关闭"
        self.cap[2].set_value(detail)
        if self._forecast_key != beta:
            self.forecast.refresh(ui, beta)
            self._forecast_key = beta
        self._details(ui, snap, ready and not public)

    def _read_status(self, ui, current, paused, preview):
        result, settings = ui.snap["result"], ui.settings
        self.status.set_value(ui.status or "正在核实拍卖画面", "bad" if ui.failure else "ink")
        warnings = " / ".join(warning_lines(result))
        if not current and not preview:
            self.advice.set_value("上次拍前快照  ·  非实时建议", "muted")
            self.info.set_value("等待核实当前回合与拍卖界面", "muted")
            return
        # Keep the order on the same line through price checks. Only a
        # warning takes precedence over it.
        order = public_hint(preview)
        if current and ui.snap.get("stage") == "线索购买" and ui.snap["state"].get("round") == 1:
            order = ui.opening
        prefix = "核验  " if settings.play else "建议  "
        if warnings:
            self.advice.set_value(warnings, "bad" if paused else "accent")
        elif order:
            self.advice.set_value(order, "blue")
            order = ""
            if current and ui.reading_ready and ui.advice:
                self.info.set_value((prefix if preview else "") + ui.advice, "muted")
                return
        elif current and ui.reading_ready and ui.advice:
            self.advice.set_value(prefix + ui.advice, "accent")
        else:
            self.advice.set_value("正在核实最新拍卖信息", "muted")
        info = ""
        stage = "线索拍卖" if preview else ui.snap.get("stage")
        if self.small and settings.play:
            if stage == "最终拍卖" and settings.max_bid:
                info = bid_mode_summary(settings)
            elif stage == "线索拍卖":
                info = "公共线索竞价  " + public_bid_summary(settings)
        if order and (preview or self.small or not ui.reading_ready):
            self.info.set_value(order, "blue")
        elif info:
            self.info.set_value(info, "muted" if preview else "blue")
        elif warnings and ui.reading_ready and ui.advice:
            self.info.set_value(ui.advice, "muted")
        elif not preview and ui.decision and (not ui.advice or ui.advice not in ui.decision):
            self.info.set_value("最近操作记录  " + ui.decision, "muted")
        elif self.final:
            low = "暂停" if settings.low_sample_bid == "pause" else settings.low_sample_bid.upper()
            self.info.set_value(f"常规 {settings.normal_bid.upper()}   ·   低样本 {low}", "muted")
        else:
            self.info.set_value("局内累计投入  " + money(ui.snap["state"].get("spent")) + " 币", "muted")

    def _compact_data(self, r, beta):
        band = calibrated_interval(r)
        if band:
            self.calibrated.set_value(f"实战校准 · {band['matches']:,} 局     {money(band['low'])}  –  {money(band['high'])}", "blue")
        else:
            self.calibrated.set_value("平均估价   " + money(r.get("mean")), "muted")
        if r.get("mode") == "算术锁价":
            self.band.set_value("算术锁价")
        else:
            self.band.set_value(f"模拟 P10 – P90     {money(r.get('low'))}  –  {money(r.get('high'))}")
        count = money(beta.get("hidden_count", {}).get("estimate"))
        value = money(beta.get("hidden_value", {}).get("estimate"))
        rival = rival_figure(beta.get("opponent", {}))
        rate = percent(beta.get("confidence", {}).get("rate"))
        self.hidden.set_value(f"AI Beta   隐藏 {count} 件  ·  {value}")
        self.rival.set_value(f"对手最高价 {rival}   ·   误差 ≤ 20% 的概率 {rate}")
        ref = terminal_note(beta.get("terminal"))
        combined = (r.get("refined") or {}).get("median")
        notes = []
        if ref:
            notes.append("终拍整箱参考 " + money(beta["terminal"]["estimate"]))
        if combined is not None:
            notes.append("联合参考 " + money(combined))
        self.terminal.setVisible(bool(notes))
        self.terminal.set_value("   ".join(notes) + "  ·  不参与出价" if notes else "", tooltip=ref)

    def _details(self, ui, snap, current):
        # These sections can contain a large board and a user-expanded example.
        # A different price, timer, button or suggestion is not a new board.
        s, r = snap["state"], snap["result"]
        basis = (s.get("room"), s.get("spent"), *(r.get(k) for k in (
            "mode", "mean", "low", "high", "median", "p25", "p37_5", "calibrated_interval",
            "effective_samples", "candidates", "warnings", "normal_bid", "low_sample_bid", "bid_cap", "refined",
            "distribution")))
        if basis != self._estimate_key:
            self._replace(self.basis, ui.estimate_details, snap)
            self._estimate_key = basis
        summary = self.basis.itemAt(0).widget()
        summary.distribution_heading.setText("估价分布" if current else "上次估价分布")
        board = (s.get("items"), s.get("partial"), s.get("known"), s.get("group_facts"),
                 r.get("layout"), r.get("packing"), r.get("deductions"), r.get("engine"))
        if board != self._board_key:
            self._replace(self.board, ui.board_details, snap)
            self._board_key = board

    @staticmethod
    def _replace(layout, build, snap):
        group = CardGroup()
        old = layout.itemAt(0).widget() if layout.count() else None
        sample = getattr(old, "example", None)
        if sample is not None and not sample.isHidden():
            build(group, snap, expanded=True)
        else:
            build(group, snap)
        if old:
            layout.removeWidget(old)
            old.setParent(None)
            old.deleteLater()
        layout.addWidget(group)
