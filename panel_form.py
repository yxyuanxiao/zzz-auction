"""Panel preferences. No changes are applied to a session already in flight."""
from dataclasses import asdict

from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import QButtonGroup, QComboBox, QLabel, QLineEdit, QSlider

from auction.bidding import (LOW_SAMPLE_BIDS, MAX_BID_SECONDS, MAX_PUBLIC_STOP_SECONDS, MIN_BID_SECONDS,
                             MIN_FINAL_STOP_SECONDS, MIN_PUBLIC_STOP_SECONDS, NORMAL_BIDS)
from auction.metadata import AGENTS, DATA, LIVE_AGENTS
from panel_settings import FLOWS, Settings
from panel_widgets import Page, Toggle, box, button, icon, line, row


AUTO_FIELDS = ("public_bid_cap", "public_stop_seconds", "max_bid", "final_stop_seconds")


def agent_picker(stack, ui):
    """Use the same catalogue and live capability checks on both pages."""
    picker = QComboBox()
    picker.setAccessibleName("代理人")
    picker.setCursor(Qt.PointingHandCursor)
    picker.setFixedWidth(184)
    arrow = QLabel(picker)
    arrow.setAttribute(Qt.WA_TransparentForMouseEvents)
    arrow.setPixmap(icon("down", ui.c["muted"], 16).pixmap(16, 16))
    arrow.setAlignment(Qt.AlignCenter)
    arrow.setFixedWidth(30)
    picker.setLayout(row(None, arrow))
    picker.setMaxVisibleItems(8)
    picker.setDisabled(ui.busy)
    for name in sorted(AGENTS, key=lambda a: a not in LIVE_AGENTS):
        enabled = name in LIVE_AGENTS
        picker.addItem(name if enabled else f"{name}  ·  暂未支持", name)
        if not enabled:
            picker.model().item(picker.count() - 1).setEnabled(False)
    picker.setCurrentIndex(picker.findData(ui.settings.agent))
    skills = {s["id"]: s for s in DATA["skills"]}
    badge = ui.badge("", "blue", "sky")
    hint = ui.tip("")
    stack.addLayout(row(ui.title("代理人"), badge, None, picker))
    stack.addWidget(hint)
    stack.addWidget(line())

    def refresh():
        name = picker.currentData()
        if name in LIVE_AGENTS:
            selected = skills[AGENTS[name]]
            badge.setText(selected["name"])
            hint.setText("前 3 轮各揭示一个不同品类的全部轮廓与品质。"
                         if name == "叶瞬光" else selected["effect"])
            hint.setToolTip(selected["effect"])

    refresh()
    picker.currentIndexChanged.connect(refresh)
    return picker


class Preferences(Page):
    def __init__(self, ui):
        super().__init__()
        self.ui = ui
        self.s = ui.settings
        self.fields = {}
        self.dynamic = []
        self.stack.addLayout(row(ui.title("运行设置"), None,
                                 ui.tip("运行中已锁定" if ui.busy else "修改后自动保存到本机")))
        stack = self.card()
        for key, title, sub in (
            ("play", "自动操作", "实验性点击，可能花费竞拍硬币"),
            ("record", "数据采集", "保存本机对局、结算棋盘并整理样本"),
        ):
            widget = Toggle(getattr(self.s, key), ui.c)
            widget.setAccessibleName(title)
            self.fields[key] = widget
            details, col = box(gap=2)
            col.addWidget(ui.title(title))
            col.addWidget(ui.tip(sub))
            stack.addLayout(row((details,1),widget))
            stack.addWidget(line())
        self.fields["agent"] = agent_picker(stack, ui)
        self.segments(stack, "room", (("新贵场", "新贵场   5 万"), ("富豪场", "富豪场   10 万")))
        self.number(stack, "games", "运行局数", "0 表示不限局数，F8 停止")
        stack = self.card(ui.title("出价与线索"), ui.tip("原始币数  ·  0 关闭对应付款"))
        self.number(stack, "clue_budget", "个人线索 · 每局总预算", "手动时用于判断可购买的线索")
        self.number(stack, "public_bid_cap", "公共线索 · 每张上限", "按下一口报价核对，同时涨价可能超限")
        self.number(stack, "public_stop_seconds", "公共线索 · 停止出价秒数",
                    f"可填 {MIN_PUBLIC_STOP_SECONDS}–{MAX_PUBLIC_STOP_SECONDS} 秒，等于仍可报，低于才停")
        self.number(stack, "max_bid", "终拍 · 每局出价上限", "被反超后跟价，受估价和余额约束")
        stack.addWidget(line())
        stack.addLayout(row(ui.text("终拍出价方式", bold=True), None, ui.tip("仅自动操作时生效")))
        self.segments(stack, "final_bid_mode", (("step", "逐档加价"), ("minimum", "优先最低出价")))
        self.dynamic.extend(self.fields["final_bid_mode"].buttons())
        self.number(stack, "minimum_bid_seconds", "最低出价 · 开始秒数",
                    f"可填 {MIN_BID_SECONDS}–{MAX_BID_SECONDS} 秒，仅优先最低出价时生效")
        self.number(stack, "final_stop_seconds", "终拍 · 停止出价秒数",
                    f"可填 {MIN_FINAL_STOP_SECONDS}–{MAX_BID_SECONDS} 秒，等于仍可报，低于才停")
        self.mode_info = ui.tip("")
        self.mode_risk = ui.tip("点击「最低出价」会直接提交，对手同时涨价可能超限。", "accent")
        stack.addWidget(self.mode_info)
        stack.addWidget(self.mode_risk)
        stack.addWidget(line())
        stack.addLayout(row(ui.text("常规终拍", bold=True), None, ui.tip("越靠左越保守")))
        self.segments(stack, "normal_bid", ((v, v.upper()) for v in NORMAL_BIDS))
        stack.addWidget(ui.tip("P37.5 取模拟箱值的第 37.5 百分位，P50 取中位数。各档均扣除入场费和局内投入。"))
        stack.addWidget(line())
        stack.addLayout(row(ui.text("低样本终拍", bold=True), None, ui.tip("越靠左越保守")))
        self.segments(stack, "low_sample_bid",
                      ((v, "暂停" if v == "pause" else v.upper()) for v in LOW_SAMPLE_BIDS))
        stack.addWidget(ui.tip("仅在有效样本不足、模拟估值有差异且无其他警告时生效。与常规终拍独立设置，扣费规则相同。"))
        stack = self.card(ui.title("自动对局流程"), ui.tip("入场费另计"))
        group = QButtonGroup(self)
        self.fields["flow"] = group
        for value, (title, desc) in FLOWS.items():
            b = button(title, lambda: None, "segment")
            b.setCheckable(True)
            b.setChecked(self.s.flow == value)
            group.addButton(b, value)
            self.dynamic.append(b)
            stack.addWidget(b)
            stack.addWidget(ui.tip(desc, "bad" if value == 2 else "muted"))
        stack = self.card(ui.title("窗口"), ui.tip("顶部图标可切换主题和置顶"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(65, 100)
        self.slider.setValue(self.s.opacity)
        self.slider.setAccessibleName("窗口不透明度")
        self.percent = ui.text(f"{self.s.opacity}%", bold=True, wrap=False)
        stack.addLayout(row(ui.text("不透明度"), (self.slider,1), self.percent))
        self.stack.addWidget(ui.tip("读屏支持简体中文原生客户端、16∶9 窗口或无边框模式，客户区至少 1280 × 720。自动操作需要游戏在前台。"))
        for field in self.fields.values():
            if isinstance(field, QButtonGroup):
                field.idClicked.connect(self.changed)
                for b in field.buttons():
                    b.setDisabled(ui.busy)
            elif isinstance(field, QComboBox):
                field.currentIndexChanged.connect(self.changed)
            elif isinstance(field, QLineEdit):
                field.setDisabled(ui.busy)
                field.textChanged.connect(self.changed)
            else:
                field.setDisabled(ui.busy)
                field.toggled.connect(self.changed)
        self.slider.valueChanged.connect(self.changed)
        self.availability()

    def segments(self, stack, key, choices):
        group = QButtonGroup(self)
        segment = row()
        for i, (value, caption) in enumerate(choices):
            b = button(caption, lambda: None, "segment")
            b.setProperty("choice", value)
            b.setCheckable(True)
            b.setChecked(getattr(self.s, key) == value)
            group.addButton(b, i)
            segment.addWidget(b, 1)
        self.fields[key] = group
        stack.addLayout(segment)

    def number(self, stack, key, title, hint):
        details, col = box(gap=1)
        col.addWidget(self.ui.text(title, bold=True))
        col.addWidget(self.ui.tip(hint))
        edit = QLineEdit(f"{getattr(self.s,key):,}")
        edit.setAccessibleName(title)
        edit.setAlignment(Qt.AlignRight)
        edit.setMaxLength(16)
        edit.setFixedWidth(119)
        stack.addLayout(row((details,1), edit))
        self.fields[key] = edit
        if key in AUTO_FIELDS:
            self.dynamic.append(edit)

    def availability(self):
        active = self.fields["play"].isChecked() and not self.ui.busy
        modes = self.fields["final_bid_mode"]
        if not active and self.ui.invalid:
            # An unfinished edit (or incompatible pair of timers) must not
            # trap a manual user with a disabled field blocking startup.
            for b in modes.buttons():
                if b.property("choice") == self.ui.settings.final_bid_mode:
                    b.setChecked(True)
            for key in (*AUTO_FIELDS, "minimum_bid_seconds"):
                edit = self.fields[key]
                with QSignalBlocker(edit):
                    edit.setText(f"{getattr(self.ui.settings, key):,}")
        for item in self.dynamic:
            item.setEnabled(active)
        minimum = modes.checkedButton().property("choice") == "minimum"
        timer = self.fields["minimum_bid_seconds"]
        if timer.isEnabled() and active and not minimum:
            with QSignalBlocker(timer):
                timer.setText(str(self.ui.settings.minimum_bid_seconds))
        timer.setEnabled(minimum and active)
        self.mode_risk.setVisible(minimum)
        self.mode_info.setText(
            "仅在开始至停止秒数之间提交，倒计时回升超过开始秒数时重新等待。接近上限时可能提前免费调整预览，再按固定金额确认。"
            if minimum else "助手模拟手动逐档加价，确认预览金额后提交。倒计时低于停止秒数或无法识别时暂停出价。")

    def changed(self, *_):
        self.availability()
        data = asdict(self.ui.settings)
        data["opacity"] = self.slider.value()
        self.percent.setText(f"{data['opacity']}%")
        for key, field in self.fields.items():
            if isinstance(field, QButtonGroup):
                data[key] = field.checkedId() if key == "flow" else field.checkedButton().property("choice")
            elif isinstance(field, QComboBox):
                data[key] = field.currentData()
            else:
                data[key] = field.text() if isinstance(field,QLineEdit) else field.isChecked()
        try:
            value = Settings.from_form(data)
        except ValueError as exc:
            self.ui.invalid = str(exc)
            self.ui.save_timer.stop()
            self.ui.footer()
            return
        self.ui.invalid = ""
        self.ui.update_settings(value)
