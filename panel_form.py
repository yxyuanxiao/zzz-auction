"""Panel preferences. No changes are applied to a session already in flight."""
from dataclasses import asdict

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QButtonGroup, QLineEdit, QSlider

from auction.bidding import LOW_SAMPLE_BIDS
from panel_settings import Settings
from panel_widgets import Page, Toggle, box, button, line, row


FLOWS = {
    1: ("手动匹配", "自己匹配、准备、选物和返回，助手处理局内操作。"),
    3: ("自动匹配 · 自选物品", "自动准备、结算返回和下一局，获拍后等你选物。"),
    2: ("自动匹配 · 全部转币", "获拍后跳过选物，全部转为竞拍硬币，不可撤销。"),
}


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
        self.segments(stack, "room", (("新贵场", "新贵场   5 万"), ("富豪场", "富豪场   10 万")))
        self.number(stack, "games", "运行局数", "0 表示不限局数，F8 停止")
        stack = self.card(ui.title("出价与线索"), ui.tip("原始币数  ·  0 关闭对应付款"))
        self.number(stack, "clue_budget", "个人线索 · 每局总预算", "手动时用于判断可购买的线索")
        self.number(stack, "public_bid_cap", "公共线索 · 每张上限", "预留一档，仍有同时涨价风险")
        self.number(stack, "max_bid", "终拍 · 每局出价上限", "同时受数学上限和余额约束")
        stack.addWidget(line())
        stack.addLayout(row(ui.text("低样本终拍", bold=True), None, ui.tip("越靠左越保守")))
        self.segments(stack, "low_sample_bid",
                      ((v, "暂停" if v == "pause" else v.upper()) for v in LOW_SAMPLE_BIDS))
        stack.addWidget(ui.tip("仅在有效样本不足、模拟估值有差异且无其他警告时生效。P50 比常规 P25 更积极，仍扣除入场费和已付线索费。"))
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
        if key in ("public_bid_cap", "max_bid"):
            self.dynamic.append(edit)

    def availability(self):
        for item in self.dynamic:
            item.setEnabled(self.fields["play"].isChecked() and not self.ui.busy)

    def changed(self, *_):
        self.availability()
        data = asdict(self.ui.settings)
        data["opacity"] = self.slider.value()
        self.percent.setText(f"{data['opacity']}%")
        for key, field in self.fields.items():
            if isinstance(field, QButtonGroup):
                data[key] = field.checkedId() if key == "flow" else field.checkedButton().property("choice")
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
