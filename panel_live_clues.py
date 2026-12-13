"""Three persistent ranking rows for the live personal and public clue shops."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QSizePolicy, QVBoxLayout

from panel_views import clue_name, money, public_bid_summary
from panel_widgets import LiveLabel, line, row


def _entries(snap):
    """Keep the estimator's order. An unreadable card cannot inherit a price."""
    offers = snap.get("offers") or []
    ranked = (snap.get("result") or {}).get("ranking") or []
    ids = set()
    for card in ranked[:3]:
        key = card.get("id")
        matches = [o for o in offers if key and o.get("id") == key]
        if key:
            ids.add(key)
        yield card, matches[0] if len(matches) == 1 else {}
    # Leading or unavailable cards no longer have scores, but still have slots.
    for offer in offers:
        if offer.get("id") not in ids:
            yield {}, offer


def _details(card, offer):
    if offer.get("confirmed"):
        return "已获得", "本轮已取得这条线索", False
    if offer.get("leading"):
        return "领先", "等待竞拍结果", False
    if offer.get("closing") or offer.get("locked"):
        return "—", "当前不可选", False
    if card.get("redundant") or card.get("reason"):
        return "重复", card.get("reason") or "已知信息可以推出，跳过。", False
    cost, score = card.get("cost"), card.get("score")
    if (offer.get("slot") not in (1, 2, 3)
            or type(cost) is not int or cost <= 0 or cost != offer.get("cost")
            or offer.get("quote_verified") is False or type(score) is not int):
        return "—", "等待核实报价和评分", False
    return money(score, True), f"预计减少 {money(card.get('gain'))}    成本 {money(cost)}", score > 0


class LiveClues(QFrame):
    def __init__(self, ui):
        super().__init__()
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.public = "公共线索竞价  " + public_bid_summary(ui.settings) if ui.settings.play else ""
        self.colors = ui.c
        stack = QVBoxLayout(self)
        stack.setContentsMargins(14, 12, 14, 12)
        stack.setSpacing(6)
        self.heading = ui.title("线索优先级")
        stack.addLayout(row(self.heading, None, ui.text("评分 = 预计误差减少 − 成本", "muted", 12, wrap=False)))
        self.note = LiveLabel(ui, size=12)
        stack.addWidget(self.note)
        self.rows = []
        for i in range(3):
            if i:
                stack.addWidget(line())
            tag = ui.badge("—", "muted", "field")
            tag.setAlignment(Qt.AlignCenter)
            tag.setFixedSize(46, 24)
            name = LiveLabel(ui, bold=True)
            score = ui.text("—", "muted", 14, True, wrap=False)
            score.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            score.setFixedHeight(20)
            detail = LiveLabel(ui, size=12, color="muted")
            stack.addLayout(row(tag, (name, 1)))
            stack.addLayout(row((detail, 1), score))
            self.rows.append((tag, name, score, detail))
        self.refresh({}, False)

    def refresh(self, snap, current):
        self.heading.setText("线索优先级" if current else "上次线索")
        if not current:
            self.note.set_value("等待读取当前画面，暂不提供购买建议", "muted")
        elif self.public and snap.get("stage") == "线索拍卖":
            self.note.set_value(self.public, "blue")
        else:
            self.note.set_value("按评分从高到低排列，购买前还需核对预算和报价。", "muted")
        entries = _entries(snap)
        for index, (tag, name, score, detail) in enumerate(self.rows, 1):
            card, offer = next(entries, ({}, {}))
            slot = offer.get("slot")
            key = card.get("id") or offer.get("id")
            title = card.get("text") or (clue_name(key) if key else "")
            positive = False
            if not current:
                amount, note = "—", "等待核实当前线索和报价"
            elif title:
                amount, note, positive = _details(card, offer)
            else:
                amount, note = "—", "等待核实卡位和价格"
            tone = "good" if positive else "muted"
            fill = "mild" if positive else "field"
            tag.setText(f"{slot} 号" if slot in (1, 2, 3) else f"#{index}" if current and card else "—")
            if tag.property("tone") != tone:
                tag.setProperty("tone", tone)
                tag.setStyleSheet(f"color:{self.colors[tone]};background:{self.colors[fill]};"
                                  "font-size:12px;font-weight:700;border-radius:6px;")
                score.setStyleSheet(f"color:{self.colors[tone]};font-size:14px;font-weight:700;")
            name.set_value(title.rstrip("。") or "线索待识别", "ink" if title and current else "muted")
            score.setText(amount)
            basis = card.get("basis") if current else None
            detail.set_value(note, tooltip=f"{note}。{basis}" if basis else None)
