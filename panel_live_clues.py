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


def _public_rows(snap, preview):
    """Position by the game's slot even if the best score changes or a card is unreadable."""
    entries = ([(card, card) for card in preview["cards"]] if preview else list(_entries(snap)))
    slots = {}
    for card, offer in entries:
        slot = offer.get("slot")
        if slot in (1, 2, 3):
            # A conflicting slot cannot provide a price or take another row.
            slots[slot] = (card, offer) if slot not in slots else ({}, {})
    for slot in (1, 2, 3):
        yield slots.get(slot, ({}, {}))


def public_hint(preview):
    if not preview:
        return ""
    if preview["order"]:
        slots = "  ›  ".join(f"{slot} 号" for slot in preview["order"])
        return f"参考顺序  {slots}" + ("  ·  按上次盘面" if preview["initial"] else "")
    for card in preview["cards"]:
        if card.get("leading"):
            state = "已获得" if card.get("confirmed") else "暂时领先，等待竞拍结果"
            return f"{card['slot']} 号{state}"
    return "当前暂无推荐的公共线索"


def _details(card, offer):
    if offer.get("confirmed"):
        return "已获得", "本轮已取得这条线索", False, None
    if offer.get("leading"):
        return "领先", "等待竞拍结果", False, None
    if offer.get("closing") or offer.get("locked"):
        return "—", "当前不可选", False, None
    if card.get("redundant") or card.get("reason"):
        return "重复", card.get("reason") or "已知信息可以推出，跳过。", False, None
    cost, score = card.get("cost"), card.get("score")
    if card.get("over"):
        if card.get("estimate"):
            return "可能超限", "下一口报价待核实", False, None
        return "超上限", "下一口超过公共线索单张上限", False, None
    tag = card.get("skill")
    prefix = f"{tag}  ·  " if tag else ""
    gain = f"{prefix}预计减少 {money(card.get('gain'))}"
    if card.get("estimate"):
        return "≈" + money(score, True), gain + "    成本待核", score > 0, card.get("basis")
    if card.get("waiting"):
        return "—", gain + "    等待报价", False, card.get("basis")
    if (offer.get("slot") not in (1, 2, 3)
            or type(cost) is not int or cost <= 0 or cost != offer.get("cost")
            or offer.get("quote_verified") is False or type(score) is not int):
        return "—", "等待核实报价和评分", False, None
    detail = f"{gain}  成本 {money(cost)}"
    basis = card.get("basis")
    if type(card.get("decision_net")) is int:
        detail += "  竞价试算 " + money(card["decision_net"], True)
        basis = "。".join(filter(None,(basis,"历史对手报价下，改变终拍上限的模拟收益差，已扣卡费。仅供参考，不改购买顺序")))
    return money(score, True), detail, score > 0, basis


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
        self.picks = []
        for i in range(3):
            if i:
                stack.addWidget(line())
            tag = ui.badge("—", "muted", "field")
            tag.setAlignment(Qt.AlignCenter)
            tag.setFixedSize(46, 24)
            name = LiveLabel(ui, bold=True)
            pick = LiveLabel(ui, size=12, color="blue", bold=True, align=Qt.AlignRight)
            pick.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            pick.setFixedWidth(32)
            self.picks.append(pick)
            score = LiveLabel(ui, size=14, color="muted", bold=True, align=Qt.AlignRight)
            score.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            score.setFixedSize(80, 20)
            detail = LiveLabel(ui, size=12, color="muted")
            stack.addLayout(row(tag, (name, 1), pick))
            stack.addLayout(row((detail, 1), score))
            self.rows.append((tag, name, score, detail))
        self.refresh({}, False)

    def refresh(self, snap, current, preview=None):
        live = current or bool(preview)
        public = bool(preview) or snap.get("stage") == "线索拍卖"
        self.heading.setText("线索优先级" if live else "上次线索")
        if not live:
            self.note.set_value("等待读取当前画面，暂不提供购买建议", "muted")
        elif self.public and public:
            self.note.set_value(self.public, "blue")
        elif public:
            self.note.set_value("按游戏卡位显示，≈ 为参考分，出价前请核价。", "muted")
        else:
            self.note.set_value("按评分从高到低排列，购买前还需核对预算和报价。", "muted")
        entries = _public_rows(snap, preview) if public else _entries(snap)
        order = preview["order"] if preview else []
        for index, (tag, name, score, detail) in enumerate(self.rows, 1):
            card, offer = next(entries, ({}, {}))
            slot = offer.get("slot")
            key = card.get("id") or offer.get("id")
            title = card.get("text") or (clue_name(key) if key else "")
            positive = False
            basis = None
            if not live:
                amount, note = "—", "等待核实当前线索和报价"
            elif title:
                amount, note, positive, basis = _details(card, offer)
            else:
                amount, note = "—", "等待核实卡位和价格"
            # Keep slot labels neutral during price verification. Only the
            # score changes colour, and the first choice has its own column.
            pick = self.picks[index-1]
            pick.setVisible(public)
            pick.set_value("首选" if positive and order and order[0] == slot else "")
            score_tone = "good" if positive else "muted"
            if (positive and card.get("estimate")) or (preview and card.get("leading")):
                score_tone = "blue"
            tone, fill = ("good", "mild") if positive and not public else ("muted", "field")
            if public:
                tag.setText(f"{index} 号")
            else:
                tag.setText(f"{slot} 号" if slot in (1, 2, 3) else f"#{index}" if live and card else "—")
            if tag.property("tone") != tone:
                tag.setProperty("tone", tone)
                tag.setStyleSheet(f"color:{self.colors[tone]};background:{self.colors[fill]};"
                                  "font-size:12px;font-weight:700;border-radius:6px;")
            name.set_value(title.rstrip("。") or "线索待识别", "ink" if title and live else "muted")
            score.set_value(amount, score_tone)
            detail.set_value(note, tooltip=f"{note}。{basis}" if basis else None)
