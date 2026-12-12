"""Read-only 12 × 10 board. Solver examples never become observed items."""
from math import ceil

from PySide6.QtCore import QEvent, QRectF, QSize, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget


_LIGHT = {"Z": "#c23544", "S": "#a56a06", "A": "#7842c0", "B": "#2862c7",
          "C": "#16805d", "?": "#65748c"}
_DARK = {"Z": "#ff888d", "S": "#f4c167", "A": "#c19afa", "B": "#83b1ff",
         "C": "#65d6b0", "?": "#a9b7cc"}
_LEGEND_HEIGHT = 26


def _box(item, single=False):
    if not isinstance(item, dict):
        return None
    x, y = item.get("x"), item.get("y")
    w, h = (1, 1) if single else (item.get("w"), item.get("h"))
    if (all(type(n) is int and n > 0 for n in (x, y, w, h))
            and x + w <= 13 and y + h <= 11):
        return x, y, w, h


def _cells(box):
    x, y, w, h = box
    return {(c, r) for r in range(y, y + h) for c in range(x, x + w)}


def _example(layout, observed):
    """Reject stale or incomplete witnesses, including any moved known outline."""
    if not isinstance(layout, dict) or type(layout.get("cells")) is not int:
        return None
    rects = layout.get("rects")
    if not isinstance(rects, (list, tuple)) or not 1 <= len(rects) <= 120:
        return None
    fixed, other, occupied = set(), [], set()
    for rect in rects:
        box = _box(rect)
        if not box or occupied.intersection(_cells(box)):
            return None
        occupied.update(_cells(box))
        if rect.get("fixed") is True:
            fixed.add(box)
        else:
            other.append(box)
    if fixed == set(observed) and len(occupied) == layout["cells"]:
        return other


def _grade(item):
    quality = item.get("q")
    return quality if isinstance(quality, str) and quality in _LIGHT else "?"


def _price(item):
    value = item.get("price")
    return value if type(value) in (int, float) and 0 <= value <= 100_000_000 else None


def _identified(item):
    """Look up a verified catalogue ID. Never infer an identity from shape or grade."""
    if type(item.get("id")) is int and not item.get("name"):
        from auction.boards import CATALOG
        ref = CATALOG.get(item["id"])
        if ref and all(item.get(k, ref[k]) == ref[k] for k in ("w", "h", "q", "cat", "price")):
            return {**ref, **item}
    return dict(item)


class Board(QWidget):
    """Pass state items/partial and optionally result.layout, or receipt items/grid."""

    def __init__(self, items, partial=(), *, layout=None, dark=False, grid=None):
        super().__init__()
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.colors = _DARK if dark else _LIGHT
        self.background = QColor("#202937" if dark else "#ffffff")
        self.ink = QColor("#e6eef9" if dark else "#28364e")
        self.border = QColor("#3e4a5d" if dark else "#e4e9f0")
        self.items, self.partial, self.known = {}, {}, {}
        for item in items or ():
            box = _box(item)
            if box and not self.known.keys() & _cells(box):
                self.items[box] = _identified(item)
                self.known.update(dict.fromkeys(_cells(box), box))
        for mark in partial or ():
            box = _box(mark, single=True)
            if box and box[:2] not in self.known:
                self.partial[box[:2]] = dict(mark)

        # Only receipt masks can label an actual empty cell. The empty space
        # outside a packing witness is explicitly hypothetical.
        self.example = _example(layout, self.items) if grid is None else None
        self.inferred = {pos: box for box in self.example or () for pos in _cells(box)}
        self.empty = set()
        if self.example is not None:
            self.empty = {(x, y) for x in range(1, 13) for y in range(1, 11)}
        elif (isinstance(grid, (list, tuple)) and len(grid) == 10
              and all(isinstance(row, (list, tuple)) and len(row) == 12 for row in grid)):
            self.empty = {(x, y) for y, row in enumerate(grid, 1) for x, n in enumerate(row, 1)
                          if type(n) is int and n == 0}
        self.empty.difference_update(self.known, self.inferred, self.partial)
        self.setAccessibleName(f"12 列 10 行棋盘，已定位 {len(self.items)} 件，占 {len(self.known)} 格")

    def heightForWidth(self, width):
        return ceil(width * 10 / 12) + _LEGEND_HEIGHT

    def sizeHint(self):
        return QSize(384, self.heightForWidth(384))

    def minimumSizeHint(self):
        return QSize(288, self.heightForWidth(288))

    def _geometry(self):
        step = min(self.width() / 12, (self.height() - _LEGEND_HEIGHT) / 10)
        return (self.width() - 12 * step) / 2, step

    def cell_tip(self, x, y):
        pos = x, y
        if pos in self.known:
            box = self.known[pos]
            item = self.items[box]
            col, row, w, h = box
            title = item.get("name") or "已知轮廓"
            lines = [f"{title}  ·  {w}×{h}", f"左上角第 {col} 列，第 {row} 行"]
            grade = _grade(item)
            lines.append("  ·  ".join(filter(None, ("品质未知" if grade == "?" else grade + " 级",
                                                   str(item.get("cat") or "")))))
            if _price(item) is not None:
                lines.append(f"{_price(item):,.0f} 竞拍硬币")
            return "\n".join(lines)
        lines = [f"第 {x} 列，第 {y} 行"]
        if pos in self.partial:
            mark = self.partial[pos]
            lines.append(f"局部线索  ·  {_grade(mark)}  {mark.get('cat') or ''}")
            lines.append("未确定边界，不单独计件")
        if pos in self.inferred:
            _, _, w, h = self.inferred[pos]
            lines.append(f"示例排布  ·  {w}×{h}，实际轮廓待揭示")
        elif pos in self.empty:
            lines.append("示例留空，实际占格待揭示" if self.example is not None else "结算空格")
        elif pos not in self.partial:
            lines.append("尚未确认，底部可能留空")
        return "\n".join(lines)

    def event(self, event):
        if event.type() == QEvent.Type.ToolTip:
            left, step = self._geometry()
            if step > 0:
                x = int((event.pos().x() - left) // step) + 1
                y = int(event.pos().y() // step) + 1
                if 1 <= x <= 12 and 1 <= y <= 10:
                    QToolTip.showText(event.globalPos(), self.cell_tip(x, y), self)
                    return True
            QToolTip.hideText()
            return True
        return super().event(event)

    def paintEvent(self, event):
        left, step = self._geometry()
        if step <= 0:
            return
        with QPainter(self) as p:
            p.fillRect(self.rect(), self.background)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.translate(left, 0)
            font = QFont("Microsoft YaHei UI")
            font.setPixelSize(max(10, min(13, round(step * .36))))
            p.setFont(font)

            def bounds(x, y, w=1, h=1):
                return QRectF((x - 1) * step + 2, (y - 1) * step + 2,
                              w * step - 4, h * step - 4)

            p.setPen(self.border)
            stripes = QBrush(self.border, Qt.BrushStyle.BDiagPattern)
            for y in range(1, 11):
                for x in range(1, 13):
                    if (x, y) in self.empty:
                        p.setBrush(stripes)
                    else:
                        p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawRoundedRect(bounds(x, y), 3, 3)
            muted = QColor(self.colors["?"])
            p.setPen(QPen(muted, 1.35, Qt.PenStyle.DashLine))
            muted.setAlpha(19)
            p.setBrush(muted)
            for box in self.example or ():
                p.drawRoundedRect(bounds(*box), 4, 4)
            for box, item in self.items.items():
                self._paint_item(p, bounds(*box), item, font)
            for pos, item in self.partial.items():
                rect = bounds(*pos).adjusted(3, 3, -3, -3)
                p.setBrush(QColor(self.colors[_grade(item)]))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(rect)
                p.setPen(self.background)
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, _grade(item))
            self._paint_legend(p, 10 * step + 5, font)

    def _paint_item(self, p, rect, item, font):
        grade = _grade(item)
        color = QColor(self.colors[grade])
        fill = QColor(color)
        fill.setAlpha(36)
        p.setBrush(fill)
        p.setPen(QPen(color, 1.5))
        p.drawRoundedRect(rect, 4, 4)
        pad = rect.adjusted(4, 2, -4, -2)
        bold = QFont(font)
        bold.setBold(True)
        p.setFont(bold)
        p.setPen(color)
        align = Qt.AlignmentFlag
        p.drawText(pad, align.AlignLeft | align.AlignTop, grade)
        price = _price(item)
        amount = ""
        if price is not None:
            amount = (f"{price:,.0f}" if price < 10000 else
                      f"{price / 10000:.3f}".rstrip("0").rstrip(".") + "万")
        label = str(item.get("name") or item.get("cat") or "")
        metrics = p.fontMetrics()
        two_lines = pad.height() >= 2 * metrics.height()
        tail = pad if two_lines else pad.adjusted(metrics.horizontalAdvance(grade) + 4, 0, 0, 0)
        p.setPen(self.ink)
        shown = amount and metrics.horizontalAdvance(amount) <= tail.width()
        if shown:
            p.drawText(tail, align.AlignLeft | (align.AlignBottom if two_lines else align.AlignTop), amount)
            tail = pad.adjusted(metrics.horizontalAdvance(grade) + 4, 0, 0, 0) if two_lines else None
        p.setFont(font)
        if label and tail and tail.width() >= font.pixelSize() * 2:
            text = p.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, int(tail.width()))
            p.drawText(tail, align.AlignLeft | (align.AlignTop if shown else align.AlignBottom), text)

    def _paint_legend(self, p, top, font):
        font.setPixelSize(11)
        p.setFont(font)
        entries = [(grade, grade) for grade in "ZSABC"]
        entries.append(("?", "? 品质未知" if self.width() >= 340 else "? 未知"))
        if self.partial:
            entries.append(("?", "● 局部"))
        if self.example:
            entries.append(("?", "虚线示例"))
        if self.empty:
            entries.append(("?", "斜纹可空" if self.example is not None else "斜纹空格"))
        elif not self.example and len(self.known) + len(self.partial) < 120:
            entries.append(("?", "空白待揭示"))
        widths = [p.fontMetrics().horizontalAdvance(text) + (13 if len(text) == 1 else 0)
                  for _, text in entries]
        available = self._geometry()[1] * 12 - 4
        if sum(widths) + 3 * len(widths) > available:
            p.scale(available / (sum(widths) + 3 * len(widths)), 1)
            gap = 3
        else:
            gap = min(13, (available - sum(widths)) / (len(widths) - 1))
        x = 2
        for (grade, text), width in zip(entries, widths):
            if len(text) == 1:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(self.colors[grade]))
                p.drawRoundedRect(QRectF(x, top + 4, 9, 9), 2, 2)
                x += 13
                width -= 13
            p.setPen(QColor(self.colors["?"]))
            p.drawText(QRectF(x, top, width + 1, 17), Qt.AlignmentFlag.AlignVCenter, text)
            x += width + gap
