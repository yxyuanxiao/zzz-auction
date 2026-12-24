"""Small, read-only chart for the mathematical box estimate and saved snapshots."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QLayout, QSizePolicy, QWidget

from panel_widgets import box, row


def _bins(result):
    """Validate archived data before using it as chart coordinates."""
    data = result.get("distribution")
    if not isinstance(data, dict):
        return
    start, step, counts = (data.get(k) for k in ("start", "step", "counts"))
    if (type(start) is not int or not 0 <= start < 10**10
            or type(step) is not int or not 0 <= step < 10**10
            or not isinstance(counts, list) or not 1 <= len(counts) <= 31
            or any(type(n) is not int or not 0 <= n < 10**9 for n in counts)
            or not counts[0] or not counts[-1] or (step == 0) != (len(counts) == 1)):
        return
    if start <= result["low"] and result["high"] <= start + max(1, step * len(counts)):
        return start, step, counts


def _wan(n):
    return f"{n / 10000:.4f}".rstrip("0").rstrip(".")


def _share(value):
    if 0 < value < .001:
        return "<0.1%"
    if .999 < value < 1:
        return ">99.9%"
    return f"{value:.1%}"


def add_distribution(ui, stack, result):
    """Old snapshots have only percentiles. Never invent bars from those."""
    frame, body = box("soft", 10, 4)
    body.setSizeConstraint(QLayout.SetMinimumSize)
    frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    stack.addWidget(frame)
    heading = ui.text("估价分布", bold=True, wrap=False)
    caption = ui.text("", "muted", 12, wrap=False)
    body.addLayout(row(heading, None, caption))
    low, mid, high = (result.get(k) for k in ("low", "median", "high"))
    if not all(type(x) is int and 0 <= x < 10**10 for x in (low, mid, high)) or not low <= mid <= high:
        caption.setText("暂无分布数据")
        return heading
    bins = _bins(result)
    if result.get("mode") == "算术锁价":
        caption.setText("已锁定唯一箱值")
        body.addWidget(ui.text(f"{mid:,} 币", "good", 17, True))
    elif bins and not bins[1]:
        caption.setText("模拟结果集中于单一价格")
        body.addWidget(ui.text(f"{mid:,} 币  ·  仍需核实线索", "accent", bold=True))
    elif not bins and low == high:
        caption.setText("仅保存分位数")
        body.addWidget(ui.tip(f"P10、P50 和 P90 均为 {mid:,} 币"))
    else:
        caption.setText("模拟占比  ·  蓝色区间 P10–P90" if bins else "仅保存分位数")
        body.addWidget(ValueDistribution(ui.c, low, mid, high, bins))
        if bins and result.get("warnings"):
            body.addWidget(ui.tip("本次模拟有警告，分布可能偏窄。", "accent"))
    return heading


class ValueDistribution(QWidget):
    """A linear value axis. Each column is the share in one equal-width bin."""
    def __init__(self, colors, low, mid, high, bins):
        super().__init__()
        self.c = colors
        self.low, self.mid, self.high = low, mid, high
        self.start, self.step, self.counts = bins or (low, 0, [])
        self.stop = self.start + self.step * len(self.counts) if bins else high
        self.total = sum(self.counts)
        self.hover = None
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(172 if bins else 61)
        self.setAccessibleName("估价分布")
        description = f"P10 {low:,} 币，P50 {mid:,} 币，P90 {high:,} 币。"
        if bins:
            self.peak = self.counts.index(max(self.counts))
            self.setMouseTracking(True)
            self.setCursor(Qt.CrossCursor)
            description += "占比最高  " + "，".join(self.readout(self.peak))
            self.setToolTip("柱高为各档模拟占比，包含下限、不含上限。金线为中位数。\n移到柱上查看该档占比和达到该档下限的比例。")
        else:
            self.setToolTip("此快照只展示已记录的分位数，无法还原各档占比。")
        self.setAccessibleDescription(description)

    def readout(self, index):
        lower = self.start + index * self.step
        within = _share(self.counts[index] / self.total)
        above = _share(sum(self.counts[index:]) / self.total)
        return f"{_wan(lower)}–{_wan(lower+self.step)} 万  {within}", f"≥ {_wan(lower)} 万  {above}"

    def _plot(self):
        return QRectF(37, 29, max(1, self.width() - 54), 96)

    def mouseMoveEvent(self, event):
        plot = self._plot()
        pos = event.position()
        index = None
        if self.counts and plot.contains(pos):
            index = min(len(self.counts) - 1, int((pos.x() - plot.left()) / plot.width() * len(self.counts)))
        if index != self.hover:
            self.hover = index
            self.update()

    def leaveEvent(self, event):
        self.hover = None
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        font = self.font()
        font.setPixelSize(11)
        p.setFont(font)
        if self.counts:
            plot = self._plot()
            self._histogram(p, plot)
        else:
            plot = QRectF(40, 29, max(1, self.width() - 80), 6)
            self._interval(p, plot)
        x = self._x(plot, self.mid)
        p.setPen(QPen(QColor(self.c["gold"]), 2))
        p.drawLine(QPointF(x, 21), QPointF(x, plot.bottom()))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(self.c["gold"]))
        p.drawEllipse(QPointF(x, plot.bottom()), 3, 3)
        font.setPixelSize(12)
        font.setBold(True)
        p.setFont(font)
        text = f"P50  {_wan(self.mid)} 万"
        w = p.fontMetrics().horizontalAdvance(text) + 16
        rect = QRectF(max(0, min(x - w / 2, self.width() - w)), 0, w, 22)
        p.setBrush(QColor(self.c["tint"]))
        p.drawRoundedRect(rect, 6, 6)
        p.setPen(QColor(self.c["accent"]))
        p.drawText(rect, Qt.AlignCenter, text)
        p.end()

    def _x(self, plot, value):
        return plot.left() + (value - self.start) / (self.stop - self.start) * plot.width()

    def _interval(self, p, plot):
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(self.c["blue"]))
        p.drawRoundedRect(plot, 3, 3)
        p.setPen(QColor(self.c["muted"]))
        line = QRectF(0, 40, self.width(), 18)
        p.drawText(line, Qt.AlignLeft, f"P10   {_wan(self.low)} 万")
        p.drawText(line, Qt.AlignRight, f"P90   {_wan(self.high)} 万")

    def _histogram(self, p, plot):
        left, right = self._x(plot, self.low), self._x(plot, self.high)
        p.fillRect(QRectF(left, plot.top(), right - left, plot.height()), QColor(self.c["sky"]))
        p.setPen(QPen(QColor(self.c["blue"]), 1, Qt.DotLine))
        for x in (left, right):
            p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
        peak = self.counts[self.peak] / self.total
        scale = next(v for v in (5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100) if v >= peak * 100)
        for fraction in (0, .5, 1):
            y = plot.bottom() - plot.height() * fraction
            p.setPen(QColor(self.c["muted"]))
            p.drawText(QRectF(0, y-9, 31, 18), Qt.AlignRight | Qt.AlignVCenter, f"{scale*fraction:g}%")
            p.setPen(QPen(QColor(self.c["line"]), 1))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))

        # Space ticks in value units independently of the number of bars.
        span = self.stop - self.start
        target = span * 40 / plot.width()
        unit = 10 ** max(0, len(str(int(target))) - 1)
        tick = next(v for v in (unit, 2*unit, 5*unit, 10*unit) if v >= target)
        p.setPen(QColor(self.c["muted"]))
        last = -5
        for value in range(-(-self.start // tick) * tick, self.stop + 1, tick):
            label = _wan(value) + "万"
            width = p.fontMetrics().horizontalAdvance(label) + 2
            x = max(0, min(self.width()-width, self._x(plot, value)-width/2))
            if x >= last + 5:
                p.drawText(QRectF(x, plot.bottom()+3, width, 17), Qt.AlignCenter, label)
                last = x + width

        width = plot.width() / len(self.counts)
        p.setPen(Qt.NoPen)
        for i, n in enumerate(self.counts):
            x = plot.left() + i * width
            if self.hover == i:
                p.fillRect(QRectF(x, plot.top(), width, plot.height()), QColor(self.c["tint"]))
            if not n:
                continue
            height = max(1., plot.height() * n / self.total * 100 / scale)
            bar = QRectF(x+1, plot.bottom()-height, width-2, height)
            p.setBrush(QColor(self.c["accent" if self.hover == i else "blue"]))
            p.drawRoundedRect(bar, 2, 2)

        font = p.font()
        font.setPixelSize(12)
        p.setFont(font)
        current, tail = self.readout(self.peak if self.hover is None else self.hover)
        prefix = "占比最高  " if self.hover is None else "当前档  "
        fm = p.fontMetrics()
        if fm.horizontalAdvance(prefix + current + tail) + 12 > self.width():
            prefix = ""
        line = QRectF(0, 150, self.width(), 20)
        p.setPen(QColor(self.c["ink"]))
        p.drawText(line, Qt.AlignVCenter | Qt.AlignLeft, prefix + current)
        if fm.horizontalAdvance(current + tail) + 12 <= self.width():
            p.setPen(QColor(self.c["blue"]))
            p.drawText(line, Qt.AlignVCenter | Qt.AlignRight, tail)
