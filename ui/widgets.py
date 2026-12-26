"""Small Qt controls shared by the live view, replay and preferences."""
from PySide6.QtCore import Qt, QRectF, QSize, QPointF
from PySide6.QtGui import QIcon, QPainter, QColor, QFont, QPen, QPixmap, QTextLayout, QTextOption
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                               QSizePolicy, QVBoxLayout, QWidget)

LIGHT = dict(bg="#f0f3f8", paper="#ffffff", field="#f6f8fc", line="#dde4ef", ink="#18253c",
             muted="#63738c", accent="#a36505", tint="#fff4d9", gold="#e3a329",
             good="#008064", mild="#e0f6ee", bad="#bc4251", warn="#ffebed", blue="#426cca",
             sky="#eaf1ff", primary="#203350", button="#ffffff", hover="#e8edf6")
DARK = dict(bg="#141b26", paper="#202937", field="#293445", line="#354154", ink="#edf3fd",
            muted="#a2b1c7", accent="#ffcc6a", tint="#403523", gold="#ffc45b",
            good="#61d9b4", mild="#163c39", bad="#ff8c95", warn="#462c37", blue="#8cb3ff",
            sky="#263b5d", primary="#efba53", button="#192031", hover="#334259")
ICONS = {
    "shrink": '<path d="M5 3l7 6 7-6M5 21l7-6 7 6"/>',
    "expand": '<path d="M5 9l7-6 7 6M5 15l7 6 7-6"/>',
    "live": '<path d="M4 18a10 10 0 1 1 16 0M12 14l5-6M3 12h2M19 12h2M12 3v2"/><circle cx="12" cy="14" r="1.5"/>',
    "stats": '<path d="M3 20h18M6 16V9M12 16V4M18 16v-5"/>',
    "settings": '<path d="M3 7h4m4 0h10M3 17h10m4 0h4"/><circle cx="9" cy="7" r="2.3"/><circle cx="15" cy="17" r="2.3"/>',
    "moon": '<path d="M20.5 14.1A9 9 0 0 1 10 3.5 9 9 0 1 0 20.5 14.1Z"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
    "pin": '<path d="M7 3h10l-1 3v5l3 3v1H5v-1l3-3V6ZM12 15v6"/>',
    "min": '<path d="M5 12h14"/>',
    "close": '<path d="M6 6l12 12M18 6 6 18"/>',
    "right": '<path d="M9 6l6 6-6 6"/>',
    "down": '<path d="M6 9l6 6 6-6"/>',
    "back": '<path d="M19 12H4m7-7-7 7 7 7"/>',
    "play": '<path d="M7 4l13 8-13 8Z" fill="currentColor"/>',
    "stop": '<rect x="5" y="5" width="14" height="14" rx="2" fill="currentColor"/>',
    "edit": '<path d="M14 5l5 5M4 20l5-1L21 7l-4-4L5 15Z"/>',
    "log": '<path d="M6 3h12a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2ZM8 8h8m-8 4h8m-8 4h4"/>',
    "layers": '<path d="M12 2 2 8l10 6 10-6ZM2 12l10 6 10-6M2 16l10 6 10-6"/>',
    "aim": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 2v3m0 14v3M2 12h3m14 0h3"/>',
    "box": '<path d="M12 2 3 7v10l9 5 9-5V7ZM3 7l9 5 9-5m-9 5v10M8 5l9 5"/>',
}


def icon(name, color, size=18):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
           f'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
           + ICONS[name].replace("currentColor", color) + '</svg>')
    pic = QPixmap(size*2, size*2)
    pic.fill(Qt.transparent)
    p = QPainter(pic)
    QSvgRenderer(svg.encode()).render(p, QRectF(pic.rect()))
    p.end()
    pic.setDevicePixelRatio(2)
    return QIcon(pic)


def style(c):
    return """
    QWidget {{color:{ink};background:transparent;font:14px "Microsoft YaHei UI";}}
    #shell {{background:{bg};border:1px solid {line};}}
    #bar {{background:{paper};border-top:1px solid {line};}}
    #card {{background:{paper};border:1px solid {line};border-radius:13px;}}
    #soft {{background:{field};border-radius:9px;}}
    #sep {{background:{line};}}
    QScrollArea {{border:0;}}
    QScrollBar:vertical {{background:transparent;width:6px;margin:0;}}
    QScrollBar::handle:vertical {{background:{line};border-radius:3px;min-height:35px;}}
    QScrollBar::handle:hover {{background:{muted};}}
    QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {{height:0;}}
    QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {{background:transparent;}}
    QPushButton {{border:0;border-radius:7px;padding:6px 9px;background:{field};color:{muted};font-weight:600;}}
    QPushButton:hover {{background:{hover};color:{ink};}}
    QPushButton:checked {{background:{tint};color:{accent};}}
    QPushButton:disabled, QLineEdit:disabled, QComboBox:disabled {{color:{muted};background:{bg};}}
    QPushButton#tool {{background:transparent;padding:0;}}
    QPushButton#tool:hover {{background:{hover};}}
    QPushButton#tool:checked {{background:{tint};}}
    QPushButton#nav {{background:transparent;border-radius:0px;border-bottom:3px solid transparent;
                      padding:8px 2px 9px;font-size:15px;}}
    QPushButton#nav:hover {{background:{hover};}}
    QPushButton#nav:checked {{border-bottom:3px solid {gold};color:{ink};}}
    QPushButton#start {{background:{primary};color:{button};font-size:15px;border-radius:10px;}}
    QPushButton#start:hover {{background:{blue};}}
    QPushButton#start:disabled {{background:{muted};}}
    QPushButton#halt {{background:{warn};color:{bad};font-size:15px;border-radius:10px;}}
    QPushButton#halt:hover {{border:1px solid {bad};}}
    QPushButton#segment {{background:{field};border:1px solid {line};border-radius:8px;padding:7px 3px;}}
    QPushButton#segment:checked {{background:{tint};color:{accent};border:1px solid {gold};}}
    QLineEdit, QComboBox {{background:{field};border:1px solid {line};border-radius:7px;padding:6px 9px;}}
    QLineEdit:focus, QComboBox:focus {{border:1px solid {gold};}}
    QComboBox::drop-down {{border:0;width:24px;}}
    QComboBox QAbstractItemView {{background:{paper};border:1px solid {line};selection-background-color:{tint};selection-color:{ink};}}
    QComboBox QAbstractItemView::item:disabled {{color:{muted};}}
    QToolTip {{background:{paper};color:{ink};padding:5px;border:1px solid {line};}}
    QSlider::groove:horizontal {{height:5px;background:{line};border-radius:2px;}}
    QSlider::sub-page:horizontal {{background:{gold};border-radius:2px;}}
    QSlider::handle:horizontal {{background:{accent};width:14px;margin:-5px 0;border-radius:7px;}}
    """.format(**c)


def row(*widgets, gap=8):
    layout = QHBoxLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(gap)
    for w in widgets:
        if w is None:
            layout.addStretch()
        elif isinstance(w, tuple):
            layout.addWidget(*w)
        elif isinstance(w, (QVBoxLayout, QHBoxLayout)):
            layout.addLayout(w)
        else:
            layout.addWidget(w)
    return layout


def box(name="", pad=0, gap=8):
    root = QFrame()
    root.setObjectName(name)
    layout = QVBoxLayout(root)
    layout.setContentsMargins(pad, pad, pad, pad)
    layout.setSpacing(gap)
    return root, layout


def line():
    w = QFrame()
    w.setObjectName("sep")
    w.setFixedHeight(1)
    return w


def label(text, color, size=13, bold=False, *, wrap=False, fill=None):
    w = QLabel()
    w.setTextFormat(Qt.PlainText)
    w.setText(str(text))
    w.setWordWrap(wrap)
    weight = 700 if bold else 400
    css = f"color:{color};font-size:{size}px;font-weight:{weight};"
    if fill:
        css += f"background:{fill};border-radius:6px;padding:3px 7px;"
    w.setStyleSheet(css)
    return w


class LiveLabel(QLabel):
    """A fixed number of lines. Changing a quote must not resize adjacent rows."""
    def __init__(self, ui, *, size=13, bold=False, lines=1, color="ink", align=Qt.AlignLeft,
                 elide=Qt.ElideRight):
        super().__init__()
        self._colors = ui.c
        self._css = f"font-size:{size}px;font-weight:{700 if bold else 400};"
        self._lines = lines
        self._elide = elide
        self._tone = None
        self.setTextFormat(Qt.PlainText)
        self.setAlignment(align | Qt.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.set_value("", color)
        self.ensurePolished()
        self.setFixedHeight(max(size+5, self.fontMetrics().lineSpacing()+1)*lines)

    def set_value(self, text, color=None, tooltip=None):
        if color and color != self._tone:
            self._tone = color
            self.setStyleSheet(self._css + f"color:{self._colors[color]};")
        full = str(text)
        tip = full if tooltip is None else tooltip
        if self.toolTip() != tip:
            self.setToolTip(tip)
        if self.text() != full:
            self.setText(full)

    def paintEvent(self, event):
        # Keep the complete label available to accessibility tools. Elide
        # only at paint time so resizing never triggers another layout pass.
        width = self.contentsRect().width()
        text = self.text().replace("\n", " ")
        fm = self.fontMetrics()
        if text == self.text() and fm.horizontalAdvance(text) <= width:
            return super().paintEvent(event)
        if width > 0:
            lines = []
            if self._lines > 1:
                layout = QTextLayout(text, self.font())
                option = QTextOption()
                option.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
                layout.setTextOption(option)
                layout.beginLayout()
                for _ in range(self._lines-1):
                    part = layout.createLine()
                    if not part.isValid():
                        break
                    part.setLineWidth(width)
                    lines.append(text[:part.textLength()].rstrip())
                    text = text[part.textLength():]
                layout.endLayout()
            text = "\n".join([*lines, fm.elidedText(text, self._elide, width)])
        painter = QPainter(self)
        painter.setPen(QColor(self._colors[self._tone]))
        painter.drawText(self.contentsRect(), self.alignment(), text)
        painter.end()


def button(text, slot, name="", glyph=None, color=None):
    w = QPushButton(text)
    w.setObjectName(name)
    w.setCursor(Qt.PointingHandCursor)
    w.clicked.connect(lambda checked=False: slot())
    if glyph:
        w.setIcon(icon(glyph, color))
        w.setIconSize(QSize(17, 17))
    return w


class CardGroup(QFrame):
    def __init__(self):
        super().__init__()
        self.stack = QVBoxLayout(self)
        self.stack.setContentsMargins(0, 0, 0, 0)
        self.stack.setSpacing(10)
        self.stack.setAlignment(Qt.AlignTop)

    def card(self, title="", tail=None):
        w, stack = box("card", 14, 9)
        self.stack.addWidget(w)
        if title:
            header = row(title, None)
            if tail:
                if isinstance(tail, QLabel):
                    tail.setWordWrap(False)
                header.addWidget(tail)
            stack.addLayout(header)
        return stack


class Page(QScrollArea):
    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.body = CardGroup()
        self.stack = self.body.stack
        self.stack.setContentsMargins(12, 11, 9, 12)
        self.setWidget(self.body)

    def card(self, title="", tail=None):
        return self.body.card(title, tail)


class Toggle(QPushButton):
    def __init__(self, checked, colors):
        super().__init__()
        self.colors = colors
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(42, 25)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(self.colors["accent" if self.isChecked() else "muted"]))
        p.drawRoundedRect(0, 1, 42, 23, 11.5, 11.5)
        p.setBrush(QColor("white"))
        p.drawEllipse(21 if self.isChecked() else 3, 4, 17, 17)
        p.end()


class Chart(QWidget):
    """Small time series. Gaps mean the game did not report a value."""
    def __init__(self, data, colors, *, profit=False):
        super().__init__()
        self.data, self.c, self.profit = data, colors, profit
        self.setFixedHeight(124 if profit else 112)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        values = [v for _, v in self.data if v is not None] or [0]
        lo, hi = min(values), max(values)
        if self.profit:
            lo, hi = min(lo, 0), max(hi, 0)
        width = self.width() / max(1, len(self.data))
        floor = self.height()-38
        def y(v):
            return floor - (floor-19) * ((v-lo)/(hi-lo) if hi != lo else .5)
        baseline = y(0) if self.profit else floor
        p.setPen(QPen(QColor(self.c["line"]), 1))
        p.drawLine(QPointF(0, baseline), QPointF(self.width(), baseline))
        previous = None
        font = QFont("Segoe UI")
        font.setPixelSize(12)
        p.setFont(font)
        for index, (ts, value) in enumerate(self.data):
            x = width*(index+.5)
            p.setPen(QColor(self.c["muted"]))
            p.drawText(QRectF(x-width/2, self.height()-19, width, 18), Qt.AlignCenter, str(ts))
            if value is None:
                previous = None
                p.drawText(QRectF(x-12, baseline-20, 24, 18), Qt.AlignCenter, "—")
                continue
            h = y(value)
            color = ("bad" if value < 0 else "good") if self.profit else "blue"
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(self.c[color]))
            if self.profit:
                p.drawRoundedRect(QRectF(x-width*.24, min(h, baseline), width*.48,
                                         max(1,abs(h-baseline))), 3, 3)
            else:
                if previous:
                    p.setPen(QPen(QColor(self.c[color]), 2))
                    p.drawLine(previous, QPointF(x,h))
                p.setPen(Qt.NoPen)
                p.drawEllipse(QPointF(x,h), 4, 4)
                previous = QPointF(x,h)
            p.setPen(QColor(self.c["ink"]))
            text = f"{value/10000:+.1f}" if self.profit else f"{value/10000:.1f}"
            p.drawText(QRectF(x-width/2, h+1 if value < 0 else h-20, width, 17),
                       Qt.AlignCenter, text)
        p.end()
