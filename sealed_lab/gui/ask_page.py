"""The "Ask" page of Format Discovery: a question in plain English, answered with a chart from the set's 17Lands games.

The sentence is read by `sealed_lab.ask` and worked out by `sealed_lab.ask_data` (api.ask); nothing leaves the computer.  "Read as" always shows
how the question was understood, with the words that were not used, and every button under the chart is another question in words.
"""
from __future__ import annotations

import json
import logging
import math
from html import escape
from typing import Any

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFontMetricsF, QMouseEvent, QPainter, QPainterPath, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import QAbstractItemView, QApplication, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSizePolicy, QTableWidget, QTableWidgetItem, QToolTip, QVBoxLayout, QWidget

from . import helptext as H
from .widgets import Collapsible, FlowLayout, apply_page_layout, bulk_fill, help_button, is_dark, more_button, muted, new_settings, primary_button, resizable_columns, semantic, short_error, sized_font
from .workers import TaskController

log = logging.getLogger(__name__)

# line colors in a fixed order, checked for color blindness on both backgrounds; and one hue from light to dark for lines with an order
LINES = {False: ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"), True: ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b")}
STEPS = {False: ("#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"), True: ("#1757ac", "#2b7fdb", "#6aabf1", "#9dc8f7", "#cce3fd")}
HISTORY = 12
MIN_SPAN = 4.0          # points a win-rate axis covers at least: a small difference must not look like a big one
MAX_BANDS = 3           # with more lines the 95% bands only hide each other (the pop-ups and the numbers have them)
NO_SET = "No set has game data yet.  Calculate a set on the Sets tab first."
PLACEHOLDER = "Ask about this set's games, for example: win rate by number of lands"


def short_label(t: str) -> str:
    """An axis label in as few letters as possible: "6 or fewer" -> "≤6", "15 or more" -> "15+"."""
    return "≤" + t.removesuffix(" or fewer") if t.endswith(" or fewer") else t.removesuffix(" or more") + "+" if t.endswith(" or more") else t.replace("under ", "<")


def value_text(v: float, unit: str) -> str:
    return f"{v:.1f}{unit}"


def line_colors(n: int, ordered: bool) -> list[QColor]:
    """The colors of n lines: steps of one hue for few / usual / many, else the fixed order."""
    s = STEPS[is_dark()]
    if ordered and n > 1:
        return [QColor(s[round(i * (len(s) - 1) / (n - 1))]) for i in range(min(n, len(s)))]
    return [QColor(c) for c in LINES[is_dark()][:n]]


def _step(span: float, target: int = 5) -> float:
    raw = max(span, 1e-9) / target
    m = 10 ** math.floor(math.log10(raw))
    return next(m * k for k in (1, 2, 2.5, 5, 10) if m * k >= raw - 1e-12)


class AskChart(QWidget):
    """Draws an answer: lines over a number axis (columns for a share of decks), or one row per name with a dot and its interval (a bar for
    shares, which start at 0)."""

    ROW_H = 26

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.answer: dict = {}
        self._hover: int | None = None
        self._spots: list[tuple[QRectF, int]] = []          # (area, index of the x position or row)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(260)

    # ---------------------------------------------------------------- data
    def set_answer(self, answer: dict) -> None:
        self.answer = answer or {}
        self._hover = None
        rows = len(self.names()) if self.is_rows() else 0
        need = self._top() + rows * self.row_h() + (24 if self.answer.get("reference") else 10)
        self.setMinimumHeight(need if rows else 260)
        self.setMaximumHeight(need if rows else 16777215)            # rows are as high as they need; a line chart fills the page
        text = str(self.answer.get("headline") or "")
        self.setAccessibleName("Chart: " + str(self.answer.get("read_as") or ""))
        self.setAccessibleDescription(text)
        self.updateGeometry()
        self.update()

    def series(self) -> list[dict]:
        return self.answer.get("series") or []

    def is_rows(self) -> bool:
        return self.answer.get("chart") in ("bars", "cards")

    def from_zero(self) -> bool:
        return self.answer.get("measure") in ("share", "mulligans")

    def names(self) -> list[str]:
        """The positions of the chart (rows or x values), in the order they are drawn."""
        out: dict[str, float] = {}
        for s in self.series():
            for p in s["points"]:
                out.setdefault(p["label"], p["x"])
        if self.is_rows() and len(self.series()) == 1:
            return list(out)
        return sorted(out, key=lambda n: out[n])

    def row_h(self) -> int:
        fm = QFontMetricsF(self.font())
        return max(int(fm.height() * 1.55), self.ROW_H, len(self.series()) * 13 + 8)

    def _top(self) -> int:
        axis = int(2.3 * QFontMetricsF(self.font()).height()) if self.is_rows() else 0             # rows have their axis on top: a long list scrolls
        return (34 if len(self.series()) > 1 else 8 if axis else 12) + axis

    def sizeHint(self) -> QSize:
        return QSize(760, max(320, self.minimumHeight()))

    def _span(self) -> tuple[float, float]:
        ys = [p["y"] for s in self.series() for p in s["points"]]
        if not ys:
            return 0.0, 1.0
        lo, hi = min(ys), max(ys)
        room = max(0.6 * (hi - lo), 2.0 if self.answer.get("unit") == "%" else 0.04 * max(abs(hi), 1e-9))
        lows = [max(p["lo"], lo - room) for s in self.series() for p in s["points"]]
        highs = [min(p["hi"], hi + room) for s in self.series() for p in s["points"]]
        ref = (self.answer.get("reference") or {}).get("y")
        lo, hi = min(lows + ([ref] if ref is not None else [])), max(highs + ([ref] if ref is not None else []))
        if self.from_zero():
            return 0.0, hi * 1.06 or 1.0
        pad = max(0.04 * (hi - lo or 1.0), (MIN_SPAN - (hi - lo)) / 2 if self.answer.get("unit") == "%" else 0.0)
        return lo - pad, hi + pad

    # ---------------------------------------------------------------- hover
    def _at(self, pos: QPointF) -> int | None:
        if not self._spots:
            return None
        if self.is_rows():
            return next((i for r, i in self._spots if r.contains(pos)), None)
        r, i = min(self._spots, key=lambda s: abs(s[0].center().x() - pos.x()))
        return i if abs(r.center().x() - pos.x()) <= max(24.0, r.width()) else None

    def tip_at(self, i: int) -> str:
        """The numbers of every line at position i, as a tooltip."""
        name = self.names()[i]
        unit, share = self.answer.get("unit") or "", self.answer.get("measure") == "share"
        xl = str(self.answer.get("x_label") or "")
        rows = [f"{escape(name)}{' ' + escape(xl) if xl and not self.is_rows() and xl != 'week starting' else ''}"]
        for s in self.series():
            p = next((p for p in s["points"] if p["label"] == name), None)
            if p is None:
                continue
            n = f"{p['decks']:,} of {p['games']:,} decks" if share else f"{p['games']:,} {self.answer.get('rows_are', 'games')}" + (f" of {p['decks']:,} decks" if self.answer.get("rows_are") == "games" else "")
            rows.append(f"<b>{value_text(p['y'], unit)}</b>  ({p['lo']:.1f} to {p['hi']:.1f}){'  ' + escape(s['name']) if s['name'] else ''}<br><span style='color:gray'>{n}</span>")
        return H.tip(*rows, width=260)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        i = self._at(event.position())
        if i != self._hover:
            self._hover = i
            self.update()
        if i is None:
            QToolTip.hideText()
        else:
            QToolTip.showText(event.globalPosition().toPoint(), self.tip_at(i), self)
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = None
        self.update()
        super().leaveEvent(event)

    # ---------------------------------------------------------------- drawing
    def paintEvent(self, _e) -> None:
        self._spots = []
        if not self.series():
            return
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        pal = QApplication.palette()
        self._ink, self._soft, self._bg = pal.color(QPalette.ColorRole.WindowText), pal.color(QPalette.ColorRole.PlaceholderText), pal.color(QPalette.ColorRole.Base)
        self._grid = QColor(self._soft)
        self._grid.setAlpha(60)
        self._cols = line_colors(len(self.series()), bool(self.answer.get("ordered")))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._bg)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
        p.setFont(sized_font(self.font(), -0.5))
        if len(self.series()) > 1:
            self._legend(p)
        (self._rows if self.is_rows() else self._lines)(p)
        p.end()

    def _legend(self, p: QPainter) -> None:
        fm = QFontMetricsF(p.font())
        x = 14.0
        room = (self.width() - 28.0) / len(self.series()) - 34
        for s, c in zip(self.series(), self._cols):
            p.setPen(QPen(c, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(x, 19), QPointF(x + 14, 19))
            t = s["name"] if fm.horizontalAdvance(s["name"]) <= room or fm.horizontalAdvance(" ".join(z["name"] for z in self.series())) + 40 * len(self.series()) < self.width() else fm.elidedText(s["name"], Qt.TextElideMode.ElideRight, room)
            p.setPen(self._ink)
            w = fm.horizontalAdvance(t)
            p.drawText(QRectF(x + 20, 9, w + 4, 20), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, t)
            x += w + 42

    def _dot(self, p: QPainter, at: QPointF, c: QColor, r: float = 4.0) -> None:
        p.setPen(QPen(self._bg, 2))
        p.setBrush(c)
        p.drawEllipse(at, r + 1, r + 1)

    def _tick_text(self, v: float, st: float) -> str:
        return f"{v:.{0 if st >= 1 and abs(st - round(st)) < 1e-9 else 1 if st >= 0.1 else 2}f}{self.answer.get('unit') or ''}"

    def _lines(self, p: QPainter) -> None:
        fm = QFontMetricsF(p.font())
        lo, hi = self._span()
        st = _step(hi - lo)
        ticks = [k * st for k in range(math.ceil(lo / st - 1e-9), math.floor(hi / st + 1e-9) + 1)]
        left = 16 + max([fm.horizontalAdvance(self._tick_text(v, st)) for v in ticks] or [20])
        plot = QRectF(left, self._top() + fm.height(), max(80.0, self.width() - left - 22), max(80.0, self.height() - self._top() - 3.4 * fm.height() - 12))
        names = self.names()
        xs = {pt["label"]: pt["x"] for s in self.series() for pt in s["points"]}
        a, b = min(xs.values()), max(xs.values())
        pad = 26.0
        X = lambda n: plot.left() + pad + (xs[n] - a) / ((b - a) or 1) * (plot.width() - 2 * pad)  # noqa: E731
        Y = lambda v: plot.bottom() - (v - lo) / ((hi - lo) or 1) * plot.height()  # noqa: E731
        p.setPen(self._soft)
        p.drawText(QRectF(12, self._top() - 6, self.width() - 24, fm.height() + 2), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, str(self.answer.get("y_label") or ""))
        for v in ticks:
            p.setPen(QPen(self._grid, 1))
            p.drawLine(QPointF(plot.left(), Y(v)), QPointF(plot.right(), Y(v)))
            p.setPen(self._soft)
            p.drawText(QRectF(0, Y(v) - 10, left - 8, 20), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self._tick_text(v, st))
        last = -1e9
        texts = [(n, X(n), short_label(n)) for n in names]
        keep: list[tuple[str, float, str]] = []
        for k, (n, x, t) in enumerate(texts):              # the labels that fit side by side, the last one always
            w = fm.horizontalAdvance(t) / 2 + 5
            end = texts[-1]
            if x - w >= last and (k == len(texts) - 1 or x + w <= end[1] - fm.horizontalAdvance(end[2]) / 2 - 5):
                keep.append((n, x, t))
                last = x + w
        for _n, x, t in keep:
            w = fm.horizontalAdvance(t)
            p.drawText(QRectF(x - w / 2 - 2, plot.bottom() + 5, w + 4, fm.height()), Qt.AlignmentFlag.AlignCenter, t)
        p.drawText(QRectF(plot.left(), plot.bottom() + 7 + fm.height(), plot.width(), fm.height() + 4), Qt.AlignmentFlag.AlignCenter, str(self.answer.get("x_label") or ""))
        for i, n in enumerate(names):
            self._spots.append((QRectF(X(n) - 8, plot.top(), 16, plot.height()), i))
        if self._hover is not None and self._hover < len(names):
            p.setPen(QPen(self._soft, 1))
            p.drawLine(QPointF(X(names[self._hover]), plot.top()), QPointF(X(names[self._hover]), plot.bottom()))
        columns = self.from_zero() and self.answer.get("measure") == "share" and len(self.series()) == 1 and self.answer.get("x_label") not in ("week starting", "day")
        p.save()
        p.setClipRect(plot.adjusted(-2, -2, 2, 2))
        for s, c in zip(self.series(), self._cols):
            pts = sorted(s["points"], key=lambda q: q["x"])
            if columns:
                gap = min((X(v["label"]) - X(u["label"]) for u, v in zip(pts, pts[1:])), default=40.0)
                w = min(24.0, max(4.0, gap - 4))
                for q in pts:
                    r = QRectF(X(q["label"]) - w / 2, Y(q["y"]), w, plot.bottom() - Y(q["y"]))
                    self._bar(p, r, c.lighter(115) if self._hover is not None and names[self._hover] == q["label"] else c, up=True)
                continue
            if len(self.series()) <= MAX_BANDS:
                band = QColor(c)
                band.setAlpha(34 if len(self.series()) == 1 else 20)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(band))
                p.drawPolygon(QPolygonF([QPointF(X(q["label"]), Y(q["hi"])) for q in pts] + [QPointF(X(q["label"]), Y(q["lo"])) for q in reversed(pts)]))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(c, 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.drawPolyline(QPolygonF([QPointF(X(q["label"]), Y(q["y"])) for q in pts]))
            for q in pts:
                self._dot(p, QPointF(X(q["label"]), Y(q["y"])), c, 5.0 if self._hover is not None and names[self._hover] == q["label"] else 4.0)
        p.restore()

    def _bar(self, p: QPainter, r: QRectF, c: QColor, up: bool = False) -> None:
        """A bar with its far end rounded and its foot square."""
        k = min(4.0, r.width() / 2, r.height() / 2)
        x0, y0, x1, y1 = r.left(), r.top(), r.right(), r.bottom()
        path = QPainterPath(QPointF(x0, y1) if up else QPointF(x0, y0))
        if up:
            path.lineTo(x0, y0 + k)
            path.quadTo(x0, y0, x0 + k, y0)
            path.lineTo(x1 - k, y0)
            path.quadTo(x1, y0, x1, y0 + k)
            path.lineTo(x1, y1)
        else:
            path.lineTo(x1 - k, y0)
            path.quadTo(x1, y0, x1, y0 + k)
            path.lineTo(x1, y1 - k)
            path.quadTo(x1, y1, x1 - k, y1)
            path.lineTo(x0, y1)
        path.closeSubpath()
        p.fillPath(path, c)

    def _rows(self, p: QPainter) -> None:
        fm = QFontMetricsF(p.font())
        names, unit = self.names(), self.answer.get("unit") or ""
        cap = min(0.42 * self.width(), 340.0)
        left = 16 + min(cap, max(fm.horizontalAdvance(n) for n in names))
        vw = fm.horizontalAdvance(value_text(99.9, unit)) + 12
        lo, hi = self._span()
        single = len(self.series()) == 1
        plot = QRectF(left + 10, self._top(), max(80.0, self.width() - left - 28 - (vw if single else 0)), len(names) * self.row_h())
        X = lambda v: plot.left() + (min(max(v, lo), hi) - lo) / ((hi - lo) or 1) * plot.width()  # noqa: E731
        st = _step(hi - lo, max(3, int(plot.width() / 110)))
        for k in range(math.ceil(lo / st - 1e-9), math.floor(hi / st + 1e-9) + 1):
            x = X(k * st)
            p.setPen(QPen(self._grid, 1))
            p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            p.setPen(self._soft)
            t = self._tick_text(k * st, st)
            p.drawText(QRectF(x - 40, plot.top() - fm.height() - 3, 80, fm.height()), Qt.AlignmentFlag.AlignCenter, t)
        p.setPen(self._soft)
        p.drawText(QRectF(plot.left(), plot.top() - 2 * fm.height() - 5, plot.width(), fm.height() + 2), Qt.AlignmentFlag.AlignCenter, str(self.answer.get("y_label") or ""))
        ref = self.answer.get("reference")
        if ref:
            p.setPen(QPen(self._soft, 1.5, Qt.PenStyle.CustomDashLine))
            pen = p.pen()
            pen.setDashPattern([4, 3])
            p.setPen(pen)
            p.drawLine(QPointF(X(ref["y"]), plot.top()), QPointF(X(ref["y"]), plot.bottom()))
            t = f"{ref['label']} {value_text(ref['y'], unit)}"
            w = fm.horizontalAdvance(t) + 4
            p.drawText(QRectF(min(max(X(ref["y"]) - w / 2, 8.0), self.width() - w - 8), plot.bottom() + 3, w, 18), Qt.AlignmentFlag.AlignCenter, t)
        n = len(self.series())
        for i, name in enumerate(names):
            y0 = plot.top() + i * self.row_h()
            row = QRectF(6, y0, self.width() - 12, self.row_h())
            self._spots.append((row, i))
            if self._hover == i:
                hl = QColor(self._grid)
                hl.setAlpha(36)
                p.fillRect(row, hl)
            p.setPen(self._ink)
            p.drawText(QRectF(10, y0, left - 10, self.row_h()), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, fm.elidedText(name, Qt.TextElideMode.ElideRight, left - 12))
            for j, (s, c) in enumerate(zip(self.series(), self._cols)):
                q = next((q for q in s["points"] if q["label"] == name), None)
                if q is None:
                    continue
                y = y0 + self.row_h() / 2 + (j - (n - 1) / 2) * 13
                if self.from_zero():
                    h = min(16.0, self.row_h() - 8.0) if n == 1 else 9.0
                    self._bar(p, QRectF(X(0), y - h / 2, max(1.0, X(q["y"]) - X(0)), h), c)
                else:
                    w = QColor(c)
                    w.setAlpha(110)
                    p.setPen(QPen(w, 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    p.drawLine(QPointF(X(q["lo"]), y), QPointF(X(q["hi"]), y))
                    self._dot(p, QPointF(X(q["y"]), y), c, 4.5)
                if single:
                    p.setPen(self._ink)
                    p.drawText(QRectF(plot.right() + 6, y0, vw, self.row_h()), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, value_text(q["y"], unit))


class AskPage(QWidget):
    """The page: question box, how it was read, chart, numbers, and questions to go on with."""

    answered = Signal(dict)

    def __init__(self, api: Any, parent: QWidget | None = None):
        super().__init__(parent)
        self.api = api
        self.set_code, self.fmt = "", "bo1"
        self.calculating: set[str] = set()
        self.built = ""
        self.answer: dict = {}
        self.question = ""                                    # the last one asked
        self._stale = False
        self._want: tuple[str, str, str] | None = None
        self._examples: dict[tuple[str, str, str], list[str]] = {}
        self.task = TaskController(self)
        self.task.result.connect(self._on_result)
        self.task.error.connect(self._on_error)
        self.task.ended.connect(self._pump)

        root = apply_page_layout(QVBoxLayout(self))
        top = QHBoxLayout()
        top.setSpacing(8)
        self.edit = QLineEdit()
        self.edit.setObjectName("askQuestion")
        self.edit.setPlaceholderText(PLACEHOLDER)
        self.edit.setAccessibleName("Your question")
        self.edit.setClearButtonEnabled(True)
        self.edit.setFont(sized_font(self.font(), 1))
        self.edit.setMinimumHeight(int(self.edit.fontMetrics().height() * 1.9))
        self.edit.returnPressed.connect(self._submit)
        top.addWidget(self.edit, 1)
        self.ask_btn = primary_button("Ask")
        self.ask_btn.clicked.connect(self._submit)
        top.addWidget(self.ask_btn)
        self.recent_btn, self.recent_menu = more_button("Recent")
        self.recent_btn.setToolTip("Questions you asked before")
        top.addWidget(self.recent_btn)
        top.addWidget(help_button(H.ASK_HELP_TIP))
        root.addLayout(top)

        self.read_as = QLabel("")
        self.read_as.setObjectName("askReadAs")
        self.read_as.setWordWrap(True)
        self.read_as.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.read_as)
        self.others, self.others_lay = self._chips()
        root.addWidget(self.others)
        self.headline = QLabel("")
        self.headline.setObjectName("askHeadline")
        self.headline.setWordWrap(True)
        f = self.headline.font()
        f.setBold(True)
        self.headline.setFont(f)
        root.addWidget(self.headline)

        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(8)
        self.chart = AskChart()
        bl.addWidget(self.chart, 1)
        self.table = QTableWidget(0, 5)
        self.table.setObjectName("askNumbers")
        self.table.setHorizontalHeaderLabels(["Point", "Line", "Value", "95% range", "Games"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(180)
        resizable_columns(self.table, "ask_numbers", flex=0)
        self.numbers = Collapsible("Numbers", self.table)
        bl.addWidget(self.numbers)
        self.notes = QLabel("")
        self.notes.setObjectName("askNotes")
        self.notes.setWordWrap(True)
        bl.addWidget(muted(self.notes))
        self.rest = QWidget()                                 # takes the spare height under a chart of rows
        bl.addWidget(self.rest, 1)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setWidget(body)
        root.addWidget(self.scroll, 1)

        self.next_label = muted(QLabel(""))
        root.addWidget(self.next_label)
        self.next, self.next_lay = self._chips()
        root.addWidget(self.next)
        self.spare = QWidget()                                # keeps the examples at the top while there is no chart
        root.addWidget(self.spare, 1)
        self._load_history()
        self._show_start()

    # ---------------------------------------------------------------- small parts
    @staticmethod
    def _chips() -> tuple[QWidget, FlowLayout]:
        w = QWidget()
        lay = FlowLayout(w, spacing=6)
        lay.setContentsMargins(0, 0, 0, 0)
        return w, lay

    def _fill_chips(self, host: QWidget, lay: FlowLayout, items: list[tuple[str, str]]) -> None:
        while lay.count():
            w = lay.takeAt(0).widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        for label, question in items:
            b = QPushButton(label)
            b.setToolTip(H.tip("Ask", escape(question)) if question != label else "")
            b.setProperty("question", question)
            b.setObjectName("askChip")
            b.clicked.connect(lambda _c=False, q=question: self.ask(q))
            lay.addWidget(b)
        host.setVisible(bool(items))
        host.updateGeometry()

    def chips(self, host: QWidget | None = None) -> list[tuple[str, str]]:
        """(text, question) of the buttons under the chart (or of `host`)."""
        lay = self.others_lay if host is self.others else self.next_lay
        return [(lay.itemAt(i).widget().text(), lay.itemAt(i).widget().property("question")) for i in range(lay.count())]

    # ---------------------------------------------------------------- history
    def _load_history(self) -> None:
        try:
            h = json.loads(str(new_settings().value("ask/recent", "[]") or "[]"))
        except ValueError:
            h = []
        self.history = [str(x) for x in h if str(x).strip()][:HISTORY] if isinstance(h, list) else []
        self._fill_recent()

    def _fill_recent(self) -> None:
        self.recent_menu.clear()
        for q in self.history:
            self.recent_menu.addAction(q.replace("&", "&&"), lambda q=q: self.ask(q))
        self.recent_btn.setVisible(bool(self.history))

    def _remember(self, q: str) -> None:
        self.history = [q, *[x for x in self.history if x.casefold() != q.casefold()]][:HISTORY]
        new_settings().setValue("ask/recent", json.dumps(self.history, ensure_ascii=False))
        self._fill_recent()

    # ---------------------------------------------------------------- set, format
    def set_choice(self, set_code: str, fmt: str, built: str = "") -> None:
        """Follow the set and format of Format Discovery: a question on the page is asked again for them."""
        if (set_code, fmt, built) == (self.set_code, self.fmt, self.built):
            return
        self.set_code, self.fmt, self.built = set_code, fmt, built
        self._stale = True
        if self.isVisible():
            self._refresh()

    def set_calculating(self, sets: set[str]) -> None:
        was = self.set_code in self.calculating
        self.calculating = {s.upper() for s in sets}
        if was != (self.set_code in self.calculating):
            self._stale = True
            if self.isVisible():
                self._refresh()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._stale:
            self._refresh()
        if not self.question:
            self.edit.setFocus()

    def _refresh(self) -> None:
        self._stale = False
        if self.question and self.set_code and self.set_code not in self.calculating:
            self._start(self.question)
        else:
            self._show_start()

    # ---------------------------------------------------------------- asking
    def ask(self, question: str) -> None:
        """Ask in words (the buttons, the recent questions and tests do)."""
        self.edit.setText(question)
        self._submit()

    def _submit(self) -> None:
        q = " ".join(self.edit.text().split())
        if not q:
            self.edit.setFocus()
            return
        self._start(q)

    def _start(self, q: str) -> None:
        if not self.set_code or self.set_code in self.calculating:
            self._show_start()
            return
        self.question = q
        self._want = (self.set_code, self.fmt, q)
        self._pump()

    def _pump(self) -> None:
        if self.task.running or self._want is None:
            return
        key = self._want
        api = self.api
        self.ask_btn.setEnabled(False)
        if key[2]:
            work = lambda progress, cancel: (key, api.ask(key[0], key[2], key[1]))  # noqa: E731
        else:
            work = lambda progress, cancel: (key, api.ask_examples(key[0], key[1]))  # noqa: E731
        self.task.run(work, label=f"ask {key[0]}: {key[2]}")

    def _on_result(self, res: object) -> None:
        key, data = res                                       # type: ignore[misc]
        if key != self._want:
            return
        self._want = None
        self.ask_btn.setEnabled(True)
        if not key[2]:
            self._examples[(key[0], key[1], self.built)] = list(data)
            if not self.question:
                self._show_start()
            return
        self._show(data)

    def _on_error(self, tb: str) -> None:
        want, self._want = self._want, None
        self.ask_btn.setEnabled(True)
        if want is None or "Cancelled" in tb:
            return
        if not want[2]:
            self._examples[(want[0], want[1], self.built)] = []
            return
        busy = "SetBusy" in tb
        self._show(dict(ok=False, set_code=want[0], message=f"{want[0]} is being recalculated: ask again when the calculation finishes." if busy else short_error(tb)))

    def wait(self, ms: int = 8000) -> None:
        self.task.wait(ms)

    # ---------------------------------------------------------------- showing
    def _show_start(self) -> None:
        """No question yet (or no set): what can be asked, with cards of the set."""
        self.answer = {}
        msg = NO_SET if not self.set_code else f"{self.set_code} is being recalculated: questions can be asked again when the calculation finishes." if self.set_code in self.calculating else ""
        for w in (self.edit, self.ask_btn):
            w.setEnabled(not msg)
        self.read_as.setText(msg or "Ask in your own words.  The answer comes from the 17Lands games on this computer; nothing is sent anywhere.")
        self.headline.setVisible(False)
        self.scroll.setVisible(False)
        self.spare.setVisible(True)
        self.others.setVisible(False)
        key = (self.set_code, self.fmt, self.built)
        ex = [] if msg else self._examples.get(key)
        if ex is None:
            ex = []
            if self.isVisible() and self._want is None:
                self._want = (self.set_code, self.fmt, "")
                self._pump()
        self.next_label.setText("For example:")
        self.next_label.setVisible(bool(ex))
        self._fill_chips(self.next, self.next_lay, [(q, q) for q in ex])

    def _show(self, a: dict) -> None:
        self.answer = a
        for w in (self.edit, self.ask_btn):
            w.setEnabled(True)
        sem = semantic()
        ok = bool(a.get("ok"))
        read = f"Read as: <b>{escape(a['read_as'])}</b>" + (f"  ({escape(str(a.get('set_code') or ''))})" if a.get("read_as") else "") if a.get("read_as") else ""
        if a.get("unread"):
            read += ("<br>" if read else "") + f"<span style='color:{sem['warn'].name()}'>Not understood, so not used: {escape(', '.join(a['unread']))}</span>"
        self.read_as.setText(read)
        self.read_as.setVisible(bool(read))
        self._fill_chips(self.others, self.others_lay, [(f"{n} instead", q) for n, q in (a.get("others") or [])[:4]])
        self.headline.setText(str(a.get("headline") or "") if ok else str(a.get("message") or ""))
        self.headline.setVisible(bool(self.headline.text()))
        self.scroll.setVisible(ok)
        self.spare.setVisible(not ok)
        if ok:
            self.chart.set_answer(a)
            self._fill_table(a)
            t = a.get("total") or {}
            shown = f"{t.get('games', 0):,} games of {t.get('decks', 0):,} decks." if a.get("rows_are") == "games" else f"{t.get('decks', 0):,} decks, each event counted once."
            self.rest.setVisible(self.chart.is_rows())
            n = len(a["series"])
            band = "" if a.get("measure") == "share" or a.get("chart") == "line" and n > MAX_BANDS else f"The {'line through' if self.chart.is_rows() else 'band around'} a value is its 95% range."
            self.notes.setText("  ".join(x for x in (shown, band, *(a.get("counted") or []), *(a.get("notes") or [])) if x))
            self.scroll.verticalScrollBar().setValue(0)
            if self.question:
                self._remember(self.question)
        nxt = [(str(x), str(q)) for x, q in a.get("next") or []]
        if not ok and not nxt:
            nxt = [(q, q) for q in self._examples.get((self.set_code, self.fmt, self.built), [])[:5]]
        self.next_label.setText("Go on with:" if ok else "Try instead:")
        self.next_label.setVisible(bool(nxt))
        self._fill_chips(self.next, self.next_lay, nxt)
        self.answered.emit(a)

    @bulk_fill("table")
    def _fill_table(self, a: dict) -> None:
        rows = [(s["name"], p) for s in a["series"] for p in s["points"]]
        unit, share = a.get("unit") or "", a.get("measure") == "share"
        t = self.table
        t.setColumnHidden(1, len(a["series"]) < 2)
        t.horizontalHeaderItem(0).setText((str(a.get("x_label") or "") or "Card" if a.get("chart") == "cards" else str(a.get("x_label") or "") or "Decks").capitalize())
        t.horizontalHeaderItem(2).setText(str(a.get("y_label") or "Value").capitalize())
        t.horizontalHeaderItem(4).setText("Decks" if a.get("rows_are") == "decks" else "Games")
        t.setRowCount(len(rows))
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for i, (name, p) in enumerate(rows):
            for j, (text, al) in enumerate(((p["label"], None), (name, None), (value_text(p["y"], unit), right), (f"{p['lo']:.1f} to {p['hi']:.1f}", right), (f"{(p['decks'] if share else p['games']):,}", right))):
                it = QTableWidgetItem(text)
                if al is not None:
                    it.setTextAlignment(al)
                t.setItem(i, j, it)
