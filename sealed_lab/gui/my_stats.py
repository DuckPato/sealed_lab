"""My Events > Your stats: how you draft and build, from the events shown (the tab's filters apply).

* a donut of the color pairs you played (each slice in its two mana colors), with a table: events, share, record, win rate;
* your results by event (events, record, win rate, trophies, average wins);
* how often each color is in your decks, and how often you splash.

Numbers only: nothing here is a model estimate.  Pairs come from `my_events_tab.event_color_pair` (the deck's two main colors).
"""
from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QEvent, QRectF, QSize, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .widgets import COLOR_NAMES, MTG_COLORS, ColorPips, heading_font, is_dark, make_table, muted, semantic

WUBRG = "WUBRG"
OTHER = "Other"                       # mono-color decks, or decks whose colors could not be read
MIN_EVENTS_FOR_RATE = 3               # a win rate from fewer events is shown greyed


def _trophy(ev: dict) -> bool:
    w = ev.get("wins")
    if w is None:
        return False
    fmt = str(ev.get("fmt") or "")
    return int(w) >= (3 if fmt == "dbo3" else (4 if fmt == "bo3" else 7))


def drafting_stats(events: list[dict], pair_of) -> dict[str, Any]:
    """Statistics of `events`; `pair_of(ev)` gives the deck's color pair ("WU", or "WU+R" with a splash) or "" when it has none."""
    from .my_events_tab import event_short_name

    pairs: dict[str, dict[str, Any]] = {}
    by_event: dict[str, dict[str, Any]] = {}
    color_events = {c: 0 for c in WUBRG}
    n_with_colors = 0
    n_splash = 0
    for ev in events:
        w, l = ev.get("wins"), ev.get("losses")
        has = w is not None and l is not None
        pair, _, splash = (pair_of(ev) or "").partition("+")
        pair = pair or OTHER
        for key, table in ((pair, pairs), (event_short_name(ev) or "Other events", by_event)):
            r = table.setdefault(key, {"events": 0, "wins": 0, "losses": 0, "with_record": 0, "trophies": 0})
            r["events"] += 1
            if has:
                r["wins"] += int(w)
                r["losses"] += int(l)
                r["with_record"] += 1
                r["trophies"] += int(_trophy(ev))
        main_cols = set(pair) & set(WUBRG) if pair != OTHER else set()
        if main_cols:
            n_with_colors += 1
            for c in main_cols:
                color_events[c] += 1
            if any(c in WUBRG for c in splash):
                n_splash += 1

    def rows(table: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for key, r in table.items():
            tot = r["wins"] + r["losses"]
            out.append(dict(r, key=key, win_rate=(r["wins"] / tot) if tot else None,
                            avg_wins=(r["wins"] / r["with_record"]) if r["with_record"] else None))
        return out

    pair_rows = sorted(rows(pairs), key=lambda r: (r["key"] == OTHER, -r["events"], r["key"]))
    event_rows = sorted(rows(by_event), key=lambda r: (-r["events"], r["key"]))
    n = len(events)
    for r in pair_rows:
        r["share"] = r["events"] / n if n else 0.0
    return {
        "n_events": n,
        "pairs": pair_rows,
        "by_event": event_rows,
        "colors": [(c, color_events[c], (color_events[c] / n_with_colors) if n_with_colors else 0.0) for c in WUBRG],
        "n_with_colors": n_with_colors,
        "n_splash": n_splash,
    }


class PairDonut(QWidget):
    """A donut of color pairs: each slice's inner half in its first color and outer half in its second; grey for Other."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._rows: list[dict[str, Any]] = []
        self._total = 0
        self.setMinimumSize(QSize(200, 200))
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(220, 220)

    def set_rows(self, rows: list[dict[str, Any]], total: int) -> None:
        self._rows, self._total = list(rows), int(total)
        self.setToolTip("\n".join(f"{r['key']}: {r['events']} event{'s' if r['events'] != 1 else ''} ({100 * r['share']:.0f}%)"
                                  for r in self._rows))
        self.update()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:
            self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        side = min(self.width(), self.height()) - 8
        outer = QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)
        r_out, r_mid, r_in = side / 2, side / 2 * 0.78, side / 2 * 0.56
        c = outer.center()
        gap = QColor(self.palette().window().color())
        grey = QColor("#6b6f76" if is_dark() else "#b9bcc2")
        total = sum(r["events"] for r in self._rows)
        if total <= 0:
            p.setPen(QPen(grey, max(2.0, r_out - r_in)))
            p.drawEllipse(c, (r_out + r_in) / 2, (r_out + r_in) / 2)
            return
        start = 90.0
        for r in self._rows:
            span = -360.0 * r["events"] / total
            key = r["key"]
            inner_col = QColor(MTG_COLORS.get(key[0], grey.name())) if key != OTHER else grey
            outer_col = QColor(MTG_COLORS.get(key[-1], grey.name())) if key != OTHER else grey
            for (ra, rb), col in (((r_in, r_mid), inner_col), ((r_mid, r_out), outer_col)):
                path = QPainterPath()
                path.arcMoveTo(QRectF(c.x() - rb, c.y() - rb, 2 * rb, 2 * rb), start)
                path.arcTo(QRectF(c.x() - rb, c.y() - rb, 2 * rb, 2 * rb), start, span)
                path.arcTo(QRectF(c.x() - ra, c.y() - ra, 2 * ra, 2 * ra), start + span, -span)
                path.closeSubpath()
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(col))
                p.drawPath(path)
            if len(self._rows) > 1:                                    # a thin gap between slices
                p.setPen(QPen(gap, 2))
                a = math.radians(start)
                p.drawLine(c.x() + r_in * math.cos(a), c.y() - r_in * math.sin(a),
                           c.x() + r_out * math.cos(a), c.y() - r_out * math.sin(a))
            start += span
        p.setPen(self.palette().windowText().color())
        f = p.font()
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() * 1.8)
        p.setFont(f)
        top = QRectF(c.x() - r_in, c.y() - r_in * 0.55, 2 * r_in, r_in * 0.7)
        p.drawText(top, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, str(self._total))
        f.setBold(False)
        f.setPointSizeF(f.pointSizeF() / 1.8 * 0.9)
        p.setFont(f)
        p.setPen(self.palette().placeholderText().color())
        p.drawText(QRectF(c.x() - r_in, c.y() + r_in * 0.15, 2 * r_in, r_in * 0.5),
                   Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, "events")


def _pct(v: float | None) -> str:
    return "—" if v is None else f"{100 * v:.0f}%"


def _rate_item(r: dict[str, Any]) -> QTableWidgetItem:
    it = QTableWidgetItem(_pct(r["win_rate"]))
    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    if r["win_rate"] is not None:
        it.setData(Qt.ItemDataRole.UserRole, r["win_rate"])
        if r["with_record"] < MIN_EVENTS_FOR_RATE:
            it.setForeground(QBrush(QColor("#8a8f98")))
            it.setToolTip(f"Only {r['with_record']} event{'s' if r['with_record'] != 1 else ''} with a result: too few to judge")
        elif r["win_rate"] != 0.5:
            it.setForeground(QBrush(semantic()["good" if r["win_rate"] > 0.5 else "bad"]))
    return it


def _num_item(text: str) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return it


def _fit_table(t) -> None:
    t.resizeColumnsToContents()
    t.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    h = t.horizontalHeader().height() + sum(t.rowHeight(i) for i in range(t.rowCount())) + 2 * t.frameWidth() + 2
    t.setFixedHeight(h)


class _ColorBar(QWidget):
    """One horizontal bar per color: how often it is one of your deck's main colors."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._rows: list[tuple[str, int, float]] = []
        self.setMinimumHeight(5 * 26)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_rows(self, rows: list[tuple[str, int, float]]) -> None:
        self._rows = list(rows)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        fm = self.fontMetrics()
        name_w = max(fm.horizontalAdvance(COLOR_NAMES[c]) for c in WUBRG) + 10
        num_w = fm.horizontalAdvance("100% (999)") + 10
        row_h = self.height() / max(1, len(self._rows) or 5)
        bar_w = max(10.0, self.width() - name_w - num_w)
        track = QColor(self.palette().alternateBase().color())
        for i, (c, n, share) in enumerate(self._rows):
            y = i * row_h
            p.setPen(self.palette().windowText().color())
            p.drawText(QRectF(0, y, name_w, row_h), Qt.AlignmentFlag.AlignVCenter, COLOR_NAMES[c])
            r = QRectF(name_w, y + row_h * 0.22, bar_w, row_h * 0.56)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(track)
            p.drawRoundedRect(r, 3, 3)
            p.setBrush(QColor(MTG_COLORS[c]))
            p.setPen(QPen(QColor(0, 0, 0, 70), 1))
            p.drawRoundedRect(QRectF(r.x(), r.y(), max(0.0, bar_w * share), r.height()), 3, 3)
            p.setPen(self.palette().placeholderText().color())
            p.drawText(QRectF(name_w + bar_w + 8, y, num_w, row_h), Qt.AlignmentFlag.AlignVCenter, f"{100 * share:.0f}% ({n})")


class MyStatsPage(QScrollArea):
    """The "Your stats" page of My Events."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        self.setWidget(body)
        col = QVBoxLayout(body)
        col.setContentsMargins(0, 0, 8, 8)
        col.setSpacing(10)

        self.title = QLabel("Your stats")
        self.title.setFont(heading_font(self.font(), 2))
        col.addWidget(self.title)
        self.intro = muted(QLabel(""))
        self.intro.setWordWrap(True)
        col.addWidget(self.intro)

        # color pairs: donut + table
        self.pairs_title = QLabel("Color pairs you play")
        self.pairs_title.setFont(heading_font(self.font(), 3))
        col.addWidget(self.pairs_title)
        prow = QHBoxLayout()
        prow.setSpacing(16)
        self.donut = PairDonut()
        prow.addWidget(self.donut, 0, Qt.AlignmentFlag.AlignTop)
        self.pairs_table = make_table(["Pair", "Events", "Share", "Record", "Win rate"])
        self.pairs_table.setSortingEnabled(False)
        prow.addWidget(self.pairs_table, 1, Qt.AlignmentFlag.AlignTop)
        col.addLayout(prow)

        # colors
        self.colors_title = QLabel("Colors in your decks")
        self.colors_title.setFont(heading_font(self.font(), 3))
        col.addWidget(self.colors_title)
        self.color_bars = _ColorBar()
        col.addWidget(self.color_bars)
        self.splash_label = muted(QLabel(""))
        self.splash_label.setWordWrap(True)
        col.addWidget(self.splash_label)

        # events
        self.events_title = QLabel("Results by event")
        self.events_title.setFont(heading_font(self.font(), 3))
        col.addWidget(self.events_title)
        self.events_table = make_table(["Event", "Events", "Record", "Win rate", "Trophies", "Average wins"])
        self.events_table.setSortingEnabled(False)
        col.addWidget(self.events_table)
        col.addStretch(1)
        self.stats: dict[str, Any] | None = None

    def set_events(self, events: list[dict], pair_of, scope: str = "") -> None:
        s = drafting_stats(events, pair_of)
        self.stats = s
        n = s["n_events"]
        self.intro.setText(
            f"From the {n} event{'s' if n != 1 else ''} shown{(' (' + scope + ')') if scope else ''}: change Show and the set at the "
            f"top to narrow them. Win rates from fewer than {MIN_EVENTS_FOR_RATE} events are grey."
            if n else "No events to count yet: refresh from Arena's log, or change Show and the set at the top.")
        self.donut.set_rows(s["pairs"], n)

        t = self.pairs_table
        t.setRowCount(len(s["pairs"]))
        for i, r in enumerate(s["pairs"]):
            key = r["key"]
            name = "Other" if key == OTHER else " / ".join(COLOR_NAMES.get(c, c) for c in key)
            name_it = QTableWidgetItem("")
            name_it.setToolTip(name if key != OTHER else "Mono-color decks, or decks whose colors could not be read")
            t.setItem(i, 0, name_it)
            pips = ColorPips()
            pips.set_colors(key if key != OTHER else "", "")
            holder = QWidget()
            hl = QHBoxLayout(holder)
            hl.setContentsMargins(2, 0, 2, 0)
            hl.addWidget(pips)
            hl.addWidget(QLabel(name))
            hl.addStretch(1)
            t.setCellWidget(i, 0, holder)
            t.setItem(i, 1, _num_item(str(r["events"])))
            t.setItem(i, 2, _num_item(f"{100 * r['share']:.0f}%"))
            t.setItem(i, 3, _num_item(f"{r['wins']}–{r['losses']}" if r["with_record"] else "—"))
            t.setItem(i, 4, _rate_item(r))
        for i in range(t.rowCount()):
            t.setRowHeight(i, max(t.rowHeight(i), ColorPips().height() + 6))
        _fit_table(t)
        t.setColumnWidth(0, max(t.columnWidth(0), max((t.cellWidget(i, 0).sizeHint().width() for i in range(t.rowCount())),
                                                      default=0) + 8))

        self.color_bars.set_rows(s["colors"])
        nc = s["n_with_colors"]
        self.splash_label.setText(
            f"Share of your {nc} deck{'s' if nc != 1 else ''} with known colors that play each color. "
            f"You splashed a third color (a spell of it and a basic land of it) in {s['n_splash']} of them "
            f"({_pct(s['n_splash'] / nc if nc else None)})."
            if nc else "")

        e = self.events_table
        e.setRowCount(len(s["by_event"]))
        for i, r in enumerate(s["by_event"]):
            e.setItem(i, 0, QTableWidgetItem(r["key"]))
            e.setItem(i, 1, _num_item(str(r["events"])))
            e.setItem(i, 2, _num_item(f"{r['wins']}–{r['losses']}" if r["with_record"] else "—"))
            e.setItem(i, 3, _rate_item(r))
            e.setItem(i, 4, _num_item(str(r["trophies"]) if r["with_record"] else "—"))
            e.setItem(i, 5, _num_item(f"{r['avg_wins']:.1f}" if r["avg_wins"] is not None else "—"))
        _fit_table(e)
        for w in (self.pairs_title, self.donut, self.pairs_table, self.colors_title, self.color_bars, self.events_title,
                  self.events_table):
            w.setVisible(bool(n))
