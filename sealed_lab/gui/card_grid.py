"""Cards shown as pictures, with a few lines under each: `CardGrid` (Live pick's pack and the cards missing from it) with its size slider,
and `WinrateChart` (a card's win rate by deck colors, as 17Lands draws it)."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QScrollArea, QSizePolicy, QSlider, QWidget

from sealed_lab import card_winrates as CW

from .deckbuilder import ImageStore
from .hover_card import DumbbellChart, nice_step
from .widgets import CardPreview, FlowLayout, _CardPopup, elide_wrapped, muted, new_settings, semantic, sized_font

CARD_W_MIN, CARD_W_MAX = 70, 320


def _frame_tint(colors: str) -> QColor:
    from .format_explorer import card_tint                    # (format_explorer imports widgets and hover_card: not at module load)

    return card_tint(colors)


class CardTile(QWidget):
    """One card: its picture (a frame with the name until it arrives), a place number, and text lines under it.

    `lines`: (text, tone) with tone "good" | "bad" | "warn" | "accent" | "muted" | "bold" | ""."""

    hovered = Signal(object)                 # the card's dict itself (a Signal(dict) would hand over a copy)

    def __init__(self, store: ImageStore, set_code: str, card: dict[str, Any], width: int, lines: list[tuple[str, str]], badge: str = "",
                 tooltip: str = "", parent: QWidget | None = None, border_tone: str = ""):
        super().__init__(parent)
        self.store, self.set_code, self.card, self.badge = store, set_code, card, badge
        self.lines = list(lines)
        self.border_tone = border_tone
        self.active = False
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(tooltip)
        self.setAccessibleName(str(card.get("name") or ""))
        self.set_width(width)

    def set_width(self, w: int) -> None:
        self.card_w = int(w)
        self.setFixedSize(self.sizeHint())
        self.update()

    def _line_h(self) -> int:
        return self.fontMetrics().height() + 1

    def _art_h(self) -> int:
        return int(round(self.card_w * CardPreview.RATIO))

    def sizeHint(self) -> QSize:
        return QSize(self.card_w + 6, self._art_h() + 8 + self._line_h() * len(self.lines))

    def text(self) -> str:
        return "\n".join(t for t, _ in self.lines)

    def enterEvent(self, event) -> None:
        self.hovered.emit(self.card)
        super().enterEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.hovered.emit(self.card)
            _CardPopup(self.store, self.set_code, str(self.card.get("name") or ""), self).show_near(self)
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        pal, sem = self.palette(), semantic()
        name = str(self.card.get("name") or "")
        r = QRectF(3, 3, self.card_w, self._art_h())
        corner = self.card_w * 0.05
        pm = self.store.pixmap(self.set_code, name, self.card_w, self.devicePixelRatioF()) if name else None
        if pm is not None:
            clip = QPainterPath()                                  # (the pictures have black corners)
            clip.addRoundedRect(r, corner, corner)
            p.save()
            p.setClipPath(clip)
            p.drawPixmap(r.toRect(), pm)
            p.restore()
        else:
            tint = _frame_tint(str(self.card.get("colors") or ""))
            fill = QColor(tint)
            fill.setAlpha(60)
            p.setPen(QPen(tint, 2))
            p.setBrush(fill)
            p.drawRoundedRect(r.adjusted(1, 1, -1, -1), corner, corner)
            p.setPen(pal.color(QPalette.ColorRole.WindowText))
            box = r.adjusted(5, 5, -5, -5)
            p.drawText(box, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       elide_wrapped(p.fontMetrics(), name, int(box.width()), int(box.height())))
        if self.active:
            p.setPen(QPen(sem["accent"], 3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r.adjusted(-1, -1, 1, 1), corner, corner)
            if self.border_tone and sem.get(self.border_tone) is not None and self.border_tone != "accent":
                p.setPen(QPen(sem[self.border_tone], 2))
                p.drawRoundedRect(r.adjusted(1.5, 1.5, -1.5, -1.5), max(1.0, corner - 1.5), max(1.0, corner - 1.5))
        elif self.border_tone and sem.get(self.border_tone) is not None:
            p.setPen(QPen(sem[self.border_tone], 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r.adjusted(-1, -1, 1, 1), corner, corner)
        if self.badge:
            f = sized_font(self.font(), 1, bold=True)
            p.setFont(f)
            fm = QFontMetricsF(f)
            h = fm.height() + 2
            b = QRectF(r.left(), r.top() + 0.115 * r.height(), max(h, fm.horizontalAdvance(self.badge) + 10), h)      # under the card's name
            p.setPen(QPen(QColor("#ffffff"), 1.2))
            p.setBrush(QColor("#1f6feb") if self.badge == "1" else QColor(30, 32, 36, 225))
            p.drawRoundedRect(b, h / 2, h / 2)
            p.drawText(b, Qt.AlignmentFlag.AlignCenter, self.badge)
        y = r.bottom() + 3
        for text, tone in self.lines:
            p.setFont(sized_font(self.font(), 0, bold=tone in ("bold", "good", "bad")))
            p.setPen(sem.get(tone) or pal.color(QPalette.ColorRole.PlaceholderText if tone == "muted" else QPalette.ColorRole.WindowText))
            p.drawText(QRectF(3, y, self.card_w, self._line_h()), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, self.card_w))
            y += self._line_h()
        p.end()


class CardGrid(QScrollArea):
    """Tiles in reading order that wrap to the width and scroll; `size_control()` is the slider that sets and remembers their size."""

    hovered = Signal(object)                 # the card's dict itself (a Signal(dict) would hand over a copy)
    widthChanged = Signal(int)               # emitted after `card_w` changes (slider or `set_card_width`)

    def __init__(self, store: ImageStore, key: str, default_w: int, parent: QWidget | None = None):
        super().__init__(parent)
        self.store, self.key = store, key
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.host = QWidget()
        self.flow = FlowLayout(self.host, spacing=8, align="top")
        self.setWidget(self.host)
        self.setStyleSheet("QScrollArea { background: transparent; } QScrollArea > QWidget > QWidget { background: transparent; }")
        self.tiles: list[CardTile] = []
        try:
            w = int(new_settings().value(key, default_w))
        except (TypeError, ValueError):
            w = default_w
        self.card_w = min(max(w, CARD_W_MIN), CARD_W_MAX)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(CARD_W_MIN, CARD_W_MAX)
        self.slider.setSingleStep(10)
        self.slider.setPageStep(30)
        self.slider.setFixedWidth(120)
        self.slider.setValue(self.card_w)
        self.slider.setToolTip("Size of the pictures")
        self.slider.setAccessibleName("Picture size")
        self.slider.valueChanged.connect(self.set_card_width)
        store.ready.connect(self._on_image)

    def size_control(self, label: str = "Picture size") -> QWidget:
        box = QWidget()
        hl = QHBoxLayout(box)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(5)
        hl.addWidget(muted(QLabel(label)))
        hl.addWidget(self.slider)
        return box

    def minimumSizeHint(self) -> QSize:
        return QSize(CARD_W_MIN + 40, 80)

    def sizeHint(self) -> QSize:
        return QSize(4 * self.card_w, 240)

    def set_tiles(self, set_code: str, items: list[dict[str, Any]]) -> None:
        """`items`: dicts with card, lines, and optionally badge and tooltip, in the order to show them."""
        for t in self.tiles:
            self.flow.removeWidget(t)
            t.hide()
            t.deleteLater()
        self.tiles = []
        self.store.prefetch(set_code, [str(i["card"].get("name") or "") for i in items])
        for i in items:
            t = CardTile(
                self.store, set_code, i["card"], self.card_w, i["lines"], i.get("badge", ""), i.get("tooltip", ""),
                self.host, border_tone=str(i.get("border_tone") or ""),
            )
            t.hovered.connect(self.hovered)
            self.flow.addWidget(t)
            t.show()
            self.tiles.append(t)
        self.verticalScrollBar().setValue(0)
        self._relayout()

    def _on_theme_changed(self) -> None:
        for t in self.tiles:
            t.update()

    def set_active(self, card: dict[str, Any] | None) -> None:
        for t in self.tiles:
            on = card is not None and t.card is card
            if t.active != on:
                t.active = on
                t.update()

    def names(self) -> list[str]:
        return [str(t.card.get("name") or "") for t in self.tiles]

    def row_height(self) -> int:
        """Height of one row of tiles."""
        return max([t.sizeHint().height() for t in self.tiles] + [0]) + 4

    def set_card_width(self, w: int) -> None:
        new_w = min(max(int(w), CARD_W_MIN), CARD_W_MAX)
        changed = new_w != self.card_w
        self.card_w = new_w
        if self.slider.value() != self.card_w:
            self.slider.blockSignals(True)
            self.slider.setValue(self.card_w)
            self.slider.blockSignals(False)
        new_settings().setValue(self.key, self.card_w)
        for t in self.tiles:
            t.set_width(self.card_w)
        self._relayout()
        if changed:
            self.widthChanged.emit(self.card_w)

    def _relayout(self) -> None:
        self.flow.invalidate()
        self.host.setMinimumHeight(self.flow.heightForWidth(max(self.viewport().width(), CARD_W_MIN)))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        QTimer.singleShot(0, self, self._relayout)

    def _on_image(self, name: str) -> None:
        for t in self.tiles:
            if t.card.get("name") == name:
                t.update()


class WinrateChart(DumbbellChart):
    """The dumbbell chart of a card: one line per deck colors, from the win rate of all those decks to the card's own; as wide as its
    panel."""

    ROW_H = 26
    BAR_W = 44
    PLOT_W = 90

    def __init__(self, lines: list[dict], axis: dict, parent: QWidget | None = None):
        super().__init__(lines, axis, None, parent)
        need = self.sizeHint()
        self._rest = need.width() - self.PLOT_W
        self.setMinimumWidth(need.width())
        self.setMaximumWidth(16777215)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.PLOT_W = max(WinrateChart.PLOT_W, self.width() - self._rest)


MAX_LINES = 7
MIN_LINE_GAMES = 100


def winrate_lines(rec: dict | None, data: dict | None, mine: str = "") -> tuple[list[dict], dict] | None:
    """`WinrateChart`'s lines and axis for one card of a `card_winrates` payload; None without figures.  "All" first, then the deck colors
    the card was drawn in most (at least MIN_LINE_GAMES), and always your own colors `mine` when there is a row for them (bold)."""
    if not rec or not data or not data.get("available"):
        return None
    rows = [r for r in rec["rows"] if r["n"] >= MIN_LINE_GAMES][:MAX_LINES - 1]
    own = CW.row_for(rec, mine) if mine else None
    if own is not None and own not in rows:
        rows = rows[:MAX_LINES - 2] + [own]
    lines: list[dict] = []
    for key, n, wr, base in [("All", rec["n"], rec["wr"], data["deck_wr"])] + [
            (r["key"], r["n"], r["wr"], (data["colors"].get(r["key"]) or {}).get("wr")) for r in rows]:
        lines.append(dict(label=key, n=n, text=f"{wr:.1f}%" + ("" if base is None else f"  {wr - base:+.1f}"),
                          bold=bool(mine) and key == mine, link=None if base is None else (base, wr),
                          dots=[(base, False, "base"), (wr, True, "main")], gap_before=len(lines) == 1))
    vals = [v for ln in lines for v, _b, _k in ln["dots"] if v is not None]
    lo, hi = min(vals), max(vals)
    return lines, dict(lo=lo - 1.0, hi=hi + 1.0, step=max(2.0, nice_step(max(hi - lo, 4.0), 3)), fmt=lambda v: f"{v:.0f}%")
