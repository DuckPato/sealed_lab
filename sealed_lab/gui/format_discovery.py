"""Format Discovery pages: Meta map, Archetypes (profile), Card relations (hosting Cards by color pair and Pair
specialists via a top switch), and Over time.

Visual design: headline tiles, color pips, card picture rows (reusing `gui/card_grid.CardTile` + `ImageStore`),
diverging structure bars with close-to-average fold, quadrant-shaded meta map, compact trend sparkline table,
and a single compact header line with an info (ⓘ) popup holding the methodological notes.

Built against `sealed_lab/discovery.py` and `docs/format_discovery/PLAN.md` sections 3 & 5.  Deliberately does NOT
include a matchup matrix, a pair-synergy graph, or enabler/payoff labels.
"""
from __future__ import annotations

import logging
import math
import weakref
from html import escape
from typing import Any

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSize, QStringListModel, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QFontMetrics,
    QFontMetricsF,
    QIcon,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCompleter,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from sealed_lab import role_rules as RR

from . import helptext as H
from .card_grid import CardTile
from .deckbuilder import ImageStore
from .widgets import (
    MTG_COLORS,
    CardPreview,
    Collapsible,
    ColorPips,
    ElidedCombo,
    ElidedLabel,
    FloatingCardPreview,
    FlowLayout,
    FullTextTipDelegate,
    SetCombo,
    Splitter,
    apply_page_layout,
    elide_wrapped,
    empty_state,
    heading_font,
    is_dark,
    muted,
    new_settings,
    semantic,
    short_error,
    sized_font,
    with_full_text,
)
from .workers import TaskController

log = logging.getLogger(__name__)

MINUS = "\u2212"
DISCOVERY_FORMATS: tuple[tuple[str, str], ...] = (
    ("Draft", "draft"),
    ("Sealed Bo1", "bo1"),
    ("Sealed Bo3", "bo3"),
)
CATEGORY_ORDER: tuple[tuple[str, str, str], ...] = (
    ("popular_strong", "Popular and strong", "good"),
    ("niche_strong", "Niche and strong", "accent"),
    ("popular_weak", "Popular but weak", "warn"),
    ("niche_weak", "Niche and weak", "bad"),
)
CATEGORY_BY_KEY: dict[str, tuple[str, str]] = {k: (lbl, tone) for k, lbl, tone in CATEGORY_ORDER}
TREND_META: dict[str, tuple[str, str, str]] = {
    # verdict -> (arrow, plain label, semantic tone)
    "rising": ("▲", "Rising", "good"),
    "falling": ("▼", "Falling", "bad"),
    "steady": ("–", "Steady", "muted"),
    "too_few": ("", "Too few", "muted"),
}
MATCHUP_EXPLANATION = (
    "Matchups between archetypes are not shown: 17Lands records only the colors an opponent showed during the game, "
    "and that depends on how the game went (short games show fewer colors)."
)
HABIT_CAPTION = "A habit, not strength — cards most often played in the same deck (co-play lift)."
CARD_TILE_W = 118
MOVER_TILE_W = 114
HEADER_CARD_W = 176
STRUCT_CARD_THRESHOLD = 0.5
STRUCT_MV_THRESHOLD = 0.1


# --------------------------------------------------------------------------- formatting & palette helpers


def signed(v: float | None, digits: int = 1) -> str:
    if v is None:
        return "—"
    s = f"{abs(v):.{digits}f}"
    if float(s) == 0.0:
        return s
    return (MINUS if v < 0 else "+") + s


def pct(v: float | None, digits: int = 1) -> str:
    """Format a 0..1 share/rate as a percentage."""
    return "—" if v is None else f"{100.0 * v:.{digits}f}%"


def pct_int(v: float | None) -> str:
    return "—" if v is None else f"{round(100.0 * v)}%"


def interval_pts(lo: float | None, hi: float | None, digits: int = 1, unit: str = " pts") -> str:
    if lo is None or hi is None:
        return ""
    return f"[{signed(lo, digits)} to {signed(hi, digits)}{unit}]"


def interval_pct(lo: float | None, hi: float | None, digits: int = 1) -> str:
    if lo is None or hi is None:
        return ""
    return f"[{pct(lo, digits)} to {pct(hi, digits)}]"


def range_words(lo: float | None, hi: float | None, digits: int = 1) -> str:
    if lo is None or hi is None:
        return "interval unavailable"
    return f"likely between {signed(lo, digits)} and {signed(hi, digits)} points"


def is_clear_interval(lo: float | None, hi: float | None) -> bool:
    return lo is not None and hi is not None and (float(lo) > 0.0 or float(hi) < 0.0)


def clear_tone(val: float | None, lo: float | None, hi: float | None) -> str:
    """Semantic tone ('good' / 'bad') ONLY when the 95% interval strictly excludes zero; 'muted' otherwise."""
    if not is_clear_interval(lo, hi) or val is None:
        return "muted"
    return "good" if float(val) > 0.0 else "bad"


def plain_roles(roles: list[str] | None) -> list[str]:
    """Translate `role_rules` codes to plain English via `role_rules.SHORT` and drop `'creature'`."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in roles or []:
        key = str(raw or "").strip()
        if not key or key.lower() == "creature":
            continue
        label = RR.SHORT.get(key, key.replace("_", " "))
        if label.lower() == "creature" or label in seen:
            continue
        seen.add(label)
        out.append(label)
    return out


def archetype_color(colors: str) -> QColor:
    """Reuse the color pair chart's palette (`format_explorer.card_tint` / `MTG_COLORS`)."""
    from .format_explorer import card_tint

    cols = [c for c in "WUBRG" if c in (colors or "").upper()]
    if len(cols) <= 2:
        return card_tint("".join(cols))
    rgb = [QColor(MTG_COLORS[c]) for c in cols]
    n = len(rgb)
    return QColor(
        sum(c.red() for c in rgb) // n,
        sum(c.green() for c in rgb) // n,
        sum(c.blue() for c in rgb) // n,
    )


def _archetype_sort_key(a: dict) -> tuple[int, float, str]:
    """Pairs first, then triads; highest share first inside each group."""
    return (0 if a.get("kind") == "pair" else 1, -float(a.get("share") or 0.0), str(a.get("key") or ""))


def _muted_qcolor() -> QColor:
    pal = QApplication.palette()
    c = pal.color(QPalette.ColorRole.PlaceholderText)
    if c.isValid():
        return c
    a, b = pal.color(QPalette.ColorRole.WindowText), pal.color(QPalette.ColorRole.Window)
    return QColor((a.red() + b.red()) // 2, (a.green() + b.green()) // 2, (a.blue() + b.blue()) // 2)


def _rgba(c: QColor, alpha: int) -> str:
    return f"rgba({c.red()},{c.green()},{c.blue()},{alpha})"


def _nice_step(span: float, target: int = 5) -> float:
    raw = max(span, 1e-6) / max(1, target)
    for step in (0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 25.0):
        if step >= raw:
            return step
    return 50.0


def _badge_word(badge: str | None) -> str:
    return {
        "strong": "Strong",
        "likely": "Likely",
        "weak": "Weak",
    }.get(str(badge or ""), "Uncertain")


def _badge_label(badge: str | None) -> str:
    return {
        "strong": "Strong signal",
        "likely": "Likely signal",
        "weak": "Weak signal",
    }.get(str(badge or ""), "Uncertain (could be chance)")


def _make_card_frame() -> QFrame:
    f = QFrame()
    f.setProperty("card", True)
    return f


def _pips_pixmap(colors: str, d: int = 12, dpr: float = 2.0) -> QPixmap:
    """Compact row of MTG color pips as a crisp high-DPI pixmap (for tables, tiles, and rows)."""
    cols = [c for c in "WUBRG" if c in (colors or "").upper()] or [""]
    gap = 2
    w = len(cols) * d + max(0, len(cols) - 1) * gap + 2
    h = d + 2
    pm = QPixmap(int(round(w * dpr)), int(round(h * dpr)))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    x = 1.0
    for c in cols:
        fill = QColor(MTG_COLORS.get(c, "#9aa0a6"))
        ring = fill.darker(155) if c == "W" or not is_dark() else fill.lighter(120)
        p.setBrush(QBrush(fill))
        p.setPen(QPen(ring, 1.0))
        p.drawEllipse(QRectF(x, 1.0, d, d))
        x += d + gap
    p.end()
    return pm


class _MiniPips(QWidget):
    """Compact row of small MTG color pips."""

    def __init__(self, colors: str, size: int = 12, parent: QWidget | None = None):
        super().__init__(parent)
        self._colors = [c for c in "WUBRG" if c in (colors or "").upper()] or [""]
        self._size = size
        gap = 2
        self.setFixedSize(len(self._colors) * size + max(0, len(self._colors) - 1) * gap + 2, size + 2)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        d = self._size
        x = 1.0
        for c in self._colors:
            fill = QColor(MTG_COLORS.get(c, "#9aa0a6"))
            ring = fill.darker(155) if c == "W" or not is_dark() else fill.lighter(120)
            p.setBrush(QBrush(fill))
            p.setPen(QPen(ring, 1.0))
            p.drawEllipse(QRectF(x, 1.0, d, d))
            x += d + 2


def _configure_readonly_table(tbl: QTableWidget, headers: list[str], tips: list[str] | None = None) -> None:
    tbl.setColumnCount(len(headers))
    tbl.setHorizontalHeaderLabels(headers)
    tbl.verticalHeader().setVisible(False)
    tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    tbl.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    tbl.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    tbl.setAlternatingRowColors(True)
    tbl.setShowGrid(False)
    tbl.setTextElideMode(Qt.TextElideMode.ElideRight)
    tbl.setItemDelegate(FullTextTipDelegate(tbl))
    tbl.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    tbl.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    for i, h in enumerate(headers):
        item = tbl.horizontalHeaderItem(i)
        if item is not None:
            tip_text = tips[i] if tips and i < len(tips) else h
            item.setToolTip(with_full_text(tip_text, h))


def _fit_table_height(tbl: QTableWidget, min_row_h: int = 26) -> None:
    tbl.resizeRowsToContents()
    hh = tbl.horizontalHeader().sizeHint().height()
    rows_h = 0
    for r in range(tbl.rowCount()):
        rh = max(tbl.rowHeight(r), tbl.fontMetrics().height() + 8, min_row_h)
        tbl.setRowHeight(r, rh)
        rows_h += rh
    tbl.setFixedHeight(max(hh + rows_h + 6, hh + 24))


def _set_cell(tbl: QTableWidget, row: int, col: int, text: str, align: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignLeft,
              tip: str = "", color: QColor | None = None, bold: bool = False,
              icon: QIcon | None = None) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    it.setTextAlignment(align | Qt.AlignmentFlag.AlignVCenter)
    it.setToolTip(with_full_text(tip, text) if tip else text)
    if color is not None:
        it.setForeground(color)
    if bold:
        f = it.font()
        f.setBold(True)
        it.setFont(f)
    if icon is not None:
        it.setIcon(icon)
    tbl.setItem(row, col, it)
    return it


def _clear_layout(lay) -> None:
    while lay.count():
        it = lay.takeAt(0)
        w = it.widget() if it is not None else None
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()
        elif it is not None and it.layout() is not None:
            _clear_layout(it.layout())


def _structure_diff_over_threshold(row: dict) -> bool:
    name = str(row.get("name") or "")
    mean_v = row.get("mean")
    fmt_v = row.get("format_mean")
    if mean_v is None or fmt_v is None:
        return False
    thresh = STRUCT_MV_THRESHOLD if "mana" in name.lower() else STRUCT_CARD_THRESHOLD
    return abs(float(mean_v) - float(fmt_v)) >= thresh


# --------------------------------------------------------------------------- reusable visual components


class _InfoPopup(QFrame):
    """Non-modal popup anchored under the info (ⓘ) button displaying methodological notes."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("discoveryInfoPopup")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setAutoFillBackground(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(6)
        self.title_label = QLabel("About these numbers")
        self.title_label.setFont(heading_font(self.font(), 2))
        lay.addWidget(self.title_label)
        self.body_label = QLabel("")
        self.body_label.setTextFormat(Qt.TextFormat.RichText)
        self.body_label.setWordWrap(True)
        self.body_label.setMinimumWidth(340)
        self.body_label.setMaximumWidth(440)
        lay.addWidget(self.body_label)
        self._notes_plain: str = ""
        self._apply_style()

    def _apply_style(self) -> None:
        pal = QApplication.palette()
        bg = pal.color(QPalette.ColorRole.Base).name()
        bd = pal.color(QPalette.ColorRole.Mid).name()
        css = f"QFrame#discoveryInfoPopup {{ background: {bg}; border: 1px solid {bd}; border-radius: 8px; }}"
        if getattr(self, "_popup_css", None) != css:
            self._popup_css = css
            self.setStyleSheet(css)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.ApplicationPaletteChange:
            self._apply_style()
        super().changeEvent(event)

    def set_notes(self, notes: list[str]) -> None:
        clean = [str(n).strip() for n in notes if str(n).strip()]
        if not any("matchup" in n.lower() for n in clean):
            clean.append(MATCHUP_EXPLANATION)
        self._notes_plain = "\n".join(clean)
        html = "".join(f"<p style='margin:0 0 6px 0'>• {escape(n)}</p>" for n in clean)
        self.body_label.setText(html)
        self.adjustSize()

    def plain_text(self) -> str:
        return self._notes_plain

    def show_below(self, anchor: QWidget) -> None:
        self._apply_style()
        self.adjustSize()
        pos = anchor.mapToGlobal(QPoint(0, anchor.height() + 4))
        scr = QApplication.screenAt(pos) or QApplication.primaryScreen()
        if scr is not None:
            area = scr.availableGeometry()
            x = min(max(pos.x(), area.left() + 6), max(area.right() - self.width() - 6, area.left()))
            y = pos.y()
            if y + self.height() > area.bottom() - 6:
                y = max(area.top() + 6, anchor.mapToGlobal(QPoint(0, 0)).y() - self.height() - 4)
            pos = QPoint(x, y)
        self.move(pos)
        self.show()
        self.raise_()


class _InfoButton(QToolButton):
    """Compact info (ⓘ) button that pops up the methodological notes."""

    def __init__(self, popup: _InfoPopup, parent: QWidget | None = None):
        super().__init__(parent)
        self._popup = popup
        self.setObjectName("discoveryInfoBtn")
        self.setText("ⓘ")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Notes on formats, skill-adjusted estimates, and why matchups are omitted")
        self.setAccessibleName("Format Discovery notes")
        self._apply_style()
        self.clicked.connect(self._toggle)

    def _apply_style(self) -> None:
        acc = semantic()["accent"].name()
        mc = _muted_qcolor().name()
        css = (
            f"QToolButton#discoveryInfoBtn {{ color: {mc}; border: none; padding: 1px 6px; font-weight: 600; }}"
            f"QToolButton#discoveryInfoBtn:hover {{ color: {acc}; }}"
        )
        if getattr(self, "_btn_css", None) != css:
            self._btn_css = css
            self.setStyleSheet(css)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.ApplicationPaletteChange:
            self._apply_style()
        super().changeEvent(event)

    def _toggle(self) -> None:
        if self._popup.isVisible():
            self._popup.hide()
        else:
            self._popup.show_below(self)


class _CategoryChip(QLabel):
    """Small colored pill showing a meta-map category (e.g. 'Popular and strong')."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._tone = "accent"
        self.setFont(sized_font(self.font(), -1.0, bold=True))
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setVisible(False)

    def set_category(self, category: str | None) -> None:
        key = str(category or "unclear")
        meta = CATEGORY_BY_KEY.get(key)
        if not meta:
            self.setVisible(False)
            self.setText("")
            return
        label, tone = meta
        self._tone = tone
        self.setText(label)
        self._apply_style()
        self.setVisible(True)

    def _apply_style(self) -> None:
        c = semantic().get(self._tone, semantic()["accent"])
        css = (
            f"QLabel {{ color: {c.name()}; background: {_rgba(c, 34)}; "
            f"border: 1px solid {_rgba(c, 130)}; border-radius: 8px; padding: 2px 8px; }}"
        )
        if getattr(self, "_chip_css", None) != css:
            self._chip_css = css
            self.setStyleSheet(css)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.ApplicationPaletteChange and self.isVisible():
            self._apply_style()
        super().changeEvent(event)


class _HeadlineTile(QFrame):
    """Compact metric card for the Archetype profile's 4-tile headline row."""

    def __init__(self, caption: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setProperty("card", True)
        self.setBackgroundRole(QPalette.ColorRole.AlternateBase)
        self.setAutoFillBackground(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(11, 8, 11, 8)
        lay.setSpacing(2)
        self.caption = muted(QLabel(caption))
        self.caption.setFont(sized_font(self.font(), -1.0))
        self.caption.setWordWrap(True)
        self.value = QLabel("—")
        self.value.setFont(sized_font(self.font(), 4.0, bold=True))
        self.sub = muted(QLabel(""))
        self.sub.setFont(sized_font(self.font(), -1.0))
        self.sub.setWordWrap(True)
        self._roles: tuple[str | None, str | None] = (None, None)
        lay.addWidget(self.caption)
        lay.addWidget(self.value)
        lay.addWidget(self.sub)
        lay.addStretch(1)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

    def set(self, value: str, sub: str = "", *, role: str | None = None, sub_role: str | None = None, tip: str = "") -> None:
        self.value.setText(value)
        self.sub.setText(sub)
        self.sub.setVisible(bool(sub))
        self._roles = (role, sub_role)
        self._apply_colors()
        for w in (self, self.caption, self.value, self.sub):
            w.setToolTip(tip)

    def _apply_colors(self) -> None:
        role, sub_role = self._roles
        sem = semantic()
        pal = QApplication.palette()
        vp = self.value.palette()
        vc = sem.get(role) if role in sem else (pal.color(QPalette.ColorRole.PlaceholderText) if role == "muted" else None)
        vp.setColor(QPalette.ColorRole.WindowText, vc or pal.color(QPalette.ColorRole.WindowText))
        self.value.setPalette(vp)

        sp = self.sub.palette()
        sc = sem.get(sub_role) if sub_role in sem else None
        sp.setColor(QPalette.ColorRole.PlaceholderText, sc or pal.color(QPalette.ColorRole.PlaceholderText))
        self.sub.setPalette(sp)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.ApplicationPaletteChange:
            self._apply_colors()
        super().changeEvent(event)


class DiscoveryCardTile(CardTile):
    """Card picture tile reusing `gui/card_grid.CardTile` with `ImageStore`.

    Shows a rounded value/metric chip and muted subtitle under the card picture; hover shows `FloatingCardPreview`,
    and left-click emits `cardClicked(name)` (navigating to Card relations) unless `clickable=False`.
    """

    cardClicked = Signal(str)

    def __init__(
        self,
        store: ImageStore,
        set_code: str,
        card: dict[str, Any],
        width: int,
        chip_text: str = "",
        chip_tone: str = "muted",
        sub_text: str = "",
        sub_tone: str = "muted",
        *,
        preview: FloatingCardPreview | None = None,
        preview_caption: str = "",
        tooltip: str = "",
        clickable: bool = True,
        parent: QWidget | None = None,
    ):
        self._chip_text = chip_text
        self._chip_tone = chip_tone
        self._sub_text = sub_text
        self._sub_tone = sub_tone
        self._preview = preview
        self._preview_caption = preview_caption
        self._clickable = clickable
        lines: list[tuple[str, str]] = []
        if chip_text:
            lines.append((chip_text, chip_tone))
        if sub_text:
            lines.append((sub_text, sub_tone))
        super().__init__(store, set_code, card, width, lines, badge="", tooltip=tooltip, parent=parent)
        if card.get("name"):
            store.pixmap(set_code, str(card["name"]), width)      # ask for the picture now, not only once scrolled into view
        if not clickable:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        ref = weakref.ref(self)

        def _on_ready(nm: str) -> None:
            obj = ref()
            if obj is not None and nm == str(obj.card.get("name") or ""):
                try:
                    obj.update()
                except RuntimeError:
                    pass

        self._ready_cb = _on_ready
        store.ready.connect(_on_ready)

    def _chip_h(self) -> int:
        return self.fontMetrics().height() + 6 if self._chip_text else 0

    def _sub_h(self) -> int:
        return self.fontMetrics().height() + 2 if self._sub_text else 0

    def sizeHint(self) -> QSize:
        extra = (4 + self._chip_h() if self._chip_text else 0) + (2 + self._sub_h() if self._sub_text else 0)
        return QSize(self.card_w + 6, self._art_h() + 6 + extra)

    def enterEvent(self, event) -> None:
        self.active = True
        self.update()
        if self._preview is not None and self.set_code:
            name = str(self.card.get("name") or "")
            if name:
                self._preview.show_card(self.set_code, name, self._preview_caption, QCursor.pos())
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.active = False
        self.update()
        if self._preview is not None:
            self._preview.hide()
        super().leaveEvent(event)

    def hideEvent(self, event) -> None:
        if self._preview is not None:
            self._preview.hide()
        super().hideEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if self._preview is not None:
                self._preview.hide()
            if self._clickable:
                name = str(self.card.get("name") or "")
                if name:
                    self.cardClicked.emit(name)
                event.accept()
                return
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.TextAntialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        pal, sem = QApplication.palette(), semantic()
        name = str(self.card.get("name") or "")
        r = QRectF(3.0, 3.0, float(self.card_w), float(self._art_h()))
        corner = max(3.0, self.card_w * 0.05)
        pm = self.store.pixmap(self.set_code, name, self.card_w, self.devicePixelRatioF()) if name else None
        if pm is not None:
            clip = QPainterPath()
            clip.addRoundedRect(r, corner, corner)
            p.save()
            p.setClipPath(clip)
            p.drawPixmap(r.toRect(), pm)
            p.restore()
        else:
            tint = archetype_color(str(self.card.get("colors") or ""))
            fill = QColor(tint)
            fill.setAlpha(65 if not is_dark() else 80)
            p.setPen(QPen(tint.darker(120) if not is_dark() else tint.lighter(110), 1.8))
            p.setBrush(fill)
            p.drawRoundedRect(r.adjusted(1.0, 1.0, -1.0, -1.0), corner, corner)
            p.setPen(pal.color(QPalette.ColorRole.WindowText))
            f_name = sized_font(self.font(), -0.5, bold=True)
            p.setFont(f_name)
            box = r.adjusted(6.0, 6.0, -6.0, -6.0)
            p.drawText(
                box,
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                elide_wrapped(p.fontMetrics(), name, int(box.width()), int(box.height())),
            )
        if self.active:
            p.setPen(QPen(sem["accent"], 2.4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r.adjusted(-1.0, -1.0, 1.0, 1.0), corner, corner)

        y = r.bottom() + 4.0
        if self._chip_text:
            ch = float(self._chip_h())
            cf = sized_font(self.font(), -0.5, bold=True)
            p.setFont(cf)
            fm = QFontMetricsF(cf)
            txt = p.fontMetrics().elidedText(self._chip_text, Qt.TextElideMode.ElideRight, self.card_w - 10)
            pw = min(float(self.card_w), max(46.0, fm.horizontalAdvance(txt) + 14.0))
            pr = QRectF(r.center().x() - pw / 2.0, y, pw, ch)
            if self._chip_tone in sem:
                col = sem[self._chip_tone]
                bg = QColor(col)
                bg.setAlpha(36 if not is_dark() else 52)
                bd = QColor(col)
                bd.setAlpha(140)
                fg = col
            else:
                bg = QColor(pal.color(QPalette.ColorRole.Mid))
                bg.setAlpha(45)
                bd = QColor(pal.color(QPalette.ColorRole.Mid))
                bd.setAlpha(110)
                fg = _muted_qcolor()
            p.setBrush(QBrush(bg))
            p.setPen(QPen(bd, 1.0))
            p.drawRoundedRect(pr, ch / 2.0, ch / 2.0)
            p.setPen(fg)
            p.drawText(pr, Qt.AlignmentFlag.AlignCenter, txt)
            y += ch + 2.0

        if self._sub_text:
            sh = float(self._sub_h())
            sf = sized_font(self.font(), -1.0)
            p.setFont(sf)
            p.setPen(sem.get(self._sub_tone) or _muted_qcolor())
            stxt = p.fontMetrics().elidedText(self._sub_text, Qt.TextElideMode.ElideRight, self.card_w)
            p.drawText(QRectF(3.0, y, float(self.card_w), sh), Qt.AlignmentFlag.AlignCenter, stxt)
        p.end()


class _HoverCardLink(QPushButton):
    """Flat clickable card link (used in winners bars & variant cluster lists): hover = FloatingCardPreview, click = Card relations."""

    cardClicked = Signal(str)
    elides = True

    def __init__(self, card_name: str, set_code_fn, preview: FloatingCardPreview, caption: str = "",
                 parent: QWidget | None = None):
        super().__init__(card_name, parent)
        self._card_name = card_name
        self._set_code_fn = set_code_fn
        self._preview = preview
        self._caption = caption
        self.setFlat(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.setToolTip(with_full_text(caption or "Click to open Card relations", card_name))
        self._apply_style()
        self.clicked.connect(lambda: self.cardClicked.emit(self._card_name))

    def full_text(self) -> str:
        return self._card_name

    def is_elided(self) -> bool:
        return self.text() != self._card_name

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        avail = max(24, self.width() - 10)
        el = QFontMetrics(self.font()).elidedText(self._card_name, Qt.TextElideMode.ElideRight, avail)
        if el != self.text():
            self.setText(el)

    def _apply_style(self) -> None:
        acc = semantic()["accent"].name()
        css = (
            f"QPushButton {{ color: {acc}; border: none; padding: 1px 5px; text-align: left; font-weight: 600; }}"
            f"QPushButton:hover {{ text-decoration: underline; }}"
        )
        if getattr(self, "_styled_css", None) != css:
            self._styled_css = css
            self.setStyleSheet(css)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.ApplicationPaletteChange:
            self._apply_style()
        super().changeEvent(event)

    def enterEvent(self, event) -> None:
        sc = self._set_code_fn()
        if sc:
            self._preview.show_card(sc, self._card_name, self._caption, QCursor.pos())
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._preview.hide()
        super().leaveEvent(event)

    def hideEvent(self, event) -> None:
        self._preview.hide()
        super().hideEvent(event)


class _ArchetypeLink(QPushButton):
    """Flat clickable archetype link that opens the Archetypes profile."""

    archetypeClicked = Signal(str)

    def __init__(self, key: str, label: str, colors: str, muted_look: bool = False, parent: QWidget | None = None):
        super().__init__(label, parent)
        self._key = key
        self._colors = colors
        self._muted_look = muted_look
        self.setFlat(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.setToolTip(with_full_text(f"Open {label} profile", label))
        self._apply_style()
        self.clicked.connect(lambda: self.archetypeClicked.emit(self._key))

    def _apply_style(self) -> None:
        col = _muted_qcolor().name() if self._muted_look else semantic()["accent"].name()
        weight = "500" if self._muted_look else "600"
        css = (
            f"QPushButton {{ color: {col}; border: none; padding: 1px 5px; text-align: left; font-weight: {weight}; }}"
            f"QPushButton:hover {{ text-decoration: underline; }}"
        )
        if getattr(self, "_styled_css", None) != css:
            self._styled_css = css
            self.setStyleSheet(css)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.ApplicationPaletteChange:
            self._apply_style()
        super().changeEvent(event)


# --------------------------------------------------------------------------- shared controller & compact header


class DiscoveryController(QObject):
    """Shared state and worker-thread loader for the four Format Discovery pages."""

    setsChanged = Signal()
    choiceChanged = Signal(str, str)        # set_code, fmt
    stateChanged = Signal()                 # state, data, message changed

    def __init__(self, api: Any, parent: QWidget | None = None):
        super().__init__(parent)
        self.api = api
        self.statuses: dict[str, Any] = {}
        self._built: dict[str, str] = {}
        self.calculating: set[str] = set()
        self.set_code: str = ""
        self.fmt: str = "draft"
        self.cache: dict[tuple[str, str], dict] = {}
        self._card_names_cache: dict[str, list[str]] = {}
        self._card_colors_cache: dict[str, dict[str, str]] = {}
        self.data: dict | None = None
        self.state: str = "empty"           # loading | ready | empty | error
        self.message: str = "No set has game data yet.  Calculate a set on the Sets tab first."
        self.active: bool = False
        self._want: tuple[str, str] | None = None
        self._loading: tuple[str, str] | None = None
        self._force_next: bool = False
        self._mode: str = ""
        self.task = TaskController(self)
        self.task.result.connect(self._on_result)
        self.task.error.connect(self._on_error)
        self.task.ended.connect(self._pump)

    def available_sets(self) -> list[str]:
        return list(self.statuses)

    def fmt_label(self, fmt: str | None = None) -> str:
        f = fmt or self.fmt
        return {"draft": "Premier Draft", "bo1": "Sealed Bo1", "bo3": "Sealed Bo3"}.get(f, f)

    def _load_card_index(self, sc: str) -> None:
        if sc in self._card_colors_cache:
            return
        cmap: dict[str, str] = {}
        try:
            info = self.api.card_info(sc) or {}
            for d in info.values():
                if isinstance(d, dict) and d.get("name"):
                    nm = str(d["name"])
                    cols = str(d.get("colors") or "")
                    cmap[nm] = cols
                    if " // " in nm:
                        cmap[nm.split(" // ")[0]] = cols
        except Exception:  # noqa: BLE001
            cmap = {}
        self._card_colors_cache[sc] = cmap

    def card_colors(self, name: str, set_code: str | None = None) -> str:
        sc = (set_code or self.set_code or "").upper()
        if not sc or not name:
            return ""
        self._load_card_index(sc)
        cmap = self._card_colors_cache.get(sc) or {}
        return cmap.get(name) or cmap.get(name.split(" // ")[0]) or ""

    def card_names(self, set_code: str | None = None) -> list[str]:
        sc = (set_code or self.set_code or "").upper()
        if not sc:
            return []
        if sc in self._card_names_cache:
            return self._card_names_cache[sc]
        names: list[str] = []
        try:
            info = self.api.card_info(sc) or {}
            names = sorted(
                {str(d["name"]).split(" // ")[0] for d in info.values()
                 if isinstance(d, dict) and d.get("name") and not d.get("is_basic")}
            )
        except Exception:  # noqa: BLE001
            names = []
        if not names:
            try:
                names = sorted({str(n).split(" // ")[0] for n in (self.api.deck_search_cards(sc) or []) if n})
            except Exception:  # noqa: BLE001
                names = []
        if not names and self.data and self.data.get("set_code") == sc:
            seen: set[str] = set()
            for prof in (self.data.get("profiles") or {}).values():
                for lst in (prof.get("cards") or {}).values():
                    for c in lst:
                        if c.get("name"):
                            seen.add(str(c["name"]))
            names = sorted(seen)
        if names:
            self._card_names_cache[sc] = names
        return names

    def notes(self) -> list[str]:
        data = self.data or {}
        raw = [str(n).strip() for n in (data.get("notes") or []) if str(n).strip()]
        if not any("matchup" in n.lower() for n in raw):
            raw.append(MATCHUP_EXPLANATION)
        return raw

    def refresh_sets(self, statuses: list) -> None:
        self.statuses = {
            st.set_code: st
            for st in statuses
            if (getattr(st, "has_corpus", False) and not getattr(st, "provisional", False))
            or (getattr(st, "provisional", False) and getattr(st, "has_model", False))
        }
        prev = self.set_code or str(new_settings().value("formatexplorer/set", "") or "")
        new_sc = prev if prev in self.statuses else (next(iter(self.statuses)) if self.statuses else "")

        for code, st in self.statuses.items():
            built = str(getattr(st, "built_at", "") or "")
            if self._built.get(code) not in (None, built):
                self.cache = {k: v for k, v in self.cache.items() if k[0] != code}
                self._card_names_cache.pop(code, None)
                self._card_colors_cache.pop(code, None)
                if self.data is not None and self.data.get("set_code") == code:
                    self.data = None
            self._built[code] = built

        changed_sc = new_sc != self.set_code
        self.set_code = new_sc
        self.setsChanged.emit()
        if changed_sc:
            self.choiceChanged.emit(self.set_code, self.fmt)
        if not self.statuses:
            self.data = None
            self._want = None
            self._set_state("empty", "No set has game data yet.  Calculate a set on the Sets tab first.")
        else:
            self._sync_data(load_if_active=True)

    def set_calculating(self, sets: set[str]) -> None:
        self.calculating = {s.upper() for s in sets}
        for s in self.calculating:
            self.cache = {k: v for k, v in self.cache.items() if k[0] != s}
            self._card_names_cache.pop(s, None)
            self._card_colors_cache.pop(s, None)
        if self.set_code and self.set_code in self.calculating:
            self.data = None
            self._want = None
            self._set_state("empty", f"{self.set_code} is being recalculated: Format Discovery returns when the calculation finishes.")
        elif self.statuses:
            self._sync_data(load_if_active=True)

    def set_mode(self, mode: str) -> None:
        mode = "draft" if mode == "draft" else "sealed"
        if mode == self._mode:
            return
        self._mode = mode
        if mode == "draft" and self.fmt != "draft":
            self.set_choice(fmt="draft", save=False)
        elif mode == "sealed" and self.fmt == "draft":
            self.set_choice(fmt="bo1", save=False)

    def sync_set_from_external(self, set_code: str) -> None:
        sc = (set_code or "").upper()
        if sc and sc in self.statuses and sc != self.set_code:
            self.set_choice(set_code=sc, save=False)

    def set_choice(self, set_code: str | None = None, fmt: str | None = None, *, save: bool = True, force: bool = False) -> None:
        new_sc = self.set_code if set_code is None else str(set_code).upper()
        new_fmt = self.fmt if fmt is None else str(fmt).lower()
        if new_fmt not in ("draft", "bo1", "bo3"):
            new_fmt = "draft"
        changed = (new_sc != self.set_code) or (new_fmt != self.fmt)
        self.set_code = new_sc
        self.fmt = new_fmt
        if save and self.set_code:
            new_settings().setValue("formatexplorer/set", self.set_code)
        if changed:
            self.choiceChanged.emit(self.set_code, self.fmt)
        self._sync_data(load_if_active=True, force=force)

    def activate(self) -> None:
        self.active = True
        self._sync_data(load_if_active=True)

    def reload(self, force: bool = True) -> None:
        self.active = True
        self._sync_data(load_if_active=True, force=force)

    def _set_state(self, state: str, message: str = "") -> None:
        self.state = state
        self.message = message
        self.stateChanged.emit()

    def _sync_data(self, *, load_if_active: bool, force: bool = False) -> None:
        sc = self.set_code
        if not sc:
            self.data = None
            self._want = None
            self._set_state("empty", "No set has game data yet.  Calculate a set on the Sets tab first.")
            return
        if sc in self.calculating:
            self.data = None
            self._want = None
            self._set_state("empty", f"{sc} is being recalculated: Format Discovery returns when the calculation finishes.")
            return
        key = (sc, self.fmt)
        if force:
            self.cache.pop(key, None)
        if key in self.cache:
            self._want = None
            self._adopt(self.cache[key])
            return
        if not force and self.data is not None and (self.data.get("set_code"), self.data.get("fmt")) == key and self.state == "ready":
            return
        if not load_if_active or not self.active:
            return
        self._want = key
        self._force_next = force
        self.data = None
        self._set_state("loading", f"Loading {sc} ({self.fmt_label()})…  The first time can take a few seconds.")
        self._pump()

    def _pump(self) -> None:
        if self.task.running or self._want is None:
            return
        key = self._want
        if key[0] in self.calculating:
            return
        if not self._force_next and key in self.cache:
            self._want = None
            self._adopt(self.cache[key])
            return
        sc, fmt = key
        refresh = self._force_next
        self._force_next = False
        self._loading = key
        api = self.api
        self.task.run(
            lambda progress, cancel: (key, api.discovery(sc, fmt, refresh=refresh)),
            label=f"format discovery {sc} {fmt}",
        )

    def _on_result(self, res: object) -> None:
        key, data = res  # type: ignore[misc]
        self._loading = None
        self.cache[key] = data
        if key == (self.set_code, self.fmt):
            self._want = None
            self._adopt(data)
        elif self._want == key:
            self._want = None

    def _on_error(self, tb: str) -> None:
        failed, self._loading = self._loading, None
        if self._want is not None and self._want != failed:
            return
        want, self._want = self._want, None
        if "Cancelled" in tb:
            return
        self.data = None
        if "SetBusy" in tb:
            sc = want[0] if want else self.set_code
            self._set_state("empty", f"{sc} is being recalculated: Format Discovery returns when the calculation finishes.")
        else:
            self._set_state("error", short_error(tb))

    def _adopt(self, data: dict) -> None:
        self.data = data
        archetypes = data.get("archetypes") or []
        n_games = int(data.get("n_games") or 0)
        if data.get("available") is False or not archetypes or n_games <= 0:
            reason = str(data.get("reason") or "").strip()
            if not reason:
                notes = [str(n).strip() for n in (data.get("notes") or []) if str(n).strip()]
                reason = notes[0] if notes else ""
            if reason and "not enough games" in reason.lower():
                msg = reason
            elif reason:
                msg = f"Not enough games of this format ({self.fmt_label()}).  {reason}"
            else:
                msg = f"Not enough games of this format ({self.fmt_label()}) for {self.set_code}."
            self._set_state("empty", msg)
            return
        self._set_state("ready", "")

    def wait(self, ms: int = 8000) -> None:
        self.task.wait(ms)


class DiscoveryHeader(QWidget):
    """Shared top bar for every Format Discovery page: Set picker, format switch, Refresh, optional page
    controls, and ONE compact muted summary line plus an info (ⓘ) button whose popup holds the notes."""

    def __init__(self, ctrl: DiscoveryController, extra_widgets: list[QWidget] | None = None,
                 show_summary_line: bool = True, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctrl = ctrl
        self._show_summary_line = show_summary_line
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)

        bar_host = QWidget()
        self.flow = FlowLayout(bar_host, spacing=8)

        set_wrap = QWidget()
        sl = QHBoxLayout(set_wrap)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(6)
        sl.addWidget(QLabel("Set"))
        self.set_combo = SetCombo(ctrl.api)
        self.set_combo.setToolTip("Set to explore (shared across Format Discovery pages)")
        self.set_combo.activated.connect(self._on_set_activated)
        sl.addWidget(self.set_combo)
        self.flow.addWidget(set_wrap)

        fmt_frame = _make_card_frame()
        fl = QHBoxLayout(fmt_frame)
        fl.setContentsMargins(3, 2, 3, 2)
        fl.setSpacing(3)
        self.fmt_group = QButtonGroup(self)
        self.fmt_group.setExclusive(True)
        self.fmt_buttons: dict[str, QPushButton] = {}
        for label, key in DISCOVERY_FORMATS:
            b = QPushButton(label)
            b.setCheckable(True)
            b.setToolTip(f"Show {label} games only (formats are never mixed)")
            b.setStyleSheet("QPushButton { padding: 0.2em 0.7em; border-radius: 0.3em; }")
            b.clicked.connect(lambda _c=False, k=key: self.ctrl.set_choice(fmt=k))
            self.fmt_group.addButton(b)
            self.fmt_buttons[key] = b
            fl.addWidget(b)
        self.flow.addWidget(fmt_frame)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setToolTip("Recompute Format Discovery from the current game files")
        self.refresh_btn.clicked.connect(lambda: self.ctrl.reload(force=True))
        self.flow.addWidget(self.refresh_btn)

        for w in extra_widgets or []:
            self.flow.addWidget(w)

        outer.addWidget(bar_host)

        # Compact single-line metadata + ⓘ popup (no two-line disclaimer)
        self.info_popup = _InfoPopup(self)
        self.meta_row = QWidget()
        ml = QHBoxLayout(self.meta_row)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(4)
        self.summary_label = muted(ElidedLabel(""))
        self.summary_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        ml.addWidget(self.summary_label, 0)
        self.info_btn = _InfoButton(self.info_popup, self.meta_row)
        ml.addWidget(self.info_btn, 0)
        ml.addStretch(1)
        self.meta_row.setVisible(False)
        outer.addWidget(self.meta_row)

        self.ctrl.setsChanged.connect(self._sync_sets)
        self.ctrl.choiceChanged.connect(self._sync_choice)
        self.ctrl.stateChanged.connect(self._sync_summary)
        self._sync_sets()
        self._sync_choice(ctrl.set_code, ctrl.fmt)
        self._sync_summary()

    def _on_set_activated(self, _index: int) -> None:
        sc = str(self.set_combo.currentData() or "")
        if sc:
            self.ctrl.set_choice(set_code=sc)

    def _sync_sets(self) -> None:
        codes = self.ctrl.available_sets()
        self.set_combo.blockSignals(True)
        self.set_combo.set_codes(codes, keep=self.ctrl.set_code, default_index=0 if codes else None)
        self.set_combo.blockSignals(False)
        self.refresh_btn.setEnabled(bool(codes))

    def _sync_choice(self, sc: str, fmt: str) -> None:
        self.set_combo.blockSignals(True)
        ix = self.set_combo.findData(sc)
        if ix >= 0 and self.set_combo.currentIndex() != ix:
            self.set_combo.setCurrentIndex(ix)
        self.set_combo.blockSignals(False)
        if fmt in self.fmt_buttons:
            self.fmt_buttons[fmt].setChecked(True)

    def _sync_summary(self) -> None:
        data = self.ctrl.data
        if self.ctrl.state == "ready" and data:
            parts = [
                f"{data.get('set_code', self.ctrl.set_code)} · {data.get('fmt_label', self.ctrl.fmt_label())}",
                f"{int(data.get('n_games') or 0):,} games · {int(data.get('n_decks') or 0):,} decks",
            ]
            d0, d1 = str(data.get("date_from") or ""), str(data.get("date_to") or "")
            if d0 and d1:
                parts.append(f"{d0} to {d1}")
            self.summary_label.setText("  ·  ".join(parts))
            self.info_popup.set_notes(self.ctrl.notes())
            self.meta_row.setVisible(self._show_summary_line)
        else:
            self.summary_label.setText("")
            self.info_popup.set_notes([])
            self.meta_row.setVisible(False)


class _StateStack(QStackedWidget):
    """Four-state page body: content, loading, empty, or error (with Try again button)."""

    retryRequested = Signal()

    def __init__(self, content: QWidget, parent: QWidget | None = None):
        super().__init__(parent)
        self.content = content
        self.loading_label = empty_state("Loading…")
        self.empty_label = empty_state("Not enough games of this format.")

        err_host = QWidget()
        el = QVBoxLayout(err_host)
        el.setContentsMargins(24, 24, 24, 24)
        el.setSpacing(10)
        el.addStretch(1)
        self.error_title = QLabel("Could not load Format Discovery")
        self.error_title.setFont(heading_font(self.font(), 2))
        self.error_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.error_title.setWordWrap(True)
        el.addWidget(self.error_title)
        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        muted(self.error_label)
        el.addWidget(self.error_label)
        row = QHBoxLayout()
        row.addStretch(1)
        self.retry_btn = QPushButton("Try again")
        self.retry_btn.clicked.connect(self.retryRequested.emit)
        row.addWidget(self.retry_btn)
        row.addStretch(1)
        el.addLayout(row)
        el.addStretch(1)
        self.error_widget = err_host

        self.addWidget(self.content)
        self.addWidget(self.loading_label)
        self.addWidget(self.empty_label)
        self.addWidget(self.error_widget)

    def show_content(self) -> None:
        self.setCurrentWidget(self.content)

    def show_loading(self, msg: str) -> None:
        self.loading_label.setText(msg or "Loading…")
        self.setCurrentWidget(self.loading_label)

    def show_empty(self, msg: str) -> None:
        self.empty_label.setText(msg or "Not enough games of this format.")
        self.setCurrentWidget(self.empty_label)

    def show_error(self, msg: str) -> None:
        self.error_label.setText(msg or "Unexpected error.")
        self.setCurrentWidget(self.error_widget)


# --------------------------------------------------------------------------- Page 1: Meta map


class _MetaCategoryTile(QFrame):
    """Small visual tile in the Meta map side panel: pips, name, colored effect (only when clear), share."""

    clicked = Signal(str)
    hovered = Signal(object)            # key str or None

    def __init__(self, archetype: dict, parent: QWidget | None = None):
        super().__init__(parent)
        self._arch = archetype
        self._key = str(archetype.get("key") or "")
        self._hot = False
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(2)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(6)
        top.addWidget(_MiniPips(str(archetype.get("colors") or ""), size=11), 0, Qt.AlignmentFlag.AlignVCenter)
        self.name_lbl = ElidedLabel(str(archetype.get("label") or self._key))
        self.name_lbl.setFont(sized_font(self.font(), 0.0, bold=True))
        top.addWidget(self.name_lbl, 1)
        lay.addLayout(top)

        bot = QHBoxLayout()
        bot.setContentsMargins(0, 0, 0, 0)
        bot.setSpacing(8)
        eff = archetype.get("effect_pp")
        tone = clear_tone(eff, archetype.get("lo_pp"), archetype.get("hi_pp"))
        self.eff_lbl = QLabel(f"{signed(eff)} pts")
        self.eff_lbl.setFont(sized_font(self.font(), -0.5, bold=True))
        self._tone = tone
        bot.addWidget(self.eff_lbl)
        self.share_lbl = muted(QLabel(f"{pct(archetype.get('share'))} share"))
        self.share_lbl.setFont(sized_font(self.font(), -1.0))
        bot.addWidget(self.share_lbl)
        bot.addStretch(1)
        lay.addLayout(bot)

        tr = archetype.get("trend") or {}
        arrow, tlbl, _ttone = TREND_META.get(str(tr.get("verdict") or "too_few"), ("", "Too few", "muted"))
        tip = H.tip(
            escape(str(archetype.get("label") or self._key)),
            f"<b>Sample:</b> {int(archetype.get('n_decks') or 0):,} decks · {int(archetype.get('n_games') or 0):,} games",
            f"<b>Estimated effect (same-skill):</b> {signed(eff)} pts {interval_pts(archetype.get('lo_pp'), archetype.get('hi_pp'))}",
            f"<b>Observed win rate:</b> {pct(archetype.get('raw_wr'))}",
            f"<b>Share:</b> {pct(archetype.get('share'))} {interval_pct(archetype.get('share_lo'), archetype.get('share_hi'))}",
            f"<b>Trend:</b> {escape((arrow + ' ' if arrow else '') + tlbl)}",
            "<i>Click to open archetype profile.</i>",
        )
        self.setToolTip(tip)
        self._apply_style()

    def _apply_style(self) -> None:
        sem = semantic()
        pal = QApplication.palette()
        ec = sem.get(self._tone) or _muted_qcolor()
        ep = self.eff_lbl.palette()
        ep.setColor(QPalette.ColorRole.WindowText, ec)
        self.eff_lbl.setPalette(ep)
        bd = sem["accent"].name() if self._hot else pal.color(QPalette.ColorRole.Mid).name()
        bg = _rgba(sem["accent"], 22) if self._hot else pal.color(QPalette.ColorRole.Base).name()
        css = f"_MetaCategoryTile {{ background: {bg}; border: 1px solid {bd}; border-radius: 6px; }}"
        if getattr(self, "_tile_css", None) != css:
            self._tile_css = css
            self.setStyleSheet(css)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.ApplicationPaletteChange:
            self._apply_style()
        super().changeEvent(event)

    def enterEvent(self, event) -> None:
        self._hot = True
        self._apply_style()
        self.hovered.emit(self._key)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hot = False
        self._apply_style()
        self.hovered.emit(None)
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._key)
            event.accept()
            return
        super().mousePressEvent(event)


class MetaMapCanvas(QWidget):
    """Quadrant-shaded scatter plot: x = effect_pp (with horizontal 95% interval bar), y = share (%),
    split at x = 0 and y = median share with muted corner labels, hollow rings for badge=None,
    and overlap-free labels (dropping smaller colliding labels into tooltips)."""

    hovered = Signal(object)            # archetype dict or None
    clicked = Signal(str)               # archetype key

    MARGIN_L, MARGIN_R, MARGIN_T, MARGIN_B = 54, 20, 28, 44

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.archetypes: list[dict] = []
        self._hover_key: str | None = None
        self._ext_highlight_key: str | None = None
        self._points: list[tuple[dict, QPointF, float]] = []
        self._clipped: list[tuple[str, float, float]] = []
        self.drawn_labels: list[str] = []
        self.setMouseTracking(True)
        self.setMinimumSize(360, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("Format meta map scatter plot")

    def sizeHint(self) -> QSize:
        return QSize(680, 460)

    def clipped_texts(self) -> list[tuple[str, float, float]]:
        return list(self._clipped)

    def set_archetypes(self, archetypes: list[dict]) -> None:
        self.archetypes = list(archetypes)
        self._hover_key = None
        self._ext_highlight_key = None
        self._rebuild_geometry()
        self.update()

    def set_highlighted(self, key: str | None) -> None:
        if key != self._ext_highlight_key:
            self._ext_highlight_key = key
            self.update()

    def highlighted_key(self) -> str | None:
        return self._hover_key or self._ext_highlight_key

    def point_pos(self, key: str) -> QPoint | None:
        for a, pt, _rad in self._points:
            if a.get("key") == key:
                return QPoint(int(round(pt.x())), int(round(pt.y())))
        return None

    def _median_share_pct(self) -> float:
        shares = sorted(100.0 * float(a.get("share") or 0.0) for a in self.archetypes)
        if not shares:
            return 8.0
        m = len(shares) // 2
        return shares[m] if len(shares) % 2 == 1 else (shares[m - 1] + shares[m]) / 2.0

    def _axis_bounds(self) -> tuple[float, float, float, float]:
        if not self.archetypes:
            return -3.0, 3.0, 0.0, 20.0
        xs = [0.0]
        ys = [0.0]
        for a in self.archetypes:
            for k in ("effect_pp", "lo_pp", "hi_pp"):
                v = a.get(k)
                if v is not None:
                    xs.append(float(v))
            for k in ("share", "share_hi"):
                v = a.get(k)
                if v is not None:
                    ys.append(100.0 * float(v))
        x_lo, x_hi = min(xs), max(xs)
        x_pad = max(0.6, (x_hi - x_lo) * 0.12)
        y_hi = max(10.0, max(ys) * 1.16)
        return x_lo - x_pad, x_hi + x_pad, 0.0, y_hi

    def _plot_rect(self) -> QRectF:
        return QRectF(
            self.MARGIN_L,
            self.MARGIN_T,
            max(100.0, self.width() - self.MARGIN_L - self.MARGIN_R),
            max(100.0, self.height() - self.MARGIN_T - self.MARGIN_B),
        )

    def _rebuild_geometry(self) -> None:
        pr = self._plot_rect()
        x0, x1, y0, y1 = self._axis_bounds()
        span_x = max(x1 - x0, 1e-6)
        span_y = max(y1 - y0, 1e-6)
        max_nd = max((int(a.get("n_decks") or 1) for a in self.archetypes), default=1)
        min_nd = min((int(a.get("n_decks") or 1) for a in self.archetypes), default=1)
        s_lo, s_hi = math.sqrt(max(min_nd, 1)), math.sqrt(max(max_nd, 1))

        ordered = sorted(self.archetypes, key=lambda a: -int(a.get("n_decks") or 0))
        pts: list[tuple[dict, QPointF, float]] = []
        for a in ordered:
            eff = float(a.get("effect_pp") or 0.0)
            sh = 100.0 * float(a.get("share") or 0.0)
            px = pr.left() + (eff - x0) / span_x * pr.width()
            py = pr.bottom() - (sh - y0) / span_y * pr.height()
            sq = math.sqrt(max(int(a.get("n_decks") or 1), 1))
            t = 0.5 if s_hi <= s_lo else (sq - s_lo) / (s_hi - s_lo)
            rad = 7.0 + t * 11.0
            pts.append((a, QPointF(px, py), rad))
        self._points = pts

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rebuild_geometry()

    def _hit_test(self, pos: QPointF) -> dict | None:
        best: tuple[float, dict] | None = None
        for a, pt, rad in reversed(self._points):
            d = math.hypot(pos.x() - pt.x(), pos.y() - pt.y())
            if d <= max(rad + 4.0, 11.0):
                if best is None or d < best[0]:
                    best = (d, a)
        return best[1] if best is not None else None

    def _tooltip_html(self, a: dict) -> str:
        tr = a.get("trend") or {}
        arrow, t_lbl, _ = TREND_META.get(str(tr.get("verdict") or "too_few"), ("", "Too few", "muted"))
        t_ch = (
            f" ({signed(tr.get('share_change_pp'))} pts {interval_pts(tr.get('share_lo_pp'), tr.get('share_hi_pp'), unit='')})"
            if tr.get("share_change_pp") is not None
            else ""
        )
        return H.tip(
            escape(str(a.get("label") or a.get("key"))),
            f"<b>Sample:</b> {int(a.get('n_decks') or 0):,} decks · {int(a.get('n_games') or 0):,} games",
            f"<b>Win rate vs average deck:</b> {signed(a.get('effect_pp'))} pts "
            f"{interval_pts(a.get('lo_pp'), a.get('hi_pp'))} · {_badge_label(a.get('badge'))}",
            f"<b>Plain win rate:</b> {pct(a.get('raw_wr'))} (not adjusted for skill)",
            f"<b>Share of decks:</b> {pct(a.get('share'))} {interval_pct(a.get('share_lo'), a.get('share_hi'))}",
            f"<b>Trend:</b> {escape((arrow + ' ' if arrow else '') + t_lbl)}{escape(t_ch)}",
            "<i>Click to open archetype profile.</i>",
        )

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        hit = self._hit_test(event.position())
        key = hit.get("key") if hit else None
        if key != self._hover_key:
            self._hover_key = key
            self.setCursor(Qt.CursorShape.PointingHandCursor if hit else Qt.CursorShape.ArrowCursor)
            self.hovered.emit(hit)
            self.update()
        if hit is not None:
            QToolTip.showText(event.globalPosition().toPoint(), self._tooltip_html(hit), self)
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hover_key is not None:
            self._hover_key = None
            self.hovered.emit(None)
            self.update()
        QToolTip.hideText()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._hit_test(event.position())
            if hit and hit.get("key"):
                self.clicked.emit(str(hit["key"]))
                event.accept()
                return
        super().mousePressEvent(event)

    def paintEvent(self, _e) -> None:
        self._clipped = []
        self.drawn_labels = []
        self._rebuild_geometry()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)

        pal = QApplication.palette()
        sem = semantic()
        ink = pal.color(QPalette.ColorRole.WindowText)
        muted_c = _muted_qcolor()
        bg = pal.color(QPalette.ColorRole.Base)
        grid = QColor(pal.color(QPalette.ColorRole.Mid))
        grid.setAlpha(85)

        pr = self._plot_rect()
        x0, x1, y0, y1 = self._axis_bounds()
        span_x = max(x1 - x0, 1e-6)
        span_y = max(y1 - y0, 1e-6)

        def to_x(v: float) -> float:
            return pr.left() + (v - x0) / span_x * pr.width()

        def to_y(v: float) -> float:
            return pr.bottom() - (v - y0) / span_y * pr.height()

        # Plot surface + light quadrant shading split at x = 0 and y = median share
        p.setBrush(QBrush(bg))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(pr, 4.0, 4.0)

        zx = max(pr.left(), min(pr.right(), to_x(0.0)))
        my = max(pr.top(), min(pr.bottom(), to_y(self._median_share_pct())))
        q_alpha = 26 if is_dark() else 18
        quads = (
            (QRectF(zx, pr.top(), pr.right() - zx, my - pr.top()), sem["good"], "Popular and strong",
             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop),
            (QRectF(zx, my, pr.right() - zx, pr.bottom() - my), sem["accent"], "Niche and strong",
             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom),
            (QRectF(pr.left(), pr.top(), zx - pr.left(), my - pr.top()), sem["warn"], "Popular but weak",
             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop),
            (QRectF(pr.left(), my, zx - pr.left(), pr.bottom() - my), sem["bad"], "Niche and weak",
             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom),
        )
        small_f = sized_font(self.font(), -1.0)
        bold_f = sized_font(self.font(), -1.0, bold=True)
        sfm = QFontMetricsF(small_f)
        p.setFont(small_f)

        corner_boxes: list[QRectF] = []
        p.save()
        clip_path = QPainterPath()
        clip_path.addRoundedRect(pr, 4.0, 4.0)
        p.setClipPath(clip_path)
        for qr, qcol, qname, qalign in quads:
            if qr.width() > 2 and qr.height() > 2:
                fill = QColor(qcol)
                fill.setAlpha(q_alpha)
                p.fillRect(qr, fill)
                tw = sfm.horizontalAdvance(qname) + 6.0
                th = sfm.height() + 2.0
                if qr.width() >= tw + 12.0 and qr.height() >= th + 10.0:
                    cx = qr.right() - tw - 8.0 if (qalign & Qt.AlignmentFlag.AlignRight) else qr.left() + 8.0
                    cy = qr.bottom() - th - 6.0 if (qalign & Qt.AlignmentFlag.AlignBottom) else qr.top() + 6.0
                    cr = QRectF(cx, cy, tw, th)
                    corner_boxes.append(cr)
                    lbl_c = QColor(muted_c)
                    lbl_c.setAlpha(185)
                    p.setPen(lbl_c)
                    p.drawText(cr, qalign, qname)
        p.restore()

        # Frame outline
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(grid, 1.0))
        p.drawRoundedRect(pr, 4.0, 4.0)

        # Horizontal grid + Y ticks (share %)
        y_step = _nice_step(y1 - y0, 4)
        yv = 0.0
        while yv <= y1 + 1e-6:
            py = to_y(yv)
            if pr.top() <= py <= pr.bottom() + 0.5:
                p.setPen(QPen(grid, 0.7))
                p.drawLine(QPointF(pr.left(), py), QPointF(pr.right(), py))
                p.setPen(muted_c)
                p.drawText(QRectF(2.0, py - 8.0, self.MARGIN_L - 8.0, 16.0),
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{yv:.0f}%")
            yv += y_step

        # Vertical grid + X ticks (effect_pp)
        x_step = _nice_step(x1 - x0, 5)
        xv = math.ceil(x0 / x_step - 1e-9) * x_step
        while xv <= x1 + 1e-9:
            px = to_x(xv)
            if pr.left() - 0.5 <= px <= pr.right() + 0.5:
                if abs(xv) > 1e-6:
                    p.setPen(QPen(grid, 0.7))
                    p.drawLine(QPointF(px, pr.top()), QPointF(px, pr.bottom()))
                p.setPen(muted_c)
                lbl = signed(xv, 1 if x_step < 1 else 0)
                w_lbl = max(36.0, sfm.horizontalAdvance(lbl) + 6.0)
                p.drawText(QRectF(px - w_lbl / 2.0, pr.bottom() + 4.0, w_lbl, 16.0),
                           Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, lbl)
            xv += x_step

        # Median horizontal split line + x = 0 dashed "Average deck" line
        if pr.top() < my < pr.bottom():
            mpen = QPen(muted_c, 1.0, Qt.PenStyle.DotLine)
            p.setPen(mpen)
            p.drawLine(QPointF(pr.left(), my), QPointF(pr.right(), my))
        if pr.left() <= zx <= pr.right():
            p.setPen(QPen(ink, 1.3, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(zx, pr.top()), QPointF(zx, pr.bottom()))
            avg_lbl = "Average deck"
            aw = sfm.horizontalAdvance(avg_lbl) + 8.0
            ax = min(max(zx - aw / 2.0, pr.left() + 2.0), pr.right() - aw - 2.0)
            p.setPen(muted_c)
            p.drawText(QRectF(ax, 6.0, aw, 18.0), Qt.AlignmentFlag.AlignCenter, avg_lbl)

        # Axis titles
        x_title = "Win rate vs average deck (pts, same-skill players)"
        if sfm.horizontalAdvance(x_title) > pr.width():
            x_title = "Win rate vs average deck (pts)"
        p.setPen(muted_c)
        p.drawText(QRectF(pr.left(), self.height() - 18.0, pr.width(), 16.0), Qt.AlignmentFlag.AlignCenter, x_title)

        p.save()
        p.translate(14.0, pr.center().y())
        p.rotate(-90.0)
        p.drawText(QRectF(-pr.height() / 2.0, -8.0, pr.height(), 16.0), Qt.AlignmentFlag.AlignCenter, "Share of decks (%)")
        p.restore()

        active_key = self.highlighted_key()

        # Confidence interval whiskers behind points
        for a, pt, _rad in self._points:
            lo, hi = a.get("lo_pp"), a.get("hi_pp")
            if lo is None or hi is None:
                continue
            lx = max(pr.left() + 2.0, min(pr.right() - 2.0, to_x(float(lo))))
            rx = max(pr.left() + 2.0, min(pr.right() - 2.0, to_x(float(hi))))
            is_act = a.get("key") == active_key
            hollow = a.get("badge") is None
            wc = QColor(sem["accent"] if is_act else (muted_c if hollow else ink))
            wc.setAlpha(235 if is_act else (95 if hollow else 140))
            p.setPen(QPen(wc, 2.2 if is_act else 1.2))
            p.drawLine(QPointF(lx, pt.y()), QPointF(rx, pt.y()))
            p.drawLine(QPointF(lx, pt.y() - 3.0), QPointF(lx, pt.y() + 3.0))
            p.drawLine(QPointF(rx, pt.y() - 3.0), QPointF(rx, pt.y() + 3.0))

        # Archetype circles (highlight ring when hovered on canvas OR side tile)
        point_boxes: list[QRectF] = []
        for a, pt, rad in self._points:
            key = str(a.get("key") or "")
            badge = a.get("badge")
            hollow = badge is None
            is_act = key == active_key
            base_col = archetype_color(str(a.get("colors") or ""))
            ring_col = base_col.darker(135) if not is_dark() else base_col.lighter(120)

            if is_act:
                glow = QColor(sem["accent"])
                glow.setAlpha(65)
                p.setBrush(QBrush(glow))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(pt, rad + 6.0, rad + 6.0)

            if hollow:
                p.setBrush(QBrush(bg))
                p.setPen(QPen(sem["accent"] if is_act else ring_col, 2.6 if is_act else 2.1))
            else:
                fill = QColor(base_col)
                fill.setAlpha(245 if badge == "strong" else 215 if badge == "likely" else 165)
                p.setBrush(QBrush(fill))
                p.setPen(QPen(sem["accent"] if is_act else ring_col, 2.6 if is_act else 1.3))
            p.drawEllipse(pt, rad, rad)
            point_boxes.append(QRectF(pt.x() - rad, pt.y() - rad, 2.0 * rad, 2.0 * rad))

        # Overlap-free labels: largest archetypes first; drop smaller label if it would collide (kept in tooltip)
        placed: list[QRectF] = list(corner_boxes)
        label_order = sorted(self._points, key=lambda item: (item[0].get("key") != active_key, -int(item[0].get("n_decks") or 0)))
        for a, pt, rad in label_order:
            key = str(a.get("key") or "")
            is_act = key == active_key
            p.setFont(bold_f if is_act else small_f)
            fm_cur = QFontMetricsF(p.font())
            tw = fm_cur.horizontalAdvance(key) + 5.0
            th = fm_cur.height()
            d_diag = (rad + 4.0) * 0.72
            candidates = (
                QRectF(pt.x() + rad + 4.0, pt.y() - th / 2.0, tw, th),
                QRectF(pt.x() - tw / 2.0, pt.y() - rad - th - 3.0, tw, th),
                QRectF(pt.x() - rad - tw - 4.0, pt.y() - th / 2.0, tw, th),
                QRectF(pt.x() - tw / 2.0, pt.y() + rad + 3.0, tw, th),
                QRectF(pt.x() + d_diag, pt.y() - d_diag - th, tw, th),
                QRectF(pt.x() - d_diag - tw, pt.y() - d_diag - th, tw, th),
                QRectF(pt.x() + d_diag, pt.y() + d_diag, tw, th),
                QRectF(pt.x() - d_diag - tw, pt.y() + d_diag, tw, th),
            )
            chosen: QRectF | None = None
            for cand in candidates:
                if not pr.adjusted(2.0, 2.0, -2.0, -2.0).contains(cand):
                    continue
                if any(cand.adjusted(-1, -1, 1, 1).intersects(prev) for prev in placed):
                    continue
                # Avoid drawing a label on top of another point's circle
                own_box = QRectF(pt.x() - rad, pt.y() - rad, 2.0 * rad, 2.0 * rad)
                if any(cand.intersects(pb) and pb != own_box for pb in point_boxes):
                    continue
                chosen = cand
                break
            if chosen is None and is_act:
                cand = candidates[0]
                cx = min(max(cand.left(), pr.left() + 3.0), pr.right() - tw - 3.0)
                cy = min(max(cand.top(), pr.top() + 3.0), pr.bottom() - th - 3.0)
                chosen = QRectF(cx, cy, tw, th)
            if chosen is not None:
                placed.append(chosen)
                self.drawn_labels.append(key)
                p.setPen(sem["accent"] if is_act else ink)
                p.drawText(chosen, Qt.AlignmentFlag.AlignCenter, key)


class MetaMapPage(QWidget):
    """Meta map page: quadrant-shaded scatter plot on the left, visual category tile groups on the right
    (hovering a tile highlights its point on the map; clicking opens its profile)."""

    archetypeSelected = Signal(str)

    def __init__(self, ctrl: DiscoveryController, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctrl = ctrl
        self.category_tiles: dict[str, _MetaCategoryTile] = {}
        root = apply_page_layout(QVBoxLayout(self))
        self.header = DiscoveryHeader(ctrl)
        root.addWidget(self.header)

        content = QWidget()
        cl = QVBoxLayout(content)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(6)

        self.splitter = Splitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 4, 0)
        ll.setSpacing(4)
        legend = muted(ElidedLabel(
            "Circle size = decks  ·  Bars = 95% interval  ·  Hollow ring = uncertain  ·  Click any point for its profile"
        ))
        ll.addWidget(legend)

        self.canvas = MetaMapCanvas()
        self.canvas.clicked.connect(self.archetypeSelected.emit)
        ll.addWidget(self.canvas, 1)
        self.splitter.addWidget(left)

        right = QWidget()
        right.setMinimumWidth(240)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(4, 0, 0, 0)
        rl.setSpacing(6)

        self.cat_scroll = QScrollArea()
        self.cat_scroll.setWidgetResizable(True)
        self.cat_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.cat_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.cat_body = QWidget()
        self.cat_lay = QVBoxLayout(self.cat_body)
        self.cat_lay.setContentsMargins(0, 0, 4, 0)
        self.cat_lay.setSpacing(8)
        self.cat_scroll.setWidget(self.cat_body)
        rl.addWidget(self.cat_scroll, 1)

        self.splitter.addWidget(right)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setSizes([780, 340])
        cl.addWidget(self.splitter, 1)

        self.stack = _StateStack(content)
        self.stack.retryRequested.connect(lambda: self.ctrl.reload(force=True))
        root.addWidget(self.stack, 1)

        self.ctrl.stateChanged.connect(self._refresh)
        self._refresh()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.ctrl.activate()

    def _refresh(self) -> None:
        st = self.ctrl.state
        if st == "loading":
            self.stack.show_loading(self.ctrl.message)
            return
        if st == "error":
            self.stack.show_error(self.ctrl.message)
            return
        if st != "ready" or not self.ctrl.data:
            self.stack.show_empty(self.ctrl.message)
            return

        archetypes = list(self.ctrl.data.get("archetypes") or [])
        self.canvas.set_archetypes(archetypes)
        _clear_layout(self.cat_lay)
        self.category_tiles = {}
        sem = semantic()

        by_cat: dict[str, list[dict]] = {}
        unclear_n = 0
        for a in sorted(archetypes, key=_archetype_sort_key):
            cat = str(a.get("category") or "unclear")
            if cat == "unclear":
                unclear_n += 1
                continue
            by_cat.setdefault(cat, []).append(a)

        any_cat = False
        for cat_key, cat_title, tone in CATEGORY_ORDER:
            items = by_cat.get(cat_key) or []
            if not items:
                continue
            any_cat = True
            box = _make_card_frame()
            bl = QVBoxLayout(box)
            bl.setContentsMargins(9, 8, 9, 8)
            bl.setSpacing(5)
            head = QLabel(cat_title)
            head.setFont(sized_font(self.font(), 0.0, bold=True))
            head.setStyleSheet(f"QLabel {{ color: {sem[tone].name()}; }}")
            bl.addWidget(head)
            for a in items:
                tile = _MetaCategoryTile(a)
                tile.clicked.connect(self.archetypeSelected.emit)
                tile.hovered.connect(self.canvas.set_highlighted)
                self.category_tiles[str(a["key"])] = tile
                bl.addWidget(tile)
            self.cat_lay.addWidget(box)

        if not any_cat:
            note = muted(QLabel("No archetype clearly separates from the average deck yet."))
            note.setWordWrap(True)
            self.cat_lay.addWidget(note)
        if unclear_n:
            u_note = muted(QLabel(
                f"{unclear_n} near-average archetype{'s' if unclear_n != 1 else ''} shown on the map without a category label."
            ))
            u_note.setFont(sized_font(self.font(), -1.0))
            u_note.setWordWrap(True)
            self.cat_lay.addWidget(u_note)
        self.cat_lay.addStretch(1)
        self.stack.show_content()


# --------------------------------------------------------------------------- Page 2: Archetypes (Profile)


class WeeklyMiniChart(QWidget):
    """Compact two-strip weekly chart inside the Archetype Profile: share (%) on top, estimated effect_pp with
    interval whiskers on the bottom (gapping null thin weeks)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.weeks: list[dict] = []
        self.rows: list[dict] = []
        self.color: QColor = QColor("#4a90d9")
        self._hover_idx: int | None = None
        self._xs: list[float] = []
        self.setMouseTracking(True)
        self.setMinimumHeight(148)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(560, 152)

    def clipped_texts(self) -> list[tuple[str, float, float]]:
        return []

    def set_series(self, weeks: list[dict], rows: list[dict], colors: str) -> None:
        self.weeks = list(weeks)
        self.rows = sorted(list(rows), key=lambda r: int(r.get("week", 0)))
        self.color = archetype_color(colors)
        self._hover_idx = None
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._xs:
            return
        mx = event.position().x()
        best = min(range(len(self._xs)), key=lambda i: abs(self._xs[i] - mx))
        if abs(self._xs[best] - mx) <= 32.0:
            self._hover_idx = best
            r = self.rows[best]
            wi = int(r.get("week", best))
            wk = self.weeks[wi] if 0 <= wi < len(self.weeks) else {}
            dates = f"{wk.get('from', '')} to {wk.get('to', '')}".strip() or f"Week {wi + 1}"
            eff_line = (
                f"Estimated effect: {signed(r.get('effect_pp'))} pts {interval_pts(r.get('lo_pp'), r.get('hi_pp'))}"
                if r.get("effect_pp") is not None
                else "Estimated effect: too few decks this week"
            )
            tip = H.tip(
                escape(dates),
                f"Decks: {int(r.get('n_decks') or 0):,}  ·  Share: {pct(r.get('share'))} "
                f"{interval_pct(r.get('share_lo'), r.get('share_hi'))}",
                escape(eff_line),
            )
            QToolTip.showText(event.globalPosition().toPoint(), tip, self)
            self.update()
        else:
            if self._hover_idx is not None:
                self._hover_idx = None
                self.update()
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hover_idx is not None:
            self._hover_idx = None
            self.update()
        QToolTip.hideText()
        super().leaveEvent(event)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        pal = QApplication.palette()
        ink = pal.color(QPalette.ColorRole.WindowText)
        muted_c = _muted_qcolor()
        bg = pal.color(QPalette.ColorRole.Base)
        grid = QColor(pal.color(QPalette.ColorRole.Mid))
        grid.setAlpha(85)

        w, h = float(self.width()), float(self.height())
        ml, mr, mt, mb, gap = 48.0, 14.0, 18.0, 20.0, 18.0
        plot_w = max(80.0, w - ml - mr)
        strip_h = max(36.0, (h - mt - mb - gap) / 2.0)
        top_r = QRectF(ml, mt, plot_w, strip_h)
        bot_r = QRectF(ml, mt + strip_h + gap, plot_w, strip_h)

        small_f = sized_font(self.font(), -1.0)
        p.setFont(small_f)
        p.setPen(muted_c)
        p.drawText(QRectF(ml, 1.0, plot_w, 15.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   "Weekly share (%)")
        p.drawText(QRectF(ml, top_r.bottom() + 2.0, plot_w, 15.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   "Weekly effect vs average (pts)")

        for r in (top_r, bot_r):
            p.setBrush(QBrush(bg))
            p.setPen(QPen(grid, 1.0))
            p.drawRoundedRect(r, 3.0, 3.0)

        n = len(self.rows)
        if n == 0:
            self._xs = []
            return
        self._xs = [
            top_r.left() + (plot_w / 2.0 if n == 1 else (i / (n - 1)) * (plot_w - 22.0) + 11.0)
            for i in range(n)
        ]

        s_vals = [100.0 * float(r.get("share_hi") or r.get("share") or 0.0) for r in self.rows]
        s_max = max(5.0, max(s_vals) * 1.18)

        def sy(v: float) -> float:
            return top_r.bottom() - (v / s_max) * (top_r.height() - 6.0) - 3.0

        p.setPen(muted_c)
        p.drawText(QRectF(2.0, top_r.top() - 2.0, ml - 6.0, 14.0), Qt.AlignmentFlag.AlignRight, f"{s_max:.0f}%")
        p.drawText(QRectF(2.0, top_r.bottom() - 12.0, ml - 6.0, 14.0), Qt.AlignmentFlag.AlignRight, "0%")

        poly_hi = [QPointF(self._xs[i], sy(100.0 * float(r.get("share_hi") or r.get("share") or 0.0))) for i, r in enumerate(self.rows)]
        poly_lo = [QPointF(self._xs[i], sy(100.0 * float(r.get("share_lo") or r.get("share") or 0.0))) for i, r in enumerate(self.rows)]
        band_col = QColor(self.color)
        band_col.setAlpha(55)
        p.setBrush(QBrush(band_col))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(QPolygonF(poly_hi + list(reversed(poly_lo))))

        line_col = self.color.darker(125) if not is_dark() else self.color.lighter(115)
        p.setPen(QPen(line_col, 2.0))
        pts_s = [QPointF(self._xs[i], sy(100.0 * float(r.get("share") or 0.0))) for i, r in enumerate(self.rows)]
        for i in range(len(pts_s) - 1):
            p.drawLine(pts_s[i], pts_s[i + 1])
        p.setBrush(QBrush(line_col))
        for i, pt in enumerate(pts_s):
            p.drawEllipse(pt, 3.8 if i == self._hover_idx else 2.8, 3.8 if i == self._hover_idx else 2.8)

        e_nums = [0.0]
        for r in self.rows:
            for k in ("effect_pp", "lo_pp", "hi_pp"):
                if r.get(k) is not None:
                    e_nums.append(float(r[k]))
        e_lim = max(2.5, max(abs(v) for v in e_nums) * 1.15)

        def ey(v: float) -> float:
            return bot_r.bottom() - ((v + e_lim) / (2.0 * e_lim)) * (bot_r.height() - 6.0) - 3.0

        p.setPen(muted_c)
        p.drawText(QRectF(2.0, bot_r.top() - 2.0, ml - 6.0, 14.0), Qt.AlignmentFlag.AlignRight, signed(e_lim, 1))
        p.drawText(QRectF(2.0, bot_r.bottom() - 12.0, ml - 6.0, 14.0), Qt.AlignmentFlag.AlignRight, signed(-e_lim, 1))
        zy = ey(0.0)
        p.setPen(QPen(ink, 1.0, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(bot_r.left(), zy), QPointF(bot_r.right(), zy))

        prev_pt: QPointF | None = None
        for i, r in enumerate(self.rows):
            x = self._xs[i]
            eff = r.get("effect_pp")
            if eff is None:
                p.setPen(QPen(muted_c, 1.1))
                p.setBrush(QBrush(bg))
                p.drawEllipse(QPointF(x, zy), 2.8, 2.8)
                prev_pt = None
                continue
            pt = QPointF(x, ey(float(eff)))
            if r.get("lo_pp") is not None and r.get("hi_pp") is not None:
                p.setPen(QPen(line_col, 1.2))
                p.drawLine(QPointF(x, ey(float(r["lo_pp"]))), QPointF(x, ey(float(r["hi_pp"]))))
            if prev_pt is not None:
                p.setPen(QPen(line_col, 2.0))
                p.drawLine(prev_pt, pt)
            p.setPen(QPen(line_col, 1.2))
            p.setBrush(QBrush(line_col))
            p.drawEllipse(pt, 3.8 if i == self._hover_idx else 2.8, 3.8 if i == self._hover_idx else 2.8)
            prev_pt = pt

        p.setPen(muted_c)
        for i, r in enumerate(self.rows):
            wi = int(r.get("week", i))
            wk = self.weeks[wi] if 0 <= wi < len(self.weeks) else {}
            lbl = str(wk.get("from") or f"W{wi + 1}")[5:] if wk.get("from") else f"W{wi + 1}"
            p.drawText(QRectF(self._xs[i] - 24.0, bot_r.bottom() + 3.0, 48.0, 15.0),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, lbl)


STRUCT_CARD_SPAN, STRUCT_MV_SPAN = 3.0, 0.5    # half-width of the deck-difference bars: 3 cards / 0.5 mana value


class _DivergingBarWidget(QWidget):
    """Single horizontal diverging bar centered on 0 (archetype mean minus format mean)."""

    def __init__(self, diff: float, scale: float, tint: QColor, parent: QWidget | None = None):
        super().__init__(parent)
        self._diff = float(diff)
        self._scale = max(float(scale), 0.1)
        self._tint = QColor(tint)
        self.setMinimumWidth(110)
        self.setFixedHeight(20)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        mid = w / 2.0
        k = (w / 2.0 - 4.0) / self._scale
        pal = QApplication.palette()
        sem = semantic()

        track = QColor(pal.color(QPalette.ColorRole.Mid))
        track.setAlpha(40)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(track))
        p.drawRoundedRect(QRectF(2.0, 6.0, w - 4.0, h - 12.0), 3.0, 3.0)

        p.setPen(QPen(pal.color(QPalette.ColorRole.Mid), 1.0))
        p.drawLine(QPointF(mid, 2.0), QPointF(mid, h - 2.0))

        col = QColor(sem["accent"] if self._diff >= 0 else sem["warn"])
        col.setAlpha(215)
        x_end = mid + max(-self._scale, min(self._scale, self._diff)) * k
        x0, x1 = sorted((mid, x_end))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(col))
        p.drawRoundedRect(QRectF(x0, 4.0, max(3.0, x1 - x0), h - 8.0), 3.0, 3.0)


class _MagnitudeBarWidget(QWidget):
    """Horizontal bar of length |diff| / max_abs (for 'Winning decks play more / less often')."""

    def __init__(self, diff: float, max_abs: float, tone: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._frac = min(1.0, abs(float(diff)) / max(float(max_abs), 1.0))
        self._tone = tone
        self.setMinimumWidth(52)
        self.setFixedHeight(16)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        pal = QApplication.palette()
        sem = semantic()
        track = QColor(pal.color(QPalette.ColorRole.Mid))
        track.setAlpha(38)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(track))
        p.drawRoundedRect(QRectF(0.0, 4.0, w, h - 8.0), 3.0, 3.0)

        col = QColor(sem[self._tone]) if self._tone in sem else QColor(_muted_qcolor())
        col.setAlpha(215 if self._tone in sem else 130)
        p.setBrush(QBrush(col))
        bw = max(4.0, w * self._frac)
        p.drawRoundedRect(QRectF(0.0, 3.0, bw, h - 6.0), 3.0, 3.0)


class CurveCompareChart(QWidget):
    """Grouped bar chart of mana curve (`1`..`6+`) for the archetype vs the format average."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.curve: list[dict] = []
        self.color: QColor = QColor("#4a90d9")
        self._rects: list[tuple[QRectF, dict]] = []
        self.setMouseTracking(True)
        self.setMinimumSize(260, 155)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(360, 165)

    def clipped_texts(self) -> list[tuple[str, float, float]]:
        return []

    def set_curve(self, curve: list[dict], colors: str) -> None:
        self.curve = list(curve)
        self.color = archetype_color(colors)
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pt = event.position()
        for r, c in self._rects:
            if r.contains(pt):
                tip = H.tip(
                    f"Mana value {escape(str(c.get('mv', '')))}",
                    f"<b>This archetype:</b> {float(c.get('mean') or 0.0):.2f} cards",
                    f"<b>Format average:</b> {float(c.get('format_mean') or 0.0):.2f} cards",
                )
                QToolTip.showText(event.globalPosition().toPoint(), tip, self)
                return
        QToolTip.hideText()
        super().mouseMoveEvent(event)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        pal = QApplication.palette()
        ink = pal.color(QPalette.ColorRole.WindowText)
        muted_c = _muted_qcolor()
        bg = pal.color(QPalette.ColorRole.Base)
        grid = QColor(pal.color(QPalette.ColorRole.Mid))
        grid.setAlpha(85)

        w, h = float(self.width()), float(self.height())
        ml, mr, mt, mb = 32.0, 12.0, 22.0, 22.0
        pr = QRectF(ml, mt, max(80.0, w - ml - mr), max(55.0, h - mt - mb))
        small_f = sized_font(self.font(), -1.0)
        p.setFont(small_f)

        bar_col = self.color.darker(115) if not is_dark() else self.color.lighter(110)
        fmt_col = QColor(muted_c)
        fmt_col.setAlpha(135)
        p.setBrush(QBrush(bar_col))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(ml, 5.0, 10.0, 10.0), 2.0, 2.0)
        p.setPen(ink)
        p.drawText(QRectF(ml + 14.0, 1.0, 110.0, 18.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "This archetype")
        p.setBrush(QBrush(fmt_col))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(ml + 116.0, 5.0, 10.0, 10.0), 2.0, 2.0)
        p.setPen(muted_c)
        p.drawText(QRectF(ml + 130.0, 1.0, 110.0, 18.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "Format avg")

        p.setBrush(QBrush(bg))
        p.setPen(QPen(grid, 1.0))
        p.drawRoundedRect(pr, 3.0, 3.0)

        n = len(self.curve)
        self._rects = []
        if not n:
            return
        ymax = max(2.0, max(max(float(c.get("mean") or 0.0), float(c.get("format_mean") or 0.0)) for c in self.curve) * 1.18)
        p.setPen(muted_c)
        p.drawText(QRectF(2.0, pr.top() - 2.0, ml - 6.0, 14.0), Qt.AlignmentFlag.AlignRight, f"{ymax:.0f}")
        p.drawText(QRectF(2.0, pr.bottom() - 12.0, ml - 6.0, 14.0), Qt.AlignmentFlag.AlignRight, "0")

        slot_w = pr.width() / n
        bw = max(6.0, min(20.0, slot_w * 0.34))
        for i, c in enumerate(self.curve):
            cx = pr.left() + (i + 0.5) * slot_w
            v_arch = float(c.get("mean") or 0.0)
            v_fmt = float(c.get("format_mean") or 0.0)
            h_arch = (v_arch / ymax) * (pr.height() - 12.0)
            h_fmt = (v_fmt / ymax) * (pr.height() - 12.0)

            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(bar_col))
            p.drawRoundedRect(QRectF(cx - bw - 1.5, pr.bottom() - h_arch, bw, h_arch), 2.0, 2.0)
            p.setBrush(QBrush(fmt_col))
            p.drawRoundedRect(QRectF(cx + 1.5, pr.bottom() - h_fmt, bw, h_fmt), 2.0, 2.0)

            p.setPen(ink)
            p.drawText(QRectF(cx - slot_w / 2.0, pr.bottom() + 3.0, slot_w, 16.0),
                       Qt.AlignmentFlag.AlignCenter, str(c.get("mv") or ""))
            self._rects.append((QRectF(pr.left() + i * slot_w, pr.top(), slot_w, pr.height()), c))


class ArchetypeProfilePage(QWidget):
    """Visual Archetype profile matching the owner-approved layout:
    1. Header (pips, name, category chip, set/format/decks, ⓘ)
    2. Four headline tiles (Win rate vs average deck, Share of decks, Best in, Plain win rate)
    3. Compact weekly mini chart
    4. 'How its decks differ from the average deck' (diverging bars over threshold + close-to-average/curve fold)
    5. Card sections as picture rows (Best performers, Core cards, Signature cards, Cards to avoid)
    6. 'Winning decks play more / less often' (two columns with horizontal bars + clear winners.shape)
    7. Variants (one line unless found, then clusters)."""

    cardSelected = Signal(str)                       # card_name -> Card relations
    seeDecksRequested = Signal(str, str, str)        # set_code, colors, fmt -> Deck Search
    backToMetaRequested = Signal()

    def __init__(self, ctrl: DiscoveryController, store: ImageStore, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctrl = ctrl
        self.store = store
        self.preview = FloatingCardPreview(store, self)
        self._selected_key: str = ""
        self._archetype_map: dict[str, dict] = {}
        self._filling_arch: bool = False
        self.structure_bar_names: list[str] = []
        self.card_tiles: dict[str, list[DiscoveryCardTile]] = {}

        root = apply_page_layout(QVBoxLayout(self))

        pick_wrap = QWidget()
        pl = QHBoxLayout(pick_wrap)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(6)
        pl.addWidget(QLabel("Archetype"))
        self.arch_combo = ElidedCombo()
        self.arch_combo.setMinimumWidth(230)
        self.arch_combo.setToolTip("Pairs first, then triads, ordered by share of decks")
        self.arch_combo.activated.connect(self._on_arch_chosen)
        pl.addWidget(self.arch_combo)

        self.see_decks_btn = QPushButton("See real decks")
        self.see_decks_btn.setToolTip("Open Deck Search filtered to this archetype's exact colors and format")
        self.see_decks_btn.clicked.connect(self._on_see_decks)

        self.back_btn = QPushButton("Back to the meta map")
        self.back_btn.setToolTip("Return to the Meta map scatter plot")
        self.back_btn.clicked.connect(self.backToMetaRequested.emit)

        self.header = DiscoveryHeader(ctrl, extra_widgets=[pick_wrap, self.see_decks_btn, self.back_btn], show_summary_line=False)
        root.addWidget(self.header)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.body_lay = QVBoxLayout(self.body)
        self.body_lay.setContentsMargins(0, 0, 6, 12)
        self.body_lay.setSpacing(10)
        self.scroll.setWidget(self.body)

        # 1. Profile header card
        self.profile_head = _make_card_frame()
        phl = QHBoxLayout(self.profile_head)
        phl.setContentsMargins(12, 10, 12, 10)
        phl.setSpacing(10)
        self.head_pips = ColorPips()
        phl.addWidget(self.head_pips, 0, Qt.AlignmentFlag.AlignVCenter)
        self.head_name = ElidedLabel("")
        self.head_name.setFont(heading_font(self.font(), 1))
        phl.addWidget(self.head_name, 0, Qt.AlignmentFlag.AlignVCenter)
        self.category_chip = _CategoryChip()
        phl.addWidget(self.category_chip, 0, Qt.AlignmentFlag.AlignVCenter)
        phl.addStretch(1)
        self.head_meta = muted(ElidedLabel(""))
        phl.addWidget(self.head_meta, 0, Qt.AlignmentFlag.AlignVCenter)
        self.profile_info_btn = _InfoButton(self.header.info_popup, self.profile_head)
        phl.addWidget(self.profile_info_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        self.body_lay.addWidget(self.profile_head)

        # 2. Four headline tiles in a row
        tiles_row = QHBoxLayout()
        tiles_row.setContentsMargins(0, 0, 0, 0)
        tiles_row.setSpacing(8)
        self.tile_effect = _HeadlineTile("Win rate vs average deck")
        self.tile_share = _HeadlineTile("Share of decks")
        self.tile_best_in = _HeadlineTile("Best in")
        self.tile_raw_wr = _HeadlineTile("Plain win rate")
        for tile in (self.tile_effect, self.tile_share, self.tile_best_in, self.tile_raw_wr):
            tiles_row.addWidget(tile, 1)
        self.body_lay.addLayout(tiles_row)

        # 3. Compact weekly mini chart
        self.weekly_card = _make_card_frame()
        wcl = QVBoxLayout(self.weekly_card)
        wcl.setContentsMargins(12, 8, 12, 8)
        wcl.setSpacing(4)
        self.weekly_chart = WeeklyMiniChart()
        wcl.addWidget(self.weekly_chart)
        self.body_lay.addWidget(self.weekly_card)

        # 4. "How its decks differ from the average deck"
        self.struct_card = _make_card_frame()
        stl = QVBoxLayout(self.struct_card)
        stl.setContentsMargins(12, 10, 12, 10)
        stl.setSpacing(8)
        sh = QLabel("How its decks differ from the average deck")
        sh.setFont(heading_font(self.font(), 2))
        stl.addWidget(sh)
        self.struct_bars_lay = QVBoxLayout()
        self.struct_bars_lay.setSpacing(5)
        stl.addLayout(self.struct_bars_lay)

        self.struct_fold_body = QWidget()
        sfb = QVBoxLayout(self.struct_fold_body)
        sfb.setContentsMargins(0, 4, 0, 0)
        sfb.setSpacing(6)
        self.close_avg_label = muted(QLabel(""))
        self.close_avg_label.setWordWrap(True)
        sfb.addWidget(self.close_avg_label)
        curve_lbl = QLabel("Mana curve vs format average")
        curve_lbl.setFont(sized_font(self.font(), -0.5, bold=True))
        sfb.addWidget(curve_lbl)
        self.curve_chart = CurveCompareChart()
        sfb.addWidget(self.curve_chart)
        self.struct_fold = Collapsible("Close to average and mana curve (show)", self.struct_fold_body, expanded=False)
        stl.addWidget(self.struct_fold)
        self.body_lay.addWidget(self.struct_card)

        # 5. Card sections as picture rows (Best performers, Core, Signature, Avoid)
        self.cards_container = QWidget()
        self.cards_lay = QVBoxLayout(self.cards_container)
        self.cards_lay.setContentsMargins(0, 0, 0, 0)
        self.cards_lay.setSpacing(8)
        self.body_lay.addWidget(self.cards_container)

        # 6. "Winning decks play more / less often" (hidden when winners is None)
        self.winners_card = _make_card_frame()
        wl = QVBoxLayout(self.winners_card)
        wl.setContentsMargins(12, 10, 12, 10)
        wl.setSpacing(8)
        wh = QLabel("Winning decks play more / less often")
        wh.setFont(heading_font(self.font(), 2))
        wl.addWidget(wh)
        self.winners_sub = muted(QLabel(""))
        self.winners_sub.setWordWrap(True)
        wl.addWidget(self.winners_sub)
        wcols = QHBoxLayout()
        wcols.setSpacing(14)
        self.winners_more_box = QWidget()
        self.winners_more_lay = QVBoxLayout(self.winners_more_box)
        self.winners_more_lay.setContentsMargins(0, 0, 0, 0)
        self.winners_more_lay.setSpacing(4)
        self.winners_less_box = QWidget()
        self.winners_less_lay = QVBoxLayout(self.winners_less_box)
        self.winners_less_lay.setContentsMargins(0, 0, 0, 0)
        self.winners_less_lay.setSpacing(4)
        wcols.addWidget(self.winners_more_box, 1)
        wcols.addWidget(self.winners_less_box, 1)
        wl.addLayout(wcols)
        self.winners_shape_host = QWidget()
        self.winners_shape_lay = FlowLayout(self.winners_shape_host, spacing=8, clamp=True)
        self.winners_shape_host.setVisible(False)
        wl.addWidget(self.winners_shape_host)
        self.body_lay.addWidget(self.winners_card)

        # 7. Variants (one line unless found)
        self.variants_card = _make_card_frame()
        vl = QVBoxLayout(self.variants_card)
        vl.setContentsMargins(12, 9, 12, 9)
        vl.setSpacing(6)
        self.variants_head = QLabel("Variants")
        self.variants_head.setFont(heading_font(self.font(), 2))
        vl.addWidget(self.variants_head)
        self.variants_text = QLabel("")
        self.variants_text.setWordWrap(True)
        vl.addWidget(self.variants_text)
        self.variants_clusters_lay = QVBoxLayout()
        self.variants_clusters_lay.setSpacing(6)
        vl.addLayout(self.variants_clusters_lay)
        self.body_lay.addWidget(self.variants_card)
        self.body_lay.addStretch(1)

        self.stack = _StateStack(self.scroll)
        self.stack.retryRequested.connect(lambda: self.ctrl.reload(force=True))
        root.addWidget(self.stack, 1)

        self.ctrl.stateChanged.connect(self._refresh)
        self._refresh()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.ctrl.activate()

    def select_archetype(self, key: str) -> None:
        self._selected_key = str(key or "")
        ix = self.arch_combo.findData(self._selected_key)
        if ix >= 0:
            self._filling_arch = True
            try:
                self.arch_combo.setCurrentIndex(ix)
            finally:
                self._filling_arch = False
            self._render_selected()

    def selected_archetype(self) -> str:
        return str(self.arch_combo.currentData() or self._selected_key or "")

    def _on_arch_chosen(self, _index: int) -> None:
        if self._filling_arch:
            return
        self._selected_key = str(self.arch_combo.currentData() or "")
        self._render_selected()

    def _on_see_decks(self) -> None:
        key = self.selected_archetype()
        a = self._archetype_map.get(key)
        if not a or not self.ctrl.set_code:
            return
        self.seeDecksRequested.emit(self.ctrl.set_code, str(a.get("colors") or key), self.ctrl.fmt)

    def _refresh(self) -> None:
        st = self.ctrl.state
        ready = st == "ready" and bool(self.ctrl.data)
        self.arch_combo.setEnabled(ready)
        self.see_decks_btn.setEnabled(ready)
        if st == "loading":
            self.stack.show_loading(self.ctrl.message)
            return
        if st == "error":
            self.stack.show_error(self.ctrl.message)
            return
        if not ready:
            self.stack.show_empty(self.ctrl.message)
            return

        archetypes = sorted(list(self.ctrl.data.get("archetypes") or []), key=_archetype_sort_key)
        self._archetype_map = {str(a["key"]): a for a in archetypes}
        self._filling_arch = True
        try:
            self.arch_combo.clear()
            for a in archetypes:
                lbl = f"{a.get('label', a['key'])}  ({pct(a.get('share'))}, {int(a.get('n_decks') or 0):,} decks)"
                self.arch_combo.addItem(lbl, str(a["key"]))
            want = self._selected_key if self._selected_key in self._archetype_map else (str(archetypes[0]["key"]) if archetypes else "")
            ix = self.arch_combo.findData(want)
            if ix >= 0:
                self.arch_combo.setCurrentIndex(ix)
            self._selected_key = want
        finally:
            self._filling_arch = False
        self._render_selected()
        self.stack.show_content()

    def _render_selected(self) -> None:
        data = self.ctrl.data
        if not data:
            return
        key = self.selected_archetype()
        a = self._archetype_map.get(key)
        prof = (data.get("profiles") or {}).get(key)
        if not a or not prof:
            return
        sem = semantic()
        sc = self.ctrl.set_code
        sc_fn = lambda: self.ctrl.set_code
        nd = int(a.get("n_decks") or 0)
        ng = int(a.get("n_games") or 0)
        fmt_lbl = str(data.get("fmt_label") or self.ctrl.fmt_label())

        # 1. Profile header
        self.head_pips.set_colors(str(a.get("colors") or key), "")
        self.head_name.setText(str(a.get("label") or key))
        self.category_chip.set_category(a.get("category"))
        self.head_meta.setText(f"{sc} · {fmt_lbl} · {nd:,} decks")
        self.head_meta.setToolTip(f"{sc} · {fmt_lbl} · {nd:,} decks · {ng:,} games")

        # 2. Four headline tiles
        eff = a.get("effect_pp")
        lo, hi = a.get("lo_pp"), a.get("hi_pp")
        eff_role = clear_tone(eff, lo, hi)
        badge_w = _badge_word(a.get("badge"))
        self.tile_effect.set(
            f"{signed(eff)} pts",
            f"{badge_w} · same-skill players",
            role=eff_role if eff_role in ("good", "bad") else None,
            tip=H.tip(
                "Win rate vs average deck",
                f"Estimated {signed(eff)} pts ({escape(range_words(lo, hi))}), adjusted for player skill.",
                f"Sample: {nd:,} decks · {ng:,} games · {escape(_badge_label(a.get('badge')))}.",
            ),
        )

        tr = a.get("trend") or {}
        verdict = str(tr.get("verdict") or "too_few")
        arrow, t_lbl, t_tone = TREND_META.get(verdict, ("", "Too few", "muted"))
        sch = tr.get("share_change_pp")
        if verdict in ("rising", "falling") and sch is not None:
            share_sub = f"{arrow} {t_lbl} ({signed(sch)} pts)"
        elif verdict == "steady":
            share_sub = f"{arrow} {t_lbl}"
        else:
            share_sub = "Too few games for trend"
        self.tile_share.set(
            pct(a.get("share")),
            share_sub,
            sub_role=t_tone if t_tone in ("good", "bad") else None,
            tip=H.tip(
                "Share of decks",
                f"Observed share: {pct(a.get('share'))} {escape(interval_pct(a.get('share_lo'), a.get('share_hi')))} ({nd:,} decks).",
                (
                    f"First half vs second half: {signed(sch)} pts "
                    f"{escape(interval_pts(tr.get('share_lo_pp'), tr.get('share_hi_pp')))}"
                    if sch is not None
                    else "Too few decks in one half to measure a trend."
                ),
            ),
        )

        how = prof.get("how_it_wins")
        short = (how or {}).get("short") if isinstance(how, dict) else None
        long_ = (how or {}).get("long") if isinstance(how, dict) else None
        if not short and not long_:
            self.tile_best_in.set(
                "—",
                "Not enough games",
                role="muted",
                tip=H.tip("Best in", "Not enough short and long games to compare."),
            )
        else:
            s_eff = short.get("effect_pp") if short else None
            l_eff = long_.get("effect_pp") if long_ else None
            if s_eff is not None and l_eff is not None:
                if float(s_eff) - float(l_eff) >= 0.8:
                    best_val = "Short games"
                elif float(l_eff) - float(s_eff) >= 0.8:
                    best_val = "Long games"
                else:
                    best_val = "Any length"
                best_sub = f"Short {signed(s_eff)} · Long {signed(l_eff)} pts"
            elif s_eff is not None:
                best_val = "Short games"
                best_sub = f"Short {signed(s_eff)} pts"
            else:
                best_val = "Long games"
                best_sub = f"Long {signed(l_eff)} pts"
            tip_parts = ["Best in (short vs long games)"]
            if short:
                tip_parts.append(
                    f"<b>Short games:</b> {signed(s_eff)} pts {escape(interval_pts(short.get('lo_pp'), short.get('hi_pp')))} "
                    f"({int(short.get('n_games') or 0):,} games)"
                )
            if long_:
                tip_parts.append(
                    f"<b>Long games:</b> {signed(l_eff)} pts {escape(interval_pts(long_.get('lo_pp'), long_.get('hi_pp')))} "
                    f"({int(long_.get('n_games') or 0):,} games)"
                )
            self.tile_best_in.set(best_val, best_sub, tip=H.tip(*tip_parts))

        self.tile_raw_wr.set(
            pct(a.get("raw_wr")),
            "Not adjusted for skill",
            tip=H.tip(
                "Plain win rate",
                f"Observed game win rate: {pct(a.get('raw_wr'))} across {ng:,} games.",
                "Not adjusted for player skill, play/draw, or mulligans.",
            ),
        )

        # 3. Weekly mini chart
        self.weekly_chart.set_series(
            data.get("weeks") or [],
            (data.get("history") or {}).get(key) or [],
            str(a.get("colors") or key),
        )

        # 4. "How its decks differ from the average deck" (diverging bars over threshold; rest + curve in fold)
        struct = prof.get("structure") or {}
        s_nd = int(struct.get("n_decks") or nd)
        s_rows = list(struct.get("rows") or [])
        shown_rows = [r for r in s_rows if _structure_diff_over_threshold(r)]
        close_rows = [r for r in s_rows if not _structure_diff_over_threshold(r)]
        self.structure_bar_names = [str(r.get("name") or "") for r in shown_rows]

        _clear_layout(self.struct_bars_lay)
        arch_tint = archetype_color(str(a.get("colors") or key))
        if not shown_rows:
            no_diff = muted(QLabel(f"All deck counts are close to the {fmt_lbl} average ({s_nd:,} decks)."))
            no_diff.setWordWrap(True)
            self.struct_bars_lay.addWidget(no_diff)
        else:
            # Normalize bar scale cleanly across card counts (and scale mana value separately onto equivalent span)
            card_max = max(
                [abs(float(r["mean"]) - float(r["format_mean"])) for r in shown_rows if "mana" not in str(r.get("name") or "").lower()]
                or [1.0]
            )
            mv_max = max(
                [abs(float(r["mean"]) - float(r["format_mean"])) for r in shown_rows if "mana" in str(r.get("name") or "").lower()]
                or [0.3]
            )
            for r in shown_rows:
                rname = str(r.get("name") or "")
                is_mv = "mana" in rname.lower()
                digits = 2 if is_mv else 1
                diff = float(r["mean"]) - float(r["format_mean"])
                scale = max(mv_max, STRUCT_MV_SPAN) if is_mv else max(card_max, STRUCT_CARD_SPAN)   # fixed span: small differences look small
                p25, p75 = r.get("p25"), r.get("p75")
                rng_txt = f"{float(p25):.{digits}f}–{float(p75):.{digits}f}" if p25 is not None and p75 is not None else "—"
                tip = H.tip(
                    escape(rname),
                    f"<b>This archetype:</b> {float(r['mean']):.{digits}f} (25–75%: {rng_txt}, {s_nd:,} decks)",
                    f"<b>Format average:</b> {float(r['format_mean']):.{digits}f}",
                    f"<b>Difference:</b> {signed(diff, digits)}",
                )
                row_w = QWidget()
                rl = QHBoxLayout(row_w)
                rl.setContentsMargins(0, 1, 0, 1)
                rl.setSpacing(8)
                lbl = ElidedLabel(rname)
                lbl.setMinimumWidth(140)
                lbl.setMaximumWidth(190)
                lbl.setToolTip(with_full_text(tip, rname))
                rl.addWidget(lbl)
                bar = _DivergingBarWidget(diff, scale, arch_tint)
                bar.setToolTip(tip)
                rl.addWidget(bar, 1)
                val_lbl = QLabel(f"{signed(diff, digits)}" + ("" if is_mv else " cards"))
                val_lbl.setFont(sized_font(self.font(), -0.5, bold=True))
                val_lbl.setToolTip(tip)
                val_lbl.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
                rl.addWidget(val_lbl)
                self.struct_bars_lay.addWidget(row_w)

        if close_rows:
            names_preview = ", ".join(str(r.get("name") or "") for r in close_rows[:4])
            if len(close_rows) > 4:
                names_preview += ", …"
            self.struct_fold.set_title(f"Close to average: {names_preview} (show)")
            details = []
            for r in close_rows:
                rn = str(r.get("name") or "")
                dg = 2 if "mana" in rn.lower() else 1
                details.append(f"{rn}: {float(r['mean']):.{dg}f} (avg {float(r['format_mean']):.{dg}f})")
            self.close_avg_label.setText("  ·  ".join(details))
            self.close_avg_label.setVisible(True)
        else:
            self.struct_fold.set_title("Mana curve vs format average (show)")
            self.close_avg_label.setVisible(False)
        self.struct_fold.set_expanded(False)
        self.curve_chart.set_curve(struct.get("curve") or [], str(a.get("colors") or key))

        # 5. Card sections as picture rows: Best performers, Core cards, Signature cards, Cards to avoid
        _clear_layout(self.cards_lay)
        self.card_tiles = {}
        cards_obj = prof.get("cards") or {}
        groups = (
            ("best", "Best performers", "Highest estimated value in this archetype"),
            ("core", "Core cards", "Most played here and above average"),
            ("signature", "Signature cards", "Played much more often here than in other archetypes"),
            ("avoid", "Cards to avoid", "Played here, but estimated below average"),
        )
        for g_key, g_title, g_sub in groups:
            items = list(cards_obj.get(g_key) or [])
            sec_card = _make_card_frame()
            sl = QVBoxLayout(sec_card)
            sl.setContentsMargins(12, 10, 12, 10)
            sl.setSpacing(6)
            top_row = QHBoxLayout()
            top_row.setContentsMargins(0, 0, 0, 0)
            top_row.setSpacing(8)
            gh = QLabel(g_title)
            gh.setFont(heading_font(self.font(), 2))
            top_row.addWidget(gh)
            gs = muted(ElidedLabel(g_sub))
            top_row.addWidget(gs, 1)
            sl.addLayout(top_row)

            self.card_tiles[g_key] = []
            if not items:
                sl.addWidget(muted(QLabel("None with enough games.")))
            else:
                grid_host = QWidget()
                fl = FlowLayout(grid_host, spacing=8)
                for c in items:
                    cname = str(c.get("name") or "")
                    val = c.get("value_pp")
                    v_lo, v_hi = c.get("lo_pp"), c.get("hi_pp")
                    pr = c.get("play_rate")
                    cnd = int(c.get("n_decks") or 0)
                    roles = plain_roles(c.get("roles"))
                    basis = str(c.get("value_basis") or data.get("card_values") or "model")
                    basis_line = "Value: effect in this color pair" if basis == "pair" else "Value: skill-adjusted model estimate"
                    chip_txt = f"{signed(val)} pts" if val is not None else "—"
                    chip_t = clear_tone(val, v_lo, v_hi) if val is not None else "muted"
                    sub_txt = f"{pct_int(pr)} played"
                    tip_lines = [
                        escape(cname),
                        f"<b>{escape(basis_line)}:</b> {signed(val)} pts {escape(interval_pts(v_lo, v_hi))}"
                        if val is not None
                        else "<b>Value:</b> not available",
                        f"<b>Played in:</b> {pct(pr)} of {escape(key)} decks ({cnd:,} decks)",
                    ]
                    if roles:
                        tip_lines.append(f"<b>Roles:</b> {escape(', '.join(roles))}")
                    tip_lines.append("<i>Click to open Card relations.</i>")
                    cap = (
                        f"In {a.get('label', key)}: {chip_txt} {interval_pts(v_lo, v_hi)}\n"
                        f"Played in {pct(pr)} ({cnd:,} decks)"
                        + (f"\nRoles: {', '.join(roles)}" if roles else "")
                    )
                    tile = DiscoveryCardTile(
                        self.store,
                        sc,
                        {"name": cname, "colors": self.ctrl.card_colors(cname, sc)},
                        CARD_TILE_W,
                        chip_text=chip_txt,
                        chip_tone=chip_t,
                        sub_text=sub_txt,
                        sub_tone="muted",
                        preview=self.preview,
                        preview_caption=cap,
                        tooltip=H.tip(*tip_lines),
                        clickable=True,
                    )
                    tile.cardClicked.connect(self.cardSelected.emit)
                    self.card_tiles[g_key].append(tile)
                    fl.addWidget(tile)
                sl.addWidget(grid_host)
            self.cards_lay.addWidget(sec_card)

        # 6. "Winning decks play more / less often" (two columns with horizontal bars; diff already in points!)
        winners = prof.get("winners")
        _clear_layout(self.winners_more_lay)
        _clear_layout(self.winners_less_lay)
        _clear_layout(self.winners_shape_lay)
        if winners is None:
            self.winners_card.setVisible(False)
        else:
            self.winners_card.setVisible(True)
            s_def = str(winners.get("strong_def") or "strong runs")
            w_def = str(winners.get("weak_def") or "weak runs")
            self.winners_sub.setText(
                f"{int(winners.get('n_strong') or 0):,} {s_def} vs {int(winners.get('n_weak') or 0):,} {w_def}  ·  "
                "Play-rate difference in percentage points (hover any row for 95% interval)"
            )
            more_items = list(winners.get("more") or [])
            less_items = list(winners.get("fewer") or [])
            max_abs = max(
                [abs(float(x.get("diff") or 0.0)) for x in more_items + less_items] or [1.0]
            )
            for target_lay, col_title, items, dir_tone in (
                (self.winners_more_lay, "Played more", more_items, "good"),
                (self.winners_less_lay, "Played less", less_items, "bad"),
            ):
                ch = QLabel(col_title)
                ch.setFont(sized_font(self.font(), 0.0, bold=True))
                target_lay.addWidget(ch)
                if not items:
                    target_lay.addWidget(muted(QLabel("No clear differences.")))
                for witem in items:
                    cname = str(witem.get("name") or "")
                    diff = float(witem.get("diff") or 0.0)          # already in points — DO NOT multiply!
                    wlo = witem.get("lo")
                    whi = witem.get("hi")
                    is_clr = bool(witem.get("clear")) if "clear" in witem else is_clear_interval(wlo, whi)
                    row_tone = dir_tone if is_clr else "muted"
                    tip = H.tip(
                        escape(cname),
                        f"<b>Play-rate difference:</b> {signed(diff)} pts {escape(interval_pts(wlo, whi))}",
                        f"{int(winners.get('n_strong') or 0):,} strong vs {int(winners.get('n_weak') or 0):,} weak builds.",
                    )
                    rw = QWidget()
                    rl = QHBoxLayout(rw)
                    rl.setContentsMargins(0, 1, 0, 1)
                    rl.setSpacing(6)
                    lnk = _HoverCardLink(cname, sc_fn, self.preview, caption=f"Winning vs weak: {signed(diff)} pts {interval_pts(wlo, whi)}")
                    lnk.setToolTip(with_full_text(tip, cname))
                    lnk.setFixedWidth(165)                              # same start for every bar
                    lnk.cardClicked.connect(self.cardSelected.emit)
                    rl.addWidget(lnk)
                    bar = _MagnitudeBarWidget(diff, max_abs, row_tone)
                    bar.setToolTip(tip)
                    rl.addWidget(bar, 1)
                    num_lbl = QLabel(f"{signed(diff)} pts")
                    num_lbl.setFont(sized_font(self.font(), -0.5, bold=is_clr))
                    num_lbl.setToolTip(tip)
                    num_lbl.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
                    npal = num_lbl.palette()
                    npal.setColor(QPalette.ColorRole.WindowText, sem[row_tone] if row_tone in sem else _muted_qcolor())
                    num_lbl.setPalette(npal)
                    rl.addWidget(num_lbl)
                    target_lay.addWidget(rw)
                target_lay.addStretch(1)

            # Clear deck-shape differences from winners.shape ONLY where clear is True
            clear_shapes = [s for s in (winners.get("shape") or []) if s.get("clear")]
            if clear_shapes:
                self.winners_shape_host.setVisible(True)
                sh_lbl = muted(QLabel("Deck-shape differences:"))
                sh_lbl.setFont(sized_font(self.font(), -0.5, bold=True))
                self.winners_shape_lay.addWidget(sh_lbl)
                for s in clear_shapes:
                    slbl = str(s.get("label") or s.get("key") or "")
                    dg = 2 if "mana" in slbl.lower() else 1
                    sdiff = float(s.get("diff") or 0.0)
                    slo, shi = s.get("ci_lo"), s.get("ci_hi")
                    unit = " pp" if s.get("is_pct") else ""
                    chip = QLabel(f"{slbl}: {signed(sdiff, dg)}{unit}")
                    chip.setFont(sized_font(self.font(), -0.5, bold=True))
                    chip.setToolTip(H.tip(
                        escape(slbl),
                        f"<b>Strong builds:</b> {float(s.get('strong_mean') or 0.0):.{dg}f}{unit}  ·  "
                        f"<b>Weak builds:</b> {float(s.get('weak_mean') or 0.0):.{dg}f}{unit}",
                        f"<b>Difference:</b> {signed(sdiff, dg)}{unit} {escape(interval_pts(slo, shi, dg, unit))}",
                    ))
                    c_acc = sem["accent"]
                    chip.setStyleSheet(
                        f"QLabel {{ background: {_rgba(c_acc, 28)}; border: 1px solid {_rgba(c_acc, 110)}; "
                        "border-radius: 6px; padding: 2px 7px; }}"
                    )
                    self.winners_shape_lay.addWidget(chip)
            else:
                self.winners_shape_host.setVisible(False)

        # 7. Variants (one clean line unless found, then clusters)
        variants = prof.get("variants") or {}
        v_found = bool(variants.get("found") and variants.get("clusters"))
        _clear_layout(self.variants_clusters_lay)
        self.variants_head.setVisible(v_found)
        v_txt = str(variants.get("text") or "No separate sub-archetypes found.")
        if not v_found:
            self.variants_text.setText(f"Variants: {v_txt}")
            muted(self.variants_text)
        else:
            self.variants_text.setText(v_txt)
            self.variants_text.setPalette(QApplication.palette())
            for cl_item in variants["clusters"]:
                cbox = QFrame()
                cbox.setFrameShape(QFrame.Shape.StyledPanel)
                cll = QVBoxLayout(cbox)
                cll.setContentsMargins(10, 8, 10, 8)
                cll.setSpacing(4)
                ceff = cl_item.get("effect_pp")
                clo, chi = cl_item.get("lo_pp"), cl_item.get("hi_pp")
                ctone = clear_tone(ceff, clo, chi)
                ccol = sem[ctone].name() if ctone in sem else _muted_qcolor().name()
                head = QLabel(
                    f"<b>{escape(str(cl_item.get('name') or ''))}</b>  ·  "
                    f"{pct(cl_item.get('share'))} of {escape(key)} decks  ·  "
                    f"<b style='color:{ccol}'>{signed(ceff)} pts</b>"
                )
                head.setTextFormat(Qt.TextFormat.RichText)
                head.setWordWrap(True)
                head.setToolTip(f"Estimated effect: {signed(ceff)} pts {interval_pts(clo, chi)}")
                cll.addWidget(head)
                cnames = list(cl_item.get("cards") or [])
                if cnames:
                    crow = QWidget()
                    crl = FlowLayout(crow, spacing=6, clamp=True)
                    crl.addWidget(muted(QLabel("Key cards:")))
                    for cn in cnames:
                        lnk = _HoverCardLink(str(cn), sc_fn, self.preview, caption=f"{cl_item.get('name')} variant")
                        lnk.cardClicked.connect(self.cardSelected.emit)
                        crl.addWidget(lnk)
                    cll.addWidget(crow)
                self.variants_clusters_lay.addWidget(cbox)


# --------------------------------------------------------------------------- Page 3: Card relations (+ host)


class _IntervalBarWidget(QWidget):
    """Single horizontal zero-centered bar with a 95% confidence interval whisker (for `by_archetype`)."""

    def __init__(self, effect: float, lo: float, hi: float, scale: float, parent: QWidget | None = None):
        super().__init__(parent)
        self.effect = float(effect)
        self.lo = float(lo)
        self.hi = float(hi)
        self.scale = max(float(scale), 1.0)
        self.setMinimumWidth(110)
        self.setFixedHeight(20)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        mid = w / 2.0
        k = (w / 2.0 - 4.0) / self.scale
        pal = QApplication.palette()
        sem = semantic()

        p.setPen(QPen(pal.color(QPalette.ColorRole.Mid), 1.0))
        p.drawLine(QPointF(mid, 2.0), QPointF(mid, h - 2.0))

        clear = (self.lo > 0.0) or (self.hi < 0.0)
        if clear:
            col = QColor(sem["good"] if self.effect >= 0 else sem["bad"])
            col.setAlpha(220)
            whisker_col = pal.color(QPalette.ColorRole.WindowText)
        else:
            col = QColor(_muted_qcolor())
            col.setAlpha(105)
            whisker_col = QColor(_muted_qcolor())
            whisker_col.setAlpha(175)

        x_eff = mid + max(-self.scale, min(self.scale, self.effect)) * k
        x0, x1 = sorted((mid, x_eff))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(col))
        p.drawRoundedRect(QRectF(x0, 5.0, max(2.0, x1 - x0), h - 10.0), 2.0, 2.0)

        p.setPen(QPen(whisker_col, 1.25))
        lx = mid + max(-self.scale, min(self.scale, self.lo)) * k
        rx = mid + max(-self.scale, min(self.scale, self.hi)) * k
        p.drawLine(QPointF(lx, h / 2.0), QPointF(rx, h / 2.0))
        p.drawLine(QPointF(lx, h / 2.0 - 3.5), QPointF(lx, h / 2.0 + 3.5))
        p.drawLine(QPointF(rx, h / 2.0 - 3.5), QPointF(rx, h / 2.0 + 3.5))


class CardRelationsPage(QWidget):
    """Visual per-card discovery view: large card picture header beside name/plain roles/games & decks,
    'Best and worst color pairs' sorted best-first with crossing-zero greyed out, 'Often played with'
    picture row with '×2.1' lift, and 'Pairs' with pairs_note as one line + folded list unless one clears."""

    archetypeSelected = Signal(str)

    def __init__(self, ctrl: DiscoveryController, store: ImageStore, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctrl = ctrl
        self.store = store
        self.preview = FloatingCardPreview(store, self)
        self.card_task = TaskController(self)
        self.card_task.result.connect(self._on_card_result)
        self.card_task.error.connect(self._on_card_error)
        self.card_task.ended.connect(self._pump_card)

        self._card_cache: dict[tuple[str, str, str], dict] = {}
        self._want_card: tuple[str, str, str] | None = None
        self._loading_card: tuple[str, str, str] | None = None
        self._current_card: str = ""
        self._card_data: dict | None = None
        self.played_with_tiles: list[DiscoveryCardTile] = []

        root = apply_page_layout(QVBoxLayout(self), margins=8, spacing=8)

        search_wrap = QWidget()
        swl = QHBoxLayout(search_wrap)
        swl.setContentsMargins(0, 0, 0, 0)
        swl.setSpacing(6)
        swl.addWidget(QLabel("Card"))
        self.card_edit = QLineEdit()
        self.card_edit.setPlaceholderText("Search a card…")
        self.card_edit.setMinimumWidth(220)
        self.card_edit.setToolTip("Type any card in the set and press Enter")
        self.completer = QCompleter([], self)
        self.completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.completer.activated.connect(self._on_completer_picked)
        self.card_edit.setCompleter(self.completer)
        self.card_edit.returnPressed.connect(self._on_search_submitted)
        swl.addWidget(self.card_edit)
        self.search_btn = QPushButton("Show")
        self.search_btn.clicked.connect(self._on_search_submitted)
        swl.addWidget(self.search_btn)

        self.header = DiscoveryHeader(ctrl, extra_widgets=[search_wrap])
        root.addWidget(self.header)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.body_lay = QVBoxLayout(self.body)
        self.body_lay.setContentsMargins(0, 0, 6, 12)
        self.body_lay.setSpacing(10)
        self.scroll.setWidget(self.body)

        # Header card: large CardTile (~176 px) beside name, plain roles, games & decks
        self.summary_card = _make_card_frame()
        scl = QHBoxLayout(self.summary_card)
        scl.setContentsMargins(12, 10, 12, 10)
        scl.setSpacing(14)
        self.header_tile_slot = QWidget()
        self.header_tile_lay = QVBoxLayout(self.header_tile_slot)
        self.header_tile_lay.setContentsMargins(0, 0, 0, 0)
        scl.addWidget(self.header_tile_slot, 0, Qt.AlignmentFlag.AlignTop)

        info_col = QVBoxLayout()
        info_col.setSpacing(6)
        self.card_title = QLabel("")
        self.card_title.setFont(heading_font(self.font(), 1))
        self.card_title.setWordWrap(True)
        info_col.addWidget(self.card_title)
        self.card_meta = muted(QLabel(""))
        self.card_meta.setWordWrap(True)
        info_col.addWidget(self.card_meta)
        self.roles_host = QWidget()
        self.roles_flow = FlowLayout(self.roles_host, spacing=6, clamp=True)
        info_col.addWidget(self.roles_host)
        info_col.addStretch(1)
        scl.addLayout(info_col, 1)
        self.body_lay.addWidget(self.summary_card)

        # Section 1: Best and worst color pairs
        self.arch_card = _make_card_frame()
        al = QVBoxLayout(self.arch_card)
        al.setContentsMargins(12, 10, 12, 10)
        al.setSpacing(6)
        ah = QLabel("Best and worst color pairs")
        ah.setFont(heading_font(self.font(), 2))
        al.addWidget(ah)
        asub = muted(QLabel("Skill-adjusted effect with 95% intervals (grey = crosses zero).  Click a color pair for its profile."))
        asub.setWordWrap(True)
        al.addWidget(asub)
        self.arch_bars_lay = QVBoxLayout()
        self.arch_bars_lay.setSpacing(5)
        al.addLayout(self.arch_bars_lay)
        self.body_lay.addWidget(self.arch_card)

        # Section 2: Often played with (row of small pictures with "×2.1")
        self.played_card = _make_card_frame()
        pwl = QVBoxLayout(self.played_card)
        pwl.setContentsMargins(12, 10, 12, 10)
        pwl.setSpacing(6)
        pwh = QLabel("Often played with")
        pwh.setFont(heading_font(self.font(), 2))
        pwl.addWidget(pwh)
        self.habit_note = muted(QLabel(HABIT_CAPTION))
        self.habit_note.setObjectName("cardRelationsHabitNote")
        self.habit_note.setWordWrap(True)
        pwl.addWidget(self.habit_note)
        self.played_host = QWidget()
        self.played_flow = FlowLayout(self.played_host, spacing=8)
        pwl.addWidget(self.played_host)
        self.body_lay.addWidget(self.played_card)

        # Section 3: Pairs (pairs_note as one line; list folded behind "Show the pairs" unless one clears)
        self.pairs_card = _make_card_frame()
        prl = QVBoxLayout(self.pairs_card)
        prl.setContentsMargins(12, 10, 12, 10)
        prl.setSpacing(6)
        prh = QLabel("Pairs")
        prh.setFont(heading_font(self.font(), 2))
        prl.addWidget(prh)
        self.pairs_note_label = muted(QLabel(""))
        self.pairs_note_label.setObjectName("cardRelationsPairsNote")
        self.pairs_note_label.setWordWrap(True)
        prl.addWidget(self.pairs_note_label)

        self.pairs_list_widget = QWidget()
        self.pairs_lay = QVBoxLayout(self.pairs_list_widget)
        self.pairs_lay.setContentsMargins(0, 4, 0, 0)
        self.pairs_lay.setSpacing(4)
        self.pairs_fold = Collapsible("Show the pairs", self.pairs_list_widget, expanded=False)
        prl.addWidget(self.pairs_fold)
        self.body_lay.addWidget(self.pairs_card)
        self.body_lay.addStretch(1)

        self.stack = _StateStack(self.scroll)
        self.stack.retryRequested.connect(self._retry)
        root.addWidget(self.stack, 1)

        self.ctrl.setsChanged.connect(self._sync_completer)
        self.ctrl.choiceChanged.connect(self._on_choice_changed)
        self.ctrl.stateChanged.connect(self._on_ctrl_state)
        self._sync_completer()
        self._on_ctrl_state()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.ctrl.activate()
        self._on_ctrl_state()

    def wait(self, ms: int = 8000) -> None:
        self.card_task.wait(ms)

    def show_card(self, name: str) -> None:
        name = str(name or "").strip()
        if not name:
            return
        self._current_card = name
        self.card_edit.setText(name)
        self._request_card(name)

    def current_card(self) -> str:
        return self._current_card

    def _sync_completer(self) -> None:
        self.completer.setModel(QStringListModel(self.ctrl.card_names(), self.completer))

    def _on_choice_changed(self, _sc: str, _fmt: str) -> None:
        self._sync_completer()
        names = self.ctrl.card_names()
        if self._current_card and names and self._current_card not in names:
            self._current_card = ""
            self.card_edit.setText("")

    def _on_completer_picked(self, text: str) -> None:
        self.show_card(text)

    def _on_search_submitted(self) -> None:
        q = self.card_edit.text().strip()
        if not q:
            return
        names = self.ctrl.card_names()
        exact = next((n for n in names if n.casefold() == q.casefold()), None)
        if exact is None:
            exact = next((n for n in names if q.casefold() in n.casefold()), q)
        self.show_card(exact)

    def _retry(self) -> None:
        if self.ctrl.state != "ready":
            self.ctrl.reload(force=True)
        elif self._current_card:
            self._card_cache.pop((self.ctrl.set_code, self.ctrl.fmt, self._current_card), None)
            self._request_card(self._current_card)

    def _on_ctrl_state(self) -> None:
        st = self.ctrl.state
        if st == "loading":
            self.stack.show_loading(self.ctrl.message)
            return
        if st == "error":
            self.stack.show_error(self.ctrl.message)
            return
        if st != "ready" or not self.ctrl.data:
            self.stack.show_empty(self.ctrl.message)
            return

        self._sync_completer()
        if not self._current_card:
            names = self.ctrl.card_names()
            if names:
                self._current_card = names[0]
                self.card_edit.setText(self._current_card)
        if self._current_card:
            self._request_card(self._current_card)
        else:
            self.stack.show_empty("Type a card name above to explore its relations.")

    def _request_card(self, name: str) -> None:
        sc, fmt = self.ctrl.set_code, self.ctrl.fmt
        if not sc or not name or self.ctrl.state != "ready":
            return
        key = (sc, fmt, name)
        if key in self._card_cache:
            self._want_card = None
            self._adopt_card(self._card_cache[key])
            return
        if not self.isVisible():
            self._want_card = key
            return
        self._want_card = key
        self.stack.show_loading(f"Loading card relations for {name} ({sc} · {self.ctrl.fmt_label()})…")
        self._pump_card()

    def _pump_card(self) -> None:
        if self.card_task.running or self._want_card is None:
            return
        key = self._want_card
        if key in self._card_cache:
            self._want_card = None
            self._adopt_card(self._card_cache[key])
            return
        sc, fmt, name = key
        self._loading_card = key
        api = self.ctrl.api
        self.card_task.run(
            lambda progress, cancel: (key, api.card_relations(sc, fmt, name)),
            label=f"card relations {sc} {fmt} {name}",
        )

    def _on_card_result(self, res: object) -> None:
        key, data = res  # type: ignore[misc]
        self._loading_card = None
        self._card_cache[key] = data
        if key == (self.ctrl.set_code, self.ctrl.fmt, self._current_card):
            self._want_card = None
            self._adopt_card(data)
        elif self._want_card == key:
            self._want_card = None

    def _on_card_error(self, tb: str) -> None:
        failed, self._loading_card = self._loading_card, None
        if self._want_card is not None and self._want_card != failed:
            return
        self._want_card = None
        if "Cancelled" in tb:
            return
        self.stack.show_error(short_error(tb))

    def _adopt_card(self, data: dict) -> None:
        self._card_data = data
        n_games = int(data.get("n_games") or 0)
        if data.get("available") is False or (n_games <= 0 and not data.get("by_archetype")):
            reason = str(data.get("reason") or f"Not enough games of this format ({self.ctrl.fmt_label()}) for {data.get('name', self._current_card)}.")
            self.stack.show_empty(reason)
            return

        sem = semantic()
        sc = self.ctrl.set_code
        sc_fn = lambda: self.ctrl.set_code
        cname = str(data.get("name") or self._current_card)
        fmt_lbl = str((self.ctrl.data or {}).get("fmt_label") or self.ctrl.fmt_label())

        # Header picture (~176 px)
        _clear_layout(self.header_tile_lay)
        hdr_tile = DiscoveryCardTile(
            self.store,
            sc,
            {"name": cname, "colors": self.ctrl.card_colors(cname, sc)},
            HEADER_CARD_W,
            preview=None,
            tooltip=f"{cname} (click to enlarge)",
            clickable=False,
        )
        self.header_tile_lay.addWidget(hdr_tile)

        self.card_title.setText(cname)
        n_decks = data.get("n_decks")
        sample = f"{n_games:,} games · {int(n_decks):,} decks" if n_decks is not None else f"{n_games:,} games"
        self.card_meta.setText(f"{sc} · {fmt_lbl} · {sample}")

        # Plain roles pills (role_rules.SHORT, dropping "creature")
        _clear_layout(self.roles_flow)
        roles = plain_roles(data.get("roles"))
        if roles:
            acc = sem["accent"]
            for rtxt in roles:
                pill = QLabel(rtxt)
                pill.setFont(sized_font(self.font(), -0.5, bold=True))
                pill.setStyleSheet(
                    f"QLabel {{ background: {_rgba(acc, 28)}; border: 1px solid {_rgba(acc, 115)}; "
                    "border-radius: 7px; padding: 2px 8px; }}"
                )
                self.roles_flow.addWidget(pill)
        else:
            self.roles_flow.addWidget(muted(QLabel("No role tags for this set.")))

        arch_labels = {
            str(a["key"]): (str(a.get("label") or a["key"]), str(a.get("colors") or a["key"]))
            for a in ((self.ctrl.data or {}).get("archetypes") or [])
        }

        # 1. Best and worst color pairs (sorted best first; crossing-zero greyed out)
        _clear_layout(self.arch_bars_lay)
        by_arch = sorted(list(data.get("by_archetype") or []), key=lambda r: -float(r.get("effect_pp") or 0.0))
        if not by_arch:
            self.arch_bars_lay.addWidget(muted(QLabel("Not enough games in any color pair yet.")))
        else:
            scale = max(
                2.5,
                max(
                    max(abs(float(r.get("lo_pp") or 0.0)), abs(float(r.get("hi_pp") or 0.0)), abs(float(r.get("effect_pp") or 0.0)))
                    for r in by_arch
                ),
            )
            for r in by_arch:
                ak = str(r.get("key") or "")
                albl, acols = arch_labels.get(ak, (ak, ak))
                eff = float(r.get("effect_pp") or 0.0)
                lo = float(r.get("lo_pp") if r.get("lo_pp") is not None else eff)
                hi = float(r.get("hi_pp") if r.get("hi_pp") is not None else eff)
                ng = int(r.get("n_games") or 0)
                clear = is_clear_interval(lo, hi)
                tone = clear_tone(eff, lo, hi)
                tip = H.tip(
                    escape(albl),
                    f"<b>Estimated effect:</b> {signed(eff)} pts {escape(interval_pts(lo, hi))}",
                    f"<b>Sample:</b> {ng:,} games",
                    "<i>Click the archetype name to open its profile.</i>",
                )
                row = QWidget()
                rl = QHBoxLayout(row)
                rl.setContentsMargins(0, 2, 0, 2)
                rl.setSpacing(8)
                rl.addWidget(_MiniPips(acols, size=11), 0, Qt.AlignmentFlag.AlignVCenter)
                link = _ArchetypeLink(ak, albl, acols, muted_look=not clear)
                link.archetypeClicked.connect(self.archetypeSelected.emit)
                link.setMinimumWidth(120)
                rl.addWidget(link)
                bar = _IntervalBarWidget(eff, lo, hi, scale)
                bar.setToolTip(tip)
                rl.addWidget(bar, 1)
                val_col = sem[tone].name() if tone in sem else _muted_qcolor().name()
                val_lbl = QLabel(
                    f"<span style='color:{val_col}'><b>{signed(eff)} pts</b></span>  ·  "
                    f"<span style='color:{_muted_qcolor().name()}'>{ng:,} games</span>"
                )
                val_lbl.setTextFormat(Qt.TextFormat.RichText)
                val_lbl.setToolTip(tip)
                val_lbl.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
                rl.addWidget(val_lbl)
                self.arch_bars_lay.addWidget(row)

        # 2. Often played with (small picture tiles with "×2.1" under each)
        _clear_layout(self.played_flow)
        self.played_with_tiles = []
        played = list(data.get("played_with") or [])
        if not played:
            self.played_flow.addWidget(muted(QLabel("Not enough shared decks to list frequent co-plays.")))
        else:
            for item in played:
                pname = str(item.get("name") or "")
                bd = int(item.get("both_decks") or 0)
                lift = float(item.get("lift") or 0.0)
                tile = DiscoveryCardTile(
                    self.store,
                    sc,
                    {"name": pname, "colors": self.ctrl.card_colors(pname, sc)},
                    CARD_TILE_W,
                    chip_text=f"×{lift:.1f}",
                    chip_tone="muted",
                    sub_text=f"{bd:,} decks",
                    sub_tone="muted",
                    preview=self.preview,
                    preview_caption=f"Played together in {bd:,} decks · co-play lift ×{lift:.2f} (habit, not strength)",
                    tooltip=H.tip(
                        escape(pname),
                        f"Played together in <b>{bd:,} decks</b> (co-play lift <b>×{lift:.2f}</b>).",
                        "A deckbuilding habit, not proof the pair wins extra games.  <i>Click to open Card relations.</i>",
                    ),
                    clickable=True,
                )
                tile.cardClicked.connect(self.show_card)
                self.played_with_tiles.append(tile)
                self.played_flow.addWidget(tile)

        # 3. Pairs: pairs_note as the one line; list folded behind "Show the pairs" unless at least one clears
        pairs_note = str(data.get("pairs_note") or "").strip()
        if not pairs_note:
            pairs_note = "Pair estimates are shrunk toward zero so random noise is not mistaken for synergy."
        self.pairs_note_label.setText(pairs_note)

        _clear_layout(self.pairs_lay)
        pairs = list(data.get("pairs") or [])
        any_clear = any(is_clear_interval(item.get("lo_pp"), item.get("hi_pp")) for item in pairs)
        if not pairs:
            self.pairs_fold.setVisible(False)
            self.pairs_fold.set_expanded(False)
        else:
            self.pairs_fold.setVisible(True)
            self.pairs_fold.set_title(f"Show the pairs ({len(pairs)})")
            self.pairs_fold.set_expanded(any_clear)
            for item in pairs:
                pname = str(item.get("name") or "")
                dpp = float(item.get("delta_pp") or 0.0)
                plo = float(item.get("lo_pp") if item.get("lo_pp") is not None else dpp)
                phi = float(item.get("hi_pp") if item.get("hi_pp") is not None else dpp)
                ng = int(item.get("n_games") or 0)
                tone = clear_tone(dpp, plo, phi)
                col = sem[tone].name() if tone in sem else _muted_qcolor().name()
                tip = H.tip(
                    escape(pname),
                    f"<b>Pair estimate:</b> {signed(dpp)} pts {escape(interval_pts(plo, phi))}",
                    f"<b>Shared games:</b> {ng:,}",
                )
                row = QWidget()
                rl = QHBoxLayout(row)
                rl.setContentsMargins(0, 1, 0, 1)
                rl.setSpacing(8)
                lnk = _HoverCardLink(pname, sc_fn, self.preview, caption=f"Pair estimate: {signed(dpp)} pts {interval_pts(plo, phi)}")
                lnk.setToolTip(with_full_text(tip, pname))
                lnk.cardClicked.connect(self.show_card)
                rl.addWidget(lnk, 0, Qt.AlignmentFlag.AlignTop)
                lbl = QLabel(
                    f"<span style='color:{col}'><b>{signed(dpp)} pts</b></span>  ·  "
                    f"<span style='color:{_muted_qcolor().name()}'>{ng:,} games</span>"
                )
                lbl.setTextFormat(Qt.TextFormat.RichText)
                lbl.setToolTip(tip)
                rl.addWidget(lbl, 1)
                self.pairs_lay.addWidget(row)

        self.stack.show_content()


class CardRelationsHost(QWidget):
    """Wraps Card relations alongside the existing Cards by color pair and Pair specialists pages."""

    def __init__(self, relations_page: CardRelationsPage, pair_page: QWidget, specialists_page: QWidget,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.relations_page = relations_page
        self.pair_page = pair_page
        self.specialists_page = specialists_page

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 4, 0, 0)
        root.setSpacing(0)

        bar_wrap = QWidget()
        bw = QHBoxLayout(bar_wrap)
        bw.setContentsMargins(12, 0, 12, 4)
        bw.setSpacing(6)
        bw.addWidget(muted(QLabel("View:")))
        bar = QWidget()
        fl = FlowLayout(bar, spacing=4)
        self.sub_group = QButtonGroup(self)
        self.sub_group.setExclusive(True)
        self.sub_buttons: dict[str, QPushButton] = {}
        for key, label, tip in (
            ("relations", "Card relations", "How a single card performs by color pair, co-play habits, and pair estimates"),
            ("pairs", "Cards by color pair", H.PAIR_CARDS_TIP),
            ("specialists", "Pair specialists", "Single-color and colorless cards that do clearly better in some pairs than others"),
        ):
            b = QPushButton(label)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setStyleSheet("QPushButton { padding: 0.2em 0.7em; border-radius: 0.3em; }")
            b.clicked.connect(lambda _c=False, k=key: self.show_view(k))
            self.sub_group.addButton(b)
            self.sub_buttons[key] = b
            fl.addWidget(b)
        self.sub_buttons["relations"].setChecked(True)
        bw.addWidget(bar, 1)
        root.addWidget(bar_wrap)

        self.stack = QStackedWidget()
        self.stack.addWidget(self.relations_page)
        self.stack.addWidget(self.pair_page)
        self.stack.addWidget(self.specialists_page)
        root.addWidget(self.stack, 1)

    def show_view(self, key: str) -> None:
        target = {
            "relations": self.relations_page,
            "pairs": self.pair_page,
            "specialists": self.specialists_page,
        }.get(key, self.relations_page)
        self.stack.setCurrentWidget(target)
        if key in self.sub_buttons:
            self.sub_buttons[key].setChecked(True)

    def current_view(self) -> str:
        cur = self.stack.currentWidget()
        if cur is self.pair_page:
            return "pairs"
        if cur is self.specialists_page:
            return "specialists"
        return "relations"


# --------------------------------------------------------------------------- Page 4: Over time


class _SparklineWidget(QWidget):
    """Tiny weekly share sparkline inside a cell of the Over time trends table."""

    def __init__(self, values: list[float], colors: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._values = list(values)
        self._colors = colors
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFixedSize(86, 24)

    def paintEvent(self, _e) -> None:
        if not self._values:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        col = archetype_color(self._colors)
        line_c = col.darker(125) if not is_dark() else col.lighter(115)
        lo, hi = min(self._values), max(self._values)
        span = max(hi - lo, 0.01)
        n = len(self._values)
        w, h = float(self.width()) - 8.0, float(self.height()) - 8.0
        pts = [
            QPointF(
                4.0 + (w / 2.0 if n == 1 else (i / (n - 1)) * w),
                4.0 + h - ((v - lo) / span) * h,
            )
            for i, v in enumerate(self._values)
        ]
        p.setPen(QPen(line_c, 1.7))
        for i in range(len(pts) - 1):
            p.drawLine(pts[i], pts[i + 1])
        p.setBrush(QBrush(line_c))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(pts[-1], 2.5, 2.5)


class OverTimeChart(QWidget):
    """Multi-archetype weekly line chart showing observed share (%) or estimated effect_pp (pts) with
    translucent interval bands, clean gaps for null thin weeks, and non-overlapping right-edge labels."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.weeks: list[dict] = []
        self.archetypes: list[dict] = []
        self.history: dict[str, list[dict]] = {}
        self.visible_keys: list[str] = []
        self.chart_mode: str = "share"          # "share" | "effect" (avoid shadowing QPaintDevice.metric)
        self._hover_week: int | None = None
        self._xs: list[float] = []
        self.setMouseTracking(True)
        self.setMinimumHeight(240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(720, 260)

    def clipped_texts(self) -> list[tuple[str, float, float]]:
        return []

    def set_data(self, weeks: list[dict], archetypes: list[dict], history: dict[str, list[dict]],
                 visible_keys: list[str], mode: str) -> None:
        self.weeks = list(weeks)
        self.archetypes = list(archetypes)
        self.history = dict(history)
        self.visible_keys = list(visible_keys)
        self.chart_mode = mode
        self._hover_week = None
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._xs or not self.weeks:
            return
        mx = event.position().x()
        wi = min(range(len(self._xs)), key=lambda i: abs(self._xs[i] - mx))
        if abs(self._xs[wi] - mx) <= 36.0:
            self._hover_week = wi
            wk = self.weeks[wi]
            lines = [
                f"<b>Week {wi + 1}:</b> {escape(str(wk.get('from', '')))} to {escape(str(wk.get('to', '')))}  ·  "
                f"{int(wk.get('n_decks') or 0):,} decks · {int(wk.get('n_games') or 0):,} games  ·  "
                f"Avg skill {pct(wk.get('mean_skill'))}"
            ]
            arch_map = {str(a["key"]): a for a in self.archetypes}
            for key in self.visible_keys:
                rows = self.history.get(key) or []
                row = next((r for r in rows if int(r.get("week", -1)) == wi), None)
                lbl = str((arch_map.get(key) or {}).get("label", key))
                if not row:
                    continue
                if self.chart_mode == "share":
                    lines.append(
                        f"<b>{escape(lbl)}:</b> {pct(row.get('share'))} "
                        f"{escape(interval_pct(row.get('share_lo'), row.get('share_hi')))} ({int(row.get('n_decks') or 0):,} decks)"
                    )
                else:
                    if row.get("effect_pp") is None:
                        lines.append(f"<b>{escape(lbl)}:</b> too few decks ({int(row.get('n_decks') or 0):,}) for effect estimate")
                    else:
                        lines.append(
                            f"<b>{escape(lbl)}:</b> est. {signed(row.get('effect_pp'))} pts "
                            f"{escape(interval_pts(row.get('lo_pp'), row.get('hi_pp')))} ({int(row.get('n_decks') or 0):,} decks)"
                        )
            QToolTip.showText(event.globalPosition().toPoint(), H.tip(*lines, width=440), self)
            self.update()
        else:
            if self._hover_week is not None:
                self._hover_week = None
                self.update()
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hover_week is not None:
            self._hover_week = None
            self.update()
        QToolTip.hideText()
        super().leaveEvent(event)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        pal = QApplication.palette()
        ink = pal.color(QPalette.ColorRole.WindowText)
        muted_c = _muted_qcolor()
        bg = pal.color(QPalette.ColorRole.Base)
        grid = QColor(pal.color(QPalette.ColorRole.Mid))
        grid.setAlpha(85)

        w, h = float(self.width()), float(self.height())
        ml, mr, mt, mb = 54.0, 50.0, 16.0, 30.0
        pr = QRectF(ml, mt, max(100.0, w - ml - mr), max(80.0, h - mt - mb))

        p.setBrush(QBrush(bg))
        p.setPen(QPen(grid, 1.0))
        p.drawRoundedRect(pr, 4.0, 4.0)

        small_f = sized_font(self.font(), -1.0)
        bold_f = sized_font(self.font(), -1.0, bold=True)
        p.setFont(small_f)

        nw = len(self.weeks)
        if nw == 0 or not self.visible_keys:
            self._xs = []
            p.setPen(muted_c)
            p.drawText(pr, Qt.AlignmentFlag.AlignCenter, "Select at least one archetype above to plot weekly trends.")
            return

        self._xs = [
            pr.left() + (pr.width() / 2.0 if nw == 1 else 14.0 + (i / (nw - 1)) * (pr.width() - 28.0))
            for i in range(nw)
        ]

        if self.chart_mode == "share":
            vals = [0.0]
            for key in self.visible_keys:
                for r in self.history.get(key) or []:
                    for k in ("share", "share_hi"):
                        if r.get(k) is not None:
                            vals.append(100.0 * float(r[k]))
            y0, y1 = 0.0, max(8.0, max(vals) * 1.15)
        else:
            vals = [0.0]
            for key in self.visible_keys:
                for r in self.history.get(key) or []:
                    for k in ("effect_pp", "lo_pp", "hi_pp"):
                        if r.get(k) is not None:
                            vals.append(float(r[k]))
            lim = max(2.5, max(abs(v) for v in vals) * 1.15)
            y0, y1 = -lim, lim

        span_y = max(y1 - y0, 1e-6)

        def to_y(v: float) -> float:
            return pr.bottom() - ((v - y0) / span_y) * (pr.height() - 12.0) - 6.0

        y_step = _nice_step(y1 - y0, 4)
        yv = math.ceil(y0 / y_step - 1e-9) * y_step
        while yv <= y1 + 1e-9:
            py = to_y(yv)
            if pr.top() <= py <= pr.bottom():
                p.setPen(QPen(grid, 0.8))
                p.drawLine(QPointF(pr.left(), py), QPointF(pr.right(), py))
                p.setPen(muted_c)
                lbl = f"{yv:.0f}%" if self.chart_mode == "share" else signed(yv, 1 if y_step < 1 else 0)
                p.drawText(QRectF(4.0, py - 8.0, ml - 10.0, 16.0),
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, lbl)
            yv += y_step

        if self.chart_mode == "effect":
            zy = to_y(0.0)
            p.setPen(QPen(ink, 1.2, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(pr.left(), zy), QPointF(pr.right(), zy))

        if self._hover_week is not None and 0 <= self._hover_week < nw:
            hx = self._xs[self._hover_week]
            p.setPen(QPen(semantic()["accent"], 1.0, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(hx, pr.top()), QPointF(hx, pr.bottom()))

        arch_map = {str(a["key"]): a for a in self.archetypes}
        end_labels: list[tuple[float, str, QColor]] = []
        for key in self.visible_keys:
            rows = sorted(self.history.get(key) or [], key=lambda r: int(r.get("week", 0)))
            a = arch_map.get(key) or {}
            col = archetype_color(str(a.get("colors") or key))
            line_col = col.darker(125) if not is_dark() else col.lighter(115)

            segments: list[list[tuple[float, float, float, float]]] = []
            cur_seg: list[tuple[float, float, float, float]] = []
            for r in rows:
                wi = int(r.get("week", -1))
                if not (0 <= wi < nw):
                    continue
                x = self._xs[wi]
                if self.chart_mode == "share":
                    v = 100.0 * float(r.get("share") or 0.0)
                    lo = 100.0 * float(r.get("share_lo") if r.get("share_lo") is not None else r.get("share") or 0.0)
                    hi = 100.0 * float(r.get("share_hi") if r.get("share_hi") is not None else r.get("share") or 0.0)
                    cur_seg.append((x, v, lo, hi))
                else:
                    if r.get("effect_pp") is None:
                        if cur_seg:
                            segments.append(cur_seg)
                            cur_seg = []
                        continue
                    v = float(r["effect_pp"])
                    lo = float(r["lo_pp"] if r.get("lo_pp") is not None else v)
                    hi = float(r["hi_pp"] if r.get("hi_pp") is not None else v)
                    cur_seg.append((x, v, lo, hi))
            if cur_seg:
                segments.append(cur_seg)

            band = QColor(line_col)
            band.setAlpha(42 if self.chart_mode == "effect" else 26)
            for seg in segments:
                if len(seg) >= 2:
                    poly = [QPointF(x, to_y(hi)) for x, _v, _lo, hi in seg] + [QPointF(x, to_y(lo)) for x, _v, lo, _hi in reversed(seg)]
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QBrush(band))
                    p.drawPolygon(QPolygonF(poly))
                elif len(seg) == 1:
                    x, _v, lo, hi = seg[0]
                    p.setPen(QPen(line_col, 1.3))
                    p.drawLine(QPointF(x, to_y(lo)), QPointF(x, to_y(hi)))

            last_pt: QPointF | None = None
            for seg in segments:
                p.setPen(QPen(line_col, 2.0))
                for i in range(len(seg) - 1):
                    p.drawLine(QPointF(seg[i][0], to_y(seg[i][1])), QPointF(seg[i + 1][0], to_y(seg[i + 1][1])))
                p.setBrush(QBrush(line_col))
                for x, v, _lo, _hi in seg:
                    pt = QPointF(x, to_y(v))
                    p.drawEllipse(pt, 3.0, 3.0)
                    last_pt = pt

            if last_pt is not None:
                end_labels.append((last_pt.y(), key, line_col))

        end_labels.sort(key=lambda item: item[0])
        min_gap = 13.5
        placed_y: list[float] = []
        for raw_y, _k, _c in end_labels:
            y = max(pr.top() + 8.0, min(pr.bottom() - 8.0, raw_y))
            if placed_y and y < placed_y[-1] + min_gap:
                y = placed_y[-1] + min_gap
            placed_y.append(y)
        if placed_y and placed_y[-1] > pr.bottom() - 8.0:
            shift = placed_y[-1] - (pr.bottom() - 8.0)
            placed_y = [max(pr.top() + 8.0, y - shift) for y in placed_y]
        p.setFont(bold_f)
        for y, key, line_col in zip(placed_y, (k for _, k, _ in end_labels), (c for _, _, c in end_labels)):
            p.setPen(line_col)
            p.drawText(QRectF(pr.right() + 4.0, y - 8.0, mr - 6.0, 16.0),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, key)
        p.setFont(small_f)

        p.setPen(muted_c)
        for i, wk in enumerate(self.weeks):
            lbl = str(wk.get("from") or f"W{i + 1}")[5:] if wk.get("from") else f"W{i + 1}"
            p.drawText(QRectF(self._xs[i] - 28.0, pr.bottom() + 5.0, 56.0, 16.0),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, lbl)


class OverTimePage(QWidget):
    """Over time page: weekly line chart, compact trends table with sparklines (click row -> profile),
    compact week/skill table, and two-column 'More played' / 'Less played' card picture movers."""

    archetypeSelected = Signal(str)
    cardSelected = Signal(str)

    def __init__(self, ctrl: DiscoveryController, store: ImageStore, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctrl = ctrl
        self.store = store
        self.preview = FloatingCardPreview(store, self)
        self._metric: str = "share"
        self._chip_buttons: dict[str, QPushButton] = {}
        self._trend_row_keys: list[str] = []
        self.mover_tiles: list[DiscoveryCardTile] = []

        root = apply_page_layout(QVBoxLayout(self))

        metric_frame = _make_card_frame()
        ml = QHBoxLayout(metric_frame)
        ml.setContentsMargins(3, 2, 3, 2)
        ml.setSpacing(3)
        self.metric_group = QButtonGroup(self)
        self.metric_group.setExclusive(True)
        self.share_btn = QPushButton("Share (%)")
        self.effect_btn = QPushButton("Estimated effect (pts)")
        for key, btn, tip in (
            ("share", self.share_btn, "Observed share of decks each week"),
            ("effect", self.effect_btn, "Skill-adjusted win-rate difference vs average deck each week, with 95% interval bands"),
        ):
            btn.setCheckable(True)
            btn.setToolTip(tip)
            btn.setStyleSheet("QPushButton { padding: 0.2em 0.7em; border-radius: 0.3em; }")
            btn.clicked.connect(lambda _c=False, k=key: self.set_metric(k))
            self.metric_group.addButton(btn)
            ml.addWidget(btn)
        self.share_btn.setChecked(True)

        self.header = DiscoveryHeader(ctrl, extra_widgets=[metric_frame])
        root.addWidget(self.header)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.body_lay = QVBoxLayout(self.body)
        self.body_lay.setContentsMargins(0, 0, 6, 12)
        self.body_lay.setSpacing(10)
        self.scroll.setWidget(self.body)

        # 1. Weekly line chart + archetype chips
        chart_card = _make_card_frame()
        ccl = QVBoxLayout(chart_card)
        ccl.setContentsMargins(12, 10, 12, 10)
        ccl.setSpacing(6)
        self.chart_title = QLabel("Archetype share over time")
        self.chart_title.setFont(heading_font(self.font(), 2))
        self.chart_title.setWordWrap(True)
        ccl.addWidget(self.chart_title)

        chip_bar = QWidget()
        self.chip_flow = FlowLayout(chip_bar, spacing=5)
        ccl.addWidget(chip_bar)

        self.chart = OverTimeChart()
        ccl.addWidget(self.chart)
        self.body_lay.addWidget(chart_card)

        # 2. Compact trends table (pips + name, sparkline, share now, arrow + verdict, effect change; click row -> profile)
        trends_card = _make_card_frame()
        tcl = QVBoxLayout(trends_card)
        tcl.setContentsMargins(12, 10, 12, 10)
        tcl.setSpacing(6)
        th = QLabel("Archetype trends")
        th.setFont(heading_font(self.font(), 2))
        tcl.addWidget(th)
        tsub = muted(QLabel("First half vs second half (hover for 95% intervals).  Click any row to open its profile."))
        tsub.setWordWrap(True)
        tcl.addWidget(tsub)
        self.trends_table = QTableWidget(0, 5)
        _configure_readonly_table(
            self.trends_table,
            ["Archetype", "Weekly share", "Share now", "Trend", "Effect change"],
            [
                "Archetype colors and name (click row to open profile)",
                "Sparkline of observed weekly share across the period",
                "Observed share of decks in the latest week",
                "First-half vs second-half share direction (colored only when clearly non-zero)",
                "First-half vs second-half change in skill-adjusted effect (colored only when clear)",
            ],
        )
        self.trends_table.setCursor(Qt.CursorShape.PointingHandCursor)
        self.trends_table.setIconSize(QSize(42, 14))
        self.trends_table.cellClicked.connect(self._on_trend_row_clicked)
        thh = self.trends_table.horizontalHeader()
        thh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        thh.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.trends_table.setColumnWidth(1, 96)
        for col in (2, 3, 4):
            thh.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        tcl.addWidget(self.trends_table)
        self.body_lay.addWidget(trends_card)

        # 3. Compact week/skill table
        weeks_card = _make_card_frame()
        wcl = QVBoxLayout(weeks_card)
        wcl.setContentsMargins(12, 10, 12, 10)
        wcl.setSpacing(6)
        wh = QLabel("Weeks and player skill")
        wh.setFont(heading_font(self.font(), 2))
        wcl.addWidget(wh)
        self.weeks_table = QTableWidget(0, 4)
        _configure_readonly_table(
            self.weeks_table,
            ["Week", "Decks", "Games", "Avg skill"],
            [
                "Date range of the week",
                "Observed decks completed in this week",
                "Observed games played in this week",
                "Observed average 17Lands win rate of active players that week",
            ],
        )
        whh = self.weeks_table.horizontalHeader()
        whh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3):
            whh.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        wcl.addWidget(self.weeks_table)
        self.body_lay.addWidget(weeks_card)

        # 4. Card movers: two columns "More played" / "Less played" of small card pictures with "9% → 19%"
        movers_card = _make_card_frame()
        mcl = QVBoxLayout(movers_card)
        mcl.setContentsMargins(12, 10, 12, 10)
        mcl.setSpacing(8)
        mh = QLabel("Card movers")
        mh.setFont(heading_font(self.font(), 2))
        mcl.addWidget(mh)
        msub = muted(QLabel("Largest play-rate shifts from first half to second half.  Hover to preview; click for Card relations."))
        msub.setWordWrap(True)
        mcl.addWidget(msub)
        mcols = QHBoxLayout()
        mcols.setSpacing(14)

        more_wrap = QWidget()
        more_l = QVBoxLayout(more_wrap)
        more_l.setContentsMargins(0, 0, 0, 0)
        more_l.setSpacing(6)
        more_h = QLabel("More played")
        more_h.setFont(sized_font(self.font(), 0.0, bold=True))
        more_l.addWidget(more_h)
        self.more_movers_host = QWidget()
        self.more_movers_flow = FlowLayout(self.more_movers_host, spacing=8)
        more_l.addWidget(self.more_movers_host)
        more_l.addStretch(1)

        less_wrap = QWidget()
        less_l = QVBoxLayout(less_wrap)
        less_l.setContentsMargins(0, 0, 0, 0)
        less_l.setSpacing(6)
        less_h = QLabel("Less played")
        less_h.setFont(sized_font(self.font(), 0.0, bold=True))
        less_l.addWidget(less_h)
        self.less_movers_host = QWidget()
        self.less_movers_flow = FlowLayout(self.less_movers_host, spacing=8)
        less_l.addWidget(self.less_movers_host)
        less_l.addStretch(1)

        mcols.addWidget(more_wrap, 1)
        mcols.addWidget(less_wrap, 1)
        mcl.addLayout(mcols)
        self.body_lay.addWidget(movers_card)
        self.body_lay.addStretch(1)

        self.stack = _StateStack(self.scroll)
        self.stack.retryRequested.connect(lambda: self.ctrl.reload(force=True))
        root.addWidget(self.stack, 1)

        self.ctrl.stateChanged.connect(self._refresh)
        self._refresh()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.ctrl.activate()

    def chart_metric(self) -> str:
        return self._metric

    def set_metric(self, metric: str) -> None:
        self._metric = "effect" if metric == "effect" else "share"
        self.share_btn.setChecked(self._metric == "share")
        self.effect_btn.setChecked(self._metric == "effect")
        self.chart_title.setText(
            "Archetype share over time" if self._metric == "share" else "Archetype estimated effect over time (pts)"
        )
        self._update_chart()

    def _on_trend_row_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._trend_row_keys):
            self.archetypeSelected.emit(self._trend_row_keys[row])

    def _visible_keys(self) -> list[str]:
        return [k for k, b in self._chip_buttons.items() if b.isChecked()]

    def _update_chart(self) -> None:
        if self.ctrl.state != "ready" or not self.ctrl.data:
            return
        d = self.ctrl.data
        self.chart.set_data(
            d.get("weeks") or [],
            d.get("archetypes") or [],
            d.get("history") or {},
            self._visible_keys(),
            self._metric,
        )

    def _select_preset(self, kind: str) -> None:
        archetypes = sorted(list((self.ctrl.data or {}).get("archetypes") or []), key=_archetype_sort_key)
        top5 = {str(a["key"]) for a in archetypes[:5]}
        for k, b in self._chip_buttons.items():
            b.blockSignals(True)
            b.setChecked((k in top5) if kind == "top5" else True)
            b.blockSignals(False)
        self._update_chart()

    def _refresh(self) -> None:
        st = self.ctrl.state
        if st == "loading":
            self.stack.show_loading(self.ctrl.message)
            return
        if st == "error":
            self.stack.show_error(self.ctrl.message)
            return
        if st != "ready" or not self.ctrl.data:
            self.stack.show_empty(self.ctrl.message)
            return

        d = self.ctrl.data
        sem = semantic()
        sc = self.ctrl.set_code
        archetypes = sorted(list(d.get("archetypes") or []), key=_archetype_sort_key)
        history = d.get("history") or {}

        # Archetype filter chips
        _clear_layout(self.chip_flow)
        self._chip_buttons = {}
        top_btn = QPushButton("Top 5")
        top_btn.setStyleSheet("QPushButton { padding: 0.15em 0.55em; }")
        top_btn.clicked.connect(lambda: self._select_preset("top5"))
        self.chip_flow.addWidget(top_btn)
        all_btn = QPushButton("All")
        all_btn.setStyleSheet("QPushButton { padding: 0.15em 0.55em; }")
        all_btn.clicked.connect(lambda: self._select_preset("all"))
        self.chip_flow.addWidget(all_btn)

        for idx, a in enumerate(archetypes):
            key = str(a["key"])
            col = archetype_color(str(a.get("colors") or key))
            b = QPushButton(key)
            b.setCheckable(True)
            b.setChecked(idx < 5)
            b.setToolTip(f"Show or hide {a.get('label', key)} on the chart")
            ring = col.darker(130) if not is_dark() else col.lighter(115)
            b.setStyleSheet(
                f"QPushButton {{ padding: 0.15em 0.55em; border-radius: 0.3em; border: 1px solid {ring.name()}; }}"
                f"QPushButton:checked {{ background: {_rgba(col, 85)}; font-weight: 600; }}"
            )
            b.toggled.connect(lambda _c=False: self._update_chart())
            self._chip_buttons[key] = b
            self.chip_flow.addWidget(b)

        self._update_chart()

        # Compact trends table with sparkline
        tt = self.trends_table
        tt.setRowCount(len(archetypes))
        self._trend_row_keys = []
        for i, a in enumerate(archetypes):
            key = str(a["key"])
            self._trend_row_keys.append(key)
            cols = str(a.get("colors") or key)
            label = str(a.get("label") or key)
            h_rows = sorted(list(history.get(key) or []), key=lambda r: int(r.get("week", 0)))
            shares = [float(r.get("share") or 0.0) for r in h_rows]
            latest = h_rows[-1] if h_rows else None
            share_now = latest.get("share") if latest else a.get("share")
            tr = a.get("trend") or {}
            verdict = str(tr.get("verdict") or "too_few")
            arrow, t_lbl, t_tone = TREND_META.get(verdict, ("", "Too few", "muted"))
            t_disp = f"{arrow} {t_lbl}".strip()
            t_color = sem[t_tone] if t_tone in sem else _muted_qcolor()

            ech = tr.get("effect_change_pp")
            elo, ehi = tr.get("effect_lo_pp"), tr.get("effect_hi_pp")
            e_tone = clear_tone(ech, elo, ehi)
            e_color = sem[e_tone] if e_tone in sem else _muted_qcolor()
            e_disp = f"{signed(ech)} pts" if ech is not None else "—"

            nd = int(a.get("n_decks") or 0)
            ng = int(a.get("n_games") or 0)
            arch_tip = f"{label} ({nd:,} decks · {ng:,} games) — click to open profile"
            now_tip = (
                f"Latest week share: {pct(share_now)} {interval_pct(latest.get('share_lo'), latest.get('share_hi'))} "
                f"({int(latest.get('n_decks') or 0):,} decks)"
                if latest
                else f"Share: {pct(share_now)}"
            )
            tr_tip = (
                f"{t_lbl}: share change {signed(tr.get('share_change_pp'))} pts "
                f"{interval_pts(tr.get('share_lo_pp'), tr.get('share_hi_pp'))} ({nd:,} decks)"
                if tr.get("share_change_pp") is not None
                else f"{t_lbl} ({nd:,} decks)"
            )
            eff_tip = (
                f"Effect change: {signed(ech)} pts {interval_pts(elo, ehi)} ({nd:,} decks)"
                if ech is not None
                else "Too few decks in one half for an effect change estimate."
            )

            _set_cell(tt, i, 0, label, Qt.AlignmentFlag.AlignLeft, tip=arch_tip, bold=True, icon=QIcon(_pips_pixmap(cols)))
            spark_wrap = QWidget()
            spark_wrap.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            swl = QHBoxLayout(spark_wrap)
            swl.setContentsMargins(4, 1, 4, 1)
            swl.addWidget(_SparklineWidget(shares, cols), 0, Qt.AlignmentFlag.AlignCenter)
            tt.setCellWidget(i, 1, spark_wrap)
            _set_cell(tt, i, 2, pct(share_now), Qt.AlignmentFlag.AlignRight, tip=now_tip)
            _set_cell(tt, i, 3, t_disp, Qt.AlignmentFlag.AlignLeft, tip=tr_tip, color=t_color, bold=t_tone in ("good", "bad"))
            _set_cell(tt, i, 4, e_disp, Qt.AlignmentFlag.AlignRight, tip=eff_tip, color=e_color, bold=e_tone in ("good", "bad"))
        _fit_table_height(tt, min_row_h=28)

        # Compact weeks table
        weeks = list(d.get("weeks") or [])
        wt = self.weeks_table
        wt.setRowCount(len(weeks))
        for i, wk in enumerate(weeks):
            dates = f"W{i + 1} · {wk.get('from', '')} – {wk.get('to', '')}"
            _set_cell(wt, i, 0, dates, Qt.AlignmentFlag.AlignLeft)
            _set_cell(wt, i, 1, f"{int(wk.get('n_decks') or 0):,}", Qt.AlignmentFlag.AlignRight)
            _set_cell(wt, i, 2, f"{int(wk.get('n_games') or 0):,}", Qt.AlignmentFlag.AlignRight)
            _set_cell(wt, i, 3, pct(wk.get("mean_skill")), Qt.AlignmentFlag.AlignRight, bold=True)
        _fit_table_height(wt, min_row_h=24)

        # Card movers: two columns ("More played" / "Less played") of small picture tiles with "9% → 19%"
        _clear_layout(self.more_movers_flow)
        _clear_layout(self.less_movers_flow)
        self.mover_tiles = []
        movers = list(d.get("movers") or [])
        more_m = sorted((m for m in movers if float(m.get("change_pp") or 0.0) > 0), key=lambda m: -float(m.get("change_pp") or 0.0))
        less_m = sorted((m for m in movers if float(m.get("change_pp") or 0.0) < 0), key=lambda m: float(m.get("change_pp") or 0.0))

        for flow_lay, items, tone in (
            (self.more_movers_flow, more_m, "good"),
            (self.less_movers_flow, less_m, "bad"),
        ):
            if not items:
                flow_lay.addWidget(muted(QLabel("None with a clear shift.")))
            for m in items:
                cname = str(m.get("name") or "")
                early, late = m.get("early_rate"), m.get("late_rate")
                ch = float(m.get("change_pp") or 0.0)
                lo, hi = m.get("lo_pp"), m.get("hi_pp")
                is_clr = is_clear_interval(lo, hi)
                chip_txt = f"{pct_int(early)} → {pct_int(late)}"
                sub_txt = f"{signed(ch)} pts"
                tip = H.tip(
                    escape(cname),
                    f"<b>Observed play rate:</b> {pct(early)} → {pct(late)}",
                    f"<b>Shift:</b> {signed(ch)} pts {escape(interval_pts(lo, hi))}",
                    "<i>Click to open Card relations.</i>",
                )
                tile = DiscoveryCardTile(
                    self.store,
                    sc,
                    {"name": cname, "colors": self.ctrl.card_colors(cname, sc)},
                    MOVER_TILE_W,
                    chip_text=chip_txt,
                    chip_tone=tone if is_clr else "muted",
                    sub_text=sub_txt,
                    sub_tone=tone if is_clr else "muted",
                    preview=self.preview,
                    preview_caption=f"Play rate {pct(early)} → {pct(late)} ({signed(ch)} pts {interval_pts(lo, hi)})",
                    tooltip=tip,
                    clickable=True,
                )
                tile.cardClicked.connect(self.cardSelected.emit)
                self.mover_tiles.append(tile)
                flow_lay.addWidget(tile)

        self.stack.show_content()
