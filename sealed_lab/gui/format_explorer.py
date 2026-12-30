"""The Format Explorer tab: three pages, "Cards by color pair" (a chart of how each card does in each two-color pair), "Deck Search"
(the existing tab, unchanged) and "Sealed vs Draft" (each card's value in both kinds of format, side by side).  The chart is purely descriptive: the model, the Deck Builder and the pick advice do not use it."""
from __future__ import annotations

import logging
import math
from html import escape
from typing import Any

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QIcon, QPainter, QPalette, QPen, QPixmap, QResizeEvent
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QFrame, QGraphicsItem, QGraphicsScene,
    QGraphicsSimpleTextItem, QGraphicsView, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSizePolicy,
    QSpinBox, QStackedWidget, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from .. import role_rules as RR
from ..config import EXTRA_SEALED_FMT, EXTRA_SEALED_LABEL
from . import helptext as H
from .deckbuilder import ImageStore
from .hover_card import CompareHoverCard, RowHover, SpecialistHoverCard, ThemeHoverCard
from .widgets import resizable_columns
from .widgets import ModeChoice
from .widgets import (
    COLOR_NAMES, MTG_COLORS, Collapsible, FlowLayout, Splitter, UI_HEADER_GAP, apply_page_layout, bulk_fill, empty_state, heading_font, is_dark,
    muted, new_settings, remember_splitter, semantic, short_error,
)
from .workers import TaskController

log = logging.getLogger(__name__)

PAIRS = ("WU", "WB", "WR", "WG", "UB", "UR", "UG", "BR", "BG", "RG")
FORMATS = (("Draft", "draft"), ("Sealed Bo1", "bo1"), ("Sealed Bo3", "bo3"))
EXTRA_FORMAT = (EXTRA_SEALED_LABEL, EXTRA_SEALED_FMT)      # offered only for a set that has those games (they are in no model)
RARITIES = (("C", "common", "Common"), ("U", "uncommon", "Uncommon"), ("R", "rare", "Rare"), ("M", "mythic", "Mythic"))
DEFAULT_MIN_GAMES = {"draft": 350, "bo1": 100, "bo3": 100, EXTRA_SEALED_FMT: 100}
DEFAULT_SPLASH_MIN = 100
MIN_GAMES_RANGE = (30, 3000)
CARD_ASPECT = 680 / 488
CARD_NATIVE_W = 488                 # the card image's own width: the panel's picture is never scaled up past it
PANEL_W = 272                       # default width of the card panel of the pair page
PANEL_MIN_W = 220
CHART_MIN_W = 300
W_MIN, W_MAX = 22, 48
MINUS = "−"
ZONES = (("specialist", "Pair specialist", "good"), ("everywhere", "Good everywhere", "accent"),
         ("best_here", "Best here, below average", "warn"), ("elsewhere", "Better elsewhere", "bad"))
COMPARE_MAX = 4
COMPARE_COLORS = ("#f08c00", "#1c7ed6", "#e64980", "#2f9e44")   # badge colors of the compared cards, in order
COMPARE_HINT = "Ctrl+click cards to compare them (up to 4); they stay when you change the pair."
THIN_TEXT = "Too few games in this format to tell the cards apart: most cards sit near 0."
PICKS_TEXT = ("<b>{sc}: from 17Lands pick files.</b>  Its game files are not out yet, so these numbers come from {games:,} Premier Draft "
              "games, with each deck rebuilt from its picks.  A card counts when it is in the deck (not when it was drawn), so the "
              "differences are about half as large as with game files.  The chart switches to game data once they are out.")


def pair_names(pair: str) -> str:
    return "-".join(COLOR_NAMES.get(c, c) for c in pair)


def signed(v: float | None, digits: int = 1) -> str:
    if v is None:
        return "-"
    s = f"{abs(v):.{digits}f}"
    if float(s) == 0:
        return s
    return (MINUS if v < 0 else "+") + s


def pct(v: float | None, digits: int = 1) -> str:
    return "-" if v is None else f"{v:.{digits}f}%"


SPREAD_TIP = ("How specialized: how much the card's skill-adjusted effect differs between the pairs it fits, with the luck "
              "taken out (only pairs with 300+ games).  0 = no clear difference.  It describes the data; the pick advice does not use "
              "it (ranking versatile cards first was tested and made worse decks).")


SHAPE_TIP = ("Deck composition rules from a study of this set's Premier Draft decks: every card got roles from its text (removal, "
             "flyer, combat trick...), and for each pair the count of each role was compared with how the decks did.\n"
             "A rule was found on half of the drafts and kept only if it held up on the other half.  Win rates are skill-adjusted.\n"
             "'Beyond card strength': it still held after taking out how strong the deck's cards are; otherwise the gain may "
             "just be that those cards are good cards.")
SHAPE_MEANS = (("creature", "creatures"), ("removal", "removal"), ("card_advantage", "card advantage"), ("flyer", "flyers"),
               ("offense_early", "offensive early drops"), ("defense_early", "defensive early drops"),
               ("late_payoff", "late payoffs"), ("trick", "tricks"), ("synergy", "archetype cards"))


def muted_color() -> str:
    return QApplication.palette().color(QPalette.ColorRole.PlaceholderText).name()


def _rule_line(r: dict, sem: dict) -> str:
    tone = sem["good"].name() if r["beyond_strength"] else sem["warn"].name()
    how = "beyond card strength" if r["beyond_strength"] else "may just be stronger cards"
    return (f"<b>{escape(RR.range_text(r))}</b>: {signed(r['gap'])} pts "
            f"<span style='color:{tone}'>({how})</span> · {round(100 * r['share'])}% of decks")


def shape_html(sc: str, pair: str, g: dict, all_pairs: dict | None) -> str:
    """The deck-shape box: the pair's rules, its average deck next to its 6+ win decks, and the set-wide rules."""
    sem = semantic()
    parts = []
    if g["rules"]:
        parts.append(f"{pair} decks inside the range won more than the rest:<br>"
                     + "<br>".join("• " + _rule_line(r, sem) for r in g["rules"]))
    else:
        parts.append(f"No count of any role made a clear difference for {pair} decks.")
    ma, m6 = g["mean_all"], g["mean_6plus"]
    typ = ", ".join(f"{label} {ma[k]:.1f}" + (f" → <b>{m6[k]:.1f}</b>" if m6.get(k) is not None else "")
                    for k, label in SHAPE_MEANS if k in ma)
    parts.append(f"<span style='color:{muted_color()}'>Average {pair} deck → decks that won 6+ ({g['decks']:,} decks, "
                 f"{g['decks_6plus']:,} with 6+ wins): {typ}</span>")
    if all_pairs and all_pairs["rules"]:
        top = [r for r in all_pairs["rules"] if r["beyond_strength"]][:4]
        if top:
            parts.append(f"<span style='color:{muted_color()}'>All {sc} pairs, beyond card strength: "
                         + "; ".join(f"{escape(RR.range_text(r))} ({signed(r['gap'])})" for r in top) + "</span>")
    if RR.source(sc) == "picks":
        parts.append(f"<span style='color:{sem['warn'].name()}'>{sc}: decks rebuilt from pick files, fewer runs: read these as "
                     "hints.</span>")
    return "<br><br>".join(parts)


def spread_text(card: dict, q: dict | None) -> str:
    """The side panel's "How specialized" line."""
    sp, k = card.get("spread"), int(card.get("spread_pairs") or 0)
    if sp is None:
        return ("How specialized: <i>too few games outside one pair to tell</i>" if k <= 1 and len(set(card.get("colors") or "")) < 2
                else "How specialized: <i>fits one pair only</i>" if k <= 1 else "How specialized: <i>too few games to tell</i>")
    q = q or {}
    if sp <= 0:
        word = "no clear difference between its pairs"
    elif q.get("q90") is not None and sp >= q["q90"]:
        word = "among the most specialized in the set"
    elif q.get("q75") is not None and sp >= q["q75"]:
        word = "more specialized than most"
    else:
        word = "a little"
    return f"How specialized: <b>{sp:.1f} pts</b> over {k} pairs ({word})"


def zone_of(x: float, y: float) -> str:
    if y >= 0:
        return "specialist" if x >= 0 else "everywhere"
    return "best_here" if x >= 0 else "elsewhere"


def card_tint(colors: str) -> QColor:
    cols = [c for c in "WUBRG" if c in (colors or "")]
    if not cols:
        return QColor("#9aa0a6")
    if len(cols) == 1:
        return QColor(MTG_COLORS[cols[0]])
    a, b = QColor(MTG_COLORS[cols[0]]), QColor(MTG_COLORS[cols[1]])
    return QColor((a.red() + b.red()) // 2, (a.green() + b.green()) // 2, (a.blue() + b.blue()) // 2)


def initials(name: str) -> str:
    words = [w for w in name.replace(",", " ").split() if w and w[0].isalpha()]
    return "".join(w[0].upper() for w in words[:2]) or "?"


def placeholder_pixmap(name: str, colors: str, w: int, dpr: float = 1.0) -> QPixmap:
    h = int(round(w * CARD_ASPECT))
    pm = QPixmap(int(w * dpr), int(h * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    _paint_placeholder(p, QRectF(0.5, 0.5, w - 1, h - 1), name, colors)
    p.end()
    return pm


def _paint_placeholder(p: QPainter, r: QRectF, name: str, colors: str) -> None:
    tint = card_tint(colors)
    p.setBrush(tint)
    p.setPen(QPen(tint.darker(150), 1))
    p.drawRoundedRect(r, max(2.0, r.width() * 0.12), max(2.0, r.width() * 0.12))
    f = QFont(p.font())
    f.setBold(True)
    f.setPixelSize(max(7, int(r.width() * 0.36)))
    p.setFont(f)
    p.setPen(QColor("#1d1d1f") if tint.lightness() > 120 else QColor("#ffffff"))
    p.drawText(r, Qt.AlignmentFlag.AlignCenter, initials(name))


class PointItem(QGraphicsItem):
    """One card in the chart: its picture (or a tinted placeholder with initials) centred on its (x, y)."""

    def __init__(self, chart: "PairChart", info: dict, w: int):
        super().__init__()
        self.chart = chart
        self.info = info                       # {key, card, row}
        self.w = w
        self.h = int(round(w * CARD_ASPECT))
        self.hover = False
        self.pinned = False
        self.compare: int | None = None        # 0-based place in the comparison, None when not compared
        self.base_z = 1000.0 - w
        self.setZValue(self.base_z)

    def boundingRect(self) -> QRectF:
        m = 12                                 # room for the comparison badge
        return QRectF(-self.w / 2 - m, -self.h / 2 - m, self.w + 2 * m, self.h + 2 * m)

    def shape(self):
        from PySide6.QtGui import QPainterPath

        path = QPainterPath()
        path.addRect(QRectF(-self.w / 2, -self.h / 2, self.w, self.h))
        return path

    def paint(self, p: QPainter, _opt, _widget=None) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(-self.w / 2, -self.h / 2, self.w, self.h)
        card = self.info["card"]
        dpr = self.chart.devicePixelRatioF()
        pm = self.chart.store.pixmap(self.chart.set_code, card["name"], self.w, dpr) if self.chart.set_code else None
        rad = max(2.0, self.w * 0.07)
        if pm is not None:
            p.drawPixmap(r.toRect().topLeft(), pm)
        else:
            _paint_placeholder(p, r, card["name"], card.get("colors", ""))
        sem = semantic()
        if self.info["row"].get("splash"):
            pen = QPen(sem["warn"], 1.6, Qt.PenStyle.DashLine)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(pen)
            p.drawRoundedRect(r.adjusted(-1.5, -1.5, 1.5, 1.5), rad, rad)
        if self.hover or self.pinned:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(sem["accent"], 2.6 if self.pinned else 1.8))
            p.drawRoundedRect(r.adjusted(-2, -2, 2, 2), rad, rad)
        if self.compare is not None:
            c = QColor(COMPARE_COLORS[self.compare % len(COMPARE_COLORS)])
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(c, 3.0))
            p.drawRoundedRect(r.adjusted(-3, -3, 3, 3), rad, rad)
            d = max(14.0, min(20.0, self.w * 0.34))
            badge = QRectF(r.left() - d / 3, r.top() - d / 3, d, d)
            p.setBrush(c)
            p.setPen(QPen(QColor("white"), 1.4))
            p.drawEllipse(badge)
            f = p.font()
            f.setBold(True)
            f.setPixelSize(int(d * 0.62))
            p.setFont(f)
            p.drawText(badge, int(Qt.AlignmentFlag.AlignCenter), str(self.compare + 1))


class PairChart(QGraphicsView):
    """The chart: four tinted zones around the zero lines, one card per row.  Hover raises a card, a click pins it."""

    hovered = Signal(object)            # info of the card under the pointer (None: none)
    clicked = Signal(object)            # info of the clicked card (None: empty space)
    compareToggled = Signal(object)     # info of a Ctrl+clicked card

    MARGIN_L, MARGIN_B, MARGIN_T, MARGIN_R = 58, 50, 8, 10

    def __init__(self, store: ImageStore, parent: QWidget | None = None):
        super().__init__(parent)
        self.store = store
        self.set_code = ""
        self.pair = ""
        self.rows: list[dict] = []              # [{key, card, row}]
        self.points: list[PointItem] = []
        self._hover: PointItem | None = None
        self._pinned_key: Any = None
        self._compare: dict[int, int] = {}      # card_id -> place in the comparison
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumSize(300, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("Cards by color pair chart")
        self.x_range = (-5.0, 5.0)
        self.y_range = (-5.0, 5.0)
        store.ready.connect(self._on_image)

    def sizeHint(self) -> QSize:
        return QSize(640, 460)

    # ---------------------------------------------------------------- data
    def set_rows(self, set_code: str, pair: str, rows: list[dict]) -> None:
        """`rows`: [{key, card, row}] with row['x'] not None; the pair's name titles the y axis."""
        self.set_code = set_code
        self.pair = pair
        self.rows = rows
        self.rebuild()

    def _on_image(self, _name: str) -> None:
        self.scene().update()

    def _ranges(self) -> None:
        def rng(vals: list[float]) -> tuple[float, float]:
            lo, hi = min(vals + [0.0]), max(vals + [0.0])
            span = max(hi - lo, 2.0)
            lo, hi = min(lo, -0.18 * span), max(hi, 0.18 * span)
            pad = 0.05 * (hi - lo)
            return lo - pad, hi + pad

        if not self.rows:
            self.x_range = self.y_range = (-5.0, 5.0)
            return
        self.x_range = rng([r["row"]["x"] for r in self.rows])
        self.y_range = rng([r["row"]["eff"] for r in self.rows])

    def plot_rect(self) -> QRectF:
        w, h = max(self.viewport().width(), 10), max(self.viewport().height(), 10)
        return QRectF(self.MARGIN_L, self.MARGIN_T, max(w - self.MARGIN_L - self.MARGIN_R, 10), max(h - self.MARGIN_T - self.MARGIN_B, 10))

    def _inner(self, plot: QRectF) -> QRectF:
        px = min(W_MAX / 2 + 4, plot.width() * 0.1)
        py = min(W_MAX * CARD_ASPECT / 2 + 4, plot.height() * 0.12)
        return plot.adjusted(px, py, -px, -py)

    def to_scene(self, x: float, y: float) -> QPointF:
        inner = self._inner(self.plot_rect())
        x0, x1 = self.x_range
        y0, y1 = self.y_range
        return QPointF(inner.left() + (x - x0) / (x1 - x0) * inner.width(), inner.bottom() - (y - y0) / (y1 - y0) * inner.height())

    @staticmethod
    def _ticks(lo: float, hi: float, target: int) -> list[float]:
        span = hi - lo
        step = 1.0
        for cand in (0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100):
            step = cand
            if span / cand <= max(target, 2):
                break
        k0, k1 = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
        return [round(k * step, 6) for k in range(k0, k1 + 1)]

    @staticmethod
    def tick_text(v: float) -> str:
        if abs(v) < 1e-9:
            return "0"
        txt = f"{abs(v):g}"
        return (MINUS if v < 0 else "+") + txt

    # ---------------------------------------------------------------- drawing
    def rebuild(self) -> None:
        sc = self.scene()
        self._hover = None
        sc.clear()
        self.points = []
        self._ranges()
        plot = self.plot_rect()
        sc.setSceneRect(QRectF(0, 0, self.viewport().width(), self.viewport().height()))
        sem = semantic()
        dark = is_dark()
        pal = QApplication.palette()
        text = pal.color(QPalette.ColorRole.WindowText)
        faint = QColor(text)
        faint.setAlpha(120)
        grid = QColor(text)
        grid.setAlpha(28)
        alpha = 52 if dark else 36
        zx, zy = self.to_scene(0, 0).x(), self.to_scene(0, 0).y()
        zx = min(max(zx, plot.left()), plot.right())
        zy = min(max(zy, plot.top()), plot.bottom())
        quads = {"specialist": QRectF(zx, plot.top(), plot.right() - zx, zy - plot.top()),
                 "everywhere": QRectF(plot.left(), plot.top(), zx - plot.left(), zy - plot.top()),
                 "best_here": QRectF(zx, zy, plot.right() - zx, plot.bottom() - zy),
                 "elsewhere": QRectF(plot.left(), zy, zx - plot.left(), plot.bottom() - zy)}
        font = QFont(self.font())
        small = QFont(font)
        small.setPointSizeF(max(font.pointSizeF() - 1, 7.5))
        bold = QFont(small)
        bold.setBold(True)
        fm_bold = QFontMetricsF(bold)
        for key, label, tone in ZONES:
            c = QColor(sem[tone])
            c.setAlpha(alpha)
            sc.addRect(quads[key], QPen(Qt.PenStyle.NoPen), QBrush(c)).setZValue(0)
        frame = QColor(text)
        frame.setAlpha(70)
        sc.addRect(plot, QPen(frame, 1), QBrush(Qt.BrushStyle.NoBrush)).setZValue(1)
        # ticks and grid
        x0, x1 = self.x_range
        y0, y1 = self.y_range
        for v in self._ticks(x0, x1, max(int(plot.width() / 70), 2)):
            px = self.to_scene(v, 0).x()
            if plot.left() - 0.5 <= px <= plot.right() + 0.5:
                if abs(v) > 1e-9:
                    sc.addLine(px, plot.top(), px, plot.bottom(), QPen(grid, 1)).setZValue(1)
                t = QGraphicsSimpleTextItem(self.tick_text(v))
                t.setFont(small)
                t.setBrush(faint)
                t.setPos(px - t.boundingRect().width() / 2, plot.bottom() + 4)
                sc.addItem(t)
        for v in self._ticks(y0, y1, max(int(plot.height() / 45), 2)):
            py = self.to_scene(0, v).y()
            if plot.top() - 0.5 <= py <= plot.bottom() + 0.5:
                if abs(v) > 1e-9:
                    sc.addLine(plot.left(), py, plot.right(), py, QPen(grid, 1)).setZValue(1)
                t = QGraphicsSimpleTextItem(self.tick_text(v))
                t.setFont(small)
                t.setBrush(faint)
                t.setPos(plot.left() - 6 - t.boundingRect().width(), py - t.boundingRect().height() / 2)
                sc.addItem(t)
        zero = QPen(text, 1.4)
        zero.setColor(QColor(text.red(), text.green(), text.blue(), 170))
        sc.addLine(zx, plot.top(), zx, plot.bottom(), zero).setZValue(2)
        sc.addLine(plot.left(), zy, plot.right(), zy, zero).setZValue(2)
        # axis titles
        xt = QGraphicsSimpleTextItem("vs the card's own average (pts)")
        xt.setFont(small)
        xt.setBrush(text)
        xt.setPos(plot.center().x() - xt.boundingRect().width() / 2, plot.bottom() + 6 + QFontMetricsF(small).height())
        sc.addItem(xt)
        yt = QGraphicsSimpleTextItem(f"vs {self.pair or 'pair'} average (pts)")
        yt.setFont(small)
        yt.setBrush(text)
        yt.setRotation(-90)
        yt.setPos(6, plot.center().y() + yt.boundingRect().width() / 2)
        sc.addItem(yt)
        # corner labels
        pad = 6
        for key, label, tone in ZONES:
            c = QColor(sem[tone])
            r = quads[key]
            t = QGraphicsSimpleTextItem(label)
            t.setFont(bold)
            t.setBrush(c)
            w = fm_bold.horizontalAdvance(label)
            if r.width() < w + 2 * pad or r.height() < fm_bold.height() + 2 * pad:
                t.setVisible(False)
            right = key in ("specialist", "best_here")
            top = key in ("specialist", "everywhere")
            t.setPos(r.right() - pad - w if right else r.left() + pad,
                     r.top() + pad if top else r.bottom() - pad - fm_bold.height())
            t.setZValue(3)
            sc.addItem(t)
        # cards: bigger ones below smaller ones
        for info in self.rows:
            it = PointItem(self, info, info["w"])
            it.setPos(self.to_scene(info["row"]["x"], info["row"]["eff"]))
            it.pinned = info["key"] == self._pinned_key
            it.compare = self._compare.get(info["key"][0])
            if it.compare is not None:
                it.base_z += 5000.0
                it.setZValue(it.base_z)
            sc.addItem(it)
            self.points.append(it)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.rebuild()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (event.Type.PaletteChange, event.Type.ApplicationPaletteChange):
            self.rebuild()

    # ---------------------------------------------------------------- pointer
    def point_at(self, pos) -> PointItem | None:
        for it in self.items(pos):
            if isinstance(it, PointItem):
                return it
        return None

    def set_hover(self, it: PointItem | None) -> None:
        if it is self._hover:
            return
        if self._hover is not None:
            self._hover.hover = False
            self._hover.setZValue(self._hover.base_z)
            self._hover.update()
        self._hover = it
        if it is not None:
            it.hover = True
            it.setZValue(10000.0)
            it.update()
        self.hovered.emit(it.info if it is not None else None)

    def set_pinned(self, key: Any) -> None:
        self._pinned_key = key
        for it in self.points:
            it.pinned = it.info["key"] == key
            it.update()

    def set_compare(self, places: dict[int, int]) -> None:
        """`places`: card_id -> 0-based place of the compared cards."""
        self._compare = dict(places)
        for it in self.points:                  # in place: the card under the pointer stays highlighted
            it.compare = self._compare.get(it.info["key"][0])
            it.base_z = 1000.0 - it.w + (5000.0 if it.compare is not None else 0.0)
            if not it.hover:
                it.setZValue(it.base_z)
            it.update()

    def mouseMoveEvent(self, event) -> None:
        self.set_hover(self.point_at(event.position().toPoint()))
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self.set_hover(None)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            it = self.point_at(event.position().toPoint())
            if it is not None and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.compareToggled.emit(it.info)
            else:
                self.clicked.emit(it.info if it is not None else None)
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:
        """Keyboard: Tab-less browsing; arrows move the highlight to the nearest card in that direction, Enter pins it, Escape unpins."""
        k = event.key()
        if k == Qt.Key.Key_Escape:
            self.clicked.emit(None)
            return
        if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space) and self._hover is not None:
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.compareToggled.emit(self._hover.info)
            else:
                self.clicked.emit(self._hover.info)
            return
        dirs = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}
        if k in dirs and self.points:
            dx, dy = dirs[k]
            cur = self._hover.pos() if self._hover is not None else QPointF(self.plot_rect().center())
            best, best_d = None, None
            for it in self.points:
                if it is self._hover:
                    continue
                vx, vy = it.pos().x() - cur.x(), it.pos().y() - cur.y()
                along, across = vx * dx + vy * dy, abs(vx * dy) + abs(vy * dx)
                if along <= 0.5 and self._hover is not None:
                    continue
                d = along + 2 * across
                if best_d is None or d < best_d:
                    best, best_d = it, d
            if best is not None:
                self.set_hover(best)
            return
        super().keyPressEvent(event)


class PairCardsPage(QWidget):
    """The "Cards by color pair" page: controls, the chart, and the side panel of the card under the pointer."""

    def __init__(self, api: Any, parent: QWidget | None = None):
        super().__init__(parent)
        self.api = api
        self.store = ImageStore.for_api(api)
        self.statuses: dict[str, Any] = {}
        self.calculating: set[str] = set()
        self.data: dict | None = None               # the answer on screen
        self.cache: dict[tuple[str, str], dict] = {}
        self._built: dict[str, str] = {}
        self._want: tuple[str, str] | None = None
        self._loading: tuple[str, str] | None = None
        self._set_code: str = ""
        self._mode = "sealed"
        self._bo = "bo1"
        self._fmt_override: str = ""                # optional explicit format override (e.g. from standalone callers)
        self._has_extra = False
        self._pinned: Any = None                    # key of the pinned card
        self._pin_info: dict | None = None              # panel info of a pinned card that has no point in this pair
        self._pin_card: tuple[str, int] | None = None   # (set, card_id) of the pinned card: kept when the pair or format changes
        self._compare: list[int] = []               # card_ids of the compared cards, in order
        self._compare_set: str = ""                 # their set: a different set clears them
        self._shown: dict | None = None             # info of the card in the side panel
        self.shown: list[dict] = []                 # the rows on the chart
        self.zone_counts: dict[str, int] = {z[0]: 0 for z in ZONES}
        self.splash_count = 0
        self._filling = False

        self.task = TaskController(self)
        self.task.result.connect(self._on_result)
        self.task.error.connect(self._on_error)
        self.task.ended.connect(self._pump)

        root = apply_page_layout(QVBoxLayout(self))

        # ---- controls (wrap in a narrow window; set and format come from the window's shared controls)
        flow = FlowLayout(spacing=14)
        self.extra_sealed_cb = QCheckBox(EXTRA_SEALED_LABEL)
        self.extra_sealed_cb.setObjectName("extraSealedCheck")
        self.extra_sealed_cb.setToolTip("Show Arena Direct / Qualifier Play-In Sealed games (described here, in no model)")
        self.extra_sealed_cb.setVisible(False)
        self.extra_sealed_cb.toggled.connect(lambda _on: self._on_format_chosen())

        self.pair_buttons: dict[str, QToolButton] = {}
        self.pair_group = QButtonGroup(self)
        self.pair_group.setExclusive(True)
        pbox = QWidget()
        pl = QHBoxLayout(pbox)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(3)
        for key in PAIRS:
            b = QToolButton()
            b.setCheckable(True)
            b.setText(key)
            b.setIcon(self._pair_icon(key))
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            b.setToolTip(pair_names(key))
            b.setObjectName("pairButton_" + key)
            b.setEnabled(False)
            self.pair_group.addButton(b)
            pl.addWidget(b)
            self.pair_buttons[key] = b
            b.clicked.connect(lambda _c=False, k=key: self._on_pair(k))
        flow.addWidget(self._group(muted(QLabel("Colors")), pbox))

        self.rarity_buttons: dict[str, QToolButton] = {}
        rbox = QWidget()
        rl = QHBoxLayout(rbox)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(3)
        for letter, key, name in RARITIES:
            b = QToolButton()
            b.setCheckable(True)
            b.setText(letter)
            b.setToolTip(f"{name} cards (none ticked: all rarities)")
            b.toggled.connect(lambda _on: self._refilter())
            rl.addWidget(b)
            self.rarity_buttons[key] = b
        flow.addWidget(self._group(muted(QLabel("Rarity")), rbox))

        self.min_games = QSpinBox()
        self.min_games.setRange(*MIN_GAMES_RANGE)
        self.min_games.setSingleStep(50)
        self.min_games.setValue(DEFAULT_MIN_GAMES["bo1"])
        self.min_games.setToolTip("Only cards with at least this many games (in hand; in the deck for a pick-file set) in the pair (a card counts when it was in the opening "
                                  "hand or drawn)")
        self.min_games.valueChanged.connect(lambda _v: self._refilter())
        flow.addWidget(self._group(muted(QLabel("Min games")), self.min_games))

        self.splash_box = QCheckBox("Off-color splashes")
        self.splash_box.setChecked(True)
        self.splash_box.setToolTip("Also show cards outside the pair's colors that were played as a splash, with a dashed outline")
        self.splash_box.toggled.connect(self._on_splash_toggled)
        self.splash_min = QSpinBox()
        self.splash_min.setRange(*MIN_GAMES_RANGE)
        self.splash_min.setSingleStep(50)
        self.splash_min.setValue(DEFAULT_SPLASH_MIN)
        self.splash_min.setToolTip("Only splashes with at least this many games")
        self.splash_min.valueChanged.connect(lambda _v: self._refilter())
        sbox = QWidget()
        sl = QHBoxLayout(sbox)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(6)
        sl.addWidget(self.splash_box)
        self._splash_min_lbl = muted(QLabel("min games"))
        sl.addWidget(self._splash_min_lbl)
        sl.addWidget(self.splash_min)
        flow.addWidget(sbox)
        flow.addWidget(self.extra_sealed_cb)
        root.addLayout(flow)

        self.thin_banner = QLabel(THIN_TEXT)
        self.thin_banner.setObjectName("thinBanner")
        self.thin_banner.setWordWrap(True)
        self.thin_banner.setProperty("card", True)
        self.thin_banner.setContentsMargins(10, 6, 10, 6)
        self.thin_banner.setVisible(False)
        root.addWidget(self.thin_banner)
        self.source_banner = QLabel("")
        self.source_banner.setObjectName("sourceBanner")
        self.source_banner.setWordWrap(True)
        self.source_banner.setProperty("card", True)
        self.source_banner.setContentsMargins(10, 6, 10, 6)
        self.source_banner.setVisible(False)
        root.addWidget(self.source_banner)

        self.summary = muted(QLabel(""))
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)

        self.how_label = QLabel("")
        self.how_label.setTextFormat(Qt.TextFormat.RichText)
        self.how_label.setWordWrap(True)
        self.how_box = Collapsible("How to read this chart", self.how_label, expanded=False)
        self.how_box.toggle.setObjectName("howToRead")
        root.addWidget(self.how_box)

        self.shape_label = QLabel("")
        self.shape_label.setObjectName("deckShape")
        self.shape_label.setTextFormat(Qt.TextFormat.RichText)
        self.shape_label.setWordWrap(True)
        self.shape_box = Collapsible("Deck shape", self.shape_label, expanded=False)
        self.shape_box.toggle.setObjectName("deckShapeToggle")
        self.shape_box.toggle.setToolTip(SHAPE_TIP)
        self.shape_box.setVisible(False)
        root.addWidget(self.shape_box)

        # ---- chart (or a message) and the side panel
        self.body_split = Splitter(Qt.Orientation.Horizontal)
        self.body_split.setChildrenCollapsible(False)
        self.body_split.setHandleWidth(10)
        left_w = QWidget()
        left_w.setMinimumWidth(CHART_MIN_W)
        left = QVBoxLayout(left_w)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(4)
        self.chart = PairChart(self.store)
        self.chart.hovered.connect(self._on_hover)
        self.chart.clicked.connect(self._on_click)
        self.chart.compareToggled.connect(self.toggle_compare)
        self.message = empty_state("")
        self.stack = QStackedWidget()
        self.stack.addWidget(self.chart)
        self.stack.addWidget(self.message)
        left.addWidget(self.stack, 1)
        self.legend = QLabel("")
        self.legend.setTextFormat(Qt.TextFormat.RichText)
        self.legend.setWordWrap(True)
        left.addWidget(self.legend)
        self.body_split.addWidget(left_w)
        self.body_split.addWidget(self._build_panel())
        self.body_split.setStretchFactor(0, 1)                  # extra width goes to the chart
        self.body_split.setStretchFactor(1, 0)
        self.body_split.setSizes([1000, PANEL_W])
        remember_splitter(self.body_split, "formatexplorer/pairs", fixed={1: PANEL_W})
        root.addWidget(self.body_split, 1)

        self.store.ready.connect(self._on_image)
        self._refresh_how()
        self._show_message("No set has game data yet.  Calculate a set on the Sets tab first.")
        self._clear_panel()

    # ---------------------------------------------------------------- building
    @staticmethod
    def _group(label: QLabel, w: QWidget) -> QWidget:
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(label)
        lay.addWidget(w)
        return box

    @staticmethod
    def _pair_icon(pair: str) -> QIcon:
        pm = QPixmap(26, 14)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(0, 0, 0, 110), 1))
        for i, c in enumerate(pair):
            p.setBrush(QColor(MTG_COLORS[c]))
            p.drawEllipse(QRectF(1 + i * 11, 1, 11, 11))
        p.end()
        return QIcon(pm)

    def _build_panel(self) -> QWidget:
        self.panel_scroll = QScrollArea()
        self.panel_scroll.setObjectName("pairPanel")
        self.panel_scroll.setWidgetResizable(True)
        self.panel_scroll.setFrameShape(QFrame.Shape.StyledPanel)
        self.panel_scroll.setMinimumWidth(PANEL_MIN_W)
        self.panel_scroll.setMaximumWidth(PANEL_MIN_W * 2)       # kept near half the page by resizeEvent
        self._image_w = 0
        self.panel_scroll.installEventFilter(self)
        self.panel_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(6)
        self.panel_image = QLabel()
        self.panel_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.panel_name = QLabel("")
        self.panel_name.setWordWrap(True)
        f = self.panel_name.font()
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() + 1)
        self.panel_name.setFont(f)
        self.panel_sub = muted(QLabel(""))
        self.panel_roles = muted(QLabel(""))
        self.panel_roles.setWordWrap(True)
        self.panel_roles.setToolTip("What the card does in a deck, read from its rules text (the deck-shape study's roles)")
        self.panel_pair_line = QLabel("")
        self.panel_here = QLabel("")
        self.panel_all = QLabel("")
        for w in (self.panel_pair_line, self.panel_here, self.panel_all):
            w.setWordWrap(True)
            w.setTextFormat(Qt.TextFormat.RichText)
        self.panel_table = QTableWidget(0, 4)
        self.panel_table.setHorizontalHeaderLabels(["Pair", "In hand", "vs decks", "Games"])
        self.panel_table.verticalHeader().setVisible(False)
        self.panel_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.panel_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.panel_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.panel_table.setShowGrid(False)
        self.panel_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.panel_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        resizable_columns(self.panel_table, "format_panel", flex=(1, 2, 3), min_width=30)      # (the three number columns share what the pair column leaves)
        self.panel_table.horizontalHeaderItem(2).setToolTip(
            "The card's win rate in the pair minus the win rate of all the pair's decks (as on 17Lands).\n"
            "Hover a number for the skill-adjusted effect, which is the chart's height.")
        self.find_btn = QPushButton("Find decks with this card")
        self.find_btn.setObjectName("primary")
        self.find_btn.setToolTip("Open Deck Search for this card, in decks whose main colors are exactly this pair")
        self.find_btn.clicked.connect(self._on_find)
        lay.addWidget(self._build_compare())
        for w in (self.panel_image, self.panel_name, self.panel_sub, self.panel_roles, self.panel_pair_line, self.panel_here, self.panel_all,
                  self.panel_table, self.find_btn):
            lay.addWidget(w)
        lay.addStretch(1)
        self.panel_scroll.setWidget(inner)
        return self.panel_scroll

    def _build_compare(self) -> QWidget:
        self.cmp_box = QFrame()
        self.cmp_box.setObjectName("compareBox")
        self.cmp_box.setFrameShape(QFrame.Shape.StyledPanel)
        lay = QVBoxLayout(self.cmp_box)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)
        top = QHBoxLayout()
        title = QLabel("<b>Comparing</b>")
        top.addWidget(title)
        top.addStretch(1)
        self.cmp_clear = QPushButton("Clear")
        self.cmp_clear.setToolTip("Stop comparing these cards")
        self.cmp_clear.clicked.connect(self.clear_compare)
        top.addWidget(self.cmp_clear)
        lay.addLayout(top)
        self.cmp_names = QLabel("")
        self.cmp_names.setTextFormat(Qt.TextFormat.RichText)
        self.cmp_names.setWordWrap(True)
        lay.addWidget(self.cmp_names)
        self.cmp_table = QTableWidget(0, 1)
        self.cmp_table.verticalHeader().setVisible(False)
        self.cmp_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.cmp_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.cmp_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cmp_table.setShowGrid(False)
        self.cmp_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.cmp_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        resizable_columns(self.cmp_table, "format_compare_0", flex=(), min_width=30)           # (its columns change with the cards compared: see _update_compare)
        lay.addWidget(self.cmp_table)
        self.cmp_note = muted(QLabel("Win rate vs the pair's decks (pts); hover a number for the chart's x and y."))
        self.cmp_note.setWordWrap(True)
        lay.addWidget(self.cmp_note)
        self.cmp_hint = muted(QLabel(COMPARE_HINT))
        self.cmp_hint.setWordWrap(True)
        self.cmp_box.setVisible(False)
        outer = QWidget()
        ol = QVBoxLayout(outer)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.setSpacing(4)
        ol.addWidget(self.cmp_box)
        ol.addWidget(self.cmp_hint)
        return outer

    # ---------------------------------------------------------------- comparison
    def compared(self) -> list[dict]:
        """The compared cards found in the answer on screen, in order (a card the format has no row for is left out)."""
        cards = {c["card_id"]: c for c in (self.data or {}).get("cards", [])}
        return [cards[cid] for cid in self._compare if cid in cards]

    def toggle_compare(self, info: object) -> None:
        cid = int(info["key"][0])                           # type: ignore[index]
        sc = (self.data or {}).get("set_code", self.set_code())
        if sc != self._compare_set:
            self._compare, self._compare_set = [], sc
        if cid in self._compare:
            self._compare.remove(cid)
        elif len(self._compare) < COMPARE_MAX:
            self._compare.append(cid)
        else:
            self.cmp_hint.setText(f"Up to {COMPARE_MAX} cards: Ctrl+click one of them to take it out.")
            self.cmp_hint.setVisible(True)
            return
        self._update_compare()

    def clear_compare(self) -> None:
        self._compare = []
        self._update_compare()

    @bulk_fill('cmp_table')
    def _update_compare(self) -> None:
        data = self.data or {}
        if self._compare and data.get("set_code", self.set_code()) != self._compare_set:
            self._compare = []
        cards = self.compared()
        places = {c["card_id"]: i for i, c in enumerate(cards)}
        self.chart.set_compare(places)
        self.cmp_hint.setText(COMPARE_HINT)
        self.cmp_hint.setVisible(not cards)
        self.cmp_box.setVisible(bool(cards))
        if not cards:
            return
        pair = self.pair()
        deck_wr = {p["key"]: p.get("wr") for p in data.get("pairs", [])}
        on_chart = {r["key"][0] for r in self.shown}
        names = []
        for i, c in enumerate(cards):
            col = COMPARE_COLORS[i % len(COMPARE_COLORS)]
            off = "" if c["card_id"] in on_chart else f" <i>(not on the {pair} chart)</i>"
            names.append(f"<span style='color:{col}'>&#9679;</span> <b>{i + 1}</b> {escape(c['name'])}{off}")
        self.cmp_names.setText("<br>".join(names))
        rows_of = [{r["pair"]: r for r in c.get("rows", []) if not r.get("splash")} for c in cards]
        pairs = [p for p in PAIRS if any(p in ro for ro in rows_of)]
        t = self.cmp_table
        t.clear()
        t.setColumnCount(1 + len(cards))
        t.setHorizontalHeaderLabels(["Pair"] + [str(i + 1) for i in range(len(cards))])
        for i, c in enumerate(cards):
            t.horizontalHeaderItem(i + 1).setToolTip(c["name"])
            t.horizontalHeaderItem(i + 1).setForeground(QColor(COMPARE_COLORS[i % len(COMPARE_COLORS)]))
        t._col_sizer.reconfigure(f"format_compare_{len(cards)}", flex=tuple(range(1, 1 + len(cards))))   # (the pair column fits, the card columns share the rest)
        sem = semantic()
        t.setRowCount(len(pairs) + 1)
        for ri, p in enumerate(pairs):
            vals = []
            for ro in rows_of:
                r = ro.get(p)
                up = None if r is None or deck_wr.get(p) is None else r["wr"] - deck_wr[p]
                vals.append((r, up))
            best = max((up for _, up in vals if up is not None), default=None)
            items = [QTableWidgetItem(p)]
            for r, up in vals:
                it = QTableWidgetItem("—" if r is None else signed(up))
                it.setTextAlignment(Qt.AlignmentFlag.AlignRight)
                if r is not None:
                    it.setForeground(sem["good"] if up and up > 0 else sem["bad"] if up and up < 0 else QBrush())
                    it.setToolTip(f"{r['n']:,} games · chart: x {signed(r.get('x'))}, y {signed(r['eff'])} (skill-adjusted)")
                    if best is not None and up == best and len([v for _, v in vals if v is not None]) > 1:
                        f = it.font()
                        f.setUnderline(True)
                        it.setFont(f)
                items.append(it)
            for j, it in enumerate(items):
                if p == pair:
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                t.setItem(ri, j, it)
        last = len(pairs)
        head = QTableWidgetItem("Spec.")
        head.setToolTip(SPREAD_TIP)
        t.setItem(last, 0, head)
        for j, c in enumerate(cards):
            sp = c.get("spread")
            it = QTableWidgetItem("—" if sp is None else f"{sp:.1f}")
            it.setTextAlignment(Qt.AlignmentFlag.AlignRight)
            it.setToolTip(spread_text(c, data.get("spread_q")).replace("<b>", "").replace("</b>", "").replace("<i>", "").replace("</i>", ""))
            t.setItem(last, j + 1, it)
        t.resizeRowsToContents()
        t.setFixedHeight(t.horizontalHeader().height() + sum(t.rowHeight(i) for i in range(t.rowCount())) + 4)

    # ---------------------------------------------------------------- state
    findDecksRequested = Signal(str, str, str, str)       # set, card name, pair, format
    choiceChanged = Signal()                              # the set (or its state) changed: the Sealed vs Draft page follows it

    def set_code(self) -> str:
        return self._set_code

    def fmt(self) -> str:
        if self._has_extra and self.extra_sealed_cb.isChecked():
            return EXTRA_SEALED_FMT
        if self._fmt_override:
            return self._fmt_override
        return "draft" if self._mode == "draft" else self._bo

    def fmt_label(self, fmt: str | None = None) -> str:
        f = fmt or self.fmt()
        return {"draft": "Draft", "bo1": "Sealed Bo1", "bo3": "Sealed Bo3", EXTRA_SEALED_FMT: EXTRA_SEALED_LABEL}.get(f, f)

    def pair(self) -> str:
        return next((k for k, b in self.pair_buttons.items() if b.isChecked()), "")

    def select_set(self, code: str) -> None:
        sc = str(code or "").strip().upper()
        if sc and sc in self.statuses and sc != self._set_code:
            self._set_code = sc
            self._on_choice(save=False)

    def set_fmt(self, fmt: str) -> None:
        """Select a format programmatically (tests / callers)."""
        f = str(fmt or "").strip().lower()
        if f == EXTRA_SEALED_FMT:
            if self._has_extra:
                self.extra_sealed_cb.setChecked(True)
            return
        if self.extra_sealed_cb.isChecked():
            self.extra_sealed_cb.blockSignals(True)
            self.extra_sealed_cb.setChecked(False)
            self.extra_sealed_cb.blockSignals(False)
        if f == "draft":
            self._mode = "draft"
            self._fmt_override = ""
        elif f in ("bo1", "bo3"):
            self._mode = "sealed"
            self._bo = f
            self._fmt_override = ""
        else:
            self._fmt_override = f
        self._on_format_chosen()

    def set_shared_choice(self, set_code: str, mode: str, bo: str) -> None:
        """Follow MainWindow's shared (set_code, mode, bo)."""
        new_mode = "draft" if mode == "draft" else "sealed"
        new_bo = "bo3" if bo == "bo3" else "bo1"
        sc = str(set_code or "").strip().upper()
        new_sc = sc if (sc and sc in self.statuses) else ("" if not sc else self._set_code)
        old_fmt = self.fmt()
        changed = (new_sc != self._set_code) or (new_mode != self._mode) or (new_bo != self._bo) or bool(self._fmt_override)
        self._set_code = new_sc
        self._mode = new_mode
        self._bo = new_bo
        self._fmt_override = ""
        if self.fmt() != old_fmt:
            self.min_games.blockSignals(True)
            self.min_games.setValue(DEFAULT_MIN_GAMES.get(self.fmt(), 100))
            self.min_games.blockSignals(False)
        if changed:
            self._on_choice(save=False)

    def set_mode(self, mode: str) -> None:
        """The window's Sealed | Draft switch picks the format (Draft, or Sealed Bo1/Bo3)."""
        mode = "draft" if mode == "draft" else "sealed"
        if mode == self._mode and not self._fmt_override:
            return
        self._mode = mode
        self._fmt_override = ""
        if self.extra_sealed_cb.isChecked():
            self.extra_sealed_cb.blockSignals(True)
            self.extra_sealed_cb.setChecked(False)
            self.extra_sealed_cb.blockSignals(False)
        self._on_format_chosen()

    def _on_format_chosen(self) -> None:
        self.min_games.blockSignals(True)
        self.min_games.setValue(DEFAULT_MIN_GAMES.get(self.fmt(), 100))
        self.min_games.blockSignals(False)
        self._on_choice(save=False)

    def refresh_sets(self, statuses: list) -> None:
        """The Sets tab's list changed: the sets with game data (a rebuilt set drops its answers)."""
        self.statuses = {st.set_code: st for st in statuses       # game data, or a provisional model from pick files (Draft only)
                         if (getattr(st, "has_corpus", False) and not getattr(st, "provisional", False))
                         or (getattr(st, "provisional", False) and getattr(st, "has_model", False))}
        if self._set_code not in self.statuses:
            prev = str(new_settings().value("set_code", "") or new_settings().value("formatexplorer/set", "") or "").strip().upper()
            self._set_code = prev if prev in self.statuses else next(iter(self.statuses), "")
        for code, st in self.statuses.items():
            built = str(getattr(st, "built_at", "") or "")
            if self._built.get(code) not in (None, built):
                self.cache = {k: v for k, v in self.cache.items() if k[0] != code}
                if self.data is not None and self.data.get("set_code") == code:
                    self.data = None
            self._built[code] = built
        if not self.statuses:
            self.data = None
            self._show_message("No set has game data yet.  Calculate a set on the Sets tab first.")
            self._clear_panel()
        else:
            self._on_choice(save=False)

    def set_calculating(self, sets: set[str]) -> None:
        self.calculating = {s.upper() for s in sets}
        sc = self.set_code()
        for s in self.calculating:
            self.cache = {k: v for k, v in self.cache.items() if k[0] != s}
        if sc and sc in self.calculating:
            self.data = None
            self._want = None
            self._show_message(f"{sc} is being recalculated: its cards can be shown again when the calculation finishes.")
            self._clear_panel()
        else:
            self._on_choice(save=False)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._on_choice(save=False)

    def _on_choice(self, save: bool = True) -> None:
        """The set or the format changed (or the page appeared): show the answer for them, asking for it when needed."""
        sc = self.set_code()
        if save and sc:
            new_settings().setValue("formatexplorer/set", sc)
        self._sync_extra_format(sc)
        self.choiceChanged.emit()
        if not sc:
            return
        if sc in self.calculating:
            self.data = None
            self._show_message(f"{sc} is being recalculated: its cards can be shown again when the calculation finishes.")
            self._clear_panel()
            return
        key = (sc, self.fmt())
        if key in self.cache:
            self._want = None
            self._adopt(self.cache[key])
            return
        if self.data is not None and (self.data.get("set_code"), self.data.get("fmt")) == key:
            return
        if not self.isVisible():
            return                                    # (loaded when the page is shown)
        self._want = key
        self.data = None
        self._clear_panel()
        self._show_message(f"Loading {sc} ({self.fmt_label()})…  The first time can take a minute or two; you can keep using the app.")
        self._pump()

    def _sync_extra_format(self, sc: str) -> None:
        """The Arena Direct / Qualifier Sealed toggle is shown only while the chosen set has those games."""
        st = self.statuses.get(sc)
        has = bool(st is not None and getattr(st, "n_extra_games", 0))
        self._has_extra = has
        self.extra_sealed_cb.setVisible(has)
        if not has and self.extra_sealed_cb.isChecked():
            self.extra_sealed_cb.blockSignals(True)
            self.extra_sealed_cb.setChecked(False)
            self.extra_sealed_cb.blockSignals(False)
            self.min_games.blockSignals(True)
            self.min_games.setValue(DEFAULT_MIN_GAMES.get(self.fmt(), 100))
            self.min_games.blockSignals(False)

    def measure(self) -> str:
        return str((self.data or {}).get("measure") or "in hand")

    def _pump(self) -> None:
        if self.task.running or self._want is None:
            return
        key = self._want
        if key in self.cache or key[0] in self.calculating:
            return
        api = self.api
        self._loading = key
        self.task.run(lambda progress, cancel: (key, api.pair_cards(key[0], key[1])), label=f"cards by color pair {key[0]} {key[1]}")

    def _on_result(self, res: object) -> None:
        key, data = res                                # type: ignore[misc]
        self._loading = None
        self.cache[key] = data
        if key == (self.set_code(), self.fmt()):
            self._want = None
            self._adopt(data)
        elif self._want == key:
            self._want = None

    def _on_error(self, tb: str) -> None:
        failed, self._loading = self._loading, None
        if self._want is not None and self._want != failed:
            return                                     # an error for an older choice: `ended` loads the current one
        want, self._want = self._want, None
        if "Cancelled" in tb:
            return
        self.data = None
        if "SetBusy" in tb:
            self._show_message(f"{want[0] if want else self.set_code()} is being recalculated: its cards can be shown again when the "
                               "calculation finishes.")
        else:
            self._show_message(short_error(tb))
        self._clear_panel()

    def wait(self, ms: int = 8000) -> None:
        self.task.wait(ms)

    # ---------------------------------------------------------------- showing an answer
    def _adopt(self, data: dict) -> None:
        self.data = data
        self.thin_banner.setVisible(bool(data.get("available") and data.get("thin")))
        picks = data.get("source") == "picks" and bool(data.get("available"))
        self.source_banner.setText(PICKS_TEXT.format(sc=data.get("set_code", ""), games=int(data.get("n_games") or 0)) if picks else "")
        self.source_banner.setVisible(picks)
        self.panel_table.setHorizontalHeaderItem(1, QTableWidgetItem("In deck" if self.measure() == "in deck" else "In hand"))
        self._refresh_how()
        if not data.get("available"):
            self._show_message(str(data.get("reason") or "No data for this set and format."))
            self.summary.setText("")
            self._set_legend("")
            self._clear_panel()
            self.shape_box.setVisible(False)
            for b in self.pair_buttons.values():
                b.setEnabled(False)
            return
        have = {p["key"]: p for p in data.get("pairs", [])}
        for key, b in self.pair_buttons.items():
            b.setEnabled(key in have)
            b.setToolTip(pair_names(key) + (f": {have[key]['games']:,} games" if key in have else ": no data"))
        cur = self.pair()
        if cur not in have:
            best = max(have.values(), key=lambda p: p.get("games", 0), default=None)
            cur = best["key"] if best else ""
            if cur:
                self.pair_buttons[cur].setChecked(True)
            else:
                for b in self.pair_buttons.values():
                    b.setChecked(False)
        self._refilter()

    def _show_message(self, text: str) -> None:
        self.message.setText(text)
        self.stack.setCurrentWidget(self.message)

    def _on_splash_toggled(self, on: bool) -> None:
        self.splash_min.setEnabled(on)
        self._splash_min_lbl.setEnabled(on)
        self._refilter()

    def _on_pair(self, _key: str) -> None:
        self._refilter()

    def rarity_filter(self) -> set[str]:
        return {k for k, b in self.rarity_buttons.items() if b.isChecked()}

    def _rows_for(self, pair: str) -> list[dict]:
        data = self.data or {}
        rar = self.rarity_filter()
        mn, smn, splash_on = self.min_games.value(), self.splash_min.value(), self.splash_box.isChecked()
        out: list[dict] = []
        for c in data.get("cards", []):
            if rar and c.get("rarity") not in rar:
                continue
            for r in c.get("rows", []):
                if r.get("pair") != pair or r.get("x") is None:
                    continue
                if r.get("splash"):
                    if not splash_on or r["n"] < smn:
                        continue
                elif r["n"] < mn:
                    continue
                out.append(dict(key=(c["card_id"], pair), card=c, row=r))
        return out

    def _refilter(self) -> None:
        """Rebuild the chart from the answer on screen and the controls (no new calculation)."""
        data = self.data
        if not data or not data.get("available"):
            return
        pair = self.pair()
        rows = self._rows_for(pair) if pair else []
        if rows:
            roots = [math.sqrt(max(r["row"]["n"], 1)) for r in rows]
            lo, hi = min(roots), max(roots)
            for r, s in zip(rows, roots):
                r["w"] = int(round(W_MIN + (W_MAX - W_MIN) * ((s - lo) / (hi - lo) if hi > lo else 0.5)))
        self.shown = rows
        self.zone_counts = {z[0]: 0 for z in ZONES}
        for r in rows:
            self.zone_counts[zone_of(r["row"]["x"], r["row"]["eff"])] += 1
        self.splash_count = sum(1 for r in rows if r["row"].get("splash"))
        keys = {r["key"] for r in rows}
        sc = data.get("set_code", self.set_code())
        self._pin_info = None
        pin_card = None
        if self._pin_card is not None and self._pin_card[0] == sc:
            pin_card = next((c for c in data.get("cards", []) if c["card_id"] == self._pin_card[1]), None)
        if pin_card is None:
            self._pin_card = None
        self._pinned = (pin_card["card_id"], pair) if pin_card is not None and (pin_card["card_id"], pair) in keys else None
        self.stack.setCurrentWidget(self.chart)
        self.chart._compare = {c["card_id"]: i for i, c in enumerate(self.compared())} if sc == self._compare_set else {}
        self.chart.set_rows(sc, pair, rows)
        self.chart.set_pinned(self._pinned)
        self._update_compare()
        info = next((r for r in rows if r["key"] == self._pinned), None)
        if info is not None:
            self._show_card(info)
        elif pin_card is not None:
            # the pinned card has no point in this pair (no games, or hidden by a filter): keep it in the panel
            row = next((r for r in pin_card.get("rows", []) if r["pair"] == pair), None)
            self._pin_info = dict(key=(pin_card["card_id"], pair), card=pin_card, row=row)
            self._show_card(self._pin_info)
        elif self._shown is None or self._shown["key"] not in keys:
            self._clear_panel()
        else:
            self._show_card(next(r for r in rows if r["key"] == self._shown["key"]))
        pinfo = next((p for p in data.get("pairs", []) if p["key"] == pair), None)
        if pinfo is not None:
            self.summary.setText(f"{len(rows)} shown · {pair} decks win {pct(pinfo.get('wr'))} ({int(pinfo.get('games', 0)):,} games) · "
                                 f"cards: {self.measure()} win rates · card size = games")
        else:
            self.summary.setText(f"{len(rows)} shown")
        sem = semantic()
        parts = [f"<span style='color:{sem[tone].name()}'><b>{self.zone_counts[key]}</b> {label.lower() if key != 'specialist' else label.lower()}</span>"
                 for key, label, tone in ZONES]
        parts.append(f"<span style='color:{sem['warn'].name()}'><b>{self.splash_count}</b> splashes</span>")
        self._set_legend("  ·  ".join(parts))
        self._update_shape(sc, pair)

    def _update_shape(self, sc: str, pair: str) -> None:
        """The deck-shape rules of the pair (docs/role_rules), for sets the study covered."""
        g = RR.group(sc, pair) if pair else None
        if g is None:
            self.shape_box.setVisible(False)
            return
        self.shape_box.setVisible(True)
        if self.fmt() != "draft":
            self.shape_box.set_title(f"Deck shape: rules come from Draft")
            self.shape_label.setText("The deck-shape rules were measured on Premier Draft decks.  Choose <b>Draft</b> to see them.")
            return
        n = len(g["rules"])
        self.shape_box.set_title(f"Deck shape: {n} rule{'' if n == 1 else 's'} held up for {pair} decks" if n
                                 else f"Deck shape: no rule held up for {pair} decks")
        self.shape_label.setText(shape_html(sc, pair, g, RR.group(sc, "all")))

    def _set_legend(self, html: str) -> None:
        self.legend.setText(html)

    def _refresh_how(self) -> None:
        note = escape(str((self.data or {}).get("note") or ""))
        self.how_label.setText(H.PAIR_CARDS_HOW.format(note=note))

    # ---------------------------------------------------------------- side panel
    def _on_hover(self, info: object) -> None:
        if info is not None:
            self._show_card(info)                           # type: ignore[arg-type]
        elif self._pin_card is not None:
            pin = next((r for r in self.shown if r["key"] == self._pinned), None)
            if pin is not None:
                self._show_card(pin)
            elif self._pin_info is not None:
                self._show_card(self._pin_info)

    def _on_click(self, info: object) -> None:
        if info is None:
            self._pinned = None
            self._pin_card = None
            self.chart.set_pinned(None)
            return
        self._pinned = info["key"]                          # type: ignore[index]
        self._pin_card = ((self.data or {}).get("set_code", self.set_code()), info["key"][0])   # type: ignore[index]
        self.chart.set_pinned(self._pinned)
        self._show_card(info)                               # type: ignore[arg-type]

    def _clear_panel(self) -> None:
        self._shown = None
        self.panel_image.clear()
        self.panel_name.setText("Point at a card")
        self.panel_sub.setText("Hover a card to read its numbers; click to pin it.")
        self.panel_sub.setWordWrap(True)
        self.panel_roles.setText("")
        self.panel_roles.setVisible(False)
        for w in (self.panel_pair_line, self.panel_here, self.panel_all):
            w.setText("")
        self.panel_table.setRowCount(0)
        self.panel_table.setVisible(False)
        self.find_btn.setEnabled(False)

    @bulk_fill('panel_table')
    def _show_card(self, info: dict) -> None:
        self._shown = info
        card, row = info["card"], info["row"]
        pair = info["key"][1]
        data = self.data or {}
        pinfo = next((p for p in data.get("pairs", []) if p["key"] == pair), {})
        sem = semantic()
        cols = "/".join(COLOR_NAMES.get(c, c) for c in card.get("colors", "")) or "Colorless"
        self.panel_name.setText(card["name"])
        self.panel_sub.setText(f"{cols} · {card.get('rarity', '')}")
        roles = [RR.SHORT.get(r, r) for r in RR.card_roles(data.get("set_code", self.set_code()), card["name"])]
        self.panel_roles.setText(("Roles: " + ", ".join(roles)) if roles else "")
        self.panel_roles.setVisible(bool(roles))
        deck_wr = {p["key"]: p.get("wr") for p in data.get("pairs", [])}

        def lift(r: dict) -> float | None:
            base = deck_wr.get(r["pair"])
            return None if base is None or r.get("wr") is None else r["wr"] - base

        def tone(v: float | None) -> QColor:
            return (sem["good"] if v is not None and v > 0 else sem["bad"] if v is not None and v < 0
                    else QApplication.palette().color(QPalette.ColorRole.WindowText))

        self.panel_pair_line.setText(f"{pair} decks win <b>{pct(pinfo.get('wr'))}</b> ({int(pinfo.get('games', 0)):,} games)")
        if row is None:
            self.panel_here.setText(f"In {pair}: no games with this card yet.")
        else:
            up = lift(row)
            self.panel_here.setText(
                f"In {pair}{' (splash)' if row.get('splash') else ''}: <b>{pct(row['wr'])}</b> {self.measure()} ({row['n']:,} games), "
                f"<b style='color:{tone(up).name()}'>{signed(up)} pts</b> vs {pair} decks. "
                f"Skill-adjusted: <b style='color:{tone(row['eff']).name()}'>{signed(row['eff'])}</b> (the chart's height)")
        self.panel_all.setText(f"Across its pairs: <b>{pct(card.get('wr_all'))}</b> ({int(card.get('n_all', 0)):,} games)<br>"
                               + spread_text(card, data.get("spread_q")))
        self.panel_all.setToolTip(SPREAD_TIP)
        rows = sorted(card.get("rows", []), key=lambda r: (lift(r) is not None, lift(r) or 0.0), reverse=True)
        t = self.panel_table
        t.setVisible(True)
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            up = lift(r)
            vals = [r["pair"] + (" splash" if r.get("splash") else ""), pct(r["wr"]), signed(up), f"{r['n']:,}"]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setTextAlignment(Qt.AlignmentFlag.AlignLeft if j == 0 else Qt.AlignmentFlag.AlignRight)
                if j == 2:
                    it.setForeground(tone(up) if up else QBrush())
                    it.setToolTip(f"Skill-adjusted effect: {signed(r['eff'])} (raw {signed(r.get('eff_raw'))})")
                if r["pair"] == pair:
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                t.setItem(i, j, it)
        t.resizeRowsToContents()
        t.setFixedHeight(t.horizontalHeader().height() + sum(t.rowHeight(i) for i in range(len(rows))) + 4)
        self.find_btn.setEnabled(True)
        self._update_image()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.panel_scroll.setMaximumWidth(max(PANEL_MIN_W, self.width() // 2))

    def eventFilter(self, obj, ev):
        if obj is self.panel_scroll and ev.type() == QEvent.Type.Resize and self.panel_image_width() != self._image_w:
            self._update_image()                            # the card image follows the panel's width
        return super().eventFilter(obj, ev)

    def panel_image_width(self) -> int:
        """Width of the card image: the panel's width less its margins (220 px at the default 272), up to the card's native 488 and
        to about 60% of the panel's height, so the card's numbers under it stay in view."""
        fit = self.panel_scroll.width() - 52
        by_height = max(PANEL_W - 52, int(0.6 * self.panel_scroll.height() * 488 / 680))
        return max(60, min(CARD_NATIVE_W, fit, by_height))

    def _update_image(self) -> None:
        info = self._shown
        if info is None:
            return
        card = info["card"]
        dpr = self.devicePixelRatioF()
        w = self._image_w = self.panel_image_width()
        pm = self.store.pixmap(self.set_code(), card["name"], w, dpr)
        if pm is None:
            pm = placeholder_pixmap(card["name"], card.get("colors", ""), w, dpr)
        self.panel_image.setPixmap(pm)

    def _on_image(self, name: str) -> None:
        if self._shown is not None and self._shown["card"]["name"] == name:
            self._update_image()

    def _on_find(self) -> None:
        info = self._shown
        if info is None:
            return
        self.findDecksRequested.emit(self.set_code(), info["card"]["name"], info["key"][1], self.fmt())


COMPARE_PAIRS = (("bo1", "Best of 1  (Sealed vs Premier Draft)"), ("bo3", "Best of 3  (Sealed vs Traditional Draft)"))
COMPARE_COLUMNS = ("Card", "Sealed", "Draft", "Difference seen", "Likely difference", "Certainty", "Games (Sealed / Draft)")
COMPARE_TIPS = (
    "", "How the card's games went when it was in hand in Sealed, against the same players' usual results with decks of the same colors "
        "(points of win rate, adjusted for skill, play/draw and mulligans)", "The same in Draft games",
    "Sealed minus Draft, as measured: luck is part of it", "The part of the difference that is likely real, after allowing for luck "
        "(hundreds of cards are compared at once)",
    "The chance the card really is better in the format it points to; 95% or more is marked clear", "In-hand games behind each value")


ROW_ROLE = Qt.ItemDataRole.UserRole + 1          # the data row behind a table row (for the hover card)


class _SortItem(QTableWidgetItem):
    """A table item that sorts by a number (Qt.UserRole) instead of its text."""

    def __lt__(self, other: QTableWidgetItem) -> bool:        # type: ignore[override]
        a, b = self.data(Qt.ItemDataRole.UserRole), other.data(Qt.ItemDataRole.UserRole)
        if a is None or b is None:
            return super().__lt__(other)
        return a < b


class FormatComparePage(QWidget):
    """The "Sealed vs Draft" page: for each card how it did when in hand in Sealed games and in Draft games (separate games), the
    difference seen, the likely real difference and the certainty.  Follows the set chosen on the "Cards by color pair" page
    (`source`); descriptive only."""

    def __init__(self, api: Any, source: PairCardsPage, parent: QWidget | None = None):
        super().__init__(parent)
        self.api = api
        self.source = source
        self.data: dict | None = None
        self.cache: dict[tuple[str, str], dict] = {}
        self._built: dict[str, str] = {}
        self._want: tuple[str, str] | None = None
        self._loading: tuple[str, str] | None = None
        self.n_shown = 0
        self._bo_override: str = ""

        self.task = TaskController(self)
        self.task.result.connect(self._on_result)
        self.task.error.connect(self._on_error)
        self.task.ended.connect(self._pump)

        root = apply_page_layout(QVBoxLayout(self))
        flow = FlowLayout(spacing=14)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Card name")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda _t: self._fill())
        self.compare_label = muted(QLabel(dict(COMPARE_PAIRS)["bo1"]))
        self.compare_label.setObjectName("compareFormatLabel")
        flow.addWidget(PairCardsPage._group(muted(QLabel("Card")), self.search))
        flow.addWidget(self.compare_label)
        root.addLayout(flow)

        self.headline = QLabel("")
        self.headline.setObjectName("compareHeadline")
        self.headline.setWordWrap(True)
        f = self.headline.font()
        f.setBold(True)
        self.headline.setFont(f)
        self.headline.setVisible(False)
        root.addWidget(self.headline)

        self.table = QTableWidget(0, len(COMPARE_COLUMNS))
        self.table.setObjectName("compareTable")
        self.table.setHorizontalHeaderLabels(list(COMPARE_COLUMNS))
        for i, tip in enumerate(COMPARE_TIPS):
            if tip:
                self.table.horizontalHeaderItem(i).setToolTip(tip)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setSortingEnabled(True)
        resizable_columns(self.table, "format_sealed_vs_draft", flex=0)
        self.table.sortByColumn(4, Qt.SortOrder.DescendingOrder)           # the size of the likely difference, then of the one seen
        self.store = ImageStore.for_api(api)
        self.hover = RowHover(self.table, self._hover_card)
        self.message = empty_state("")
        self.stack = QStackedWidget()
        self.stack.addWidget(self.table)
        self.stack.addWidget(self.message)
        root.addWidget(self.stack, 1)
        self.note = QLabel("")
        self.note.setObjectName("compareNote")
        self.note.setWordWrap(True)
        root.addWidget(muted(self.note))
        self._show_message("No set has game data yet.  Calculate a set on the Sets tab first.")

    # ---------------------------------------------------------------- state
    def set_code(self) -> str:
        return self.source.set_code()

    def pair(self) -> str:
        return self._bo_override or self.source._bo

    def set_shared_bo(self, bo: str) -> None:
        self._bo_override = ""
        self.sync()

    def sync(self) -> None:
        """The set or the pair changed (or the page appeared): show the answer for them, asking for it when needed."""
        sc = self.set_code()
        pr = self.pair()
        self.compare_label.setText(dict(COMPARE_PAIRS).get(pr, pr))
        if not sc:
            self.data = None
            self._show_message("No set has game data yet.  Calculate a set on the Sets tab first.")
            return
        built = str(getattr(self.source.statuses.get(sc), "built_at", "") or "")
        if self._built.get(sc) not in (None, built):
            self.cache = {k: v for k, v in self.cache.items() if k[0] != sc}
            if self.data is not None and self.data.get("set_code") == sc:
                self.data = None
        self._built[sc] = built
        if sc in self.source.calculating:
            self.data = None
            self._want = None
            self._show_message(f"{sc} is being recalculated: its cards can be shown again when the calculation finishes.")
            return
        key = (sc, pr)
        if key in self.cache:
            self._want = None
            if self.data is not self.cache[key]:          # (shown again with the same answer: the table already has it)
                self._adopt(self.cache[key])
            return
        if self.data is not None and (self.data.get("set_code"), self.data.get("pair")) == key:
            return
        if not self.isVisible():
            return                                    # (loaded when the page is shown)
        self._want = key
        self.data = None
        self._show_message(f"Loading {sc}…  The first time can take a minute or two; you can keep using the app.")
        self._pump()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.sync()

    def _pump(self) -> None:
        if self.task.running or self._want is None:
            return
        key = self._want
        if key in self.cache or key[0] in self.source.calculating:
            return
        api = self.api
        self._loading = key
        self.task.run(lambda progress, cancel: (key, api.format_compare(key[0], key[1])), label=f"sealed vs draft {key[0]} {key[1]}")

    def _on_result(self, res: object) -> None:
        key, data = res                                # type: ignore[misc]
        self._loading = None
        self.cache[key] = data
        if key == (self.set_code(), self.pair()):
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
            self._show_message(f"{want[0] if want else self.set_code()} is being recalculated: its cards can be shown again when the "
                               "calculation finishes.")
        else:
            self._show_message(short_error(tb))

    def wait(self, ms: int = 8000) -> None:
        self.task.wait(ms)

    # ---------------------------------------------------------------- showing an answer
    def _show_message(self, text: str) -> None:
        self.message.setText(text)
        self.stack.setCurrentWidget(self.message)
        self.headline.setVisible(False)
        self.note.setText("")
        self.n_shown = 0

    def _adopt(self, data: dict) -> None:
        self.data = data
        if not data.get("available"):
            self._show_message(str(data.get("reason") or "No Sealed vs Draft comparison for this set."))
            return
        self.headline.setText(str(data.get("headline") or ""))
        self.headline.setVisible(True)
        self.note.setText(str(data.get("note") or ""))
        self._fill()

    def visible_rows(self) -> list[dict]:
        """The rows that pass the name search, in the order of the data (likely difference first)."""
        if not self.data or not self.data.get("available"):
            return []
        q = self.search.text().strip().casefold()
        return [r for r in self.data["rows"] if not q or q in r["name"].casefold()]

    @bulk_fill("table")
    def _fill(self) -> None:
        data = self.data
        if not data or not data.get("available"):
            return
        rows = self.visible_rows()
        t = self.table
        self.hover.hide()
        hh = t.horizontalHeader()
        order, col = hh.sortIndicatorOrder(), hh.sortIndicatorSection()
        sem = semantic()
        t.setSortingEnabled(False)
        t.setUpdatesEnabled(False)
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            cert = f"{100 * r['certainty']:.0f}%" + ("  clear" if r.get("clear") else "")
            cells = [
                (r["name"], r["name"].casefold(), Qt.AlignmentFlag.AlignLeft),
                (signed(r["sealed"]), r["sealed"], Qt.AlignmentFlag.AlignRight),
                (signed(r["draft"]), r["draft"], Qt.AlignmentFlag.AlignRight),
                (signed(r["diff"]), r["diff"], Qt.AlignmentFlag.AlignRight),
                (signed(r["likely"]), (abs(r["likely"]), abs(r["diff"])), Qt.AlignmentFlag.AlignRight),
                (cert, r["certainty"], Qt.AlignmentFlag.AlignRight),
                (f"{r['n_sealed']:,} / {r['n_draft']:,}", min(r["n_sealed"], r["n_draft"]), Qt.AlignmentFlag.AlignRight),
            ]
            for j, (text, key, al) in enumerate(cells):
                it = _SortItem(text)
                it.setData(Qt.ItemDataRole.UserRole, key)
                it.setTextAlignment(al | Qt.AlignmentFlag.AlignVCenter)
                if j == 0:
                    it.setData(ROW_ROLE, r)
                if r.get("clear") and j in (0, 4, 5):
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                    if j == 5:
                        it.setForeground(sem["good"])
                t.setItem(i, j, it)
        t.setUpdatesEnabled(True)
        t.setSortingEnabled(True)
        self.n_shown = len(rows)
        self.stack.setCurrentWidget(t)
        t.sortByColumn(col, order)

    def _hover_card(self, row: int) -> CompareHoverCard | None:
        it = self.table.item(row, 0)
        r = it.data(ROW_ROLE) if it is not None else None
        if not r:
            return None
        bo3 = self.pair() == "bo3"
        info = dict(name=r["name"], colors=r.get("colors", ""), set_code=self.set_code(),
                    sealed_label="Sealed Bo3" if bo3 else "Sealed Bo1", draft_label="Trad. Draft" if bo3 else "Premier Draft")
        return CompareHoverCard(info, [r], self.store)

    def row_names(self) -> list[str]:
        """The card names in the table, top to bottom (tests)."""
        return [self.table.item(i, 0).text() for i in range(self.table.rowCount())]


SPECIALIST_FORMATS = (("Draft", "draft"), ("Sealed Best of 1", "bo1"), ("Sealed Best of 3", "bo3"))
SPECIALIST_COLUMNS = ("Card", "Best pair", "In best pair", "Gap vs its other pairs (±)", "Weakest pair", "Certainty", "Pairs", "Games")
SPECIALIST_TIPS = (
    "", "The color pair where the card's games went best, compared with the same players' usual results in that pair",
    "The card's effect in that pair (points of win rate, adjusted for skill, play/draw and mulligans)",
    "The effect in the best pair minus the average of its other pairs, with its standard error (points)",
    "The color pair where the card did worst", "One minus the chance this could be luck, allowing for many cards being tested at once; "
    "95% or more is marked clear", "Color pairs with enough games behind this card", "In-hand games over those pairs")


class PairSpecialistsPage(QWidget):
    """The "Pair specialists" page: single-color and colorless cards that do clearly better in some two-color pairs than in others,
    with a certainty that allows for many cards being tested at once.  Follows the set chosen on the "Cards by color pair" page
    (`source`); descriptive only."""

    COLUMNS, TIPS, STATE = SPECIALIST_COLUMNS, SPECIALIST_TIPS, "format_pair_specialists"
    CLEAR_ONLY, CLEAR_TIP = True, "Show only the cards marked clear (95% certainty or more)"
    SORT, BOLD, GOOD = 5, (0, 3, 5), 5                                    # sorted by, bold when clear, green when clear
    WHAT = "pair specialists"
    WIDTHS: dict[str, Any] = dict(flex=0)                                 # of `resizable_columns`

    def __init__(self, api: Any, source: PairCardsPage, parent: QWidget | None = None):
        super().__init__(parent)
        self.api = api
        self.source = source
        self.data: dict | None = None
        self.cache: dict[tuple[str, str], dict] = {}
        self._built: dict[str, str] = {}
        self._want: tuple[str, str] | None = None
        self._loading: tuple[str, str] | None = None
        self.n_shown = 0
        self._fmt_override: str = ""

        self.task = TaskController(self)
        self.task.result.connect(self._on_result)
        self.task.error.connect(self._on_error)
        self.task.ended.connect(self._pump)

        root = apply_page_layout(QVBoxLayout(self))
        flow = FlowLayout(spacing=14)
        self.clear_only = QCheckBox("Clear only")
        self.clear_only.setChecked(self.CLEAR_ONLY)
        self.clear_only.setToolTip(self.CLEAR_TIP)
        self.clear_only.toggled.connect(lambda _c: self._fill())
        self.search = QLineEdit()
        self.search.setPlaceholderText("Card name")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda _t: self._fill())
        flow.addWidget(self.clear_only)
        flow.addWidget(PairCardsPage._group(muted(QLabel("Card")), self.search))
        root.addLayout(flow)

        self.headline = QLabel("")
        self.headline.setObjectName("specialistsHeadline")
        self.headline.setWordWrap(True)
        f = self.headline.font()
        f.setBold(True)
        self.headline.setFont(f)
        self.headline.setVisible(False)
        root.addWidget(self.headline)

        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setObjectName("specialistsTable")
        self.table.setHorizontalHeaderLabels(list(self.COLUMNS))
        for i, tip in enumerate(self.TIPS):
            if tip:
                self.table.horizontalHeaderItem(i).setToolTip(tip)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setSortingEnabled(True)
        resizable_columns(self.table, self.STATE, **self.WIDTHS)
        self.table.sortByColumn(self.SORT, Qt.SortOrder.DescendingOrder)
        self.store = ImageStore.for_api(api)
        self.hover = RowHover(self.table, self._hover_card)
        self.message = empty_state("")
        self.stack = QStackedWidget()
        self.stack.addWidget(self.table)
        self.stack.addWidget(self.message)
        root.addWidget(self.stack, 1)
        self.note = QLabel("")
        self.note.setObjectName("specialistsNote")
        self.note.setWordWrap(True)
        root.addWidget(muted(self.note))
        self._show_message("No set has game data yet.  Calculate a set on the Sets tab first.")

    # ---------------------------------------------------------------- state
    def set_code(self) -> str:
        return self.source.set_code()

    def fmt(self) -> str:
        if self._fmt_override:
            return self._fmt_override
        return "draft" if self.source._mode == "draft" else self.source._bo

    def fmt_label(self) -> str:
        return dict((k, lab) for lab, k in SPECIALIST_FORMATS).get(self.fmt(), self.fmt())

    def set_fmt(self, fmt: str) -> None:
        self._fmt_override = str(fmt or "").strip().lower()
        self.sync()

    def clear_fmt_override(self) -> None:
        self._fmt_override = ""

    def sync(self) -> None:
        """The set or the format changed (or the page appeared): show the answer for them, asking for it when needed."""
        sc = self.set_code()
        if not sc:
            self.data = None
            self._show_message("No set has game data yet.  Calculate a set on the Sets tab first.")
            return
        built = str(getattr(self.source.statuses.get(sc), "built_at", "") or "")
        if self._built.get(sc) not in (None, built):
            self.cache = {k: v for k, v in self.cache.items() if k[0] != sc}
            if self.data is not None and self.data.get("set_code") == sc:
                self.data = None
        self._built[sc] = built
        if sc in self.source.calculating:
            self.data = None
            self._want = None
            self._show_message(f"{sc} is being recalculated: its cards can be shown again when the calculation finishes.")
            return
        key = (sc, self.fmt())
        if key in self.cache:
            self._want = None
            if self.data is not self.cache[key]:          # (shown again with the same answer: the table already has it)
                self._adopt(self.cache[key])
            return
        if self.data is not None and (self.data.get("set_code"), self.data.get("fmt")) == key:
            return
        if not self.isVisible():
            return                                    # (loaded when the page is shown)
        self._want = key
        self.data = None
        self._show_message(f"Loading {sc} ({self.fmt_label()})…  The first time can take a minute or two; you can keep using the app.")
        self._pump()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.sync()

    def _pump(self) -> None:
        if self.task.running or self._want is None:
            return
        key = self._want
        if key in self.cache or key[0] in self.source.calculating:
            return
        api = self.api
        self._loading = key
        self.task.run(lambda progress, cancel: (key, self._fetch(api, key)), label=f"{self.WHAT} {key[0]} {key[1]}")

    @staticmethod
    def _fetch(api: Any, key: tuple[str, str]) -> dict:
        return api.pair_specialists(key[0], key[1])

    def _on_result(self, res: object) -> None:
        key, data = res                                # type: ignore[misc]
        self._loading = None
        self.cache[key] = data
        if key == (self.set_code(), self.fmt()):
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
            self._show_message(f"{want[0] if want else self.set_code()} is being recalculated: its cards can be shown again when the "
                               "calculation finishes.")
        else:
            self._show_message(short_error(tb))

    def wait(self, ms: int = 8000) -> None:
        self.task.wait(ms)

    # ---------------------------------------------------------------- showing an answer
    def _show_message(self, text: str) -> None:
        self.message.setText(text)
        self.stack.setCurrentWidget(self.message)
        self.headline.setVisible(False)
        self.note.setText("")
        self.n_shown = 0

    def _adopt(self, data: dict) -> None:
        self.data = data
        if not data.get("available"):
            self._show_message(str(data.get("reason") or f"No {self.WHAT} for this set."))
            return
        self.headline.setText(str(data.get("headline") or ""))
        self.headline.setVisible(True)
        self.note.setText(str(data.get("note") or ""))
        self._fill()

    def visible_rows(self) -> list[dict]:
        """The rows that pass "Clear only" and the name search, in the order of the data (clear first, by certainty)."""
        if not self.data or not self.data.get("available"):
            return []
        q = self.search.text().strip().casefold()
        only = self.clear_only.isChecked()
        return [r for r in self.data["rows"] if (not only or r.get("clear")) and (not q or q in r["name"].casefold())]

    @bulk_fill("table")
    def _fill(self) -> None:
        data = self.data
        if not data or not data.get("available"):
            return
        rows = self.visible_rows()
        t = self.table
        self.hover.hide()
        hh = t.horizontalHeader()
        order, col = hh.sortIndicatorOrder(), hh.sortIndicatorSection()
        sem = semantic()
        t.setSortingEnabled(False)
        t.setUpdatesEnabled(False)
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for j, (text, key, al) in enumerate(self._cells(r)):
                it = _SortItem(text)
                it.setData(Qt.ItemDataRole.UserRole, key)
                it.setTextAlignment(al | Qt.AlignmentFlag.AlignVCenter)
                if j == 0:
                    it.setData(ROW_ROLE, r)
                if r.get("clear") and j in self.BOLD:
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                    if j == self.GOOD:
                        it.setForeground(sem["bad" if r.get("per5", 1) < 0 else "good"])
                t.setItem(i, j, it)
        t.setUpdatesEnabled(True)
        t.setSortingEnabled(True)
        self.n_shown = len(rows)
        self.stack.setCurrentWidget(t)
        t.sortByColumn(col, order)

    def _cells(self, r: dict) -> list[tuple]:
        """(text, sort key, alignment) of every column of a row."""
        left, right = Qt.AlignmentFlag.AlignLeft, Qt.AlignmentFlag.AlignRight
        return [
            (r["name"], r["name"].casefold(), left),
            (pair_names(r["best_pair"]), pair_names(r["best_pair"]), left),
            (signed(r["best_eff"]), r["best_eff"], right),
            (f"{signed(r['gap'])} ± {r['se_gap']:.1f}", r["gap"], right),
            (f"{pair_names(r['worst_pair'])} ({signed(r['worst_eff'])})", r["worst_eff"], left),
            (f"{100 * r['certainty']:.0f}%" + ("  clear" if r.get("clear") else ""), (r["certainty"], r["gap"]), right),
            (str(r["k"]), r["k"], right),
            (f"{r['n_all']:,}", r["n_all"], right),
        ]

    def _hover_card(self, row: int) -> SpecialistHoverCard | None:
        it = self.table.item(row, 0)
        r = it.data(ROW_ROLE) if it is not None else None
        if not r or not r.get("lines"):
            return None
        return SpecialistHoverCard(dict(r, set_code=self.set_code()), r["lines"], self.store)

    def row_names(self) -> list[str]:
        """The card names in the table, top to bottom (tests)."""
        return [self.table.item(i, 0).text() for i in range(self.table.rowCount())]


THEME_COLUMNS = ("Card", "Counts on", "Worth it from", "With few", "Usual", "With many", "Per 5 more (±)", "Games")
THEME_TIPS = (
    "", "The kind of card its text names", "About how many of that kind the deck needs (without the card itself) before the card is better than the "
    "set's average card.  \"always\": already with few; \"never\": not even with many; empty: more of the kind does not help it", "Points of win rate the card gains or loses when the deck has few of that kind (one deck in ten has "
    "as few or fewer), compared with the usual deck that plays it", "How many of that kind the decks that play the card have on average, "
    "without counting the card itself", "The same when the deck has many of them (one deck in ten has as many or more)",
    "Points of win rate for every 5 more of that kind, with the standard error; bold: more than luck for this card alone",
    "Games of decks that play the card")


class ThemeCardsPage(PairSpecialistsPage):
    """The "Theme cards" view: cards that count on a kind of card (artifact creatures, Humans, noncreature spells...), and how much their worth
    changes with how many of it the deck has.  From all Draft and Sealed games of the set, whatever format is chosen."""

    COLUMNS, TIPS, STATE = THEME_COLUMNS, THEME_TIPS, "format_theme_cards"
    CLEAR_ONLY, CLEAR_TIP = False, "Show only the cards whose own games show it beyond luck"
    SORT, BOLD, GOOD = 6, (0, 6), 6
    WHAT = "theme cards"

    def __init__(self, api: Any, source: PairCardsPage, parent: QWidget | None = None):
        super().__init__(api, source, parent)
        self.search.setPlaceholderText("Card, or kind of card")
        self.search.setMinimumWidth(self.search.fontMetrics().horizontalAdvance("Card, or kind of card") + 48)
        self.table.setObjectName("themeCardsTable")

    def fmt(self) -> str:
        return "all"

    def fmt_label(self) -> str:
        return "Draft and Sealed"

    @staticmethod
    def _fetch(api: Any, key: tuple[str, str]) -> dict:
        return dict(api.deck_themes(key[0]), fmt="all")

    def visible_rows(self) -> list[dict]:
        if not self.data or not self.data.get("available"):
            return []
        q, only = self.search.text().strip().casefold(), self.clear_only.isChecked()
        return [r for r in self.data["rows"] if (not only or r.get("clear")) and (not q or q in r["name"].casefold() or q in r["label"].casefold())]

    def _cells(self, r: dict) -> list[tuple]:
        left, right = Qt.AlignmentFlag.AlignLeft, Qt.AlignmentFlag.AlignRight
        return [
            (r["name"], r["name"].casefold(), left),
            (r["label"], r["label"].casefold(), left),
            (r["worth_from"], {"always": -1, "never": 998, "": 999}.get(r["worth_from"]) or int(r["worth_from"] or 0), right),
            (f"{r['few']}:  {signed(r['few_pp'])}", r["few_pp"], right),
            (f"{r['usual']:.1f}", r["usual"], right),
            (f"{r['many']}:  {signed(r['many_pp'])}", r["many_pp"], right),
            (f"{signed(r['per5'])} ± {r['per5_se']:.1f}", r["per5"], right),
            (f"{r['n']:,}", r["n"], right),
        ]

    def _hover_card(self, row: int) -> ThemeHoverCard | None:
        it = self.table.item(row, 0)
        r = it.data(ROW_ROLE) if it is not None else None
        return ThemeHoverCard(dict(r, set_code=self.set_code()), self.store) if r else None


class FormatExplorerTab(QWidget):
    """The Format Discovery tab: Meta map (first), Archetypes, Card relations (which also reaches Cards by color pair, Pair
    specialists, Theme cards and When to play it), Over time, Sealed vs Draft, Deck Search, and Ask (a question in plain English)."""

    def __init__(self, api: Any, deck_search: QWidget, parent: QWidget | None = None):
        super().__init__(parent)
        from .ask_page import AskPage
        from .when_to_play_page import WhenToPlayPage
        from .format_discovery import (
            ArchetypeProfilePage,
            CardRelationsHost,
            CardRelationsPage,
            DiscoveryController,
            MetaMapPage,
            OverTimePage,
        )

        self.api = api
        self.deck_search = deck_search
        self.pair_page = PairCardsPage(api)
        self.compare_page = FormatComparePage(api, self.pair_page)
        self.specialists_page = PairSpecialistsPage(api, self.pair_page)
        self.themes_page = ThemeCardsPage(api, self.pair_page)
        self.when_page = WhenToPlayPage(api, self.pair_page)

        self.discovery_ctrl = DiscoveryController(api, self)
        self.meta_page = MetaMapPage(self.discovery_ctrl)
        self.archetypes_page = ArchetypeProfilePage(self.discovery_ctrl, self.pair_page.store)
        self.card_relations_page = CardRelationsPage(self.discovery_ctrl, self.pair_page.store)
        self.card_relations_host = CardRelationsHost(self.card_relations_page, self.pair_page, self.specialists_page, self.themes_page,
                                                     self.when_page)
        self.over_time_page = OverTimePage(self.discovery_ctrl, self.pair_page.store)
        self.ask_page = AskPage(api)
        self._syncing_sets = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 12, 0, 0)
        root.setSpacing(0)
        bar = QWidget()
        bl = FlowLayout(bar, spacing=4)
        self.page_group = QButtonGroup(self)
        self.page_group.setExclusive(True)
        self.page_buttons: dict[str, QPushButton] = {}
        for key, label, tip in (
            ("meta", "Meta map", H.META_MAP_TIP),
            ("archetypes", "Archetypes", H.ARCHETYPES_TIP),
            ("cards", "Card relations", H.CARD_RELATIONS_TIP),
            ("over_time", "Over time", H.OVER_TIME_TIP),
            ("compare", "Sealed vs Draft", "Each card's value in Sealed next to its value in Draft, and how sure the "
                                           "data is about the better format"),
            ("decks", "Deck Search", "Search real 17Lands decks by card or archetype"),
            ("ask", "Ask", H.ASK_TIP),
        ):
            b = QPushButton(label)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c=False, k=key: self._pick(k))
            self.page_group.addButton(b)
            self.page_buttons[key] = b
            bl.addWidget(b)
        self.page_buttons["meta"].setChecked(True)
        self.mode_choice = ModeChoice("sealed")                  # Sealed / Draft: which games every page reads
        top = QHBoxLayout()                                       # title, Sealed / Draft, pages: as the header of the Report and the Deck Builder
        top.setContentsMargins(12, 0, 12, 0)
        top.setSpacing(UI_HEADER_GAP)
        title = QLabel("Format Discovery")
        title.setObjectName("tabTitle")
        title.setFont(heading_font(self.font(), 1))
        top.addWidget(title, 0, Qt.AlignmentFlag.AlignTop)
        title.setMinimumHeight(self.page_buttons["meta"].sizeHint().height())
        top.addWidget(self.mode_choice, 0, Qt.AlignmentFlag.AlignTop)
        top.addWidget(bar, 1)
        root.addLayout(top)

        self.stack = QStackedWidget()
        self.stack.addWidget(self.meta_page)
        self.stack.addWidget(self.archetypes_page)
        self.stack.addWidget(self.card_relations_host)
        self.stack.addWidget(self.over_time_page)
        self.stack.addWidget(self.compare_page)
        self.stack.addWidget(self.deck_search)
        self.stack.addWidget(self.ask_page)
        root.addWidget(self.stack, 1)

        self.pair_page.findDecksRequested.connect(self._find_decks)
        self.pair_page.choiceChanged.connect(self._on_pair_choice_changed)
        self.discovery_ctrl.choiceChanged.connect(self._on_discovery_choice_changed)

        self.meta_page.archetypeSelected.connect(self.show_archetype)
        self.archetypes_page.cardSelected.connect(self.show_card_relations)
        self.archetypes_page.seeDecksRequested.connect(self._find_archetype_decks)
        self.archetypes_page.backToMetaRequested.connect(self.show_meta_map)
        self.card_relations_page.archetypeSelected.connect(self.show_archetype)
        self.over_time_page.archetypeSelected.connect(self.show_archetype)
        self.over_time_page.cardSelected.connect(self.show_card_relations)

    def _sync_ask(self) -> None:
        """The Ask page follows the set of the tab and its format ("draft", "bo1" or "bo3")."""
        sc = self.pair_page.set_code()
        self.ask_page.set_choice(sc, self.discovery_ctrl.fmt, str(getattr(self.pair_page.statuses.get(sc), "built_at", "") or ""))

    def _on_pair_choice_changed(self) -> None:
        self._sync_ask()
        self.compare_page.sync()
        self.specialists_page.sync()
        self.themes_page.sync()
        self.when_page.sync()
        if self._syncing_sets:
            return
        sc = self.pair_page.set_code()
        if sc:
            self._syncing_sets = True
            try:
                self.discovery_ctrl.sync_set_from_external(sc)
            finally:
                self._syncing_sets = False

    def _on_discovery_choice_changed(self, sc: str, _fmt: str) -> None:
        if self._syncing_sets or not sc:
            return
        if self.pair_page.set_code() != sc:
            self._syncing_sets = True
            try:
                self.pair_page.select_set(sc)
            finally:
                self._syncing_sets = False
        self._sync_ask()

    def refresh_sets(self, statuses: list) -> None:
        self._syncing_sets = True
        try:
            self.pair_page.refresh_sets(statuses)
            self.discovery_ctrl.refresh_sets(statuses)
            self.compare_page.sync()
            self.specialists_page.sync()
            self.themes_page.sync()
            self.when_page.sync()
        finally:
            self._syncing_sets = False
        self._sync_ask()

    def set_shared_choice(self, set_code: str, mode: str, bo: str) -> None:
        """Follow MainWindow's shared (set_code, mode, bo) across all Format Discovery and Explorer pages."""
        self.mode_choice.set_mode(mode)
        self._syncing_sets = True
        try:
            self.specialists_page.clear_fmt_override()
            self.pair_page.set_shared_choice(set_code, mode, bo)
            self.discovery_ctrl.set_shared_choice(set_code, mode, bo)
            self.compare_page.set_shared_bo(bo)
            self.specialists_page.sync()
            self.themes_page.sync()
            self.when_page.sync()
        finally:
            self._syncing_sets = False
        self._sync_ask()

    def set_mode(self, mode: str) -> None:
        self.mode_choice.set_mode(mode)
        self.specialists_page.clear_fmt_override()
        self.pair_page.set_mode(mode)
        self.discovery_ctrl.set_mode(mode)
        self.specialists_page.sync()
        self._sync_ask()

    def set_calculating(self, sets: set[str]) -> None:
        self.pair_page.set_calculating(sets)
        self.discovery_ctrl.set_calculating(sets)
        self.ask_page.set_calculating(sets)

    def _pick(self, key: str) -> None:
        target = {
            "meta": self.meta_page,
            "archetypes": self.archetypes_page,
            "cards": self.card_relations_host,
            "over_time": self.over_time_page,
            "compare": self.compare_page,
            "decks": self.deck_search,
            "ask": self.ask_page,
        }.get(key, self.meta_page)
        self.stack.setCurrentWidget(target)
        if key in self.page_buttons:
            self.page_buttons[key].setChecked(True)

    def show_meta_map(self) -> None:
        self._pick("meta")

    def show_archetype(self, key: str = "") -> None:
        self._pick("archetypes")
        if key:
            self.archetypes_page.select_archetype(key)

    def show_card_relations(self, name: str = "") -> None:
        self._pick("cards")
        self.card_relations_host.show_view("relations")
        if name:
            self.card_relations_page.show_card(name)

    def show_over_time(self) -> None:
        self._pick("over_time")

    def show_compare(self) -> None:
        self._pick("compare")

    def show_specialists(self) -> None:
        self._pick("cards")
        self.card_relations_host.show_view("specialists")

    def show_theme_cards(self) -> None:
        self._pick("cards")
        self.card_relations_host.show_view("themes")

    def show_when_to_play(self, name: str = "") -> None:
        self._pick("cards")
        self.card_relations_host.show_view("when")
        if name:
            self.when_page.search.setText(name)

    def show_pair_cards(self) -> None:
        self._pick("cards")
        self.card_relations_host.show_view("pairs")

    def show_deck_search(self) -> None:
        self._pick("decks")

    def show_ask(self, question: str = "") -> None:
        self._pick("ask")
        if question:
            self.ask_page.ask(question)

    def current_page(self) -> str:
        cur = self.stack.currentWidget()
        if cur is self.meta_page:
            return "meta"
        if cur is self.archetypes_page:
            return "archetypes"
        if cur is self.card_relations_host:
            sub = self.card_relations_host.current_view()
            return "cards" if sub == "relations" else sub
        if cur is self.over_time_page:
            return "over_time"
        if cur is self.compare_page:
            return "compare"
        if cur is self.ask_page:
            return "ask"
        return "decks"

    def _find_decks(self, set_code: str, name: str, pair: str, fmt: str) -> None:
        self.show_deck_search()
        self.deck_search.search_card(set_code, name, pair, fmt)       # type: ignore[attr-defined]

    def _find_archetype_decks(self, set_code: str, colors: str, fmt: str) -> None:
        self.show_deck_search()
        self.deck_search.search_card(set_code, "", colors, fmt)       # type: ignore[attr-defined]

    def wait(self, ms: int = 8000) -> None:
        self.discovery_ctrl.wait(ms)
        self.card_relations_page.wait(ms)
        self.pair_page.wait(ms)
        self.compare_page.wait(ms)
        self.specialists_page.wait(ms)
        self.themes_page.wait(ms)
        self.when_page.wait(ms)
        self.ask_page.wait(ms)
        self.deck_search.wait(ms)                                    # type: ignore[attr-defined]
