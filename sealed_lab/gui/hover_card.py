"""Rich hover cards for the Format Explorer tables: a frameless popup with the card's image on the left and, on the right, its name, one
plain sentence, a small dumbbell-style chart and a grey footnote.  `CardHoverCard` is the shared base; `SpecialistHoverCard` (the "Pair
specialists" page: how the card does in each color pair) and `CompareHoverCard` (the "Sealed vs Draft" page) fill it in.  `RowHover`
shows a card when the mouse rests on a table row.  Colors come from the app palette, so both themes work."""
from __future__ import annotations

import math
from typing import Callable

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QCursor, QFont, QFontMetricsF, QGuiApplication, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QLabel, QTableWidget, QVBoxLayout, QWidget

from .deckbuilder import ImageStore
from .widgets import semantic

IMAGE_W = 180                    # 180 x 251: about 250 px tall
HOVER_DELAY_MS = 300
THIN_GAMES = 300


def _fe():
    from . import format_explorer as fe          # (format_explorer imports this module)
    return fe


def _col(role: QPalette.ColorRole) -> QColor:
    return QApplication.palette().color(role)


def _grey() -> QColor:
    a, b = _col(QPalette.ColorRole.WindowText), _col(QPalette.ColorRole.Base)      # half way between the text and the background
    return QColor((a.red() + b.red()) // 2, (a.green() + b.green()) // 2, (a.blue() + b.blue()) // 2)


def nice_step(span: float, target: int = 5) -> float:
    raw = span / max(1, target)
    for s in (0.25, 0.5, 1, 2, 2.5, 5, 10, 20):
        if s >= raw:
            return s
    return 50.0


# ------------------------------------------------------------------------------------------------------------------ the chart
class DumbbellChart(QWidget):
    """Lines of (label, games bar, text, dots on a shared axis).  `lines`: dicts with label, n (games or None), text, tone ("best" |
    "worst" | "grey" | "" ), bold, link=(a, b) draws a line between two values, dots=[(value, big, kind)] with kind "base" (small grey) or
    "main", whisker=(lo, hi), gap_before.  `axis`: lo, hi, step, fmt(value) -> str, zero (draw a line at 0), title."""

    ROW_H = 30
    BAR_W = 56
    PLOT_W = 200

    def __init__(self, lines: list[dict], axis: dict, legend: list[tuple[str, str]] | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.lines = lines
        self.axis = axis
        self.legend = legend or []
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        f = QFont(self.font())
        self.small = QFont(f)
        self.small.setPointSizeF(max(6.5, f.pointSizeF() - 1.5)) if f.pointSizeF() > 0 else self.small.setPixelSize(max(9, f.pixelSize() - 2))
        self.bold = QFont(f)
        self.bold.setBold(True)
        fm = QFontMetricsF(self.bold)
        self.label_w = max([fm.horizontalAdvance(str(ln["label"])) for ln in lines] + [20.0]) + 10
        self.text_w = max([fm.horizontalAdvance(str(ln.get("text", ""))) for ln in lines] + [20.0]) + 12
        self.axis_h = 22 + (16 if self.legend else 0) + (14 if axis.get("title") else 0)
        self.setFixedSize(self.sizeHint())

    def _rows_h(self) -> float:
        return self.ROW_H * len(self.lines) + 6 * sum(1 for ln in self.lines if ln.get("gap_before"))

    def sizeHint(self) -> QSize:
        has_bar = any(ln.get("n") is not None for ln in self.lines)
        w = self.label_w + (self.BAR_W + 10 if has_bar else 0) + self.text_w + self.PLOT_W + 14
        return QSize(int(math.ceil(w)), int(math.ceil(self._rows_h() + self.axis_h + 4)))

    def line_labels(self) -> list[str]:
        return [str(ln["label"]) for ln in self.lines]

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        sem = semantic()
        txt, grey = _col(QPalette.ColorRole.WindowText), _grey()
        grid = _col(QPalette.ColorRole.Mid)
        grid.setAlpha(110)
        has_bar = any(ln.get("n") is not None for ln in self.lines)
        x_bar = self.label_w
        x_text = x_bar + (self.BAR_W + 10 if has_bar else 0)
        x0 = x_text + self.text_w
        x1 = x0 + self.PLOT_W
        lo, hi = self.axis["lo"], self.axis["hi"]
        step = self.axis["step"]
        fmt: Callable[[float], str] = self.axis["fmt"]

        def X(v: float) -> float:
            return x0 + (v - lo) / (hi - lo) * (x1 - x0)

        rows_h = self._rows_h()
        # ticks and grid
        p.setFont(self.small)
        sfm = QFontMetricsF(self.small)
        t = math.ceil(lo / step - 1e-9) * step
        while t <= hi + 1e-9:
            x = X(t)
            p.setPen(QPen(txt if self.axis.get("zero") and abs(t) < 1e-9 else grid, 1))
            p.drawLine(QPointF(x, 0), QPointF(x, rows_h))
            p.setPen(grey)
            s = fmt(t)
            p.drawText(QRectF(x - 24, rows_h + 3, 48, 14), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, s)
            t += step
        y_next = rows_h + 3 + 14
        if self.axis.get("title"):
            p.setPen(grey)
            p.drawText(QRectF(x0, y_next, x1 - x0, 14), Qt.AlignmentFlag.AlignCenter, str(self.axis["title"]))
            y_next += 14
        if self.legend:
            lx = x0
            for kind, text in self.legend:
                big = kind != "base"
                r = 4.0 if big else 2.5
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(sem["accent"] if big else grey)
                p.drawEllipse(QPointF(lx + 4, y_next + 8), r, r)
                p.setPen(grey)
                w = sfm.horizontalAdvance(text)
                p.drawText(QRectF(lx + 11, y_next, w + 4, 16), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
                lx += 11 + w + 14
        # lines
        y = 0.0
        n_max = max([ln["n"] for ln in self.lines if ln.get("n")] + [1])
        for ln in self.lines:
            if ln.get("gap_before"):
                p.setPen(QPen(grid, 1))
                p.drawLine(QPointF(0, y + 3), QPointF(x1, y + 3))
                y += 6
            tone = ln.get("tone", "")
            color = {"best": sem["good"], "worst": sem["bad"], "grey": grey}.get(tone, txt)
            bold = bool(ln.get("bold")) or tone in ("best", "worst")
            cy = y + self.ROW_H / 2
            p.setFont(self.bold if bold else self.font())
            p.setPen(color)
            p.drawText(QRectF(0, y, self.label_w - 6, self.ROW_H), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, str(ln["label"]))
            if ln.get("n") is not None:
                bw = max(1.5, self.BAR_W * ln["n"] / n_max)
                p.setPen(Qt.PenStyle.NoPen)
                bc = QColor(grey if tone == "grey" else _col(QPalette.ColorRole.Mid))
                bc.setAlpha(190)
                p.setBrush(bc)
                p.drawRoundedRect(QRectF(x_bar, y + 6, bw, 4), 2, 2)
                p.setFont(self.small)
                p.setPen(grey)
                p.drawText(QRectF(x_bar, y + 11, self.BAR_W + 8, 14), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                           f"{ln['n']:,}")
            p.setFont(self.bold if bold else self.font())
            p.setPen(color)
            p.drawText(QRectF(x_text, y, self.text_w - 4, self.ROW_H), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                       str(ln.get("text", "")))
            base_col = color if tone in ("best", "worst", "grey") else QColor(ln.get("color") or sem["accent"])
            if ln.get("whisker"):
                a, b = ln["whisker"]
                p.setPen(QPen(base_col, 1.6))
                p.drawLine(QPointF(X(a), cy), QPointF(X(b), cy))
                for e in (a, b):
                    p.drawLine(QPointF(X(e), cy - 4), QPointF(X(e), cy + 4))
            if ln.get("link"):
                a, b = ln["link"]
                lc = QColor(base_col)
                lc.setAlpha(150)
                p.setPen(QPen(lc, 2))
                p.drawLine(QPointF(X(a), cy), QPointF(X(b), cy))
            for value, big, kind in ln.get("dots", []):
                if value is None:
                    continue
                p.setPen(Qt.PenStyle.NoPen)
                if kind == "base":
                    p.setBrush(grey)
                    r = 2.8
                else:
                    p.setBrush(base_col)
                    r = 5.0 if big else 3.5
                p.drawEllipse(QPointF(X(value), cy), r, r)
            y += self.ROW_H
        p.end()


# ------------------------------------------------------------------------------------------------------------------ the popup
class CardHoverCard(QFrame):
    """Frameless popup: card image on the left; name, one plain line, a chart and a footnote on the right.  `info` has name, colors and
    set_code; `lines`/`axis`/`legend` feed the chart; `summary` and `footnote` are plain text."""

    def __init__(self, info: dict, lines: list[dict], axis: dict, summary: str, footnote: str, store: ImageStore,
                 legend: list[tuple[str, str]] | None = None, parent: QWidget | None = None):
        super().__init__(parent, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
        self.info = info
        self.store = store
        self.summary_text = summary
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAutoFillBackground(True)
        pal = self.palette()
        pal.setColor(QPalette.ColorRole.Window, _col(QPalette.ColorRole.Base))
        self.setPalette(pal)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 10, 12, 8)
        lay.setSpacing(12)
        self.image = QLabel()
        self.image.setFixedSize(IMAGE_W, int(round(IMAGE_W * _fe().CARD_ASPECT)))
        self.image.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        lay.addWidget(self.image, 0, Qt.AlignmentFlag.AlignTop)
        right = QVBoxLayout()
        right.setSpacing(4)
        self.title = QLabel(info["name"])
        f = self.title.font()
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() * 1.15) if f.pointSizeF() > 0 else None
        self.title.setFont(f)
        self.summary = QLabel(summary)
        self.summary.setWordWrap(True)
        self.chart = DumbbellChart(lines, axis, legend)
        self.foot = QLabel(footnote)
        self.foot.setWordWrap(True)
        self.foot.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        ff = self.foot.font()
        ff.setPointSizeF(max(6.5, ff.pointSizeF() - 1.5)) if ff.pointSizeF() > 0 else None
        self.foot.setFont(ff)
        cw = self.chart.width()
        for w in (self.title, self.summary, self.foot):
            w.setFixedWidth(cw)
        right.addWidget(self.title)
        right.addWidget(self.summary)
        right.addSpacing(6)
        right.addWidget(self.chart)
        right.addStretch(1)
        right.addWidget(self.foot)
        lay.addLayout(right)
        self.summary.setMinimumHeight(self.summary.heightForWidth(cw))
        self.foot.setMinimumHeight(self.foot.heightForWidth(cw))
        self.adjustSize()
        self.setFixedSize(max(self.sizeHint().width(), self.width()), max(self.sizeHint().height(), self.image.height() + 18))
        store.ready.connect(self._on_image)
        self._update_image()

    # ---- image
    def _placeholder(self, dpr: float) -> QPixmap:
        fe = _fe()
        pm = fe.placeholder_pixmap(self.info["name"], self.info.get("colors", ""), IMAGE_W, dpr)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        f = QFont(self.font())
        f.setBold(True)
        p.setFont(f)
        r = QRectF(8, IMAGE_W * fe.CARD_ASPECT * 0.68, IMAGE_W - 16, IMAGE_W * fe.CARD_ASPECT * 0.28)
        tint = fe.card_tint(self.info.get("colors", ""))
        p.setPen(QColor("#1d1d1f") if tint.lightness() > 120 else QColor("#ffffff"))
        p.drawText(r, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.info["name"])
        p.end()
        return pm

    def _update_image(self) -> None:
        dpr = self.devicePixelRatioF()
        pm = self.store.pixmap(self.info.get("set_code", ""), self.info["name"], IMAGE_W, dpr) if self.info.get("set_code") else None
        self.has_image = pm is not None
        self.image.setPixmap(pm if pm is not None else self._placeholder(dpr))

    def _on_image(self, name: str) -> None:
        if name == self.info["name"]:
            self._update_image()

    # ---- placing
    def popup_at(self, global_pos) -> None:
        """Show next to `global_pos` (a QPoint), kept on the screen the cursor is on."""
        scr = QGuiApplication.screenAt(global_pos) or QGuiApplication.primaryScreen()
        geo = scr.availableGeometry()
        w, h = self.width(), self.height()
        x, y = global_pos.x() + 18, global_pos.y() + 14
        if x + w > geo.right():
            x = global_pos.x() - 18 - w
        if y + h > geo.bottom():
            y = geo.bottom() - h
        x = max(geo.left(), min(x, geo.right() - w))
        y = max(geo.top(), min(y, geo.bottom() - h))
        self.move(x, y)
        self.show()

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        p = QPainter(self)
        p.setPen(QPen(_col(QPalette.ColorRole.Mid), 1))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        p.end()

    def grab_image(self) -> QPixmap:
        """The popup rendered to a pixmap (tests and visual checks; works offscreen)."""
        return self.grab()


# ------------------------------------------------------------------------------------------------------------------ Pair specialists
SPECIALIST_FOOT = ("Win rates as observed; the effect (+/- points) is adjusted for skill, play/draw and mulligans. Splash (+) and pairs "
                   "under 300 games are shown but not tested.")


def specialist_summary(info: dict) -> str:
    fe = _fe()
    if info.get("clear"):
        return (f"Best in {fe.pair_names(info['best_pair'])}: {fe.signed(info['gap'])} ± {info['se_gap']:.1f} points over its other pairs "
                f"({100 * info['certainty']:.0f}% certain)")
    return f"No clear best pair (certainty {100 * info['certainty']:.0f}%)"


def specialist_lines(info: dict, rows: list[dict]) -> list[dict]:
    """The chart lines of a specialist card: "All" first, then the tested pairs (best effect first), splash, then pairs under the minimum."""
    fe = _fe()
    sg = fe.signed

    def key(r: dict):
        grp = 2 if r.get("thin") else 1 if r.get("splash") else 0
        return grp, -(r.get("eff_raw") if grp == 0 and r.get("eff_raw") is not None else r.get("n", 0))

    out = [dict(label="All", n=info.get("n_all"), text=f"{info['wr_all']:.1f}%" if info.get("wr_all") is not None else "",
                bold=True, link=(info["base_all"], info["wr_all"]) if None not in (info.get("base_all"), info.get("wr_all")) else None,
                dots=[(info.get("base_all"), False, "base"), (info.get("wr_all"), True, "main")], tone="")]
    for r in sorted(rows, key=key):
        grey = bool(r.get("splash") or r.get("thin"))
        eff = f"  {sg(r['eff_raw'])}" if r.get("eff_raw") is not None else ""
        wr = r.get("wr")
        out.append(dict(
            label=r["pair"] + ("+" if r.get("splash") else ""), n=r.get("n"), text=(f"{wr:.1f}%" if wr is not None else "-") + eff,
            # green / red only for a clear specialist: an unclear best or weakest pair could be luck, so it is not singled out
            tone="grey" if grey else "best" if (r.get("best") and info.get("clear")) else "worst" if (r.get("worst") and info.get("clear")) else "",
            link=(r["base"], wr) if r.get("base") is not None and wr is not None else None,
            dots=[(r.get("base"), False, "base"), (wr, True, "main")], gap_before=(len(out) == 1)))
    return out


def specialist_axis(lines: list[dict]) -> dict:
    vals = [v for ln in lines for v, _b, _k in ln["dots"] if v is not None]
    lo, hi = (min(vals), max(vals)) if vals else (45.0, 60.0)
    lo, hi = lo - 2.0, hi + 2.0
    if hi - lo < 10:
        mid = (hi + lo) / 2
        lo, hi = mid - 5, mid + 5
    return dict(lo=lo, hi=hi, step=5.0, fmt=lambda v: f"{v:.0f}%", zero=False, title="win rate when in hand")


class SpecialistHoverCard(CardHoverCard):
    """Hover card of a "Pair specialists" row: the card's image next to a dumbbell chart of its win rate in every color pair.
    `info`: the specialist row (name, colors, set_code, n_all, wr_all, base_all, certainty, ...); `rows`: its per-pair `lines`.
    Reusable for the "Cards by color pair" page with the same fields."""

    def __init__(self, info: dict, rows: list[dict], store: ImageStore, parent: QWidget | None = None):
        lines = specialist_lines(info, rows)
        super().__init__(info, lines, specialist_axis(lines), specialist_summary(info), SPECIALIST_FOOT, store,
                         legend=[("base", "pair average"), ("main", "this card")], parent=parent)


# ------------------------------------------------------------------------------------------------------------------ Theme cards
THEME_FOOT = ("Points of win rate against the usual deck that plays the card, at equal player skill. Bars: how sure the figure is (95%). "
              "The card itself is not counted.")


def theme_lines(r: dict) -> list[dict]:
    """The card's worth with few, the usual number and many of its kind."""
    sg = _fe().signed
    out = []
    for name, n, pp in (("With few", r["few"], r["few_pp"]), ("Usual", r["usual"], 0.0), ("With many", r["many"], r["many_pp"])):
        half = 1.96 * r["per5_se"] * abs(n - r["usual"]) / 5.0
        usual = name == "Usual"
        out.append(dict(label=f"{name} ({n:.0f})", n=None, text="0" if usual else sg(pp), dots=[(pp, not usual, "base" if usual else "main")],
                        whisker=None if usual else (pp - half, pp + half), tone=""))
    return out


class ThemeHoverCard(CardHoverCard):
    """Hover card of a "Theme cards" row: the card's image, what its text counts on and its worth with few and many of that kind."""

    def __init__(self, info: dict, store: ImageStore, parent: QWidget | None = None):
        lines = theme_lines(info)
        w = info["worth_from"]
        worth = {"always": ". Better than an average card even with few.", "never": ". Below an average card even with many.",
                 "": "."}.get(w, f". Better than an average card from {w} on.")
        summary = f"Counts on {info['label']}: {_fe().signed(info['per5'])} ± {info['per5_se']:.1f} points for every 5 more{worth}"
        super().__init__(info, lines, dict(compare_axis(lines), title="points of win rate"), summary, THEME_FOOT, store, parent=parent)


# ------------------------------------------------------------------------------------------------------------------ When to play it
def when_summary(r: dict) -> str:
    """One card's reasons in plain words."""
    from sealed_lab import play_limits
    least = lambda x, same: f" The Deck Builder suggests it only with {x['min']} or more" + ("." if same else f" {x['label']}.")  # noqa: E731
    if not r.get("reasons"):
        n = f"{100 * r['played']:.0f}% of the decks in its colors that have it play it."
        lim = "".join(least(x, False) for x in play_limits.find(dict(rows=[r])))
        return n + (lim or " Nothing about the rest of the deck tells which ones clearly enough.") if r["why"] == "none" else n
    q, pc = r["reasons"][0], lambda v: f"{100 * v:.0f}%"
    why = ("It is one of them itself, and is left out when the deck already has many." if not q["more"] else "Found from the decks alone, without reading its text." if q["kind"] == "card"
           else "The app sees no reason for it in the text." if q["kind"] != "text" else "Its text does not say so: the app concludes it." if q.get("inferred") else "Its text counts on them.")
    out = f"Goes with {q['label']}. {why}"
    if q["kind"] == "card" and len(q["cards"]) > 1:
        out += " " + "; ".join(f"{n}: {pc(a)} without, {pc(b)} with" for n, (a, b, _) in zip(q["cards"], q["each"])) + "."
    if r.get("note") and q.get("below"):
        out += f" With fewer than {r['min']}, drawn: {_fe().signed(q['below'][0])} ± {q['below'][1]:.1f} points against the three weakest other cards of those decks."
    if q["gain"] is not None and q["kind"] == "card":
        out += f" When drawn: {_fe().signed(q['gain'])} ± {q['gain_se']:.1f} points in decks with one of them, against decks without."
    elif q["gain"] is not None:
        out += f" When drawn: {_fe().signed(q['gain'])} ± {q['gain_se']:.1f} points for {q['per']} {'more' if q['more'] else 'fewer'}."
    for x in play_limits.find(dict(rows=[r])):
        out += least(x, x["trait"] == q["trait"])
    for x in r["reasons"][1:]:
        few, many = ("without", "with") if x["kind"] == "card" else ("with few", "with many")
        out += f" Also: {x['label']} ({pc(x['played_few'])} {few}, {pc(x['played_many'])} {many})."
    return out


def when_lines(r: dict) -> list[dict]:
    """How often the card is played, by how many of what it goes with the deck has; one line for a card without a reason."""
    line = lambda label, n, v: dict(label=label, n=n, text=f"{100 * v:.0f}%", dots=[(100 * v, True, "main")], link=(0.0, 100 * v), tone="")  # noqa: E731
    if not r.get("reasons"):
        return [line("All decks", r["events"], r["played"])]
    c = r["reasons"][0]["curve"]
    return [line(f"{b['lo']} or more" if b is c[-1] and b["hi"] > b["lo"] else str(b["lo"]) if b["lo"] == b["hi"] else f"{b['lo']} to {b['hi']}", b["n"], b["played"]) for b in c]


class WhenHoverCard(CardHoverCard):
    """Hover card of a "When to play it" row: the card's image, its reasons and how often it is played by how many the deck has."""

    def __init__(self, info: dict, store: ImageStore, parent: QWidget | None = None):
        rs = info.get("reasons")
        foot = "Small number: decks. "
        if rs:
            what = ("copies of " if rs[0]["kind"] == "card" else "") + rs[0]["label"].removeprefix("few other ")
            foot = (f"First column: {what} in the deck" + (", counted by name, basic lands included. " if rs[0]["trait"] == "kinds of land" else
                    ". " if rs[0]["kind"] == "card" else
                    ", without the card itself (scaled to a deck of 23 spells). ") + foot)
        super().__init__(info, when_lines(info), dict(lo=0.0, hi=100.0, step=25.0, fmt=lambda v: f"{v:.0f}%", zero=False, title="how often it is played"),
                         when_summary(info), foot + "From all Draft and Sealed events of the set.", store, parent=parent)


# ------------------------------------------------------------------------------------------------------------------ Sealed vs Draft
COMPARE_FOOT = ("Separate Sealed and Draft games; values are adjusted for skill, play/draw and mulligans, in points against the same "
                "colors' average. Whiskers: ±1.96 standard errors. Certainty allows for hundreds of cards being compared.")


def compare_summary(r: dict, sealed: str = "Sealed", draft: str = "Draft") -> str:
    fe = _fe()
    cert = f"{100 * r['certainty']:.0f}"
    if r.get("clear"):
        better = sealed if r["likely"] >= 0 else draft
        return f"Likely better in {better} by {fe.signed(abs(r['likely']))} points ({cert}% certain)"
    return f"No clear difference between {sealed} and {draft} (certainty {cert}%)"


def compare_lines(r: dict, sealed: str, draft: str) -> list[dict]:
    sg = _fe().signed
    sem = semantic()
    sse, dse, lsd = r.get("sealed_se") or 0.0, r.get("draft_se") or 0.0, r.get("likely_sd") or 0.0
    return [
        dict(label=sealed, n=r["n_sealed"], text=f"{r['wr_sealed']:.1f}%  {sg(r['sealed'])}", color=sem["accent"],
             dots=[(r["sealed"], True, "main")], whisker=(r["sealed"] - 1.96 * sse, r["sealed"] + 1.96 * sse)),
        dict(label=draft, n=r["n_draft"], text=f"{r['wr_draft']:.1f}%  {sg(r['draft'])}", color=sem["warn"],
             dots=[(r["draft"], True, "main")], whisker=(r["draft"] - 1.96 * dse, r["draft"] + 1.96 * dse)),
        dict(label="Likely difference", n=None, text=sg(r["likely"]), bold=True,
             color=sem["good"] if r.get("clear") else _col(QPalette.ColorRole.WindowText), gap_before=True,
             dots=[(r["likely"], True, "main")], whisker=(r["likely"] - 1.96 * lsd, r["likely"] + 1.96 * lsd)),
    ]


def compare_axis(lines: list[dict]) -> dict:
    vals = [0.0] + [v for ln in lines for v in (ln.get("whisker") or ())] + [v for ln in lines for v, _b, _k in ln["dots"]]
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 2.0)
    step = nice_step(span)
    pad = 0.08 * span
    lo, hi = math.floor((lo - pad) / step) * step, math.ceil((hi + pad) / step) * step
    return dict(lo=lo, hi=hi, step=step, fmt=lambda v: _fe().signed(v, 1 if step < 1 else 0) if abs(v) > 1e-9 else "0", zero=True,
                title="points vs same-colors average")


class CompareHoverCard(CardHoverCard):
    """Hover card of a "Sealed vs Draft" row: the card's image, its Sealed and Draft values with ±1.96 standard error whiskers and the
    likely difference.  `info`: name, colors, set_code, sealed_label, draft_label; `rows`: [the compare row]."""

    def __init__(self, info: dict, rows: list[dict], store: ImageStore, parent: QWidget | None = None):
        r = rows[0]
        sealed, draft = info.get("sealed_label", "Sealed"), info.get("draft_label", "Draft")
        lines = compare_lines(r, sealed, draft)
        super().__init__(info, lines, compare_axis(lines), compare_summary(r, sealed, draft), COMPARE_FOOT, store, parent=parent)


# ------------------------------------------------------------------------------------------------------------------ hover on rows
class RowHover(QObject):
    """Shows `factory(row)` (a CardHoverCard, or None) when the mouse rests on a table row for `delay` ms; hides it on leave, scroll,
    click or when the table is refilled (`hide()`)."""

    def __init__(self, table: QTableWidget, factory: Callable[[int], QWidget | None], delay: int = HOVER_DELAY_MS):
        super().__init__(table)
        self.table = table
        self.factory = factory
        self.popup: QWidget | None = None
        self.row = -1
        self._pos = QCursor.pos()
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(delay)
        self.timer.timeout.connect(self._show)
        table.viewport().setMouseTracking(True)
        table.viewport().installEventFilter(self)
        table.verticalScrollBar().valueChanged.connect(lambda _v: self.hide())

    def hide(self) -> None:
        self.timer.stop()
        self.row = -1
        if self.popup is not None:
            self.popup.hide()
            self.popup.deleteLater()
            self.popup = None

    def _show(self) -> None:
        if self.row < 0:
            return
        if self.popup is not None:
            self.popup.deleteLater()
            self.popup = None
        w = self.factory(self.row)
        if w is None:
            return
        self.popup = w
        w.popup_at(self._pos)             # type: ignore[attr-defined]

    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:
        t = ev.type()
        if t == QEvent.Type.MouseMove:
            pos = ev.position().toPoint()
            row = self.table.rowAt(pos.y())
            self._pos = self.table.viewport().mapToGlobal(pos)
            if row != self.row:
                self.hide()
                if row >= 0:
                    self.row = row
                    self.timer.start()
        elif t in (QEvent.Type.Leave, QEvent.Type.Wheel, QEvent.Type.MouseButtonPress, QEvent.Type.Hide):
            self.hide()
        return False
