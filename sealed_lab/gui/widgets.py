"""Shared widgets, theme helpers and formatting helpers for the sealed_lab GUI."""
from __future__ import annotations

import functools
import json
import os
import queue
import threading
import weakref
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QIcon,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QHeaderView,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QSplitterHandle,
    QStyle,
    QStyleOptionComboBox,
    QStyleOptionToolButton,
    QStyleOptionViewItem,
    QStatusBar,
    QStyledItemDelegate,
    QStylePainter,
    QTableWidget,
    QToolButton,
    QToolTip,
    QTreeWidget,
    QVBoxLayout,
    QWidget,
)

# --------------------------------------------------------------------------- constants

# Shared spacing, padding and heading sizes (single source of truth across tabs)
UI_PAGE_MARGIN = 12          # outer page margin of every tab (px)
UI_SECTION_GAP = 8           # vertical gap between major sections/rows (px)
UI_CONTROL_GAP = 8           # horizontal gap between controls/buttons (px)
UI_HEADER_GAP = 10           # horizontal gap in tab headers (px)
UI_CARD_PAD_H = 10           # card frame horizontal padding (px)
UI_CARD_PAD_V = 8            # card frame vertical padding (px)
UI_TITLE_PT_DELTA = 3.0      # tab heading font size delta (+3 pt, bold)
UI_SUBHEAD_PT_DELTA = 1.0    # card / section heading font size delta (+1 pt, bold)
UI_SMALL_PT_DELTA = -1.0     # small note / badge font size delta (-1 pt)
SET_ICON_W = 24              # logical px width of every set symbol / fallback badge (fixed so nothing jumps)
SET_ICON_H = 18              # logical px height of every set symbol / fallback badge

RUN_RULES = {"bo1": (7, 3), "bo3": (4, 2), "dbo1": (7, 3), "dbo3": (4, 2)}  # mirrors config.RUN_RULES (wins, losses to end a run)
BASIC_NAMES = {"Plains", "Island", "Swamp", "Mountain", "Forest", "Wastes",
               "Snow-Covered Plains", "Snow-Covered Island", "Snow-Covered Swamp",
               "Snow-Covered Mountain", "Snow-Covered Forest"}
COLOR_NAMES = {"W": "White", "U": "Blue", "B": "Black", "R": "Red", "G": "Green"}
MTG_COLORS = {"W": "#f1ead0", "U": "#4a90d9", "B": "#5b5160", "R": "#d9573f", "G": "#3f9d62"}

ARENA_PLACEHOLDER = (
    "Paste an Arena export here, e.g.\n\n"
    "Deck\n"
    "1 Shock (M21) 159\n"
    "2 Llanowar Elves (M19) 314\n"
    "4 Forest\n\n"
    "Sideboard\n"
    "1 Giant Growth\n\n"
    "(Plain \"2 Card Name\" lines work too.)"
)


def run_rule_text(fmt: str) -> str:
    wins, losses = RUN_RULES.get(fmt, (7, 3))
    name = {"dbo1": "Draft Bo1", "dbo3": "Draft Bo3"}.get(fmt) or fmt.capitalize()
    return f"{name}: run ends at {wins} wins or {losses} losses"


# --------------------------------------------------------------------------- settings

def new_settings() -> QSettings:
    """App preferences. SEALED_LAB_SETTINGS (a file path) keeps them in an .ini file instead of the Windows registry:
    tests use it, because QSettings.setPath() has no effect on the registry-backed native format on Windows."""
    ini = os.environ.get("SEALED_LAB_SETTINGS")
    if ini:
        return QSettings(ini, QSettings.Format.IniFormat)
    return QSettings("sealed_lab", "sealed_lab")


class SplitHandle(QSplitterHandle):
    """A splitter handle that is easy to find: a thin line with a short grip mark in the middle, accent colored under the pointer.
    A double click asks its splitter to go back to its default sizes."""

    GRIP_LEN = 28

    def __init__(self, orientation, parent):
        super().__init__(orientation, parent)
        self.setToolTip("Drag to resize; double-click to reset")
        self._hot = False

    def enterEvent(self, event) -> None:
        self._hot = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hot = False
        self.update()
        super().leaveEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        sp = self.splitter()
        if event.button() == Qt.MouseButton.LeftButton and isinstance(sp, Splitter):
            sp.resetRequested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event) -> None:
        pal = self.palette()
        accent = semantic()["accent"]
        ink = QColor(pal.color(QPalette.ColorRole.WindowText))             # dark on the light window, light on the dark one
        line = QColor(accent) if self._hot else QColor(ink)
        line.setAlpha(255 if self._hot else 55)
        grip = QColor(accent) if self._hot else QColor(ink)
        grip.setAlpha(255 if self._hot else 150)
        p = QPainter(self)
        horiz = self.orientation() == Qt.Orientation.Horizontal        # a horizontal splitter has vertical handles
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), Qt.GlobalColor.transparent)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(line)
        if horiz:
            p.drawRect(QRectF(w / 2 - 0.5, 0, 1, h))
        else:
            p.drawRect(QRectF(0, h / 2 - 0.5, w, 1))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(grip)
        n, gap, r = 3, 5.0, 1.5                                          # three dots
        for i in range(n):
            off = (i - (n - 1) / 2) * gap
            if horiz:
                c = QPointF(w / 2, h / 2 + off)
            else:
                c = QPointF(w / 2 + off, h / 2)
            p.setBrush(self.palette().color(QPalette.ColorRole.Window))
            p.drawEllipse(c, r + 1.5, r + 1.5)                          # a halo, so the line does not run through the dots
            p.setBrush(grip)
            p.drawEllipse(c, r, r)


class Splitter(QSplitter):
    """QSplitter with the app's handle (grip mark, tooltip, double click to reset); see `remember_splitter`."""

    resetRequested = Signal()

    def setSizes(self, sizes) -> None:
        self._asked_sizes = [int(x) for x in sizes]             # what the code asked for: `remember_splitter` keeps these as the defaults
        super().setSizes(sizes)

    def createHandle(self) -> QSplitterHandle:
        return SplitHandle(self.orientation(), self)


def _split_axis(split) -> int:
    return 0 if split.orientation() == Qt.Orientation.Horizontal else 1


def _split_total(split) -> int:
    return split.width() if split.orientation() == Qt.Orientation.Horizontal else split.height()


def _split_broken(split) -> bool:
    """True when a shown pane that cannot be collapsed has no room (a saved state from another window size or an older layout)."""
    if _split_total(split) <= 0:
        return False
    sizes = split.sizes()
    return any(sz <= 0 and not split.isCollapsible(i) and not split.widget(i).isHidden() for i, sz in enumerate(sizes))


def reset_splitter(split) -> None:
    """Back to the default sizes: those set before the saved state was restored, scaled to the splitter's current size.
    Panes listed in `fixed` (index: pixels) get exactly those pixels back; the others share what is left in their default ratio."""
    d = getattr(split, "_default_sizes", None)
    if not d:
        return
    fixed = getattr(split, "_fixed_sizes", {})
    idx = [i for i in range(split.count()) if not split.widget(i).isHidden()]
    total = _split_total(split) - split.handleWidth() * max(len(idx) - 1, 0)
    if total <= 0:
        total = sum(d[i] for i in idx if i < len(d))
    free = [i for i in idx if i not in fixed]
    left = total - sum(fixed[i] for i in idx if i in fixed)
    weight = sum(max(d[i], 1) if i < len(d) else 1 for i in free) or 1
    if free and left < 40 * len(free):                              # not enough room for the fixed panes: shrink them, keep the rest usable
        scale = max(total - 40 * len(free), 0) / max(sum(fixed[i] for i in idx if i in fixed), 1)
        fixed = {i: int(v * scale) for i, v in fixed.items()}
        left = total - sum(fixed[i] for i in idx if i in fixed)
    sizes = [0] * split.count()
    for i in idx:
        if i in fixed:
            sizes[i] = max(fixed[i], 1)
        else:
            sizes[i] = max(int(left * (max(d[i], 1) if i < len(d) else 1) / weight), 1)
    split.setSizes(sizes)


def remember_splitter(split, key: str, fixed: dict[int, int] | None = None, on_reset=None) -> None:
    """Restore a QSplitter's sizes from QSettings and save them whenever the user drags a handle.

    Call it after the panes are added and their default sizes set.  Double-clicking a handle returns to those defaults (and saves
    them); `fixed` maps pane indexes to a pixel size that the reset gives them exactly; `on_reset`, if given, does the resetting itself.  A restored state that leaves a pane that cannot be collapsed at size 0 is dropped for the defaults."""
    asked = getattr(split, "_asked_sizes", None)
    split._default_sizes = list(asked) if asked and len(asked) == split.count() else list(split.sizes())   # (an unshown splitter's sizes() are not what was set)
    split._fixed_sizes = dict(fixed or {})
    st = new_settings().value(f"split/{key}")
    if st is not None:
        try:
            split.restoreState(st)
        except TypeError:
            pass
    save = lambda *_a: new_settings().setValue(f"split/{key}", split.saveState())  # noqa: E731

    def reset() -> None:
        (on_reset or (lambda: reset_splitter(split)))()
        save()

    class _Watch(QObject):
        def eventFilter(self, obj, ev):
            if ev.type() in (QEvent.Type.Show, QEvent.Type.Resize) and _split_broken(split):
                reset_splitter(split)
            return False

    split._split_watch = _Watch(split)
    split.installEventFilter(split._split_watch)
    split.splitterMoved.connect(save)
    if isinstance(split, Splitter):
        split.resetRequested.connect(reset)


# --------------------------------------------------------------------------- theme

def is_dark(pal: QPalette | None = None) -> bool:
    pal = pal or QApplication.palette()
    return pal.color(QPalette.ColorRole.Window).lightness() < 128


def semantic() -> dict[str, QColor]:
    """Theme-aware semantic colors (good / bad / warn / accent / muted)."""
    if is_dark():
        return {"good": QColor("#56d08f"), "bad": QColor("#ff7f78"), "warn": QColor("#e6b94d"),
                "accent": QColor("#5aa9ff")}
    return {"good": QColor("#1a7f4b"), "bad": QColor("#c62828"), "warn": QColor("#a35f00"),
            "accent": QColor("#1f6feb")}


def _dark_palette() -> QPalette:
    p = QPalette()
    c = QColor
    p.setColor(QPalette.Window, c(37, 38, 41))
    p.setColor(QPalette.WindowText, c(228, 230, 233))
    p.setColor(QPalette.Base, c(28, 29, 32))
    p.setColor(QPalette.AlternateBase, c(46, 48, 52))
    p.setColor(QPalette.ToolTipBase, c(46, 48, 52))
    p.setColor(QPalette.ToolTipText, c(228, 230, 233))
    p.setColor(QPalette.Text, c(228, 230, 233))
    p.setColor(QPalette.PlaceholderText, c(140, 144, 150))
    p.setColor(QPalette.Button, c(52, 54, 59))
    p.setColor(QPalette.ButtonText, c(228, 230, 233))
    p.setColor(QPalette.BrightText, c(255, 90, 90))
    p.setColor(QPalette.Link, c(90, 169, 255))
    p.setColor(QPalette.Highlight, c(48, 108, 196))
    p.setColor(QPalette.HighlightedText, c(255, 255, 255))
    p.setColor(QPalette.Light, c(70, 72, 78))
    p.setColor(QPalette.Midlight, c(60, 62, 67))
    p.setColor(QPalette.Mid, c(96, 100, 109))             # outlines of badges / chips / axes: visible on the dark window (it was nearly the window color)
    p.setColor(QPalette.Dark, c(20, 21, 23))
    p.setColor(QPalette.Shadow, c(10, 10, 11))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, c(120, 123, 128))
    return p


ACCENT = "#2f6fd6"            # primary buttons, the selected tab, focus rings (white text on it: contrast 4.9)

# Color tokens of the two looks; everything neutral that is not here comes from the palette.
_TOKENS = {
    False: dict(accent=ACCENT, accent_hover="#3d7fe8", accent_press="#2559ad", accent_text="#1b5bc4",
                accent_tint="rgba(47,111,214,0.10)", border="#b9c0cb", border_soft="#d3d8e0", btn="#f6f7f9", btn_hover="#e9eef9",
                btn_press="#dbe4f6", hover="#e9eef9", scroll="#b4bbc7", scroll_hover="#8f98a8", tab_idle="#40474f", btn_off="#e4e7ec", off_text="#848c98",
                ind_border="#7b8594", ind_fill="#ffffff", ind_off="#c9ced6"),
    True: dict(accent=ACCENT, accent_hover="#3d7fe8", accent_press="#2559ad", accent_text="#7db3ff",
               accent_tint="rgba(90,169,255,0.14)", border="#5a5e66", border_soft="#44474e", btn="#3a3c42", btn_hover="#454a57",
               btn_press="#343b4d", hover="#3b4254", scroll="#5d616b", scroll_hover="#838895", tab_idle="#c3c7ce", btn_off="#2c2e33", off_text="#8b909a",
               ind_border="#959ba6", ind_fill="#1c1d20", ind_off="#55595f"),
}


def _chevron(color: str) -> str:
    """Path of a small down-chevron PNG in `color` (style sheets can only point to files); written once into the temp folder.
    "" when it cannot be made: the combo boxes then keep the style's own arrow."""
    import tempfile

    try:
        d = Path(tempfile.gettempdir()) / "sealed_lab_qss"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"chevron_{color.lstrip('#')}.png"
        if not f.exists():
            pm = QPixmap(48, 48)
            pm.fill(Qt.GlobalColor.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            pen = QPen(QColor(color), 5.0)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.drawPolyline([QPointF(10, 17), QPointF(24, 31), QPointF(38, 17)])
            p.end()
            if not pm.save(str(f), "PNG"):
                return ""
        return f.as_posix()
    except Exception:  # noqa: BLE001 - cosmetic
        return ""


def _indicator_images(t: dict) -> dict[str, str]:
    """Paths of the check box / radio button indicator PNGs for the color tokens `t` (written once into the temp folder).  Qt's own
    indicators vanish on the dark window (their outline is darker than it); these have a clear outline in both looks.  {} when they
    cannot be made: the controls then keep the style's own look."""
    import tempfile

    try:
        d = Path(tempfile.gettempdir()) / "sealed_lab_qss"
        d.mkdir(parents=True, exist_ok=True)
        key = f"{t['ind_border'].lstrip('#')}_{t['ind_fill'].lstrip('#')}_{t['accent'].lstrip('#')}"
        names = {}

        def make(kind: str, state: str) -> str:
            f = d / f"ind_{kind}_{state}_{key}.png"
            names[f"{kind}_{state}"] = f.as_posix()
            if f.exists():
                return f.as_posix()
            pm = QPixmap(64, 64)
            pm.fill(Qt.GlobalColor.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            on = state.startswith("on")
            off = state.endswith("off")
            edge = QColor(t["ind_off"] if off else (t["accent"] if on or state == "hover" else t["ind_border"]))
            fill = QColor(t["ind_fill"])
            if on and kind == "check":
                fill = QColor(t["accent"])
            p.setPen(QPen(edge, 5.0))
            p.setBrush(QBrush(fill))
            r = QRectF(4, 4, 56, 56)
            if kind == "radio":
                p.drawEllipse(r)
                if on:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QBrush(QColor(t["accent"])))
                    p.drawEllipse(QRectF(19, 19, 26, 26))
            else:
                p.drawRoundedRect(r, 10, 10)
                if on:
                    pen = QPen(QColor("white"), 7.0)
                    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                    p.setPen(pen)
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawPolyline([QPointF(16, 33), QPointF(27, 44), QPointF(48, 20)])
            p.end()
            if not pm.save(str(f), "PNG"):
                raise OSError(str(f))
            return f.as_posix()

        for kind in ("check", "radio"):
            for state in ("off", "hover", "on", "off_off", "on_off"):
                make(kind, state)
        return names
    except Exception:  # noqa: BLE001 - cosmetic
        return {}


def app_qss(dark: bool) -> str:
    """The application style sheet, for the light or the dark palette: one accent color (primary buttons, the selected tab, focus),
    larger main tabs, rounded panels and fields, clear hover / focus states, slim scroll bars.  Sizes are in em (they follow the font);
    no rule sets a text color on labels, so the palette-based greys and the green / red of the values are untouched."""
    t = _TOKENS[dark]
    chev = _chevron("#c3c7ce" if dark else "#40474f")
    combo_arrow = (f"QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: 1.6em; border: 0; }} "
                   f"QComboBox::down-arrow {{ image: url({chev}); width: 0.8em; height: 0.8em; }}") if chev else ""
    im = _indicator_images(t)
    indicators = "".join(
        f"Q{cls}::indicator {{ width: 1.05em; height: 1.05em; image: url({im[kind + '_off']}); }} "
        f"Q{cls}::indicator:hover {{ image: url({im[kind + '_hover']}); }} "
        f"Q{cls}::indicator:checked {{ image: url({im[kind + '_on']}); }} "
        f"Q{cls}::indicator:disabled {{ image: url({im[kind + '_off_off']}); }} "
        f"Q{cls}::indicator:checked:disabled {{ image: url({im[kind + '_on_off']}); }} "
        for cls, kind in (("CheckBox", "check"), ("RadioButton", "radio"))) if im else ""
    return f"""
/* ---- buttons */
QPushButton {{ background-color: {t['btn']}; border: 1px solid {t['border']}; border-radius: 0.4em; padding: 0.3em 0.9em; }}
QPushButton:hover {{ background-color: {t['btn_hover']}; border-color: {t['accent']}; }}
QPushButton:pressed {{ background-color: {t['btn_press']}; }}
QPushButton:focus {{ border: 1px solid {t['accent']}; }}
QPushButton:checked {{ background-color: {t['accent_tint']}; border-color: {t['accent']}; }}
QPushButton:disabled {{ background-color: transparent; border-color: {t['border_soft']}; }}
QPushButton#primary {{ background-color: {t['accent']}; color: white; border: 1px solid {t['accent_press']};
    padding: 0.4em 1.5em; font-weight: 600; }}
QPushButton#primary:hover {{ background-color: {t['accent_hover']}; }}
QPushButton#primary:pressed {{ background-color: {t['accent_press']}; }}
QPushButton#primary:focus {{ border: 2px solid {t['accent_text']}; }}
QPushButton#primary:disabled {{ background-color: {t['btn_off']}; color: {t['off_text']}; border: 1px solid {t['border_soft']}; }}
QToolButton {{ border: 1px solid {t['border_soft']}; border-radius: 0.3em; padding: 0 2px; }}
QToolButton:disabled {{ border-color: transparent; }}
QToolButton:hover {{ background-color: {t['hover']}; border-color: {t['border']}; }}
QToolButton:pressed, QToolButton:checked {{ background-color: {t['btn_press']}; }}
QToolButton:focus {{ border-color: {t['accent']}; }}
QWidget#modeSwitch QToolButton {{ background-color: {t['btn']}; border: 1px solid {t['border']}; padding: 0.3em 1.1em; font-weight: 600;
    color: {t['tab_idle']}; }}
QWidget#boSwitch QToolButton {{ background-color: {t['btn']}; border: 1px solid {t['border']}; padding: 0.3em 0.8em; font-weight: 600;
    color: {t['tab_idle']}; }}
QWidget#modeSwitch QToolButton:hover, QWidget#boSwitch QToolButton:hover {{ background-color: {t['btn_hover']}; border-color: {t['accent']}; }}
QWidget#modeSwitch QToolButton[segment="left"], QWidget#boSwitch QToolButton[segment="left"] {{ border-top-right-radius: 0; border-bottom-right-radius: 0; border-top-left-radius: 0.4em; border-bottom-left-radius: 0.4em; }}
QWidget#modeSwitch QToolButton[segment="right"], QWidget#boSwitch QToolButton[segment="right"] {{ border-top-left-radius: 0; border-bottom-left-radius: 0; border-top-right-radius: 0.4em; border-bottom-right-radius: 0.4em; border-left: 0; }}
QWidget#modeSwitch QToolButton:checked, QWidget#boSwitch QToolButton:checked {{ background-color: {t['accent']}; color: white; border-color: {t['accent_press']}; }}
QLabel#modeBadge {{ background-color: {t['accent_tint']}; color: {t['accent_text']}; border: 1px solid {t['accent']}; border-radius: 0.6em;
    padding: 0.1em 0.7em; font-weight: 600; }}
QToolButton#pileSort {{ padding: 0.15em 1.9em 0.15em 0.55em; }}        /* the Deck Builder's Sort buttons: room for the menu arrow */
QToolButton#pileSort::menu-button {{ width: 1.4em; border-left: 1px solid {t['border_soft']}; }}
QToolButton#themeSwitch {{ border-color: transparent; padding: 0.15em 0.45em; margin-right: 6px; }}
QToolButton#foldWeak:checked,QToolButton#foldWeak:pressed {{ background-color: transparent; }}        /* a text link that folds rows, not a pressed button */

/* ---- tabs: the main ones large, the nested ones lighter; the selected one carries the accent */
QTabWidget::pane {{ border: 0; border-top: 1px solid {t['border_soft']}; }}
QTabBar::tab {{ padding: 0.4em 1em; margin: 0 2px 0 0; border: 0; border-bottom: 2px solid transparent; color: {t['tab_idle']}; }}
QTabBar::tab:hover {{ background-color: {t['hover']}; }}
QTabBar::tab:selected {{ color: {t['accent_text']}; border-bottom: 2px solid {t['accent']}; }}
QTabWidget#mainTabs > QStackedWidget {{ border: 0; border-top: 1px solid {t['border_soft']}; }}
QTabWidget#mainTabs::pane {{ top: -1px; }}
QTabWidget#mainTabs > QTabBar::tab {{ padding: 0.65em 1.2em; font-size: 1.12em; border-bottom: 3px solid transparent; }}
QTabWidget#mainTabs > QTabBar::tab:selected {{ border-bottom: 3px solid {t['accent']}; }}

/* ---- fields */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{ border: 1px solid {t['border']}; border-radius: 0.35em;
    padding: 0.15em 0.4em; }}
QPlainTextEdit, QTextEdit {{ padding: 0.3em; }}
QComboBox {{ padding: 0.15em 0.1em 0.15em 0.4em; }}
{combo_arrow}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{ border-color: {t['accent']}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus, QTextEdit:focus {{ border: 1px solid {t['accent']}; }}
QCheckBox:focus, QRadioButton:focus {{ color: {t['accent_text']}; }}
QCheckBox, QRadioButton {{ spacing: 0.45em; }}
{indicators}
QProgressBar#busyBar {{ border: 1px solid {t['ind_border']}; border-radius: 0.3em; background-color: palette(base); text-align: center; }}
QProgressBar#busyBar::chunk {{ background-color: {t['accent']}; border-radius: 0.2em; }}

/* ---- panels and lists */
QFrame[card="true"] {{ border: 1px solid {t['border_soft']}; border-radius: 0.5em; }}
QFrame[card="true"][flash="true"] {{ border: 2px solid {t['accent']}; background-color: {t['accent_tint']}; }}
QListWidget#reportNav {{ background: transparent; border: 0; outline: 0; }}
QListWidget#reportNav::item {{ padding: 0.3em 0.6em; border-radius: 0.4em; }}
QListWidget#reportNav::item:hover {{ background-color: {t['hover']}; }}
QListWidget#reportNav::item:selected {{ background-color: {t['accent_tint']}; color: {t['accent_text']}; font-weight: 600; }}
QFrame#datasetPanel {{ margin: 8px 12px 4px 12px; }}
QFrame#datasetPanel QTreeWidget::item {{ min-height: 1.7em; }}
QFrame#watchBanner {{ background-color: {t['accent_tint']}; border: 1px solid {t['accent']}; border-radius: 0.5em; }}
QFrame#poolStrip {{ background-color: {t['accent_tint']}; border: 1px solid {t['border_soft']}; border-radius: 0.5em; }}
QFrame#floatingPreview {{ background-color: palette(window); border: 1px solid {t['accent']}; border-radius: 0.6em; }}
QGroupBox {{ border: 1px solid {t['border_soft']}; border-radius: 0.5em; margin-top: 1.1em; padding: 0.5em; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 0.8em; padding: 0 0.3em; font-weight: 600; }}
QTableView, QTreeView, QListView {{ border: 1px solid {t['border_soft']}; border-radius: 0.4em; selection-background-color: {t['accent']};
    selection-color: white; }}
QHeaderView::section {{ background-color: palette(window); border: 0; border-bottom: 1px solid {t['border']}; padding: 0.3em 0.4em;
    font-weight: 600; }}
QMenuBar::item:selected, QMenu::item:selected {{ background-color: {t['accent']}; color: white; }}
QToolTip {{ background-color: palette(tooltip-base); color: palette(tooltip-text); border: 1px solid {t['border']}; padding: 0.25em; }}

/* ---- slim scroll bars */
QScrollBar:vertical {{ background: transparent; width: 0.9em; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 0.9em; margin: 0; }}
QScrollBar::handle:vertical {{ background: {t['scroll']}; border-radius: 0.3em; min-height: 2em; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {t['scroll']}; border-radius: 0.3em; min-width: 2em; margin: 2px; }}
QScrollBar::handle:hover {{ background: {t['scroll_hover']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: 0; background: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

/* ---- splitter handles (a drag affordance) */
QSplitter::handle:horizontal {{ width: 9px; background: transparent; }}
QSplitter::handle:vertical {{ height: 9px; background: transparent; }}
"""


THEMES = ("auto", "light", "dark")                       # follow the system, day, night
KEY_THEME = "theme"
_theme: dict = dict(mode="auto", connected=False, busy=False)


def _light_palette(app: QApplication) -> QPalette:
    """The style's light palette. A system in dark mode can hand out a dark one: the neutral colors are then set here."""
    pal = app.style().standardPalette()
    if not is_dark(pal):
        return pal
    p = QPalette(QColor(239, 239, 239), QColor(239, 239, 239))
    for role, c in ((QPalette.WindowText, "#000000"), (QPalette.Text, "#000000"), (QPalette.ButtonText, "#000000"), (QPalette.Base, "#ffffff"),
                    (QPalette.AlternateBase, "#f7f7f7"), (QPalette.ToolTipBase, "#ffffdc"), (QPalette.ToolTipText, "#000000"),
                    (QPalette.Light, "#ffffff"), (QPalette.Midlight, "#cacaca"), (QPalette.Mid, "#b8b8b8"), (QPalette.Dark, "#9f9f9f")):
        p.setColor(role, QColor(c))
    p.setColor(QPalette.PlaceholderText, QColor(0, 0, 0, 128))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor("#bebebe"))
    return p


def saved_theme() -> str:
    """The look chosen in the View menu: "auto" (follow the system), "light" (day) or "dark" (night)."""
    m = str(new_settings().value(KEY_THEME, "auto") or "auto").lower()
    return m if m in THEMES else "auto"


def theme_mode() -> str:
    return _theme["mode"]


def apply_theme(app: QApplication, mode: str | None = None) -> None:
    """Fusion style with the light or the dark look: `mode` "light" / "dark" / "auto" (follow the system), else the environment
    variable SEALED_LAB_THEME, else the saved choice. May be called again at any time: open windows change with it."""
    mode = (mode or os.environ.get("SEALED_LAB_THEME") or saved_theme()).lower()
    _theme["mode"] = mode if mode in THEMES else "auto"
    if not app.property("labStyled"):                      # (once: setting a style again re-polishes every widget)
        app.setStyle("Fusion")
        app.setProperty("labStyled", True)
    hints = app.styleHints()
    if not _theme["connected"]:
        _theme["connected"] = True
        try:
            hints.colorSchemeChanged.connect(lambda *_a: _theme["mode"] == "auto" and _refresh_theme(app))
        except Exception:  # noqa: BLE001  # pragma: no cover - old Qt
            pass
    try:                                                   # the window frames and the system's own dialogs too
        hints.setColorScheme({"dark": Qt.ColorScheme.Dark, "light": Qt.ColorScheme.Light}.get(_theme["mode"], Qt.ColorScheme.Unknown))
    except Exception:  # noqa: BLE001  # pragma: no cover - Qt before 6.8
        pass
    _refresh_theme(app)


def _refresh_theme(app: QApplication) -> None:
    if _theme["busy"]:
        return
    _theme["busy"] = True
    try:
        mode = _theme["mode"]
        dark = mode == "dark" or (mode == "auto" and app.styleHints().colorScheme() == Qt.ColorScheme.Dark)
        before = _look_colors()
        pal = _dark_palette() if dark else _light_palette(app)
        pal.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))          # selection = the accent color, in both looks
        pal.setColor(QPalette.ColorRole.HighlightedText, QColor("white"))
        link = QColor("#7fb2ff") if dark else QColor(ACCENT)          # rich-text links (the 17Lands credit) readable in both looks
        pal.setColor(QPalette.ColorRole.Link, link)
        pal.setColor(QPalette.ColorRole.LinkVisited, link)
        # Clear the style sheet first: from one full sheet straight to the other, Qt re-styles every widget far more slowly
        # (measured with all tabs open, 4,243 widgets: 2.3 s, against 0.35 s to clear + 0.35 s to apply).  Nothing is drawn in between.
        app.setStyleSheet("")
        app.setPalette(pal)
        app.setStyleSheet(app_qss(dark))
        retint(app.allWidgets(), before, _look_colors())
        _refresh_theme_aware_widgets(app)
    finally:
        _theme["busy"] = False


def _refresh_theme_aware_widgets(app: QApplication) -> None:
    """Re-tint set symbols/badges and result pills whenever the Day/Night look changes."""
    for st in list(SetInfoStore._instances.values()):
        try:
            st.clear_pixmap_cache()
        except Exception:  # noqa: BLE001
            pass
    for w in app.allWidgets():
        try:
            fn = getattr(w, "_on_theme_changed", None)
            if callable(fn):
                fn()
        except RuntimeError:
            continue


def _look_colors() -> list[QColor]:
    """The colors of the present look that texts, style sheets and table cells are given when they are filled."""
    pal = QApplication.palette()
    return [*semantic().values(), *(pal.color(r) for r in (QPalette.ColorRole.WindowText, QPalette.ColorRole.PlaceholderText, QPalette.ColorRole.Mid))]


def retint(widgets, old: list[QColor], new: list[QColor]) -> int:
    """Swap the colors of one look (`old`) for those of the other (`new`) wherever a widget keeps them: rich text, tool tips, style
    sheets, own palettes, table and tree cells. Everything painted from the palette follows by itself. Returns the changes made."""
    import re

    by_name: dict[str, str] = {}
    by_rgb: dict[tuple, QColor] = {}
    exact: dict[tuple, QColor] = {}
    for a, b in zip(old, new):
        by_name.setdefault(a.name().lower(), b.name())
        by_rgb.setdefault(a.getRgb()[:3], b)
        exact.setdefault(a.getRgb(), b)                    # (text and muted text can differ only in their opacity)
    if all(k == v for k, v in by_name.items()):
        return 0
    pat = re.compile("|".join([re.escape(k) for k in by_name]
                              + [rf"(?<=\(){r}\s*,\s*{g}\s*,\s*{b}(?=\s*[,)])" for r, g, b in by_rgb]), re.IGNORECASE)

    def one(m) -> str:
        t = m.group(0)
        if t.startswith("#"):
            return by_name[t.lower()]
        c = by_rgb[tuple(int(x) for x in t.split(","))]
        return f"{c.red()},{c.green()},{c.blue()}"

    n = 0

    def swap(text: str, put) -> None:
        nonlocal n
        t = pat.sub(one, text) if text else text
        if t != text:
            put(t)
            n += 1

    def brush(get, put) -> None:
        nonlocal n
        b = get()
        if b.style() != Qt.BrushStyle.NoBrush and b.color().getRgb()[:3] in by_rgb:
            c = exact.get(b.color().getRgb())
            if c is None:
                c = QColor(by_rgb[b.color().getRgb()[:3]])
                c.setAlpha(b.color().alpha())
            put(QBrush(c, b.style()))
            n += 1

    roles = (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText)
    for w in widgets:
        try:
            swap(w.styleSheet(), w.setStyleSheet)
            swap(w.toolTip(), w.setToolTip)
            if isinstance(w, QLabel):
                t = w.text()
                swap(t, w.setText)
                if "<a " in t and w.text() == t:           # links take the palette's color when the text is set
                    w.setText("")
                    w.setText(t)
            if w.testAttribute(Qt.WidgetAttribute.WA_SetPalette):
                pal = w.palette()
                hit = False
                for r in roles:
                    c = pal.color(r)
                    if pal.isBrushSet(QPalette.ColorGroup.Active, r) and c.getRgb()[:3] in by_rgb:
                        pal.setColor(r, exact.get(c.getRgb()) or by_rgb[c.getRgb()[:3]])
                        hit = True
                if hit:
                    w.setPalette(pal)
                    n += 1
            if isinstance(w, QTableWidget):
                for r in range(w.rowCount()):
                    for c in range(w.columnCount()):
                        it = w.item(r, c)
                        if it is not None:
                            brush(it.foreground, it.setForeground)
                            swap(it.toolTip(), it.setToolTip)
            elif isinstance(w, QTreeWidget):
                stack = [w.topLevelItem(i) for i in range(w.topLevelItemCount())]
                while stack:
                    it = stack.pop()
                    stack += [it.child(i) for i in range(it.childCount())]
                    for c in range(w.columnCount()):
                        brush(lambda it=it, c=c: it.foreground(c), lambda b, it=it, c=c: it.setForeground(c, b))
                        swap(it.toolTip(c), lambda t, it=it, c=c: it.setToolTip(c, t))
        except RuntimeError:                               # the widget is being deleted
            continue
    return n


def contrast_icon(color: QColor) -> QIcon:
    """The light / dark symbol: a ring with its right half filled, in `color` (the menu text's)."""
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(color, 5.0))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawEllipse(QPointF(32, 32), 24, 24)
    half = QPainterPath()
    half.moveTo(32, 8)
    half.arcTo(QRectF(8, 8, 48, 48), 90, -180)
    half.closeSubpath()
    p.fillPath(half, QBrush(color))
    p.end()
    return QIcon(pm)


def theme_icon(sun: bool, color: QColor) -> QIcon:
    """A small sun or moon in `color` (kept for callers outside the window; the window's button uses `contrast_icon`)."""
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    if sun:
        pen = QPen(color, 5.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.translate(32, 32)
        for _ in range(8):
            p.drawLine(QPointF(0, -21), QPointF(0, -28))
            p.rotate(45)
        p.setBrush(QBrush(color))
        p.drawEllipse(QPointF(0, 0), 10, 10)
    else:
        moon, bite = QPainterPath(), QPainterPath()
        moon.addEllipse(QPointF(30, 34), 24, 24)
        bite.addEllipse(QPointF(42, 25), 21, 21)
        p.fillPath(moon.subtracted(bite), QBrush(color))
    p.end()
    return QIcon(pm)


def mono_font(delta: float = 0.0) -> QFont:
    f = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    for fam in ("Cascadia Mono", "Consolas", "DejaVu Sans Mono", "Menlo"):
        if fam in QFontDatabase.families():
            f.setFamily(fam)
            break
    f.setStyleHint(QFont.StyleHint.Monospace)
    if delta:
        f.setPointSizeF(max(6.0, f.pointSizeF() + delta))
    return f


def sized_font(base: QFont, pt_delta: float = 0.0, bold: bool = False) -> QFont:
    f = QFont(base)
    f.setPointSizeF(max(6.0, base.pointSizeF() + pt_delta))
    f.setBold(bold)
    return f


def text_w(widget: QWidget, text: str, font: QFont | None = None) -> int:
    """Pixel width of `text` in the widget's (or the given) font: sizes of text containers come from here, never from constants."""
    return QFontMetrics(font or widget.font()).horizontalAdvance(text)


def row_height(font: QFont, min_px: int = 24) -> int:
    """Height of a table / list row: one line of `font` plus the style's padding (never below `min_px`)."""
    return max(min_px, QFontMetrics(font).lineSpacing() + 8)


def with_full_text(tip: str, text: str) -> str:
    """Tooltip that also shows `text` in full (for text that is elided): an existing tooltip keeps its content and gets the full
    text as a bold first paragraph; without a tooltip the text itself is the tooltip."""
    from html import escape

    if not tip:
        return text
    if text in tip or escape(text) in tip:
        return tip
    if tip.startswith("<html>") and "<td>" in tip:
        return tip.replace("<td>", f"<td><p style='margin:0 0 5px 0'><b>{escape(text)}</b></p>", 1)
    if "<" not in tip:
        return f"{text}\n{tip}"
    return f"<p style='margin:0 0 5px 0'><b>{escape(text)}</b></p>{tip}"


def elide_wrapped(fm: QFontMetrics, text: str, width: int, height: int) -> str:
    """`text` shortened with "…" so that it fits `width` x `height` when drawn word-wrapped (for text painted by hand)."""
    from PySide6.QtCore import QRect

    flags = int(Qt.TextFlag.TextWordWrap)

    def fits(t: str) -> bool:
        return fm.boundingRect(QRect(0, 0, max(width, 1), 100000), flags, t).height() <= height

    if fits(text):
        return text
    words = text.split()
    while len(words) > 1:
        words.pop()
        if fits(" ".join(words) + "…"):
            return " ".join(words) + "…"
    one = words[0] if words else ""
    while len(one) > 1 and not fits(one + "…"):
        one = one[:-1]
    return one + "…"


def muted(label: QLabel) -> QLabel:
    label.setForegroundRole(QPalette.ColorRole.PlaceholderText)
    return label


def primary_button(text: str) -> QPushButton:
    b = QPushButton(text)
    b.setObjectName("primary")
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


def apply_page_layout(lay: QVBoxLayout, *, margins: int = UI_PAGE_MARGIN, spacing: int = UI_SECTION_GAP) -> QVBoxLayout:
    """Apply the shared outer margin and vertical section spacing to a tab's root layout."""
    lay.setContentsMargins(margins, margins, margins, margins)
    lay.setSpacing(spacing)
    return lay


def heading_font(base: QFont, level: int = 1) -> QFont:
    """Shared heading typography: level 1 = tab title (+3 pt bold), level 2 = card/section heading (+1 pt bold)."""
    delta = UI_TITLE_PT_DELTA if level <= 1 else UI_SUBHEAD_PT_DELTA
    return sized_font(base, delta, bold=True)


def more_button(text: str = "More", parent: QWidget | None = None) -> tuple[QPushButton, QMenu]:
    """Secondary menu button for rare page actions (keyboard reachable, tooltips shown on every menu action)."""
    b = QPushButton(text, parent)
    b.setObjectName("moreButton")
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    menu = QMenu(b)
    menu.setToolTipsVisible(True)
    b.setMenu(menu)
    return b, menu


def help_button(tip: str, parent: QWidget | None = None) -> QToolButton:
    """Compact '?' button beside a heading for explanations moved out of inline grey notes."""
    b = QToolButton(parent)
    b.setObjectName("helpBtn")
    b.setText("?")
    b.setAutoRaise(True)
    b.setCursor(Qt.CursorShape.WhatsThisCursor)
    b.setToolTip(tip)
    b.clicked.connect(lambda: QToolTip.showText(b.mapToGlobal(QPoint(0, b.height())), b.toolTip(), b))
    return b


def empty_state(text: str = "", align: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignCenter) -> QLabel:
    """The one look of "nothing to show here" (no sets yet, no model, no events, no results): a muted, word-wrapped label, centred
    unless `align` says otherwise, with the object name "emptyState"."""
    lab = muted(QLabel(text))
    lab.setObjectName("emptyState")
    lab.setWordWrap(True)
    lab.setAlignment(align)
    lab.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
    return lab


class TabHeader(QWidget):
    """The header row every tab shares: a bold title (the size the Report and the Draft Assistant use), the tab's own controls
    (`add`), a stretch, a muted right-aligned status line (`set_status`, hidden while empty) and, last, widgets that belong at the right
    edge (`add_right`).  No margins of its own: the tab's layout (12 px) provides them."""

    SPACING = UI_HEADER_GAP

    def __init__(self, title: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("tabHeader")
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(self.SPACING)
        self.title = QLabel(title)
        self.title.setObjectName("tabTitle")
        self.title.setFont(heading_font(self.font(), 1))
        self.lay.addWidget(self.title)
        self.lay.addSpacing(4)
        self.lay.addStretch(1)
        self.status = muted(ElidedLabel(""))
        self.status.setObjectName("tabStatus")
        self.status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.status.setVisible(False)
        self.lay.addWidget(self.status)
        self._at = 2                                   # where the next control goes: after the title and its spacing, before the stretch
        self.setMinimumHeight(QPushButton("Ag").sizeHint().height())      # the row is as tall as a button, so every tab's title sits at the same height

    def add(self, w: QWidget, stretch: int = 0) -> QWidget:
        self.lay.insertWidget(self._at, w, stretch)
        self._at += 1
        return w

    def add_spacing(self, px: int) -> None:
        self.lay.insertSpacing(self._at, px)
        self._at += 1

    def add_right(self, w: QWidget) -> QWidget:
        self.lay.addWidget(w)
        return w

    def set_status(self, text: str) -> None:
        self.status.setText(text)
        self.status.setVisible(bool(text))


class ModeBadge(QLabel):
    """A small pill naming the window's mode ("Sealed" / "Draft"); coloured from the theme's accent tokens (the "modeBadge" style
    rule in the application style sheet), so it reads in light and dark."""

    def __init__(self, mode: str = "sealed", parent: QWidget | None = None):
        super().__init__("", parent)
        self.setObjectName("modeBadge")
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setToolTip("Sealed or Draft: what this part of the tab shows")
        self.set_mode(mode)

    def set_mode(self, mode: str) -> None:
        self._mode = "draft" if mode == "draft" else "sealed"
        self.setText("Draft" if self._mode == "draft" else "Sealed")
        self.setProperty("mode", self._mode)

    def mode(self) -> str:
        return self._mode


class ModeChoice(QComboBox):
    """The Sealed / Draft dropdown of a tab that shows one or the other (Report, Deck Builder, Format Discovery).  The choice is
    shared: picking Draft here shows Draft in the other tabs too, like the set and Bo1 / Bo3 at the top right."""
    chosen = Signal(str)                                        # "sealed" | "draft", only when the user picks

    def __init__(self, mode: str = "sealed", parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("modeChoice")
        self.addItem("Sealed", "sealed")
        self.addItem("Draft", "draft")
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setToolTip("Sealed or Draft: what this tab shows. The Report, Deck Builder and Format Discovery follow the same choice.")
        self.set_mode(mode)
        self.activated.connect(lambda _i: self.chosen.emit(self.mode()))

    def set_mode(self, mode: str) -> None:
        self.blockSignals(True)
        self.setCurrentIndex(1 if mode == "draft" else 0)
        self.blockSignals(False)

    def mode(self) -> str:
        return str(self.currentData() or "sealed")


class ElidedLabel(QLabel):
    """One-line label for text that may be longer than its room (paths, card names, messages): shows "…" where it does not fit
    and then offers the full text as tooltip (an existing tooltip is kept and gets the full text added).  Its minimum width is a
    few characters, so layouts and splitters can squeeze it without cutting anything silently."""

    elides = True

    def __init__(self, text: str = "", mode: Qt.TextElideMode = Qt.TextElideMode.ElideRight, parent: QWidget | None = None,
                 min_chars: int = 6):
        super().__init__(parent)
        self._full = ""
        self._mode = mode
        self._min_chars = min_chars
        self._base_tip = ""
        self._elided = False
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setText(text)

    def full_text(self) -> str:
        return self._full

    def is_elided(self) -> bool:
        return self._elided

    def setText(self, text: str) -> None:
        self._full = text
        super().setText(text)
        self.updateGeometry()
        self._sync()

    def setToolTip(self, tip: str) -> None:
        self._base_tip = tip
        self._sync()

    def minimumSizeHint(self) -> QSize:
        fm = self.fontMetrics()
        w = min(fm.horizontalAdvance(self._full), fm.horizontalAdvance("n" * self._min_chars) + fm.horizontalAdvance("…"))
        return QSize(w + 2 * self.frameWidth() + 2 * max(self.margin(), 0), super().minimumSizeHint().height())

    def _sync(self) -> None:
        w = self.contentsRect().width() - 2 * max(self.margin(), 0)
        self._elided = bool(self._full) and w > 0 and self.fontMetrics().horizontalAdvance(self._full) > w
        QLabel.setToolTip(self, with_full_text(self._base_tip, self._full) if self._elided else self._base_tip)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        self._sync()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        self.drawFrame(p)
        m = max(self.margin(), 0)
        r = self.contentsRect().adjusted(m, 0, -m, 0)
        p.setPen(self.palette().color(self.foregroundRole()))
        text = self.fontMetrics().elidedText(self._full, self._mode, r.width())
        align = self.alignment() | Qt.AlignmentFlag.AlignVCenter
        p.drawText(r, int(align), text)


class ElidedStatusBar(QStatusBar):
    """Status bar whose temporary message is elided with "…" when the window is too narrow for it (Qt would cut it off silently); the
    whole message is the bar's tooltip.  `currentMessage()` returns what is shown."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._full = ""
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.clearMessage)

    def full_message(self) -> str:
        return self._full

    def _room(self) -> int:
        taken = sum(w.width() + 8 for w in self.findChildren(QLabel) if w.isVisible() and w.parent() is self)
        return max(self.width() - taken - 24, 60)

    def showMessage(self, text: str, timeout: int = 0) -> None:
        self._full = text
        self._timer.stop()
        self._show_fitted()
        if timeout > 0:
            self._timer.start(timeout)

    def clearMessage(self) -> None:
        self._full = ""
        QStatusBar.setToolTip(self, "")
        super().clearMessage()

    def _show_fitted(self) -> None:
        fitted = QFontMetrics(self.font()).elidedText(self._full, Qt.TextElideMode.ElideRight, self._room())
        super().showMessage(fitted)
        QStatusBar.setToolTip(self, self._full if fitted != self._full else "")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._full:
            self._show_fitted()

    def clipped_texts(self) -> list[tuple[str, float, float]]:
        shown = self.currentMessage()
        if self._full and shown != self._full and self._full not in self.toolTip():
            return [(self._full, float(QFontMetrics(self.font()).horizontalAdvance(self._full)), float(self._room()))]
        return []


class FlowLayout(QLayout):
    """Left-to-right layout that starts a new row when the widgets do not fit the width (a row of buttons in a narrow panel wraps
    instead of forcing the panel wider).  Honours height-for-width, so it works inside scroll areas and boxes."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 6, clamp: bool = False):
        super().__init__(parent)
        self._items: list = []
        self._spacing = spacing
        self._clamp = clamp                  # True: a widget wider than the row is squeezed to the row (an elided label) instead of sticking out
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, apply=True)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        w = h = 0
        for it in self._items:
            s = it.minimumSize()
            w, h = max(w, s.width()), max(h, s.height())
        m = self.contentsMargins()
        return QSize(w + m.left() + m.right(), h + m.top() + m.bottom())

    def _do_layout(self, rect: QRect, apply: bool) -> int:
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, row_h = r.x(), r.y(), 0
        for it in self._items:
            if it.isEmpty():
                continue
            s = it.sizeHint()
            if self._clamp and r.width() > 0 and s.width() > r.width():
                s = QSize(r.width(), s.height())
            if it.hasHeightForWidth():                 # wrapped text may need more lines at this width than its size hint says
                s = QSize(s.width(), max(s.height(), it.heightForWidth(s.width())))
            if x > r.x() and x + s.width() > r.right() + 1:
                x, y, row_h = r.x(), y + row_h + self._spacing, 0
            if apply:
                it.setGeometry(QRect(QPoint(x, y), s))
            x += s.width() + self._spacing
            row_h = max(row_h, s.height())
        return y + row_h - rect.y() + m.bottom()


class HeaderLayout(QLayout):
    """A title and the widget that belongs beside it (basic-land steppers ...): on one row, the extra widget at the right, while the
    width allows; on two rows (the extra widget under the title) when it does not.  The title is never squeezed to make room.

    Unlike a flow layout it has a plain minimum height - the one of the mode the current width calls for - so a splitter that sizes
    the box from `minimumSizeHint` reserves exactly what is needed."""

    def __init__(self, parent: QWidget | None = None, gap: int = 12):
        super().__init__(parent)
        self._items: list = []
        self._gap = gap
        self._stacked = False
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def _parts(self):
        t = self._items[0]
        e = self._items[1] if len(self._items) > 1 else None
        return t, e

    def _height(self, stacked: bool) -> int:
        t, e = self._parts()
        th = t.sizeHint().height()
        eh = e.sizeHint().height() if e is not None else 0
        return th + self._gap // 2 + eh if (stacked and e is not None) else max(th, eh)

    def sizeHint(self) -> QSize:
        if not self._items:
            return QSize(0, 0)
        t, e = self._parts()
        w = t.sizeHint().width() + (self._gap + e.sizeHint().width() if e is not None else 0)
        m = self.contentsMargins()
        return QSize(w + m.left() + m.right(), self._height(self._stacked) + m.top() + m.bottom())

    def minimumSize(self) -> QSize:
        if not self._items:
            return QSize(0, 0)
        t, e = self._parts()
        w = max(t.sizeHint().width(), e.minimumSize().width() if e is not None else 0)
        m = self.contentsMargins()
        return QSize(w + m.left() + m.right(), self._height(self._stacked) + m.top() + m.bottom())

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        if not self._items:
            return
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        t, e = self._parts()
        tw, th = t.sizeHint().width(), t.sizeHint().height()
        ew, eh = (e.sizeHint().width(), e.sizeHint().height()) if e is not None else (0, 0)
        stacked = e is not None and tw + self._gap + ew > r.width()
        if stacked != self._stacked:
            self._stacked = stacked
            self.invalidate()                      # the parent asks for the new minimum height
        if e is None or not stacked:
            h = max(th, eh)
            t.setGeometry(QRect(r.x(), r.y() + (h - th) // 2, min(tw, r.width()), th))
            if e is not None:
                e.setGeometry(QRect(r.right() + 1 - ew, r.y() + (h - eh) // 2, ew, eh))
        else:
            t.setGeometry(QRect(r.x(), r.y(), min(tw, r.width()), th))
            e.setGeometry(QRect(r.x(), r.y() + th + self._gap // 2, min(ew, r.width()), eh))


class ElidedToolButton(QToolButton):
    """Tool button (the header of a Collapsible section) whose text is elided with "…" when the button is narrower than the text; the
    full text is added to the tooltip.  It can shrink to a few characters, so a long title never widens the panel it sits in."""

    elides = True

    def __init__(self, parent: QWidget | None = None, min_chars: int = 10):
        super().__init__(parent)
        self._base_tip = ""
        self._min_chars = min_chars
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)      # (Minimum would forbid shrinking below the full text)

    def _chrome(self) -> int:
        """Width of everything but the text (arrow / icon, margins)."""
        return max(super().sizeHint().width() - self.fontMetrics().horizontalAdvance(self.text()), 0)

    def full_text(self) -> str:
        return self.text()

    def is_elided(self) -> bool:
        return self.fontMetrics().horizontalAdvance(self.text()) > self.width() - self._chrome()

    def setText(self, text: str) -> None:
        super().setText(text)
        self.updateGeometry()
        self._sync()

    def setToolTip(self, tip: str) -> None:
        self._base_tip = tip
        self._sync()

    def _sync(self) -> None:
        QToolButton.setToolTip(self, with_full_text(self._base_tip, self.text()) if self.is_elided() else self._base_tip)

    def minimumSizeHint(self) -> QSize:
        fm = self.fontMetrics()
        w = min(fm.horizontalAdvance(self.text()), fm.horizontalAdvance("n" * self._min_chars) + fm.horizontalAdvance("…"))
        return QSize(self._chrome() + w, super().minimumSizeHint().height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync()

    def paintEvent(self, event) -> None:
        p = QStylePainter(self)
        opt = QStyleOptionToolButton()
        self.initStyleOption(opt)
        room = max(self.width() - self._chrome(), 8)
        opt.text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, room)
        p.drawComplexControl(QStyle.ComplexControl.CC_ToolButton, opt)


class ElidedCombo(QComboBox):
    """Combo box whose current text is elided with "…" when the field is narrower than the text (the full text is added to the
    tooltip) and that can shrink below the width of its longest item."""

    elides = True

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._base_tip = ""
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(10)
        self.currentIndexChanged.connect(lambda _i: self._sync())

    def setToolTip(self, tip: str) -> None:
        self._base_tip = tip
        self._sync()

    def _field_width(self) -> int:
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        r = self.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, opt, QStyle.SubControl.SC_ComboBoxEditField, self)
        return r.width() - 4

    def is_elided(self) -> bool:
        return bool(self.currentText()) and self.fontMetrics().horizontalAdvance(self.currentText()) > self._field_width()

    def _sync(self) -> None:
        QComboBox.setToolTip(self, with_full_text(self._base_tip, self.currentText()) if self.is_elided() else self._base_tip)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync()

    def sizeHint(self) -> QSize:
        """Wide enough for the longest item (the minimum stays a few characters: the text is elided when the field is narrower)."""
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        fm = self.fontMetrics()
        longest = max([fm.horizontalAdvance(self.itemText(i)) for i in range(self.count())] + [0])
        full = self.style().sizeFromContents(QStyle.ContentsType.CT_ComboBox, opt, QSize(longest, fm.height()), self)
        sh = super().sizeHint()
        return QSize(min(max(sh.width(), full.width()), self.maximumWidth()), sh.height())

    def paintEvent(self, event) -> None:
        p = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        p.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
        r = self.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, opt, QStyle.SubControl.SC_ComboBoxEditField, self)
        icon_w = (opt.iconSize.width() + 4) if not opt.currentIcon.isNull() else 0
        opt.currentText = self.fontMetrics().elidedText(opt.currentText, Qt.TextElideMode.ElideRight, max(r.width() - 4 - icon_w, 8))
        p.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, opt)


# --------------------------------------------------------------------------- set symbols, full names & codes

def format_set_text(code: str, name: str = "") -> str:
    """Display text for a set: full name + code ('The Hobbit  HOB'), or just code when offline/unknown."""
    sc = str(code or "").strip().upper()
    nm = str(name or "").strip()
    if nm and nm.upper() != sc:
        return f"{nm}  {sc}"
    return sc


def render_set_pixmap(code: str, svg_bytes: bytes | None, color: QColor,
                      size: QSize | None = None, dpr: float = 1.0) -> QPixmap:
    """Render a set's SVG symbol tinted in `color`, or a plain rounded badge with `code` when offline/unknown.

    Always returns a pixmap of the exact same logical `size` (default `SET_ICON_W x SET_ICON_H`), so nothing jumps
    when a symbol arrives asynchronously.
    """
    sz = size if size is not None else QSize(SET_ICON_W, SET_ICON_H)
    w, h = max(int(sz.width()), 8), max(int(sz.height()), 8)
    scale = max(float(dpr or 1.0), 1.0)
    pm = QPixmap(max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    pm.setDevicePixelRatio(scale)
    pm.fill(Qt.GlobalColor.transparent)
    sc = str(code or "").strip().upper()

    # 1) Try Scryfall SVG symbol tinted to the current text color (visible in both Day and Night themes).
    if svg_bytes:
        try:
            from PySide6.QtSvg import QSvgRenderer

            renderer = QSvgRenderer(svg_bytes)
            if renderer.isValid():
                def_sz = renderer.defaultSize()
                pad = 1.0
                avail_w, avail_h = max(w - 2 * pad, 4.0), max(h - 2 * pad, 4.0)
                if def_sz.width() > 0 and def_sz.height() > 0:
                    ar = def_sz.width() / def_sz.height()
                    if avail_w / avail_h > ar:
                        rw, rh = avail_h * ar, avail_h
                    else:
                        rw, rh = avail_w, avail_w / ar
                else:
                    rw = rh = min(avail_w, avail_h)
                rx, ry = (w - rw) / 2.0, (h - rh) / 2.0
                p = QPainter(pm)
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                renderer.render(p, QRectF(rx, ry, rw, rh))
                p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
                p.fillRect(QRectF(0, 0, w, h), color)
                p.end()
                return pm
        except Exception:  # noqa: BLE001 - fall back to rounded code badge
            pass

    # 2) Offline / unknown fallback: plain rounded badge carrying the set code in theme text color.
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    border = QColor(color)
    border.setAlpha(135)
    fill = QColor(color)
    fill.setAlpha(20)
    p.setPen(QPen(border, 1.0))
    p.setBrush(QBrush(fill))
    p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 4.0, 4.0)
    p.setPen(color)
    f = QFont(p.font())
    f.setBold(True)
    tag = sc[:4] if sc else "?"
    px_size = max(7, min(int(h * 0.50), int((w - 4) / max(len(tag), 1) * 1.45)))
    f.setPixelSize(px_size)
    p.setFont(f)
    p.drawText(QRectF(1.0, 0.0, w - 2.0, h), Qt.AlignmentFlag.AlignCenter, tag)
    p.end()
    return pm


class SetInfoStore(QObject):
    """Runtime Scryfall set names & symbol SVGs per API, fetched off the GUI thread and cached in APP_HOME.

    - One all-sets request (`api.set_metadata(fetch=True)`), never per-set metadata requests.
    - Symbol SVGs (`api.set_icon_svg`) fetched lazily on a background thread for shown sets and cached on disk.
    - Never touches the network when `api.IS_FAKE` is true (or when the API omits `set_metadata`).
    """

    updated = Signal()
    _meta_ready = Signal(object)
    _icon_ready = Signal(str, object)
    _instances: dict[int, "SetInfoStore"] = {}

    @classmethod
    def for_api(cls, api: Any) -> "SetInfoStore":
        key = id(api)
        inst = cls._instances.get(key)
        if inst is not None:
            try:
                _ = inst.objectName()
                return inst
            except RuntimeError:
                cls._instances.pop(key, None)
        inst = cls(api)
        cls._instances[key] = inst
        return inst

    def __init__(self, api: Any, parent: QObject | None = None):
        super().__init__(parent)
        self.api = api
        self._meta: dict[str, dict] = {}
        self._svgs: dict[str, bytes | None] = {}
        self._pix_cache: dict[tuple[str, str, int, int, int], QPixmap] = {}
        self._meta_started = False
        self._meta_done = False
        self._wanted: set[str] = set()
        self._icon_queued: set[str] = set()
        self._icon_q: queue.Queue[tuple[str, str]] = queue.Queue()
        self._icon_worker: threading.Thread | None = None
        self._meta_ready.connect(self._on_meta_ready)
        self._icon_ready.connect(self._on_icon_ready)
        self._load_local_cache()

    def _load_local_cache(self) -> None:
        """Read any already-cached metadata from disk (no network on GUI thread)."""
        fn = getattr(self.api, "set_metadata", None)
        if fn is None:
            return
        try:
            got = fn(None, fetch=False) or {}
            for k, v in got.items():
                if isinstance(v, dict):
                    self._meta[str(k).upper()] = dict(v)
        except Exception:  # noqa: BLE001
            pass
        if getattr(self.api, "IS_FAKE", False):
            self._meta_done = True

    def clear_pixmap_cache(self) -> None:
        self._pix_cache.clear()

    def set_meta_local(self, meta: dict[str, dict]) -> None:
        """Inject metadata directly (used in tests without network)."""
        changed = False
        for k, v in (meta or {}).items():
            sc = str(k).upper()
            if isinstance(v, dict) and self._meta.get(sc) != v:
                self._meta[sc] = dict(v)
                changed = True
        if changed:
            self._pix_cache.clear()
            self.updated.emit()

    def set_svg_local(self, code: str, svg_bytes: bytes | None) -> None:
        """Inject SVG bytes directly (used in tests without network)."""
        sc = str(code or "").upper()
        if not sc:
            return
        self._svgs[sc] = svg_bytes
        self._pix_cache.clear()
        self.updated.emit()

    def ensure_codes(self, codes) -> None:
        """Ensure metadata and symbols for `codes` are loaded (or scheduled off the GUI thread)."""
        want = [str(c).strip().upper() for c in (codes or ()) if c and str(c).strip().upper() != "ALL"]
        if not want:
            return
        self._wanted.update(want)
        is_fake = bool(getattr(self.api, "IS_FAKE", False))
        # Read any already-cached disk SVGs cheaply (no network).
        svg_fn = getattr(self.api, "set_icon_svg", None)
        for sc in want:
            if sc not in self._svgs and svg_fn is not None:
                try:
                    data = svg_fn(sc, "", fetch=False)
                except Exception:  # noqa: BLE001
                    data = None
                if data is not None:
                    self._svgs[sc] = data
        if is_fake:
            # Refresh fake metadata on demand (tests may mutate fake_api.fake_set_meta / fake_set_icons).
            fn = getattr(self.api, "set_metadata", None)
            if fn is not None:
                try:
                    got = fn(want, fetch=False) or {}
                    for k, v in got.items():
                        if isinstance(v, dict):
                            self._meta[str(k).upper()] = dict(v)
                except Exception:  # noqa: BLE001
                    pass
            return
        # Schedule ONE single background all-sets fetch if any requested code is missing metadata.
        missing_meta = [sc for sc in want if sc not in self._meta]
        if missing_meta and not self._meta_started and getattr(self.api, "set_metadata", None) is not None:
            self._meta_started = True
            t = threading.Thread(target=self._fetch_meta_bg, args=(list(missing_meta),), daemon=True, name="setinfo-meta")
            t.start()
        # Schedule background SVG downloads for codes whose icon_svg_uri is known.
        for sc in want:
            self._queue_icon(sc)

    def _fetch_meta_bg(self, codes: list[str]) -> None:
        try:
            fn = getattr(self.api, "set_metadata", None)
            if fn is not None:
                fn(codes, fetch=True)                  # (naming the codes refreshes an older list that lacks a new set; still one request)
            got = fn(None, fetch=False) if fn is not None else {}
        except Exception:  # noqa: BLE001
            got = {}
        try:
            self._meta_ready.emit(got or {})
        except RuntimeError:
            pass

    def _on_meta_ready(self, got: object) -> None:
        self._meta_done = True
        changed = False
        if isinstance(got, dict):
            for k, v in got.items():
                sc = str(k).upper()
                if isinstance(v, dict) and self._meta.get(sc) != v:
                    self._meta[sc] = dict(v)
                    changed = True
        for sc in list(self._wanted):
            self._queue_icon(sc)
        if changed:
            self._pix_cache.clear()
            self.updated.emit()

    def _queue_icon(self, sc: str) -> None:
        if sc in self._svgs or sc in self._icon_queued:
            return
        if getattr(self.api, "IS_FAKE", False) or getattr(self.api, "set_icon_svg", None) is None:
            return
        uri = str((self._meta.get(sc) or {}).get("icon_svg_uri") or "").strip()
        if not uri.startswith("https://"):
            return
        self._icon_queued.add(sc)
        self._icon_q.put((sc, uri))
        if self._icon_worker is None or not self._icon_worker.is_alive():
            self._icon_worker = threading.Thread(target=self._icon_loop, daemon=True, name="setinfo-icons")
            self._icon_worker.start()

    def _icon_loop(self) -> None:
        fn = getattr(self.api, "set_icon_svg", None)
        while True:
            try:
                sc, uri = self._icon_q.get(timeout=2.0)
            except queue.Empty:
                return
            try:
                data = fn(sc, uri, fetch=True) if fn is not None else None
            except Exception:  # noqa: BLE001
                data = None
            try:
                self._icon_ready.emit(sc, data)
            except RuntimeError:
                return

    def _on_icon_ready(self, sc: str, data: object) -> None:
        self._svgs[sc] = data if isinstance(data, (bytes, bytearray)) else None
        if self._svgs[sc]:
            self._pix_cache.clear()
            self.updated.emit()

    def name(self, code: str) -> str:
        sc = str(code or "").strip().upper()
        if not sc:
            return ""
        if getattr(self.api, "IS_FAKE", False) and sc not in self._meta:
            fn = getattr(self.api, "set_metadata", None)
            if fn is not None:
                try:
                    got = fn([sc], fetch=False) or {}
                    if sc in got and isinstance(got[sc], dict):
                        self._meta[sc] = dict(got[sc])
                except Exception:  # noqa: BLE001
                    pass
        return str((self._meta.get(sc) or {}).get("name") or "")

    def label(self, code: str) -> str:
        return format_set_text(code, self.name(code))

    def has_svg(self, code: str) -> bool:
        sc = str(code or "").strip().upper()
        return bool(self._svgs.get(sc))

    def pixmap(self, code: str, color: QColor | None = None, size: QSize | None = None, dpr: float = 1.0) -> QPixmap:
        sc = str(code or "").strip().upper()
        if sc and sc not in self._svgs:
            self._queue_icon(sc)
        col = color if color is not None else QApplication.palette().color(QPalette.ColorRole.WindowText)
        sz = size if size is not None else QSize(SET_ICON_W, SET_ICON_H)
        key = (sc, col.name(QColor.NameFormat.HexArgb), sz.width(), sz.height(), int(round(max(dpr, 1.0) * 100)))
        hit = self._pix_cache.get(key)
        if hit is not None:
            return hit
        svg = self._svgs.get(sc)
        if svg is None and getattr(self.api, "IS_FAKE", False):
            fn = getattr(self.api, "set_icon_svg", None)
            if fn is not None:
                try:
                    svg = fn(sc, "", fetch=False)
                except Exception:  # noqa: BLE001
                    svg = None
        pm = render_set_pixmap(sc, svg, col, sz, dpr)
        self._pix_cache[key] = pm
        return pm

    def icon(self, code: str, color: QColor | None = None, size: QSize | None = None) -> QIcon:
        sc = str(code or "").strip().upper()
        if not sc:
            return QIcon()
        dpr = QApplication.primaryScreen().devicePixelRatio() if QApplication.primaryScreen() else 1.0
        return QIcon(self.pixmap(sc, color=color, size=size, dpr=dpr))


class SetCombo(ElidedCombo):
    """Shared set dropdown: `[symbol] Full Name  CODE`, newest-first order preserved, code always visible even when elided.

    Icon size is fixed (`SET_ICON_W x SET_ICON_H`), so nothing jumps when Scryfall symbols arrive or when Day/Night switches.
    """

    def __init__(self, api: Any | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self._store: SetInfoStore | None = None
        self.setIconSize(QSize(SET_ICON_W, SET_ICON_H))
        self.setMinimumContentsLength(10)
        self.setMaximumWidth(300)
        if api is not None:
            self.bind_api(api)

    def bind_api(self, api: Any) -> None:
        store = SetInfoStore.for_api(api)
        if self._store is store:
            return
        if self._store is not None:
            try:
                self._store.updated.disconnect(self.refresh_set_items)
            except (RuntimeError, TypeError):
                pass
        self._store = store
        store.updated.connect(self.refresh_set_items)

    def add_set_item(self, code: str) -> None:
        sc = str(code or "").strip().upper()
        if not sc:
            return
        if self._store is not None:
            self._store.ensure_codes([sc])
            self.addItem(self._store.icon(sc), self._store.label(sc), sc)
        else:
            self.addItem(QIcon(render_set_pixmap(sc, None, QApplication.palette().color(QPalette.ColorRole.WindowText))), sc, sc)

    def set_codes(self, codes, *, prepend: list[tuple[str, Any]] | None = None, keep: Any = None,
                  default_index: int | None = None) -> None:
        """Replace items with `prepend` + `codes` (preserving order), keeping `keep` selected when still present."""
        codes_list = [str(c).strip().upper() for c in (codes or ()) if c]
        if self._store is not None and codes_list:
            self._store.ensure_codes(codes_list)
        self.blockSignals(True)
        self.clear()
        for label, data in (prepend or ()):
            self.addItem(label, data)
        for sc in codes_list:
            self.add_set_item(sc)
        idx = self.findData(keep) if keep not in (None, "") else -1
        if idx < 0:
            if default_index is not None and 0 <= default_index < self.count():
                idx = default_index
            elif self.count() > 0:
                idx = 0
        if idx >= 0:
            self.setCurrentIndex(idx)
        self.blockSignals(False)
        self._sync()
        self.updateGeometry()

    def refresh_set_items(self) -> None:
        """Refresh names and theme-tinted icons in place without changing selection or firing signals."""
        if self._store is None:
            return
        col = QApplication.palette().color(QPalette.ColorRole.Text)
        self.blockSignals(True)
        for i in range(self.count()):
            data = self.itemData(i)
            sc = str(data or "").strip().upper()
            if not sc or sc == "ALL" or data is None:
                continue
            self.setItemIcon(i, self._store.icon(sc, color=col))
            self.setItemText(i, self._store.label(sc))
        self.blockSignals(False)
        self._sync()
        self.update()

    def _field_width(self) -> int:
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        r = self.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, opt, QStyle.SubControl.SC_ComboBoxEditField, self)
        icon_w = (self.iconSize().width() + 4) if self.currentIndex() >= 0 and not self.itemIcon(self.currentIndex()).isNull() else 0
        return max(r.width() - 4 - icon_w, 8)

    def _on_theme_changed(self) -> None:
        self.refresh_set_items()

    def sizeHint(self) -> QSize:
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        fm = self.fontMetrics()
        icon_pad = self.iconSize().width() + 6
        longest = max([fm.horizontalAdvance(self.itemText(i)) + (icon_pad if not self.itemIcon(i).isNull() else 0)
                       for i in range(self.count())] + [0])
        full = self.style().sizeFromContents(QStyle.ContentsType.CT_ComboBox, opt, QSize(longest, fm.height()), self)
        sh = super(ElidedCombo, self).sizeHint()
        return QSize(min(max(sh.width(), full.width()), self.maximumWidth()), sh.height())

    def paintEvent(self, event) -> None:
        p = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        p.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
        r = self.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, opt, QStyle.SubControl.SC_ComboBoxEditField, self)
        icon_w = (opt.iconSize.width() + 4) if not opt.currentIcon.isNull() else 0
        room = max(r.width() - 4 - icon_w, 8)
        fm = self.fontMetrics()
        txt = opt.currentText
        if fm.horizontalAdvance(txt) > room:
            # Keep the trailing set code always visible when eliding a long full name ("Adventures in…  AFR").
            data = self.currentData()
            sc = str(data or "").strip().upper()
            suffix = f"  {sc}"
            if sc and sc != "ALL" and txt.endswith(suffix):
                head = txt[: -len(suffix)]
                sw = fm.horizontalAdvance(suffix)
                if room > sw + fm.horizontalAdvance("…"):
                    opt.currentText = fm.elidedText(head, Qt.TextElideMode.ElideRight, room - sw) + suffix
                else:
                    opt.currentText = fm.elidedText(sc, Qt.TextElideMode.ElideRight, room)
            else:
                opt.currentText = fm.elidedText(txt, Qt.TextElideMode.ElideRight, room)
        p.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, opt)


class SetBadge(QWidget):
    """Shared set heading / inline label: `[symbol] Full Name  CODE` with fixed symbol box (zero jump) and code always visible."""

    def __init__(self, api: Any | None = None, *, heading: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self._store: SetInfoStore | None = SetInfoStore.for_api(api) if api is not None else None
        self._code = ""
        self._heading = bool(heading)
        self._icon_sz = QSize(SET_ICON_W + (6 if heading else 0), SET_ICON_H + (4 if heading else 0))

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.icon_label = QLabel()
        self.icon_label.setFixedSize(self._icon_sz)
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.name_label = ElidedLabel("", min_chars=6)
        self.code_label = QLabel("")
        self.code_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        if heading:
            self.name_label.setFont(heading_font(self.font(), 1))
            self.code_label.setFont(sized_font(self.font(), 1, bold=True))
            muted(self.code_label)
        else:
            self.name_label.setFont(sized_font(self.font(), 0, bold=True))
            self.code_label.setFont(sized_font(self.font(), 0, bold=True))
        lay.addWidget(self.icon_label)
        lay.addWidget(self.name_label)
        lay.addWidget(self.code_label)
        if self._store is not None:
            self._store.updated.connect(self._sync)
        self._sync()

    def set_code(self, code: str) -> None:
        self._code = str(code or "").strip().upper()
        if self._store is not None and self._code:
            self._store.ensure_codes([self._code])
        self._sync()

    def code(self) -> str:
        return self._code

    def text(self) -> str:
        return format_set_text(self._code, self._store.name(self._code) if self._store else "")

    def _sync(self) -> None:
        sc = self._code
        if not sc:
            self.icon_label.clear()
            self.icon_label.setVisible(False)
            self.name_label.setText("")
            self.name_label.setVisible(False)
            self.code_label.setText("—")
            return
        self.icon_label.setVisible(True)
        col = QApplication.palette().color(QPalette.ColorRole.WindowText)
        dpr = self.devicePixelRatioF() or 1.0
        if self._store is not None:
            pm = self._store.pixmap(sc, color=col, size=self._icon_sz, dpr=dpr)
            nm = self._store.name(sc)
        else:
            pm = render_set_pixmap(sc, None, col, self._icon_sz, dpr)
            nm = ""
        self.icon_label.setPixmap(pm)
        has_name = bool(nm and nm.upper() != sc)
        self.name_label.setText(nm if has_name else "")
        self.name_label.setVisible(has_name)
        self.code_label.setText(sc)
        if self._heading:
            self.code_label.setFont(sized_font(self.font(), 1 if has_name else 3, bold=True))
            self.code_label.setForegroundRole(QPalette.ColorRole.PlaceholderText if has_name else QPalette.ColorRole.WindowText)

    def _on_theme_changed(self) -> None:
        self._sync()


# --------------------------------------------------------------------------- formatting

def pct(x: float | None, digits: int = 1) -> str:
    return "—" if x is None else f"{x * 100:.{digits}f}%"


def pct_interval(lo: float, hi: float, digits: int = 1) -> str:
    return f"80%: {lo * 100:.{digits}f}–{hi * 100:.{digits}f}"


def signed(x: float | None, digits: int = 2) -> str:
    return "" if x is None else f"{x:+.{digits}f}"


def color_title(colors: str, splash: str) -> str:
    base = " / ".join(COLOR_NAMES.get(c, c) for c in colors) or "Colorless"
    if splash:
        base += "  + splash " + " / ".join(COLOR_NAMES.get(c, c) for c in splash)
    return base


def color_tag(colors: str, splash: str) -> str:
    """Short tab label like 'WU+r'."""
    s = colors or "—"
    if splash:
        s += "+" + splash.lower()
    return s


def short_error(tb: str, limit: int = 300) -> str:
    lines = [ln for ln in tb.strip().splitlines() if ln.strip()]
    msg = lines[-1] if lines else "Unknown error"
    return msg if len(msg) <= limit else msg[: limit - 1] + "…"


def show_message(parent: QWidget | None, title: str, text: str, details: str = "",
                 icon: QMessageBox.Icon = QMessageBox.Icon.Critical) -> QMessageBox:
    """Non-blocking (window-modal) message box."""
    box = QMessageBox(icon, title, text, QMessageBox.StandardButton.Ok, parent)
    if details:
        box.setDetailedText(details)
    box.setWindowModality(Qt.WindowModality.WindowModal)
    box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    box.open()
    return box


# --------------------------------------------------------------------------- small widgets

class PasteEdit(QPlainTextEdit):
    """Monospace paste box for decklists.  `nameHovered(name)` fires when the mouse moves over a card line (the Pool tab shows that
    card in its preview); "" when it leaves the text."""

    nameHovered = Signal(str)

    def __init__(self, placeholder: str = ARENA_PLACEHOLDER, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFont(mono_font())
        self.setPlaceholderText(placeholder)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setTabChangesFocus(True)
        self.setAcceptDrops(False)
        self.viewport().setMouseTracking(True)
        self._hover_name = ""

    def mouseMoveEvent(self, event) -> None:
        super().mouseMoveEvent(event)
        from sealed_lab.deck.arena import card_name_of_line

        name = card_name_of_line(self.cursorForPosition(event.position().toPoint()).block().text()) or ""
        if name and name != self._hover_name:
            self._hover_name = name
            self.nameHovered.emit(name)

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self._hover_name = ""


class LogPane(QPlainTextEdit):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setFont(mono_font(-1))
        self.setMaximumBlockCount(5000)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.setAcceptDrops(False)
        self.setPlaceholderText("Log output appears here.")

    def append_line(self, text: str) -> None:
        self.appendPlainText(text.rstrip("\n"))
        sb = self.verticalScrollBar()
        sb.setValue(sb.maximum())


class FullTextTipDelegate(QStyledItemDelegate):
    """Item delegate for views whose cells elide long text with "…": hovering a cell whose text does not fit shows the full text as
    tooltip (added to the cell's own tooltip, if it has one).  Cells that fit keep their normal tooltip."""

    full_text_tips = True

    def helpEvent(self, event, view, option, index) -> bool:
        if event.type() == QEvent.Type.ToolTip and index.isValid():
            text = index.data(Qt.ItemDataRole.DisplayRole)
            text = "" if text is None else str(text)
            if text:
                font = index.data(Qt.ItemDataRole.FontRole)
                fm = QFontMetrics(font if isinstance(font, QFont) else option.font)
                room = option.rect.width() - 2 * (view.style().pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin) + 1)
                if not option.icon.isNull():
                    room -= option.decorationSize.width() + 4
                if fm.horizontalAdvance(text.splitlines()[0]) > room:
                    QToolTip.showText(event.globalPos(), with_full_text(str(index.data(Qt.ItemDataRole.ToolTipRole) or ""), text), view)
                    return True
        return super().helpEvent(event, view, option, index)


def make_table(columns: list[str], parent: QWidget | None = None, cls=QTableWidget, **kw) -> QTableWidget:
    t = cls(0, len(columns), parent, **kw) if cls is not QTableWidget else QTableWidget(0, len(columns), parent)
    t.setHorizontalHeaderLabels(columns)
    t.verticalHeader().setVisible(False)
    t.verticalHeader().setDefaultSectionSize(row_height(t.font()))
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    t.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
    t.setShowGrid(False)
    t.setAlternatingRowColors(True)
    t.horizontalHeader().setHighlightSections(False)
    t.setWordWrap(False)
    t.setItemDelegate(FullTextTipDelegate(t))               # text that is elided in a narrow column shows in full on hover
    return t


class ColumnSizer(QObject):
    """Every column of a table or tree can be dragged wider or narrower, and the widths are remembered between runs.

    All sections are Interactive.  Until the user drags a border the widths are the "defaults": columns fit their contents and header
    text, the flex column(s) take the rest of the viewport.  The fit is redone once per fill (a 0 ms timer coalesces the model's
    row/reset/layout/data signals; nothing is measured per cell, and sorting moves no border).  A drag on a border works like a
    splitter between neighbours: the column on the left changes by d, the column(s) on its right give or take the same d (the next
    one when a neighbour is at its minimum), so the total stays what it was.  The last column's right edge trades with the flex
    column.  Once the user has dragged, their widths are kept (refills, sorting, another set do not touch them) and a change of the
    viewport width is taken up by the flex column(s) only.  They are stored under `cols/<key>` in QSettings as column names plus
    widths; a stored state whose column names differ from the visible ones (another view, hidden columns) or that is damaged is
    ignored.  Double-click on a border fits the column on its left; the header's context menu has "Reset column widths"."""

    SAVE_DELAY_MS = 300

    def __init__(self, view, key: str, flex=0, min_width: int = 36, floor=0, flex_fit_min: bool = False, sort_room: bool = False,
                 pad: dict[int, int] | None = None, ceil: dict[int, int] | None = None):
        super().__init__(view)
        self._dead = False
        self.view = view
        self.hdr = view.horizontalHeader() if hasattr(view, "horizontalHeader") else view.header()
        self.key = key
        self.min_w = int(min_width)
        self.floor = floor
        self.flex_fit_min = flex_fit_min
        self.sort_room = sort_room
        self.ceil = dict(ceil or {})                      # widest a column's default fit may be
        self.pad = dict(pad or {})                        # room added beside the longest text of a column
        self._flex: tuple[int, ...] = ()
        self._flex_min: dict[int, int] = {}
        self._busy = False
        self._pressed = False
        self._dragged = False
        self._user = False
        self._saved: list[int] | None = None
        self._saved_applied = True
        self._sig: list[str] | None = None
        self._pre: dict[int, int] | None = None
        self.refit_count = 0                              # how many times the contents were measured (tests)
        self._set_flex(flex)
        h = self.hdr
        h.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        h.setStretchLastSection(False)
        h.setCascadingSectionResizes(False)
        h.setMinimumSectionSize(self.min_w)
        h.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        h.customContextMenuRequested.connect(self._popup_menu)
        h.sectionResized.connect(self._on_resized)
        h.sectionHandleDoubleClicked.connect(self._on_double_click)
        h.sectionCountChanged.connect(self._request)
        self._hvp, self._vvp = h.viewport(), view.viewport()
        self._hvp.installEventFilter(self)
        self._vvp.installEventFilter(self)
        view.destroyed.connect(lambda *_: setattr(self, "_dead", True))
        model = view.model()
        if model is not None:
            for sig in (model.rowsInserted, model.rowsRemoved, model.modelReset, model.layoutChanged, model.dataChanged,
                        model.columnsInserted, model.columnsRemoved):
                sig.connect(self._request)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self.refit_now)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(self.SAVE_DELAY_MS)
        self._save_timer.timeout.connect(self._save)
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.flush)
        self.refit_now()

    # ------------------------------------------------------------------ configuration
    def _set_flex(self, flex) -> None:
        self._flex = tuple(flex) if isinstance(flex, (tuple, list)) else (() if flex is None else (int(flex),))

    def reconfigure(self, key: str | None = None, flex=None) -> None:
        """Another column set of the same view (other key and/or flex column): the stored state of the new key is read at once."""
        self.flush()
        if key is not None:
            self.key = key
        if flex is not None:
            self._set_flex(flex)
        self._sig = None
        self.refit_now()

    # ------------------------------------------------------------------ helpers
    def _visible(self) -> list[int]:
        h = self.hdr
        out = []
        for v in range(h.count()):
            c = h.logicalIndex(v)
            if c >= 0 and not h.isSectionHidden(c):
                out.append(c)
        return out

    def _name(self, c: int) -> str:
        m = self.hdr.model()
        v = m.headerData(c, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole) if m is not None else None
        return "" if v is None else str(v)

    def _names(self) -> list[str]:
        return [self._name(c) for c in self._visible()]

    def _width(self, c: int) -> int:
        return self.hdr.sectionSize(c)

    def _put(self, c: int, w: int) -> None:
        was, self._busy = self._busy, True
        try:
            self.hdr.resizeSection(c, max(int(w), 1))
        finally:
            self._busy = was

    def _min_of(self, c: int) -> int:
        return self._flex_min.get(c, self.min_w) if c in self._flex else self.min_w

    def _floor_of(self, c: int) -> int:
        f = self.floor
        return int(f.get(c, 0)) if isinstance(f, dict) else int(f)

    def _measure(self, c: int) -> int:
        """The width a column needs for its contents and its header text (with the room for the sort arrow)."""
        h = self.hdr
        head = h.sectionSizeHint(c)
        if self.sort_room and not h.isSortIndicatorShown():
            st = h.style()
            head += st.pixelMetric(QStyle.PixelMetric.PM_HeaderMarkSize) + st.pixelMetric(QStyle.PixelMetric.PM_HeaderMargin)
        w = max(self.view.sizeHintForColumn(c) + self.pad.get(c, 0), head, self._floor_of(c), self.min_w)
        return min(w, self.ceil[c]) if c in self.ceil else w

    def _viewport_width(self) -> int:
        return self.view.viewport().width()

    # ------------------------------------------------------------------ fitting
    def _request(self, *_a) -> None:
        if not self._dead and not self._timer.isActive():
            self._timer.start()

    request_refit = _request

    def refit_now(self) -> None:
        """Measure now (once) and lay the columns out: the defaults, or the user's widths when there are some."""
        if self._dead:
            return
        self._timer.stop()
        names = self._names()
        if names != self._sig:
            self._sig = names
            self._load()
        vis = self._visible()
        flex = [c for c in vis if c in self._flex]
        if self._flex_fit_needed():
            self._flex_min = {c: self._measure(c) for c in flex}
        else:
            self._flex_min = {}
        if self._user:
            if not self._saved_applied and self._saved is not None and len(self._saved) == len(vis):
                for c, w in zip(vis, self._saved):
                    self._put(c, max(w, self.min_w))
                self._saved_applied = True
        else:
            self.refit_count += 1
            for c in vis:
                self._put(c, self._flex_min.get(c, self.min_w) if c in flex else self._measure(c))
        self._reflow()

    def _flex_fit_needed(self) -> bool:
        return self.flex_fit_min

    def _reflow(self) -> None:
        """The flex column(s) take up what the viewport has beyond the other columns (down to their minimum)."""
        vis = self._visible()
        flex = [c for c in vis if c in self._flex]
        if not flex or not vis:
            return
        diff = self._viewport_width() - sum(self._width(c) for c in vis)
        self._absorb(flex, diff)

    def _absorb(self, cols: list[int], diff: int) -> None:
        guard = 0
        while diff != 0 and guard < 50:
            guard += 1
            if diff > 0:
                avail = list(cols)
            else:
                avail = [c for c in cols if self._width(c) > self._min_of(c)]
            if not avail:
                return
            share = max(abs(diff) // len(avail), 1)
            for c in avail:
                if diff == 0:
                    return
                if diff > 0:
                    t = min(share, diff)
                else:
                    t = -min(share, -diff, self._width(c) - self._min_of(c))
                if t:
                    self._put(c, self._width(c) + t)
                    diff -= t

    # ------------------------------------------------------------------ the user's drags
    def eventFilter(self, obj, ev) -> bool:
        if self._dead:
            return False
        t = ev.type()
        if obj is self._hvp:
            if t == QEvent.Type.MouseButtonPress:
                if ev.button() == Qt.MouseButton.LeftButton:
                    self._pressed = True
                    self._dragged = False
            elif t == QEvent.Type.MouseButtonRelease:
                self._pressed = False
                if self._dragged:
                    self._dragged = False
                    self._save_timer.start()
            elif t == QEvent.Type.MouseButtonDblClick:
                self._pre = {c: self._width(c) for c in self._visible()}
        elif obj is self._vvp and t == QEvent.Type.Resize:
            self._reflow()
        return False

    def _on_resized(self, c: int, old: int, new: int) -> None:
        if self._dead or self._busy or not self._pressed or c not in self._visible():
            return
        self._user = True
        self._dragged = True
        self._saved_applied = True
        self._move_border(c, old, new)

    def _move_border(self, c: int, old: int, new: int) -> None:
        """Column c went from `old` to `new` (it is `new` now): the columns on its right give way / take the difference."""
        vis = self._visible()
        if c not in vis:
            return
        i = vis.index(c)
        neigh = vis[i + 1:] or [f for f in reversed(vis[:i]) if f in self._flex]
        was, self._busy = self._busy, True
        try:
            if new < old and new < self._min_of(c):
                self.hdr.resizeSection(c, self._min_of(c))
                new = self._min_of(c)
            d = new - old
            if d > 0:
                rem = d
                for n in neigh:
                    take = min(rem, max(self._width(n) - self._min_of(n), 0))
                    if take:
                        self.hdr.resizeSection(n, self._width(n) - take)
                        rem -= take
                    if not rem:
                        break
                if rem:
                    self.hdr.resizeSection(c, new - rem)
            elif d < 0 and neigh:
                self.hdr.resizeSection(neigh[0], self._width(neigh[0]) - d)
        finally:
            self._busy = was
        if d < 0 and not neigh:
            self._reflow()

    def _on_double_click(self, c: int) -> None:
        """The border on the right of column c was double-clicked: fit c to its contents, the columns on its right absorb it."""
        if c not in self._visible():
            return
        if self._pre:                                           # (undo what the view's own "fit" slot did to c: it moved nothing else)
            for k, w in self._pre.items():
                if k < self.hdr.count():
                    self._put(k, w)
        old = self._width(c)
        want = max(self.view.sizeHintForColumn(c), self.hdr.sectionSizeHint(c), self.min_w)
        self._put(c, want)
        self._user = True
        self._saved_applied = True
        self._move_border(c, old, self._width(c))
        self._pre = None
        self._save_timer.start()

    # ------------------------------------------------------------------ memory
    def _load(self) -> None:
        self._saved = None
        self._saved_applied = True
        self._user = False
        raw = new_settings().value(f"cols/{self.key}")
        if raw is None:
            return
        try:
            if isinstance(raw, (bytes, bytearray)):
                raw = bytes(raw).decode("utf-8")
            data = json.loads(raw)
            names, widths = data["names"], data["widths"]
            if (not isinstance(names, list) or not isinstance(widths, list) or len(names) != len(widths)
                    or [str(n) for n in names] != self._sig
                    or not all(isinstance(w, int) and not isinstance(w, bool) and 1 <= w <= 10000 for w in widths)):
                return
        except Exception:                                       # damaged / foreign value: the defaults
            return
        self._saved = widths
        self._saved_applied = False
        self._user = True

    def _save(self) -> None:
        if not self._user:
            return
        vis = self._visible()
        data = {"v": 1, "names": [self._name(c) for c in vis], "widths": [self._width(c) for c in vis]}
        new_settings().setValue(f"cols/{self.key}", json.dumps(data))

    def flush(self) -> None:
        if self._save_timer.isActive():
            self._save_timer.stop()
            self._save()

    def reset(self) -> None:
        """Forget the saved widths: the defaults again."""
        self._save_timer.stop()
        new_settings().remove(f"cols/{self.key}")
        self._user = False
        self._saved = None
        self._saved_applied = True
        self.refit_now()

    def menu(self) -> QMenu:
        m = QMenu(self.hdr)
        act = m.addAction("Reset column widths")
        act.triggered.connect(self.reset)
        return m

    def _popup_menu(self, pos) -> None:
        self.menu().exec(self.hdr.mapToGlobal(pos))


def resizable_columns(view, key: str, flex=0, **kw) -> ColumnSizer:
    """Make the columns of `view` (table or tree) draggable and remembered under `cols/<key>`; `flex` is the column (or tuple of
    columns) that takes the room that is left.  Call it once the columns and their labels exist; see ColumnSizer."""
    sizer = ColumnSizer(view, key, flex=flex, **kw)
    view._col_sizer = sizer
    return sizer


class MetricCard(QFrame):
    """Caption, big value, small sub-line."""

    def __init__(self, caption: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setProperty("card", True)
        self.setBackgroundRole(QPalette.ColorRole.AlternateBase)
        self.setAutoFillBackground(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(1)
        self.caption = muted(QLabel(caption))
        self.caption.setFont(sized_font(self.font(), -1))
        self.caption.setWordWrap(True)                  # captions wrap; the big number below stays on one line
        self.value = QLabel("—")
        self.value.setFont(sized_font(self.font(), 7, bold=True))
        self.sub = muted(QLabel(""))
        self.sub.setFont(sized_font(self.font(), -1))
        self.sub.setWordWrap(True)
        self._roles: tuple[str | None, str | None] = (None, None)
        lay.addWidget(self.caption)
        lay.addWidget(self.value)
        lay.addWidget(self.sub)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)

    def set_tip(self, text: str) -> None:
        for w in (self, self.caption, self.value, self.sub):
            w.setToolTip(text)

    def set(self, value: str, sub: str = "", role: str | None = None, tip: str | None = None,
            sub_role: str | None = None) -> None:
        self.value.setText(value)
        self.sub.setText(sub)
        self.sub.setVisible(bool(sub))
        self._roles = (role, sub_role)
        self._color()
        if tip is not None:
            self.set_tip(tip)

    def _on_theme_changed(self) -> None:
        self._color()

    def _color(self) -> None:
        role, sub_role = self._roles
        pal = self.value.palette()
        col = semantic().get(role) if role else None
        pal.setColor(QPalette.ColorRole.WindowText, col or QApplication.palette().color(QPalette.ColorRole.WindowText))
        self.value.setPalette(pal)
        sp = self.sub.palette()
        scol = semantic().get(sub_role) if sub_role else None
        sp.setColor(QPalette.ColorRole.PlaceholderText,
                    scol or QApplication.palette().color(QPalette.ColorRole.PlaceholderText))
        self.sub.setPalette(sp)


class TipLabel(QLabel):
    """Rich-text label whose parts carry their own tooltips: wrap a part in ``tipped(text, key)`` and register
    ``tips[key]``; hovering the part shows the tooltip next to the mouse (internally the part is a link, drawn like
    normal text)."""

    def __init__(self, text: str = "", parent: QWidget | None = None):
        super().__init__(text, parent)
        self.tips: dict[str, str] = {}
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setWordWrap(True)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse)
        self.linkHovered.connect(self._hovered)

    def set_content(self, html: str, tips: dict[str, str] | None = None) -> None:
        self.tips = dict(tips or {})
        self.setText(html)

    def _hovered(self, url: str) -> None:
        if url.startswith("tip:") and url[4:] in self.tips:
            self.setCursor(Qt.CursorShape.WhatsThisCursor)
            QToolTip.showText(QCursor.pos(), self.tips[url[4:]], self)
        else:
            self.unsetCursor()
            QToolTip.hideText()


def tipped(text: str, key: str) -> str:
    """Mark `text` (HTML) as the hover target of tooltip `key` of a TipLabel."""
    col = QApplication.palette().color(QPalette.ColorRole.WindowText).name()
    return f"<a href='tip:{key}' style='text-decoration:none; color:{col}'>{text}</a>"


class ColorPips(QWidget):
    """Row of colored circles for a color string; splash colors drawn smaller."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._colors = ""
        self._splash = ""
        self._apply_size()

    def _diameter(self) -> float:
        """Circle size: scaled from the font (the letter inside is text), not fixed pixels."""
        return max(26.0, round(self.fontMetrics().height() * 1.7))

    def _apply_size(self) -> None:
        d = self._diameter()
        ds = round(d * 0.7)
        self.setFixedHeight(int(d) + 2)
        n, k = len(self._colors), len(self._splash)
        self.setFixedWidth(max(4, int(2 + n * (d + 4) + k * (ds + 4))))
        self.update()

    def set_colors(self, colors: str, splash: str) -> None:
        self._colors, self._splash = colors, splash
        self._apply_size()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self._apply_size()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        x = 2.0
        d0 = self._diameter()
        for ch, d in [(c, d0) for c in self._colors] + [(c, float(round(d0 * 0.7))) for c in self._splash]:
            col = QColor(MTG_COLORS.get(ch, "#999999"))
            y = (self.height() - d) / 2
            p.setBrush(QBrush(col))
            p.setPen(QPen(QColor(0, 0, 0, 90), 1))
            p.drawEllipse(QRectF(x, y, d, d))
            p.setPen(QColor("#222" if ch == "W" else "#fff"))
            f = p.font()
            f.setBold(True)
            f.setPixelSize(max(8, int(d * 0.5)))
            p.setFont(f)
            p.drawText(QRectF(x, y, d, d), Qt.AlignmentFlag.AlignCenter, ch)
            x += d + 4


class BreakdownBars(QWidget):
    """Diverging horizontal bars for the contributions to the game win rate, in percentage points (pp).

    The model adds log-odds; the bars show them as pp applied one after the other starting from 50% (the first bar, the
    baseline, goes from 50% to the baseline win rate), so the pp add up to the deck's win rate - 50%.  The log-odds are
    in the tooltip of each row.  Falls back to the local slope q(1-q) when the parts do not add up to the deck's
    log-odds."""

    ROW = 26                    # least row height; the real one grows with the font

    def row_h(self) -> int:
        return max(self.ROW, self.fontMetrics().lineSpacing() + 10)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._items: list[tuple[str, float]] = []      # (key, log-odds)
        self._pp: list[float] = []
        self._exact = True
        self._game_wr = 0.5
        self._hover = -1
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    @staticmethod
    def label_of(key: str) -> str:
        from .helptext import BREAKDOWN_LABELS
        return BREAKDOWN_LABELS.get(key, key)

    def set_items(self, items: dict[str, float], game_wr: float = 0.5) -> None:
        import math

        self._items = list(items.items())
        self._game_wr = game_wr
        total = sum(v for _, v in self._items)
        q = min(max(game_wr, 1e-6), 1 - 1e-6)
        self._exact = abs(total - math.log(q / (1 - q))) < 0.02

        def sig(x: float) -> float:
            return 1.0 / (1.0 + math.exp(-x))
        if self._exact:
            cum, prev, pp = 0.0, 0.5, []
            for _k, v in self._items:
                cum += v
                cur = sig(cum)
                pp.append(100.0 * (cur - prev))
                prev = cur
            self._pp = pp
        else:
            slope = max(0.01, game_wr * (1 - game_wr))
            self._pp = [v * slope * 100 for _, v in self._items]
        self._hover = -1
        self.setFixedHeight(max(1, len(self._items)) * self.row_h() + 4)
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(max(260, self._min_width()), max(1, len(self._items)) * self.row_h() + 4)

    def minimumSizeHint(self) -> QSize:
        return QSize(self._min_width(), max(1, len(self._items)) * self.row_h() + 4)

    def _min_width(self) -> int:
        label_w, val_w, _ = self._geometry(self.fontMetrics())
        return int(label_w + val_w + 40)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self.setFixedHeight(max(1, len(self._items)) * self.row_h() + 4)
            self.updateGeometry()

    def clipped_texts(self) -> list[tuple[str, float, float]]:
        """Audit hook: labels / values need `label_w + val_w` plus a bar of at least 40 px."""
        need = self._min_width()
        return [("breakdown bars", need, self.width())] if self._items and need > self.width() + 1 else []

    def row_text(self, k: int) -> str:
        key, _v = self._items[k]
        if key == "intercept" and self._exact:
            return f"50% → {50.0 + self._pp[k]:.1f}%"
        return f"{self._pp[k]:+.1f} pp"

    def _geometry(self, fm) -> tuple[float, float, float]:
        label_w = max([fm.horizontalAdvance(self.label_of(k)) for k, _ in self._items] + [40]) + 10
        val_w = max([fm.horizontalAdvance(self.row_text(i)) for i in range(len(self._items))] + [50]) + 8
        return label_w, val_w, max(40.0, self.width() - label_w - val_w)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.palette()
        sem = semantic()
        fm = p.fontMetrics()
        label_w, val_w, bar_w = self._geometry(fm)
        bar_x0 = label_w
        mid = bar_x0 + bar_w / 2
        scale = max([abs(v) for v in self._pp] + [1.0])
        p.setPen(QPen(pal.color(QPalette.ColorRole.Mid), 1))
        p.drawLine(QPointF(mid, 0), QPointF(mid, self.height()))
        for i, (k, _v) in enumerate(self._items):
            y = i * self.row_h() + 2
            if i == self._hover:
                p.fillRect(QRectF(0, y, self.width(), self.row_h()), QColor(128, 128, 128, 36))
            p.setPen(pal.color(QPalette.ColorRole.WindowText))
            p.drawText(QRectF(0, y, label_w - 6, self.row_h()), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                       self.label_of(k))
            pp = self._pp[i]
            w = abs(pp) / scale * (bar_w / 2 - 4)
            col = pal.color(QPalette.ColorRole.PlaceholderText) if k == "intercept" else (
                sem["good"] if pp >= 0 else sem["bad"])
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(col))
            p.drawRoundedRect(QRectF(mid if pp >= 0 else mid - w, y + 5, max(w, 1.5), self.row_h() - 10), 3, 3)
            p.setPen(pal.color(QPalette.ColorRole.WindowText))
            p.drawText(QRectF(bar_x0 + bar_w + 6, y, val_w, self.row_h()),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.row_text(i))

    def row_at(self, y: float) -> int:
        k = int((y - 2) // self.row_h())
        return k if 0 <= k < len(self._items) else -1

    def tip(self, k: int) -> str:
        from .helptext import breakdown_tip

        if not (0 <= k < len(self._items)):
            return ""
        key, v = self._items[k]
        note = "" if self._exact else ("<i>The parts do not add up exactly to this deck's log-odds here, so pp use the "
                                       "local slope q(1−q) of the win-rate curve.</i>")
        return breakdown_tip(key, v, self._pp[k], note)

    def mouseMoveEvent(self, event) -> None:
        k = self.row_at(event.position().y())
        if k != self._hover:
            self._hover = k
            self.setToolTip(self.tip(k))
            self.update()

    def leaveEvent(self, event) -> None:
        self._hover = -1
        self.update()


class WarningBox(QFrame):
    """List of warnings with a colored accent; hidden when empty.

    `compact=True`: one line (the title, the number of notes and the first note, elided with the full text in the tooltip) that
    expands to the whole list on click: notes that need no action do not push the result down."""

    def __init__(self, title: str = "Warnings", parent: QWidget | None = None, compact: bool = False):
        super().__init__(parent)
        self._title = title
        self.compact = compact
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setProperty("card", True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(2)
        self.toggle: ElidedToolButton | None = None
        if compact:
            self.toggle = ElidedToolButton(min_chars=12)
            self.toggle.setCheckable(True)
            self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            self.toggle.setArrowType(Qt.ArrowType.RightArrow)
            self.toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self.toggle.setCursor(Qt.CursorShape.PointingHandCursor)
            self.toggle.toggled.connect(self._on_toggled)
            lay.addWidget(self.toggle)
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.label)
        self.label.setVisible(not compact)
        self.setVisible(False)
        self.lines: list[str] = []

    def _on_toggled(self, on: bool) -> None:
        assert self.toggle is not None
        self.toggle.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self.label.setVisible(on)

    def set_expanded(self, on: bool) -> None:
        if self.toggle is not None:
            self.toggle.setChecked(on)

    def is_expanded(self) -> bool:
        return self.toggle is None or self.toggle.isChecked()

    def set_lines(self, lines: list[str]) -> None:
        from html import escape
        self.lines = [ln for ln in lines if ln]
        col = semantic()["warn"].name()
        body = "".join(f"<li>{escape(ln)}</li>" for ln in self.lines)
        if self.toggle is None:
            self.label.setText(f"<b style='color:{col}'>⚠ {escape(self._title)}</b>"
                               f"<ul style='margin:2px 0 0 -18px'>{body}</ul>")
        else:
            self.label.setText(f"<ul style='margin:0 0 0 -18px'>{body}</ul>")
            n = len(self.lines)
            head = f"⚠ {self._title} ({n})" + (f"  ·  {self.lines[0]}" if n else "")
            self.toggle.setText(head)
            self.toggle.setToolTip("Click to show or hide the whole list")
            self.set_expanded(False)
        self.setVisible(bool(self.lines))


class Collapsible(QWidget):
    """Section with a toggle header; content shown when expanded."""

    def __init__(self, title: str, content: QWidget, expanded: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.toggle = ElidedToolButton()
        self.toggle.setStyleSheet("QToolButton { border: none; font-weight: 600; }")
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setCheckable(True)
        self.toggle.setText(title)
        self.content = content
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(self.toggle, 0, Qt.AlignmentFlag.AlignLeft)
        lay.addWidget(content)
        self.toggle.toggled.connect(self._on)
        self.toggle.setChecked(expanded)
        self._on(expanded)

    def _on(self, on: bool) -> None:
        self.toggle.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self.content.setVisible(on)

    def set_title(self, title: str) -> None:
        self.toggle.setText(title)

    def set_expanded(self, on: bool) -> None:
        self.toggle.setChecked(on)


class BusyStrip(QWidget):
    """Status/progress indicator for tabs: bar + message + optional Cancel, shown ONLY while something runs.

    Reserves a constant slim height while idle so content below never jumps when a bar appears or disappears.
    """

    cancelRequested = Signal()

    def __init__(self, cancellable: bool = True, parent: QWidget | None = None):
        super().__init__(parent)
        self._cancellable = bool(cancellable)
        self._running = False
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.bar = QProgressBar()
        self.bar.setObjectName("busyBar")
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(max(10, round(self.fontMetrics().height() * 0.6)))      # a graphic: scales with the font
        self.bar.setRange(0, 1)
        self.bar.setValue(0)
        self.label = muted(ElidedLabel(""))                       # empty while idle (no "Idle" / "Ready" clutter)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancelRequested)
        self.bar.setMinimumWidth(40)
        self.bar.setMaximumWidth(360)                             # a bar, not a rail: message and Cancel sit right beside it
        lay.setSpacing(UI_HEADER_GAP)
        lay.addWidget(self.bar, 1)
        lay.addWidget(self.label)
        lay.addWidget(self.cancel_btn)
        lay.addStretch(1)
        row_h = max(self.cancel_btn.sizeHint().height(), self.bar.height() + 4)
        self.setFixedHeight(row_h)
        self.bar.setVisible(False)
        self.cancel_btn.setVisible(False)

    def is_running(self) -> bool:
        return self._running

    def begin(self, message: str = "Working…") -> None:
        self._running = True
        self.bar.setRange(0, 0)  # indeterminate until first progress
        self.bar.setVisible(True)
        self.label.setText(message)
        self.cancel_btn.setEnabled(True)
        self.cancel_btn.setVisible(self._cancellable)

    def update_progress(self, frac: float, msg: str) -> None:
        if not self._running:
            self._running = True
            self.bar.setVisible(True)
            self.cancel_btn.setEnabled(True)
            self.cancel_btn.setVisible(self._cancellable)
        if self.bar.maximum() == 0:
            self.bar.setRange(0, 1000)
        self.bar.setValue(int(max(0.0, min(1.0, frac)) * 1000))
        if msg:
            self.label.setText(msg)

    def end(self, message: str = "") -> None:
        self._running = False
        self.bar.setRange(0, 1)
        self.bar.setValue(0)
        self.bar.setVisible(False)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setVisible(False)
        clean = "" if (message or "").strip() in ("", "Ready", "Idle") else str(message)
        self.label.setText(clean)


# --------------------------------------------------------------------------- result badges (My Events)

def result_badge_tone(wins: int | None, losses: int | None, *, completed: bool = True,
                      fmt: str = "", trophy: bool = False) -> str:
    """Tone for a run's result badge: 'good' (trophy or wins > losses), 'bad' (losses > wins), 'neutral' (even or unfinished)."""
    if wins is None or losses is None:
        return "neutral"
    trophy_wins = 3 if fmt == "dbo3" else (4 if fmt == "bo3" else 7)
    is_trophy = bool(trophy) or int(wins) >= trophy_wins
    if is_trophy:
        return "good"
    if not completed:
        return "neutral"
    if int(wins) > int(losses):
        return "good"
    if int(losses) > int(wins):
        return "bad"
    return "neutral"


def result_badge_colors(tone: str, pal: QPalette | None = None) -> tuple[QColor, QColor, QColor]:
    """(background, border, text) colors for a result badge in the active theme."""
    pal = pal or QApplication.palette()
    dark = is_dark(pal)
    sem = semantic()
    if tone in ("good", "bad"):
        fg = QColor(sem[tone])
        bg = QColor(fg)
        bg.setAlpha(48 if dark else 30)
        bd = QColor(fg)
        bd.setAlpha(155 if dark else 130)
        return bg, bd, fg
    fg = QColor(pal.color(QPalette.ColorRole.PlaceholderText))
    bg = QColor(pal.color(QPalette.ColorRole.Mid))
    bg.setAlpha(55 if dark else 38)
    bd = QColor(pal.color(QPalette.ColorRole.Mid))
    bd.setAlpha(150)
    return bg, bd, fg


class ResultBadge(QLabel):
    """Small rounded pill for an event record ('7–2', '2–3', 'In progress'); color is never the only sign."""

    def __init__(self, text: str = "", tone: str = "neutral", parent: QWidget | None = None):
        super().__init__(text, parent)
        self._tone = tone
        self.setObjectName("resultBadge")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._apply_style()

    def tone(self) -> str:
        return self._tone

    def set_result(self, text: str, tone: str) -> None:
        self._tone = tone
        self.setText(text)
        self._apply_style()

    def _apply_style(self) -> None:
        bg, bd, fg = result_badge_colors(self._tone, QApplication.palette())
        self.setStyleSheet(
            f"QLabel#resultBadge {{ background-color: rgba({bg.red()},{bg.green()},{bg.blue()},{bg.alpha()}); "
            f"border: 1px solid rgba({bd.red()},{bd.green()},{bd.blue()},{bd.alpha()}); "
            f"color: {fg.name()}; border-radius: 8px; padding: 1px 8px; font-weight: 600; }}"
        )

    def _on_theme_changed(self) -> None:
        self._apply_style()


RESULT_TONE_ROLE = Qt.ItemDataRole.UserRole + 37


class ResultBadgeDelegate(FullTextTipDelegate):
    """Table item delegate that draws cells carrying `RESULT_TONE_ROLE` as theme-aware rounded result pills."""

    PAD_H = 16

    def sizeHint(self, option, index) -> QSize:
        sh = super().sizeHint(option, index)
        if index.data(RESULT_TONE_ROLE):
            return QSize(sh.width() + self.PAD_H, max(sh.height(), option.fontMetrics.lineSpacing() + 8))
        return sh

    def paint(self, painter: QPainter, option, index) -> None:
        tone = index.data(RESULT_TONE_ROLE)
        if not tone:
            super().paint(painter, option, index)
            return
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        painter.save()
        # the cell's background (selection and stripes) drawn by the view's own style, as for the row's other cells: the table's style
        # sheet may give the selection a color other than the palette's highlight
        bg_opt = QStyleOptionViewItem(option)
        self.initStyleOption(bg_opt, index)
        bg_opt.text = ""
        bg_opt.icon = QIcon()
        w = bg_opt.widget
        (w.style() if w is not None else QApplication.style()).drawControl(QStyle.ControlElement.CE_ItemViewItem, bg_opt, painter, w)
        bg, bd, fg = result_badge_colors(str(tone), option.palette)          # the pill keeps its result colors when the row is selected
        f = QFont(option.font)
        f.setBold(True)
        painter.setFont(f)
        fm = QFontMetrics(f)
        max_w = max(option.rect.width() - 8, 12)
        shown = fm.elidedText(text, Qt.TextElideMode.ElideRight, max(max_w - 14, 8))
        pill_w = min(max_w, fm.horizontalAdvance(shown) + 14)
        pill_h = min(option.rect.height() - 4, fm.height() + 4)
        rx = option.rect.center().x() - pill_w / 2.0
        ry = option.rect.center().y() - pill_h / 2.0
        pill = QRectF(rx, ry, pill_w, pill_h)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(bd, 1.0))
        painter.setBrush(QBrush(bg))
        painter.drawRoundedRect(pill, pill_h / 2.0, pill_h / 2.0)
        painter.setPen(fg)
        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, shown)
        painter.restore()


SET_CODE_ROLE = Qt.ItemDataRole.UserRole + 38


class SetCellDelegate(FullTextTipDelegate):
    """Table item delegate for set cells (`SET_CODE_ROLE`): draws `[icon] [elided name]  [CODE]` so the code stays visible."""

    def paint(self, painter: QPainter, option, index) -> None:
        code = str(index.data(SET_CODE_ROLE) or "").strip().upper()
        if not code:
            super().paint(painter, option, index)
            return
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        text = str(opt.text or "")
        suffix = f"  {code}"
        if text.endswith(suffix):
            fm = QFontMetrics(opt.font)
            icon_w = (opt.decorationSize.width() + 8) if not opt.icon.isNull() else 0
            room = max(opt.rect.width() - 10 - icon_w, 8)
            if fm.horizontalAdvance(text) > room:
                head = text[: -len(suffix)]
                sw = fm.horizontalAdvance(suffix)
                if room > sw + fm.horizontalAdvance("…"):
                    opt.text = fm.elidedText(head, Qt.TextElideMode.ElideRight, room - sw) + suffix
                else:
                    opt.text = fm.elidedText(code, Qt.TextElideMode.ElideRight, room)
        style = opt.widget.style() if opt.widget else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)


def temp_flash(label: QLabel, text: str, ms: int = 2500) -> None:
    label.setText(text)
    ref = weakref.ref(label)

    def clear() -> None:
        lab = ref()
        if lab is not None:
            try:
                lab.setText("")
            except RuntimeError:  # underlying C++ object already deleted
                pass

    QTimer.singleShot(ms, clear)


def home_dir_hint() -> str:  # pragma: no cover - cosmetic
    return str(Path.home())


class CardPreview(QWidget):
    """The large card image with a caption under it, scaled to the room it has (docked permanently in the Pool tab's left column).

    `show_card(set_code, name, caption_html)` fetches the image through the shared `ImageStore` (background thread, disk cached)
    and repaints when it arrives; without an image the card name is drawn instead."""

    RATIO = 680 / 488

    def __init__(self, store, parent: QWidget | None = None):
        super().__init__(parent)
        self.store = store
        self.set_code = ""
        self.name = ""
        self.pm: QPixmap | None = None
        self.caption = muted(QLabel(""))
        self.caption.setWordWrap(True)
        self.caption.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self.caption.setTextFormat(Qt.TextFormat.RichText)
        self.caption.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.art = _PreviewArt(self)
        lay.addWidget(self.art, 1)
        from PySide6.QtWidgets import QScrollArea                  # a long caption scrolls instead of squeezing the card

        self.caption_scroll = QScrollArea()
        self.caption_scroll.setWidgetResizable(True)
        self.caption_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.caption_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.caption_scroll.setWidget(self.caption)
        self.caption_scroll.setStyleSheet("QScrollArea { background: transparent; } QScrollArea > QWidget > QWidget { background: transparent; }")
        lay.addWidget(self.caption_scroll)
        self._fit_caption()
        store.ready.connect(self._on_image)

    def set_min_art_height(self, h: int) -> None:
        """Let the card shrink to `h` px high (the image then scales to fit; the default is READABLE_H, where the rules text stays legible)."""
        self.art.setMinimumHeight(h)
        self._fit_caption()

    CAPTION_LINES = 7            # the caption gets the height it needs up to this many lines, then scrolls

    def _fit_caption(self) -> None:
        """Height of the caption area: what the wrapped text needs at the current width (no fixed pixels), up to CAPTION_LINES lines."""
        ls = self.caption.fontMetrics().lineSpacing()
        need = self.caption.heightForWidth(max(self.width(), 60)) if self.caption.text() else 0
        h = min(need, self.CAPTION_LINES * ls) if need else 0
        self.caption_scroll.setFixedHeight(h)
        self.caption_scroll.setVisible(h > 0)
        self.setMinimumHeight(self.art.minimumHeight() + (self.layout().spacing() + h if h else 0))      # the card and the caption never overlap

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit_caption()

    def show_card(self, set_code: str, name: str, caption: str = "") -> None:
        self.set_code, self.name = set_code, name
        self.caption.setText(caption)
        self.caption.setToolTip("")
        self.art.setToolTip(name)
        self._fit_caption()
        self.art.update()

    def clear(self) -> None:
        self.name = ""
        self.caption.setText("")
        self.art.setToolTip("")
        self._fit_caption()
        self.art.update()

    def _on_image(self, name: str) -> None:
        if name == self.name:
            self.art.update()


class _PreviewArt(QWidget):
    def __init__(self, owner: CardPreview):
        super().__init__(owner)
        self.owner = owner
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(self.READABLE_H)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click to see the card full size")

    READABLE_H = 340             # about 245 px wide: the rules text stays legible; the full-size view is one click away

    def mousePressEvent(self, event) -> None:
        o = self.owner
        if o.name and event.button() == Qt.MouseButton.LeftButton:
            _CardPopup(o.store, o.set_code, o.name, self).show_near(self)
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:
        o = self.owner
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        h = max(self.height() - 2, 10)
        w = min(self.width() - 2, int(h / o.RATIO))
        h = int(w * o.RATIO)
        x = (self.width() - w) // 2
        r = QRectF(x, 0, w, h)
        pal = self.palette()
        pm = o.store.pixmap(o.set_code, o.name, w, self.devicePixelRatioF()) if o.name else None
        if pm is not None:
            p.drawPixmap(r.toRect(), pm)
            return
        p.setPen(QPen(pal.color(QPalette.ColorRole.Mid), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(r, 8, 8)
        p.setPen(pal.color(QPalette.ColorRole.PlaceholderText))
        box = r.adjusted(8, 8, -8, -8)
        text = elide_wrapped(p.fontMetrics(), o.name or "Hover a card to see it here", int(box.width()), int(box.height()))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, text)


class _CardPopup(QWidget):
    """The card at its native size (488 x 680) in a popup; any click or Esc closes it."""

    W = 488

    def __init__(self, store, set_code: str, name: str, parent: QWidget):
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.store, self.set_code, self.name = store, set_code, name
        self.setFixedSize(self.W, round(self.W * CardPreview.RATIO))
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        store.ready.connect(self._on_image)

    def show_near(self, anchor: QWidget) -> None:
        scr = (anchor.screen() or QApplication.primaryScreen()).availableGeometry()
        top_left = anchor.mapToGlobal(QPoint(anchor.width(), 0))
        x = min(max(top_left.x(), scr.left()), scr.right() - self.width())
        y = min(max(top_left.y(), scr.top()), scr.bottom() - self.height())
        self.move(x, y)
        self.show()

    def _on_image(self, name: str) -> None:
        if name == self.name:
            self.update()

    def mousePressEvent(self, event) -> None:
        self.close()

    def keyPressEvent(self, event) -> None:
        self.close()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        pm = self.store.pixmap(self.set_code, self.name, self.width(), self.devicePixelRatioF())
        if pm is not None:
            p.drawPixmap(self.rect(), pm)
            return
        p.fillRect(self.rect(), self.palette().color(QPalette.ColorRole.Window))
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.name)


class FloatingCardPreview(QFrame):
    """The card (image, or its text while the image is missing) in a small frameless window beside the mouse pointer.

    Used by the Pool tab while the pool input - and with it the docked preview - is hidden.  A tool window that takes no focus and
    no mouse input (so it never steals a click or flickers the hover under it); `show_card` places it next to the pointer, kept on
    the screen.  `hide()` it when the pointer leaves the card."""

    W = 300
    GAP = 22                     # distance from the pointer

    def __init__(self, store, parent: QWidget | None = None):
        super().__init__(parent, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.WindowDoesNotAcceptFocus | Qt.WindowType.WindowTransparentForInput)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setObjectName("floatingPreview")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setAutoFillBackground(True)
        self.card = CardPreview(store)
        self.card.art.setCursor(Qt.CursorShape.ArrowCursor)
        self.card.CAPTION_LINES = 10                       # the caption of a floating card is shown (nearly) whole
        self.card.caption_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(0)
        lay.addWidget(self.card)
        self.setFixedWidth(self.W)

    def show_card(self, set_code: str, name: str, caption: str = "", global_pos: QPoint | None = None) -> None:
        c = self.card
        c.show_card(set_code, name, caption)
        c.art.setToolTip("")
        inner = self.W - 12
        c.setFixedWidth(inner)
        c.art.setMinimumHeight(0)
        c.art.setFixedHeight(round(inner * CardPreview.RATIO))
        c.resize(inner, c.height())
        c._fit_caption()
        cap = c.caption_scroll.height() if c.caption_scroll.isVisibleTo(c) else 0
        c.setMinimumHeight(0)
        c.setFixedHeight(c.art.height() + (c.layout().spacing() + cap if cap else 0))
        self.setFixedHeight(c.height() + 12)
        self.place(global_pos if global_pos is not None else QCursor.pos())
        self.show()
        self.raise_()

    def place(self, pos: QPoint) -> None:
        """Right of the pointer, or left of it when there is no room; vertically centred on it; always inside the screen."""
        scr = QApplication.screenAt(pos) or QApplication.primaryScreen()
        area = scr.availableGeometry()
        x = pos.x() + self.GAP
        if x + self.width() > area.right():
            x = pos.x() - self.GAP - self.width()
        y = pos.y() - self.height() // 2
        x = min(max(x, area.left()), max(area.right() - self.width() + 1, area.left()))
        y = min(max(y, area.top()), max(area.bottom() - self.height() + 1, area.top()))
        self.move(x, y)


def bulk_fill(*attrs: str):
    """Decorator for a method that fills tables cell by cell (`attrs`: the attribute names of those tables on `self`).

    A column set to fit its contents re-measures every row each time one cell is set: filling n rows then costs n squared, and with
    the app's style sheet a 270-row table took about 9 seconds and froze the window each time the page was shown.  While the method
    runs, those columns are fixed (and the table is not repainted); afterwards they fit their contents again, in one pass.
    (Tables whose columns are managed by ColumnSizer have no ResizeToContents sections: the sizer measures once per fill, from a 0 ms
    timer, so for them this only pauses repainting.)"""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(self, *a, **kw):
            paused = []
            for name in attrs:
                tbl = getattr(self, name, None)
                if not isinstance(tbl, QAbstractItemView):
                    continue
                hh = tbl.horizontalHeader()
                fit = [i for i in range(hh.count()) if hh.sectionResizeMode(i) == QHeaderView.ResizeMode.ResizeToContents]
                for i in fit:
                    hh.setSectionResizeMode(i, QHeaderView.ResizeMode.Fixed)
                upd = tbl.updatesEnabled()
                tbl.setUpdatesEnabled(False)
                paused.append((tbl, hh, fit, upd))
            try:
                return fn(self, *a, **kw)
            finally:
                for tbl, hh, fit, upd in paused:
                    for i in fit:
                        if i < hh.count() and hh.sectionResizeMode(i) == QHeaderView.ResizeMode.Fixed:
                            hh.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
                    tbl.setUpdatesEnabled(upd)
        return wrapper
    return deco


class BoButtonProxy:
    """Thin non-widget compatibility wrapper for scripts or callers that still invoke `.fmt_bo1.click()` / `.fmt_bo3.click()`
    after the duplicate per-tab Bo radio buttons were replaced by the shared top-right switch."""

    def __init__(self, on_click, is_checked, is_enabled=None, get_tip=None):
        self._on_click = on_click
        self._is_checked = is_checked
        self._is_enabled = is_enabled or (lambda: True)
        self._get_tip = get_tip or (lambda: "")

    def click(self) -> None:
        if self._is_enabled():
            self._on_click()

    def isChecked(self) -> bool:
        return bool(self._is_checked())

    def isEnabled(self) -> bool:
        return bool(self._is_enabled())

    def toolTip(self) -> str:
        return str(self._get_tip() or "")
