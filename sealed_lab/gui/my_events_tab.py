"""My events tab: the player's own Sealed and Draft events from Arena's log (kept in a journal, see sealed_lab/my_events.py)."""
from __future__ import annotations

import logging
import weakref
from datetime import datetime
from typing import Any

from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QCursor, QMouseEvent, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sealed_lab import deck_help
from sealed_lab.types import SetBusy

from .card_grid import CardTile
from .deckbuilder import ImageStore
from .pick_review_table import (
    MISS_PP,
    PICK_COLUMNS,
    PICK_TIPS,
    best_text,
    fill_pick_table,
    make_pick_table,
    missed,
    pick_label,
    rank_text,
    recolor_pick_table,
    value_text,
)
from .widgets import (
    BASIC_NAMES,
    COLOR_NAMES,
    RESULT_TONE_ROLE,
    SET_ICON_H,
    SET_ICON_W,
    ColorPips,
    ElidedLabel,
    FloatingCardPreview,
    FlowLayout,
    ResultBadge,
    ResultBadgeDelegate,
    SetCombo,
    SetInfoStore,
    Splitter,
    TabHeader,
    apply_page_layout,
    bulk_fill,
    empty_state,
    heading_font,
    muted,
    primary_button,
    remember_splitter,
    resizable_columns,
    result_badge_tone,
    row_height,
    semantic,
    short_error,
    sized_font,
)
from .workers import TaskController

log = logging.getLogger(__name__)

COLUMNS = ["Set", "Event", "Date", "Record"]
FILTERS = [("All", None), ("Sealed", "sealed"), ("Draft", "draft")]
FORMAT_NAMES = {"bo1": "Sealed Bo1", "bo3": "Sealed Bo3", "dbo1": "Draft Bo1", "dbo3": "Draft Bo3"}
EMPTY_NO_LOG = "No Arena log found. Start Arena once, then press Refresh."
EMPTY_DETAILED_OFF = ("Arena is not writing detailed logs, so events cannot be read. Turn them on in Arena: Options > Account > "
                      "Detailed Logs (Plugin Support), restart Arena, then press Refresh.")
EMPTY_NO_EVENTS = "No Sealed or Draft events yet. Play or open one in Arena, then press Refresh."
PICKS_LOADING = "Loading the pick-by-pick review..."
CLOSED_TIP = ("This event is over: Arena no longer lists it. Its last matches are in no log on this computer, so the final result is "
              "not known.")
MODEL_TIP = "The set model's score of this deck (0-100: 50 is an average real build, 90 the top 10%)."

_WUBRG = "WUBRG"
_BASIC_COLOR = {"plains": "W", "island": "U", "swamp": "B", "mountain": "R", "forest": "G"}
BEST_PAIR_MIN_EVENTS = 3
CARD_TILE_W = 86
LIST_MIN_W = 290                    # px: narrowest compact event list
DETAILS_MIN_W = 420                 # px: narrowest selected-event details pane
DECK_MIN_H = 140                    # px: narrowest Deck section
REST_MIN_H = 80                     # px: narrowest Rest of the pool section


# ------------------------------------------------------------------ formatting & pure helpers


def record_text(ev: dict) -> str:
    w, l = ev.get("wins"), ev.get("losses")
    closed = ev.get("closed") and not ev.get("completed")
    if w is None or l is None:
        return "Result unknown" if closed else "In progress" if not ev.get("completed") else "—"
    return f"{w}–{l}" + (" (end unknown)" if closed else "" if ev.get("completed") else " (in progress)")


def date_text(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return iso or ""


def short_date_text(iso: str) -> str:
    """Compact human date for the event list (full date + time stays in the tooltip)."""
    try:
        return datetime.fromisoformat(iso).strftime("%b %d, %Y")
    except (TypeError, ValueError):
        return iso or ""


def when_text(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%b %d, %Y %H:%M")
    except (TypeError, ValueError):
        return "never"


def event_short_name(ev: dict) -> str:
    """Event name without the trailing ' — SET' suffix (the set already has its own symbol column)."""
    label = str(ev.get("label") or ev.get("event") or "").strip()
    sc = str(ev.get("set") or "").strip().upper()
    if sc:
        for sep in (" — ", " - ", " – "):
            suffix = f"{sep}{sc}"
            if label.upper().endswith(suffix.upper()) and len(label) > len(suffix):
                return label[: -len(suffix)].strip()
    return label


def _is_trophy(ev: dict) -> bool:
    w = ev.get("wins")
    if w is None:
        return False
    fmt = str(ev.get("fmt") or "")
    target = 3 if fmt == "dbo3" else (4 if fmt == "bo3" else 7)
    return int(w) >= target


def event_color_pair(ev: dict, card_info: dict[int, dict] | None = None) -> str:
    """Primary two-color pair of an event's deck in WUBRG order (e.g. 'WU'), or '' if unknown / mono-color."""
    explicit = str(ev.get("colors") or "").strip().upper()
    if explicit:
        base = explicit.split("+", 1)[0]
        cols = [c for c in _WUBRG if c in base]
        if len(cols) == 2:
            return "".join(cols)

    main = ev.get("main_cards") or []
    if not main:
        return ""

    basic_counts: dict[str, int] = {c: 0 for c in _WUBRG}
    for c in main:
        bc = _BASIC_COLOR.get(str(c.get("name") or "").strip().casefold())
        if bc:
            basic_counts[bc] += int(c.get("n") or 1)

    if card_info:
        by_name = {str(d.get("name") or "").casefold(): d for d in card_info.values() if d.get("name")}
        spell_counts: dict[str, int] = {c: 0 for c in _WUBRG}
        matched = 0
        for c in main:
            nm = str(c.get("name") or "").strip().casefold()
            d = by_name.get(nm)
            if d is None or d.get("is_land"):
                continue
            matched += 1
            n = int(c.get("n") or 1)
            for col in str(d.get("colors") or "").upper():
                if col in spell_counts:
                    spell_counts[col] += n
        if matched > 0:
            ranked = sorted(
                ((cnt, -_WUBRG.index(col), col) for col, cnt in spell_counts.items() if cnt > 0),
                reverse=True,
            )
            if len(ranked) >= 2:
                second_cnt, _, second_col = ranked[1]
                if second_cnt >= 2 or basic_counts.get(second_col, 0) >= 2:
                    top2 = {ranked[0][2], second_col}
                    return "".join(c for c in _WUBRG if c in top2)
            return ""

    # Fallback when card_info is unavailable: use basic lands in the deck.
    ranked_b = sorted(
        ((cnt, -_WUBRG.index(col), col) for col, cnt in basic_counts.items() if cnt >= 2),
        reverse=True,
    )
    if len(ranked_b) >= 2:
        top2 = {ranked_b[0][2], ranked_b[1][2]}
        return "".join(c for c in _WUBRG if c in top2)
    return ""


def event_splash(ev: dict, pair: str, card_info: dict[int, dict] | None = None) -> str:
    """The deck's splash: colors outside its two-color `pair` (WUBRG order) that a spell needs AND a basic land of the deck makes
    ("" when none or unknown).  A gold card cast without a land of its third color is not counted as a splash."""
    explicit = str(ev.get("colors") or "").strip().upper()
    if "+" in explicit:
        return "".join(c for c in _WUBRG if c in explicit.split("+", 1)[1])
    main = ev.get("main_cards") or []
    if not pair or not main or not card_info:
        return ""
    by_name = {str(d.get("name") or "").casefold(): d for d in card_info.values() if d.get("name")}
    basics = {_BASIC_COLOR.get(str(c.get("name") or "").strip().casefold()) for c in main} - {None}
    found: set[str] = set()
    for c in main:
        d = by_name.get(str(c.get("name") or "").strip().casefold())
        if d is None or d.get("is_land"):
            continue
        found.update(ch for ch in str(d.get("colors") or "").upper() if ch in _WUBRG and ch not in pair and ch in basics)
    return "".join(c for c in _WUBRG if c in found)


def summarize_events(events: list[dict], info_by_set: dict[str, dict[int, dict]] | None = None) -> dict[str, Any]:
    """Summary stats for the shown events: counts, won-lost, colored win rate, and best color pair (>= 3 events)."""
    info_map = info_by_set or {}
    n_events = len(events)
    n_sealed = sum(1 for e in events if e.get("kind") == "sealed")
    n_draft = sum(1 for e in events if e.get("kind") == "draft")
    wins = 0
    losses = 0
    n_with_record = 0
    n_trophies = 0
    fmts_with_record: set[str] = set()
    by_pair: dict[str, dict[str, int]] = {}

    for ev in events:
        w, l = ev.get("wins"), ev.get("losses")
        has_rec = w is not None and l is not None
        if has_rec:
            wi, li = int(w), int(l)
            wins += wi
            losses += li
            n_with_record += 1
            if _is_trophy(ev):
                n_trophies += 1
            f = str(ev.get("fmt") or "")
            if f:
                fmts_with_record.add(f)
        sc = str(ev.get("set") or "").upper()
        pair = event_color_pair(ev, info_map.get(sc))
        if pair:
            rec = by_pair.setdefault(pair, {"events": 0, "wins": 0, "losses": 0})
            rec["events"] += 1
            if has_rec:
                rec["wins"] += int(w)
                rec["losses"] += int(l)

    total = wins + losses
    win_rate = (wins / total) if total > 0 else None
    if total == 0 or wins == losses:
        win_rate_tone = "neutral"
    elif wins > losses:
        win_rate_tone = "good"
    else:
        win_rate_tone = "bad"

    bo1_only = bool(fmts_with_record) and fmts_with_record <= {"bo1", "dbo1"}
    bo3_only = bool(fmts_with_record) and fmts_with_record <= {"bo3", "dbo3"}
    unit_label = "Games" if bo1_only else ("Matches" if bo3_only else "Matches / games")

    eligible = [
        (pair, rec)
        for pair, rec in by_pair.items()
        if rec["events"] >= BEST_PAIR_MIN_EVENTS and (rec["wins"] + rec["losses"]) > 0
    ]
    best_pair: dict[str, Any] | None = None
    if eligible:
        def _rank(item: tuple[str, dict[str, int]]):
            pair, rec = item
            tot = rec["wins"] + rec["losses"]
            wr = rec["wins"] / tot if tot else 0.0
            return (rec["wins"], wr, rec["events"], -(_WUBRG.index(pair[0]) * 5 + _WUBRG.index(pair[1])))

        pair, rec = max(eligible, key=_rank)
        tot = rec["wins"] + rec["losses"]
        best_pair = {
            "pair": pair,
            "events": rec["events"],
            "wins": rec["wins"],
            "losses": rec["losses"],
            "win_rate": rec["wins"] / tot if tot else None,
        }

    return {
        "n_events": n_events,
        "n_sealed": n_sealed,
        "n_draft": n_draft,
        "wins": wins,
        "losses": losses,
        "n_with_record": n_with_record,
        "n_trophies": n_trophies,
        "unit_label": unit_label,
        "win_rate": win_rate,
        "win_rate_tone": win_rate_tone,
        "best_pair": best_pair,
    }


def group_event_cards(cards: list[dict], card_info: dict[int, dict] | None = None) -> list[tuple[str, list[dict]]]:
    """Group `[{name, n}]` by mana value (0..6+, then Lands); gracefully falls back when card_info is missing."""
    if not cards:
        return []
    by_name = {str(d.get("name") or "").casefold(): d for d in (card_info or {}).values() if d.get("name")}
    buckets: dict[tuple[int, str], list[dict]] = {}
    any_spell_info = False

    for c in cards:
        name = str(c.get("name") or "").strip()
        if not name:
            continue
        n = int(c.get("n") or 1)
        meta = by_name.get(name.casefold())
        is_land = bool(meta.get("is_land")) if meta is not None else (name in BASIC_NAMES)
        is_basic = bool(meta.get("is_basic")) if meta is not None else (name in BASIC_NAMES)
        colors = str(meta.get("colors") or "") if meta is not None else _BASIC_COLOR.get(name.casefold(), "")
        is_creature = bool(meta.get("is_creature")) if meta is not None else False
        mv = float(meta.get("mana_value") or 0.0) if meta is not None else 0.0
        item = {
            "name": name,
            "n": n,
            "colors": colors,
            "mana_value": mv,
            "is_land": is_land,
            "is_basic": is_basic,
            "is_creature": is_creature,
        }
        if is_land:
            key = (99, "Lands")
        elif meta is not None:
            any_spell_info = True
            imv = max(0, int(round(mv)))
            key = (6, "6+ mana") if imv >= 6 else (imv, f"{imv} mana")
        else:
            key = (98, "Other spells")
        buckets.setdefault(key, []).append(item)

    if not any_spell_info and (98, "Other spells") in buckets:
        buckets[(98, "Spells")] = buckets.pop((98, "Other spells"))

    out: list[tuple[str, list[dict]]] = []
    for key in sorted(buckets):
        items = buckets[key]
        if key[0] == 99:
            items.sort(key=lambda d: (d["is_basic"], d["name"].casefold()))
        else:
            items.sort(key=lambda d: (not d["is_creature"], d["name"].casefold()))
        out.append((key[1], items))
    return out


# ------------------------------------------------------------------ widgets


class _SummaryTile(QFrame):
    """Compact metric card for My Events' top summary row."""

    def __init__(self, caption: str, *, show_pips: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setProperty("card", True)
        self.setBackgroundRole(QPalette.ColorRole.AlternateBase)
        self.setAutoFillBackground(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(1)
        self.caption = muted(QLabel(caption))
        self.caption.setFont(sized_font(self.font(), -1.0))
        val_row = QHBoxLayout()
        val_row.setContentsMargins(0, 0, 0, 0)
        val_row.setSpacing(6)
        self.pips: ColorPips | None = ColorPips(self) if show_pips else None
        if self.pips is not None:
            self.pips.setFont(sized_font(self.font(), -2.0))
            self.pips.hide()
            val_row.addWidget(self.pips, 0, Qt.AlignmentFlag.AlignVCenter)
        self.value = QLabel("—")
        self.value.setFont(sized_font(self.font(), 3.0, bold=True))
        val_row.addWidget(self.value, 0, Qt.AlignmentFlag.AlignVCenter)
        val_row.addStretch(1)
        self.sub = muted(QLabel(""))
        self.sub.setFont(sized_font(self.font(), -1.0))
        self.sub.setWordWrap(True)
        self._role: str | None = None
        lay.addWidget(self.caption)
        lay.addLayout(val_row)
        lay.addWidget(self.sub)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

    def role(self) -> str | None:
        return self._role

    def set(
        self,
        value: str,
        sub: str = "",
        *,
        caption: str | None = None,
        role: str | None = None,
        pips: str = "",
        tip: str = "",
    ) -> None:
        if caption is not None:
            self.caption.setText(caption)
        self.value.setText(value)
        self.sub.setText(sub)
        self.sub.setVisible(bool(sub))
        if self.pips is not None:
            self.pips.set_colors(pips, "")
            self.pips.setVisible(bool(pips))
        self._role = role
        self._apply_colors()
        for w in (self, self.caption, self.value, self.sub):
            w.setToolTip(tip)

    def _apply_colors(self) -> None:
        sem = semantic()
        pal = QApplication.palette()
        vp = self.value.palette()
        if self._role in sem:
            col = sem[self._role]
        elif self._role == "muted":
            col = pal.color(QPalette.ColorRole.PlaceholderText)
        else:
            col = pal.color(QPalette.ColorRole.WindowText)
        vp.setColor(QPalette.ColorRole.WindowText, col)
        self.value.setPalette(vp)

    def _on_theme_changed(self) -> None:
        self._apply_colors()

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.ApplicationPaletteChange:
            self._apply_colors()
        super().changeEvent(event)


class _EventCardTile(CardTile):
    """Card picture tile reusing `CardTile` + `ImageStore` with hover `FloatingCardPreview`."""

    def __init__(
        self,
        store: ImageStore,
        set_code: str,
        card: dict[str, Any],
        width: int,
        *,
        badge: str = "",
        preview: FloatingCardPreview | None = None,
        preview_caption: str = "",
        tooltip: str = "",
        parent: QWidget | None = None,
    ):
        self._preview = preview
        self._preview_caption = preview_caption
        super().__init__(store, set_code, card, width, lines=[], badge=badge, tooltip=tooltip, parent=parent)
        if card.get("name"):
            store.pixmap(set_code, str(card["name"]), width)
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
        if event.button() == Qt.MouseButton.LeftButton and self._preview is not None:
            self._preview.hide()
        super().mousePressEvent(event)


class _ManaGroupCardsView(QScrollArea):
    """Scrollable card picture view grouped by mana value using `CardTile` + `ImageStore`."""

    def __init__(self, store: ImageStore, preview: FloatingCardPreview, card_w: int = CARD_TILE_W,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.store = store
        self._preview = preview
        self.card_w = int(card_w)
        self.tiles: list[_EventCardTile] = []
        self.groups: list[tuple[str, list[_EventCardTile]]] = []
        self._sections: list[QWidget] = []
        self._flows: list[tuple[QWidget, FlowLayout]] = []

        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setStyleSheet("QScrollArea { background: transparent; } QScrollArea > QWidget > QWidget { background: transparent; }")

        self._host = QWidget()
        self._vlay = QVBoxLayout(self._host)
        self._vlay.setContentsMargins(2, 2, 2, 2)
        self._vlay.setSpacing(8)
        self._empty = muted(QLabel(""))
        self._empty.setWordWrap(True)
        self._empty.hide()
        self._vlay.addWidget(self._empty)
        self._vlay.addStretch(1)
        self.setWidget(self._host)

    def set_cards(
        self,
        set_code: str,
        cards: list[dict],
        card_info: dict[int, dict] | None = None,
        *,
        zone_label: str = "deck",
        empty_text: str = "",
    ) -> None:
        self._preview.hide()
        for w in self._sections:
            self._vlay.removeWidget(w)
            w.hide()
            w.setParent(None)
            w.deleteLater()
        self._sections.clear()
        self._flows.clear()
        self.tiles.clear()
        self.groups.clear()

        grouped = group_event_cards(cards, card_info)
        if not grouped:
            self._empty.setText(empty_text)
            self._empty.setVisible(bool(empty_text))
            self.verticalScrollBar().setValue(0)
            return

        self._empty.hide()
        sc = str(set_code or "").upper()
        self.store.prefetch(sc, [c["name"] for _g, items in grouped for c in items])

        insert_at = self._vlay.count() - 1      # keep the bottom stretch last
        hdr_font = sized_font(self.font(), -0.5, bold=True)
        for group_label, items in grouped:
            sec = QWidget(self._host)
            slay = QVBoxLayout(sec)
            slay.setContentsMargins(0, 0, 0, 0)
            slay.setSpacing(4)
            total_n = sum(int(c["n"]) for c in items)
            hdr = muted(QLabel(f"{group_label} ({total_n})"))
            hdr.setFont(hdr_font)
            slay.addWidget(hdr)
            row_w = QWidget(sec)
            flow = FlowLayout(row_w, spacing=6)
            group_tiles: list[_EventCardTile] = []
            for c in items:
                n = int(c["n"])
                badge = f"{n}×" if n > 1 else ""
                cap = f"{n}× in {zone_label}" + (f" · {group_label}" if group_label not in ("Spells", "Other spells") else "")
                tip = f"{n}× {c['name']}"
                tile = _EventCardTile(
                    self.store,
                    sc,
                    c,
                    self.card_w,
                    badge=badge,
                    preview=self._preview,
                    preview_caption=cap,
                    tooltip=tip,
                    parent=row_w,
                )
                flow.addWidget(tile)
                tile.show()
                group_tiles.append(tile)
                self.tiles.append(tile)
            slay.addWidget(row_w)
            self._vlay.insertWidget(insert_at, sec)
            insert_at += 1
            sec.show()
            self._sections.append(sec)
            self._flows.append((row_w, flow))
            self.groups.append((group_label, group_tiles))
        self.verticalScrollBar().setValue(0)
        self._relayout()

    def _relayout(self) -> None:
        vw = max(self.viewport().width() - 8, self.card_w + 12)
        for row_w, flow in self._flows:
            flow.invalidate()
            h = flow.heightForWidth(vw)
            if h > 0:
                row_w.setMinimumHeight(h)

    def _on_theme_changed(self) -> None:
        for t in self.tiles:
            t.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        QTimer.singleShot(0, self, self._relayout)


# ------------------------------------------------------------------ tab


class MyEventsTab(QWidget):
    errorOccurred = Signal(str, str)                      # (short message, full traceback)
    logMessage = Signal(str)
    statusMessage = Signal(str)
    openInBuilderRequested = Signal(str, str, str)        # (set_code, fmt, arena_text)
    eventsLoaded = Signal(object)                         # the journal's events (newest first) after each refresh

    def __init__(self, api: Any, parent: QWidget | None = None):
        super().__init__(parent)
        self.api = api
        self.events: list[dict] = []                      # every journal event, newest first
        self.shown: list[dict] = []                       # the rows of the table
        self._info: dict = {}                             # result of the last refresh
        self._card_info_cache: dict[str, dict[int, dict]] = {}
        self._set_store = SetInfoStore.for_api(api)
        self._set_store.updated.connect(self._refresh_set_visuals)
        self._image_store = ImageStore.for_api(api)
        self._preview = FloatingCardPreview(self._image_store, self)
        self._loaded = False
        self._again = False
        self._want_review: str | None = None              # the event whose pick review is shown (or to be shown)
        self._review_busy: str | None = None              # the key the review worker is loading
        self._reviews: dict[str, dict] = {}               # loaded reviews by event key, until the next refresh
        self._review_failed: set[str] = set()
        self._help_set: str | None = None                 # set whose lazy deck_help background job is running
        self._help_want: str | None = None
        self._help_failed: set[str] = set()
        self._help_busy: set[str] = set()

        self.review_task = TaskController(self)
        self.review_task.result.connect(self._on_review_result)
        self.review_task.error.connect(self._on_review_error)
        self.review_task.ended.connect(self._on_review_ended)

        self.help_task = TaskController(self)
        self.help_task.result.connect(self._on_help_result)
        self.help_task.error.connect(self._on_help_error)
        self.help_task.ended.connect(self._on_help_ended)

        self.task = TaskController(self)
        self.task.result.connect(self._on_result)
        self.task.error.connect(self._on_error)
        self.task.ended.connect(self._on_ended)

        # ---- Header
        self.header = TabHeader("My Events")
        self.refresh_btn = primary_button("Refresh from Arena log")
        self.refresh_btn.setToolTip("Read Arena's Player.log and Player-prev.log and add the Sealed and Draft events in them to your "
                                    "list.  Events are kept here even after Arena forgets them.")
        self.refresh_btn.clicked.connect(self.refresh)
        self.header.add(self.refresh_btn)
        self.header.add(QLabel("Show:"))
        self.filter_combo = QComboBox()
        for label, kind in FILTERS:
            self.filter_combo.addItem(label, kind)
        self.filter_combo.currentIndexChanged.connect(lambda _i: self._fill_table())
        self.header.add(self.filter_combo)
        self.set_filter_combo = SetCombo(api)
        self.set_filter_combo.setMinimumContentsLength(8)
        self.set_filter_combo.setMaximumWidth(220)
        self.set_filter_combo.set_codes([], prepend=[("All sets", None)], default_index=0)
        self.set_filter_combo.setToolTip("Filter your events and summary by set")
        self.set_filter_combo.currentIndexChanged.connect(lambda _i: self._fill_table())
        self.header.add(self.set_filter_combo)
        self.stats_btn = QPushButton("Your stats")
        self.stats_btn.setCheckable(True)
        self.stats_btn.setToolTip("How you draft and build: the color pairs you play, your colors and splashes, and your results by "
                                  "event, for the events shown. Click an event in the list to go back to it.")
        self.stats_btn.toggled.connect(self._show_stats)
        self.header.add(self.stats_btn)
        self.info_label = self.header.status                  # the header's muted status line

        # ---- Top summary strip (updates for the events shown)
        self.summary_bar = QWidget()
        sum_lay = QHBoxLayout(self.summary_bar)
        sum_lay.setContentsMargins(0, 0, 0, 0)
        sum_lay.setSpacing(8)
        self.tile_events = _SummaryTile("Events")
        self.tile_record = _SummaryTile("Matches / games")
        self.tile_winrate = _SummaryTile("Win rate")
        self.tile_best_pair = _SummaryTile("Best color pair", show_pips=True)
        for tile in (self.tile_events, self.tile_record, self.tile_winrate, self.tile_best_pair):
            sum_lay.addWidget(tile, 1)
        self.summary_bar.hide()

        self.empty_label = empty_state("")
        self.empty_label.hide()

        # ---- Left pane: compact event list (one compact line per event)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(row_height(self.table.font(), 28))
        self.table.setIconSize(QSize(SET_ICON_W, SET_ICON_H))
        self.table.setItemDelegate(ResultBadgeDelegate(self.table))
        self.table.setMinimumWidth(LIST_MIN_W)
        resizable_columns(self.table, "my_events_list", flex=1, pad={0: 8, 3: ResultBadgeDelegate.PAD_H})
        self.table.itemSelectionChanged.connect(self._show_details)

        # ---- Right pane: selected event details + card pictures / text / pick-by-pick review
        self.detail_set_icon = QLabel()
        self.detail_set_icon.setFixedSize(SET_ICON_W, SET_ICON_H)
        self.detail_set_icon.hide()
        self.detail_head = ElidedLabel("", min_chars=14)
        self.detail_head.setFont(heading_font(self.font(), 2))
        self.detail_badge = ResultBadge("", "neutral")
        self.detail_badge.hide()
        self.detail_meta = muted(ElidedLabel("", min_chars=18))
        self.detail_meta.hide()
        self.warn_label = muted(QLabel(""))
        self.warn_label.setWordWrap(True)
        self.warn_label.hide()

        self.view_deck_btn = QPushButton("Deck")
        self.view_picks_btn = QPushButton("Pick by pick")
        self.view_picks_btn.setToolTip("Review every pick of this draft against the model's ratings")
        for b in (self.view_deck_btn, self.view_picks_btn):
            b.setCheckable(True)
            b.setAutoExclusive(True)
        self.view_deck_btn.setChecked(True)
        self.view_deck_btn.clicked.connect(self._switch_view)
        self.view_picks_btn.clicked.connect(self._switch_view)

        view_row = QHBoxLayout()
        view_row.setContentsMargins(0, 0, 0, 0)
        view_row.setSpacing(6)
        view_row.addWidget(self.view_deck_btn)
        view_row.addWidget(self.view_picks_btn)
        self.view_bar = QWidget()
        self.view_bar.setLayout(view_row)

        self.show_text_btn = QPushButton("Show as text")
        self.show_text_btn.setCheckable(True)
        self.show_text_btn.setToolTip("Switch between card pictures and the plain text deck list")
        self.show_text_btn.toggled.connect(self._sync_deck_mode)

        self.builder_btn = QPushButton("Open in Deck Builder")
        self.builder_btn.clicked.connect(self.open_in_builder)
        self.builder_btn.setEnabled(False)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(8)
        title_row.addWidget(self.detail_set_icon, 0, Qt.AlignmentFlag.AlignVCenter)
        title_row.addWidget(self.detail_head, 1)
        title_row.addWidget(self.detail_badge, 0, Qt.AlignmentFlag.AlignVCenter)

        action_row = QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.setSpacing(8)
        action_row.addWidget(self.view_bar)
        action_row.addWidget(self.show_text_btn)
        action_row.addStretch(1)
        action_row.addWidget(self.builder_btn)

        # Deck & Rest panes: each supports Card pictures (default) or Plain text ("Show as text")
        self.deck_title = QLabel("Deck")
        self.deck_title.setFont(sized_font(self.font(), 0, bold=True))
        self.deck_cards_view = _ManaGroupCardsView(self._image_store, self._preview)
        self.deck_list = QListWidget()
        self.deck_mode_stack = QStackedWidget()
        self.deck_mode_stack.addWidget(self.deck_cards_view)
        self.deck_mode_stack.addWidget(self.deck_list)

        deck_pane = QWidget()
        deck_col = QVBoxLayout(deck_pane)
        deck_col.setContentsMargins(0, 0, 0, 0)
        deck_col.setSpacing(4)
        deck_col.addWidget(self.deck_title)
        deck_col.addWidget(self.deck_mode_stack, 1)
        deck_pane.setMinimumHeight(DECK_MIN_H)

        self.rest_title = QLabel("Rest of the pool")
        self.rest_title.setFont(sized_font(self.font(), 0, bold=True))
        self.rest_cards_view = _ManaGroupCardsView(self._image_store, self._preview)
        self.rest_list = QListWidget()
        self.rest_mode_stack = QStackedWidget()
        self.rest_mode_stack.addWidget(self.rest_cards_view)
        self.rest_mode_stack.addWidget(self.rest_list)

        rest_pane = QWidget()
        rest_col = QVBoxLayout(rest_pane)
        rest_col.setContentsMargins(0, 0, 0, 0)
        rest_col.setSpacing(4)
        rest_col.addWidget(self.rest_title)
        rest_col.addWidget(self.rest_mode_stack, 1)
        rest_pane.setMinimumHeight(REST_MIN_H)

        self.deck_split = Splitter(Qt.Orientation.Vertical)           # Deck | Rest of the pool
        self.deck_split.setChildrenCollapsible(False)
        self.deck_split.addWidget(deck_pane)
        self.deck_split.addWidget(rest_pane)
        self.deck_split.setStretchFactor(0, 3)
        self.deck_split.setStretchFactor(1, 1)
        self.deck_split.setSizes([360, 140])
        remember_splitter(self.deck_split, "myevents/deck")

        # Picks review page
        self.picks_values_label = muted(QLabel(""))
        self.picks_values_label.setWordWrap(True)
        self.picks_note_label = muted(QLabel(""))
        self.picks_note_label.setWordWrap(True)
        self.picks_help_label = muted(QLabel(deck_help.WORKING_NOTE))
        self.picks_help_label.setWordWrap(True)
        self.picks_help_label.hide()
        self.picks_label = muted(QLabel(""))                # the reason when there is no review (empty state)
        self.picks_label.setWordWrap(True)
        self.picks_table = make_pick_table("my_events_picks")
        self._pick_rows: list[dict] = []

        picks_col = QVBoxLayout()
        picks_col.setContentsMargins(0, 0, 0, 0)
        picks_col.addWidget(self.picks_values_label)
        picks_col.addWidget(self.picks_note_label)
        picks_col.addWidget(self.picks_help_label)
        picks_col.addWidget(self.picks_label)
        picks_col.addWidget(self.picks_table, 1)
        picks_page = QWidget()
        picks_page.setLayout(picks_col)

        self.stack = QStackedWidget()
        self.stack.addWidget(self.deck_split)
        self.stack.addWidget(picks_page)

        details_w = QWidget()
        details_w.setMinimumWidth(DETAILS_MIN_W)
        det_col = QVBoxLayout(details_w)
        det_col.setContentsMargins(0, 0, 0, 0)
        det_col.setSpacing(6)
        det_col.addLayout(title_row)
        det_col.addWidget(self.detail_meta)
        det_col.addLayout(action_row)
        det_col.addWidget(self.warn_label)
        det_col.addWidget(self.stack, 1)

        self.split = Splitter(Qt.Orientation.Horizontal)              # Event list | Selected event details
        self.split.setChildrenCollapsible(False)
        from .my_stats import MyStatsPage

        self.stats_page = MyStatsPage()
        self.stats_page.setMinimumWidth(DETAILS_MIN_W)
        self.right_stack = QStackedWidget()                               # the selected event, or Your stats
        self.right_stack.addWidget(details_w)
        self.right_stack.addWidget(self.stats_page)
        self.details_w = details_w
        self.table.clicked.connect(lambda _i: self.stats_btn.setChecked(False))
        self.split.addWidget(self.table)
        self.split.addWidget(self.right_stack)
        self.split.setStretchFactor(0, 3)
        self.split.setStretchFactor(1, 7)
        self.split.setSizes([430, 850])
        remember_splitter(self.split, "myevents/main")

        lay = apply_page_layout(QVBoxLayout(self))
        lay.addWidget(self.header)
        lay.addWidget(self.summary_bar)
        lay.addWidget(self.empty_label, 1)
        lay.addWidget(self.split, 1)
        self._show_details()

    def _on_theme_changed(self) -> None:
        self._refresh_set_visuals()
        self.table.viewport().update()
        for tile in (self.tile_events, self.tile_record, self.tile_winrate, self.tile_best_pair):
            tile._on_theme_changed()
        self.deck_cards_view._on_theme_changed()
        self.rest_cards_view._on_theme_changed()
        if self._pick_rows:
            recolor_pick_table(self.picks_table, self._pick_rows)
            self.picks_table.viewport().update()

    def _refresh_set_visuals(self) -> None:
        col = QApplication.palette().color(QPalette.ColorRole.Text)
        for r, ev in enumerate(self.shown):
            it = self.table.item(r, 0)
            sc = str(ev.get("set") or "").strip().upper()
            if it is not None and sc:
                it.setIcon(self._set_store.icon(sc, color=col))
                full = self._set_store.name(sc)
                it.setToolTip(f"{full} ({sc})" if full else sc)
        ev = self.selected_event()
        if ev is not None:
            sc = str(ev.get("set") or "").strip().upper()
            if sc:
                dpr = QApplication.primaryScreen().devicePixelRatio() if QApplication.primaryScreen() else 1.0
                self.detail_set_icon.setPixmap(self._set_store.pixmap(sc, color=col, dpr=dpr))
                self.detail_set_icon.show()
                full = self._set_store.name(sc)
                title = event_short_name(ev)
                self.detail_head.setText(f"{title} — {full}" if full else (f"{title} — {sc}" if sc else title))
        self.set_filter_combo.refresh_set_items()

    def hideEvent(self, event) -> None:
        self._preview.hide()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self._preview.hide()
        super().closeEvent(event)

    # ------------------------------------------------------------------ loading
    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._loaded:
            self._loaded = True
            QTimer.singleShot(0, self.refresh)

    def refresh(self) -> None:
        """Read the Arena log into the journal and show the journal, off the GUI thread."""
        api = self.api

        def job(progress, cancel):
            info = api.refresh_my_events()
            events = api.my_events()
            card_infos: dict[str, dict[int, dict]] = {}
            ci_fn = getattr(api, "card_info", None)
            if ci_fn is not None:
                for sc in dict.fromkeys(str(e.get("set") or "").strip().upper() for e in events if e.get("set")):
                    try:
                        got = ci_fn(sc)
                        if isinstance(got, dict) and got:
                            card_infos[sc] = got
                    except Exception:  # noqa: BLE001 - card pictures still work without card_info
                        log.debug("card_info(%s) unavailable for My Events", sc, exc_info=True)
            return dict(info=info, events=events, card_infos=card_infos)

        if not self.task.run(job, label="my events"):
            self._again = True
            return
        self.refresh_btn.setEnabled(False)
        self.header.set_status("Reading the Arena log...")

    def _on_result(self, res: Any) -> None:
        self._info = dict(res.get("info") or {})
        self.events = list(res.get("events") or [])
        for sc, ci in (res.get("card_infos") or {}).items():
            if ci:
                self._card_info_cache[sc] = ci
        self._reviews.clear()                              # a refresh may have stored more picks
        self._review_failed.clear()
        self._help_busy.clear()
        self._help_failed.clear()
        for w in self._info.get("warnings") or []:
            self.logMessage.emit(f"My events: {w}")
        i = self._info
        if i.get("added") or i.get("updated"):
            self.statusMessage.emit(f"My events: {i.get('added', 0)} new, {i.get('updated', 0)} updated")
        self._rebuild_set_filter()
        self._fill_table()
        self.eventsLoaded.emit(list(self.events))

    def _on_error(self, tb: str) -> None:
        self.header.set_status("The Arena log could not be read.")
        self.errorOccurred.emit(short_error(tb), tb)

    def _on_ended(self) -> None:
        self.refresh_btn.setEnabled(True)
        if self._again:
            self._again = False
            self.refresh()

    def _rebuild_set_filter(self) -> None:
        """Populate the set filter newest first (release date when known, else newest event)."""
        seen_order: list[str] = []
        for e in self.events:
            sc = str(e.get("set") or "").strip().upper()
            if sc and sc not in seen_order:
                seen_order.append(sc)
        if seen_order:
            self._set_store.ensure_codes(seen_order)
            # Release order newest first when metadata has released_at; ties keep event recency (already newest first).
            idx_of = {sc: i for i, sc in enumerate(seen_order)}

            def _sort_key(sc: str):
                meta = self._set_store._meta.get(sc) or {}
                rel = str(meta.get("released_at") or "")
                return (0 if rel else 1, "" if not rel else "".join(chr(0x10FFFF - ord(ch)) for ch in rel), idx_of[sc])

            seen_order.sort(key=_sort_key)
        keep = self.set_filter_combo.currentData()
        self.set_filter_combo.set_codes(seen_order, prepend=[("All sets", None)], keep=keep, default_index=0)

    def _info_for_set(self, set_code: str) -> dict[int, dict]:
        sc = str(set_code or "").strip().upper()
        if not sc:
            return {}
        hit = self._card_info_cache.get(sc)
        if hit is not None:
            return hit
        if getattr(self.api, "IS_FAKE", False):
            ci_fn = getattr(self.api, "card_info", None)
            if ci_fn is not None:
                try:
                    got = ci_fn(sc)
                    if isinstance(got, dict) and got:
                        self._card_info_cache[sc] = got
                        return got
                except Exception:  # noqa: BLE001
                    pass
        return {}

    # ------------------------------------------------------------------ table & summary
    @bulk_fill('table')
    def _fill_table(self) -> None:
        kind = self.filter_combo.currentData()
        set_filter = self.set_filter_combo.currentData()
        keep = self.selected_key()
        self.shown = [
            e for e in self.events
            if (kind is None or e.get("kind") == kind)
            and (set_filter is None or str(e.get("set") or "").strip().upper() == set_filter)
        ]
        codes = [str(e.get("set") or "").strip().upper() for e in self.shown if e.get("set")]
        if codes:
            self._set_store.ensure_codes(codes)
        col_text = QApplication.palette().color(QPalette.ColorRole.Text)

        self.table.blockSignals(True)
        self.table.setRowCount(len(self.shown))
        for r, ev in enumerate(self.shown):
            sc = str(ev.get("set") or "").strip().upper()
            ev_name = event_short_name(ev)
            d_short = short_date_text(ev.get("first_seen", ""))
            d_full = date_text(ev.get("first_seen", ""))
            rec_txt = record_text(ev)
            fmt_txt = FORMAT_NAMES.get(ev.get("fmt"), str(ev.get("fmt") or ""))
            score = ev.get("model_score")
            tone = result_badge_tone(
                ev.get("wins"),
                ev.get("losses"),
                completed=bool(ev.get("completed")),
                fmt=str(ev.get("fmt") or ""),
            )

            it_set = QTableWidgetItem(sc or "—")
            if sc:
                it_set.setIcon(self._set_store.icon(sc, color=col_text))
                full = self._set_store.name(sc)
                it_set.setToolTip(f"{full} ({sc})" if full else sc)

            it_ev = QTableWidgetItem(ev_name)
            ev_tip_parts = [p for p in (ev_name, fmt_txt, sc) if p]
            if score is not None:
                ev_tip_parts.append(f"Model score {score:.0f}")
            it_ev.setToolTip(" · ".join(ev_tip_parts))

            it_date = QTableWidgetItem(d_short)
            it_date.setToolTip(d_full)

            it_rec = QTableWidgetItem(rec_txt)
            it_rec.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            it_rec.setData(RESULT_TONE_ROLE, tone)
            if ev.get("closed") and not ev.get("completed"):
                it_rec.setToolTip(CLOSED_TIP)
            else:
                it_rec.setToolTip(f"{rec_txt} ({fmt_txt})" if fmt_txt else rec_txt)

            for c, it in enumerate((it_set, it_ev, it_date, it_rec)):
                self.table.setItem(r, c, it)
        self.table.blockSignals(False)
        row = next((i for i, e in enumerate(self.shown) if e.get("key") == keep), 0 if self.shown else -1)
        if row >= 0:
            self.table.selectRow(row)
        self._update_summary()
        self._show_details()
        self._update_status()

    def _update_summary(self) -> None:
        info_map = {
            sc: self._info_for_set(sc)
            for sc in {str(e.get("set") or "").strip().upper() for e in self.shown if e.get("set")}
        }
        s = summarize_events(self.shown, info_map)
        n = s["n_events"]
        parts = []
        if s["n_draft"]:
            parts.append(f"{s['n_draft']} Draft")
        if s["n_sealed"]:
            parts.append(f"{s['n_sealed']} Sealed")
        self.tile_events.set(str(n), " · ".join(parts), tip="Events matching the current filters")

        tot = s["wins"] + s["losses"]
        rec_val = f"{s['wins']}–{s['losses']}" if tot > 0 else "—"
        rec_sub_parts = []
        if s["n_trophies"]:
            rec_sub_parts.append(f"{s['n_trophies']} {'trophy' if s['n_trophies'] == 1 else 'trophies'}")
        if s["n_with_record"] < n:
            rec_sub_parts.append(f"{s['n_with_record']} with record")
        self.tile_record.set(
            rec_val,
            " · ".join(rec_sub_parts),
            caption=s["unit_label"],
            tip="Total won–lost across shown events with a recorded result",
        )

        wr = s["win_rate"]
        wr_val = f"{100.0 * wr:.1f}%" if wr is not None else "—"
        wr_role = s["win_rate_tone"] if s["win_rate_tone"] in ("good", "bad") else "muted"
        wr_sub = f"from {tot} {s['unit_label'].lower()}" if tot > 0 else "No recorded results yet"
        self.tile_winrate.set(
            wr_val,
            wr_sub,
            role=wr_role,
            tip="Overall win rate of shown events (green above 50%, red below 50%, grey at 50% or unknown)",
        )

        bp = s["best_pair"]
        if bp is not None:
            pair = bp["pair"]
            full_pair = " / ".join(COLOR_NAMES.get(c, c) for c in pair)
            self.tile_best_pair.set(
                pair,
                f"{bp['wins']}–{bp['losses']} · {bp['events']} events",
                pips=pair,
                tip=f"{full_pair} ({pair}): most wins among color pairs with at least {BEST_PAIR_MIN_EVENTS} events shown",
            )
        else:
            self.tile_best_pair.set(
                "—",
                f"Needs {BEST_PAIR_MIN_EVENTS}+ events in a pair" if n else "",
                role="muted",
                pips="",
                tip=f"Color pair with the most wins (requires at least {BEST_PAIR_MIN_EVENTS} events in the same pair)",
            )
        self.summary_bar.setVisible(bool(self.shown))
        scope = " · ".join(x for x in (self.filter_combo.currentText() if self.filter_combo.currentIndex() > 0 else "",
                                         self.set_filter_combo.currentText() if self.set_filter_combo.currentIndex() > 0 else "") if x)
        def colors_of(ev: dict) -> str:
            info = info_map.get(str(ev.get("set") or "").strip().upper())
            pair = event_color_pair(ev, info)
            splash = event_splash(ev, pair, info)
            return f"{pair}+{splash}" if pair and splash else pair

        self.stats_page.set_events(self.shown, colors_of, scope)

    def _show_stats(self, on: bool) -> None:
        self.right_stack.setCurrentWidget(self.stats_page if on else self.details_w)

    def _update_status(self) -> None:
        i = self._info
        n = len(self.events)
        self.header.set_status(f"{n} event{'s' if n != 1 else ''} in your journal · last refresh {when_text(i.get('last_refresh', ''))}")
        msg = ""
        if not self.events:
            if i.get("log_found") is False:
                msg = EMPTY_NO_LOG
            elif i.get("detailed_logs") is False:
                msg = EMPTY_DETAILED_OFF
            else:
                msg = EMPTY_NO_EVENTS
        elif not self.shown:
            msg = "No events match these filters yet."
        self.empty_label.setText(msg)
        self.empty_label.setVisible(bool(msg))
        self.split.setVisible(bool(self.shown))
        self.summary_bar.setVisible(bool(self.shown))

    # ------------------------------------------------------------------ details
    def selected_event(self) -> dict | None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows or rows[0].row() >= len(self.shown):
            return None
        return self.shown[rows[0].row()]

    def selected_key(self) -> str | None:
        ev = self.selected_event()
        return None if ev is None else ev.get("key")

    @staticmethod
    def _fill_list(lst: QListWidget, cards: list[dict]) -> int:
        lst.clear()
        total = 0
        for c in cards:
            lst.addItem(QListWidgetItem(f"{c['n']} {c['name']}"))
            total += int(c["n"])
        return total

    def _sync_deck_mode(self, as_text: bool | None = None) -> None:
        text_mode = self.show_text_btn.isChecked() if as_text is None else bool(as_text)
        self._preview.hide()
        idx = 1 if text_mode else 0
        self.deck_mode_stack.setCurrentIndex(idx)
        self.rest_mode_stack.setCurrentIndex(idx)

    def _show_details(self) -> None:
        self._preview.hide()
        ev = self.selected_event()
        if ev is None:
            self._fill_list(self.deck_list, [])
            self._fill_list(self.rest_list, [])
            self.deck_cards_view.set_cards("", [], None)
            self.rest_cards_view.set_cards("", [], None)
            self.deck_title.setText("Deck")
            self.rest_title.setText("Rest of the pool")
            self.detail_set_icon.hide()
            self.detail_head.setText("")
            self.detail_badge.hide()
            self.detail_meta.setText("")
            self.detail_meta.hide()
            self._want_review = None
            self.view_bar.hide()
            self.show_text_btn.hide()
            self.stack.setCurrentIndex(0)
            self.warn_label.setText("")
            self.warn_label.hide()
            self.builder_btn.setEnabled(False)
            return

        sc = str(ev.get("set") or "").strip().upper()
        info = self._info_for_set(sc)
        main_cards = ev.get("main_cards") or []
        rest_cards = ev.get("rest_cards") or []
        nm = self._fill_list(self.deck_list, main_cards)
        nr = self._fill_list(self.rest_list, rest_cards)
        self.deck_cards_view.set_cards(
            sc,
            main_cards,
            info,
            zone_label="deck",
            empty_text="Arena has not recorded a deck for this event yet.",
        )
        self.rest_cards_view.set_cards(
            sc,
            rest_cards,
            info,
            zone_label="rest of pool",
            empty_text="No extra cards in the pool.",
        )
        self.deck_title.setText(f"Deck ({nm} cards)" if nm else "Deck")
        self.rest_title.setText(f"Rest of the pool ({nr} cards)" if nr else "Rest of the pool")

        tone = result_badge_tone(
            ev.get("wins"),
            ev.get("losses"),
            completed=bool(ev.get("completed")),
            fmt=str(ev.get("fmt") or ""),
        )
        title = event_short_name(ev)
        if sc:
            col = QApplication.palette().color(QPalette.ColorRole.Text)
            dpr = QApplication.primaryScreen().devicePixelRatio() if QApplication.primaryScreen() else 1.0
            self.detail_set_icon.setPixmap(self._set_store.pixmap(sc, color=col, dpr=dpr))
            self.detail_set_icon.show()
            full = self._set_store.name(sc)
            self.detail_head.setText(f"{title} — {full}" if full else f"{title} — {sc}")
        else:
            self.detail_set_icon.hide()
            self.detail_head.setText(title)
        self.detail_badge.set_result(record_text(ev), tone)
        self.detail_badge.show()

        meta_parts: list[str] = []
        when = date_text(ev.get("first_seen", ""))
        if when:
            meta_parts.append(when)
        fmt_txt = FORMAT_NAMES.get(ev.get("fmt"), str(ev.get("fmt") or ""))
        if fmt_txt:
            meta_parts.append(fmt_txt)
        pair = event_color_pair(ev, info)
        if pair:
            meta_parts.append(pair)
        score = ev.get("model_score")
        if score is not None:
            meta_parts.append(f"Model score {score:.0f}")
        n_pool = ev.get("n_cards", len(ev.get("pool") or []))
        if n_pool:
            meta_parts.append(f"{n_pool} cards")
        self.detail_meta.setText(" · ".join(meta_parts))
        self.detail_meta.setToolTip(MODEL_TIP if score is not None else "")
        self.detail_meta.setVisible(bool(meta_parts))

        draft = ev.get("kind") == "draft"
        self.view_bar.setVisible(draft)
        if not draft:
            self.view_deck_btn.setChecked(True)
        self._want_review = ev.get("key") if draft else None
        self._switch_view()

        notes = []
        if not nm:
            notes.append("Arena has not recorded a deck for this event yet.")
        can = bool(ev.get("builder_text") or ev.get("pool_text")) and bool(ev.get("set"))
        if not can:
            notes.append("The card names of this event are not known yet (the set's card list is missing).")
        self.warn_label.setText(" ".join(notes))
        self.warn_label.setVisible(bool(notes))
        self.builder_btn.setEnabled(can)

    # ------------------------------------------------------------------ pick-by-pick review
    def _switch_view(self) -> None:
        self._preview.hide()
        picks = self.view_picks_btn.isChecked() and not self.view_bar.isHidden()
        self.stack.setCurrentIndex(1 if picks else 0)
        self.show_text_btn.setVisible((not picks) and self.selected_event() is not None)
        if picks:
            self._show_review()

    def _show_review(self) -> None:
        key = self._want_review
        if key is None:
            return
        rev = self._reviews.get(key)
        if rev is None:
            failed = key in self._review_failed
            self._clear_picks("The pick review could not be loaded." if failed else PICKS_LOADING)
            if not failed:
                self._load_review()
            return
        self._fill_picks(rev)

    def _load_review(self) -> None:
        """Load the wanted review off the GUI thread; while a worker is busy the wish stays in `_want_review` and `_on_review_ended`
        runs it (a result for another event than the wanted one is dropped)."""
        key = self._want_review
        if key is None or key in self._reviews or key in self._review_failed:
            return
        api = self.api

        def job(progress, cancel):
            return dict(key=key, review=api.my_event_review(key))
        if self.review_task.run(job, label="my event review"):
            self._review_busy = key

    def _on_review_result(self, res: Any) -> None:
        key = res.get("key")
        self._reviews[key] = dict(res.get("review") or {})
        if key == self._want_review and self.stack.currentIndex() == 1:
            self._fill_picks(self._reviews[key])

    def _on_review_error(self, tb: str) -> None:
        if self._review_busy:
            self._review_failed.add(self._review_busy)
        log.info("my event review failed: %s", tb)
        if self._review_busy == self._want_review and self.stack.currentIndex() == 1:
            self._clear_picks("The pick review could not be loaded.")

    def _on_review_ended(self) -> None:
        self._review_busy = None
        if self._want_review is not None and self.stack.currentIndex() == 1:
            self._show_review()

    def _clear_picks(self, reason: str) -> None:
        self._pick_rows = []
        self.picks_table.setRowCount(0)
        self.picks_table.hide()
        self.picks_values_label.hide()
        self.picks_note_label.hide()
        self.picks_help_label.hide()
        self.picks_label.setText(reason)
        self.picks_label.show()

    @bulk_fill('picks_table')
    def _fill_picks(self, rev: dict) -> None:
        rows = list(rev.get("rows") or [])
        if not rev.get("available") or not rows:
            self._clear_picks(rev.get("reason") or "No picks to show.")
            return
        self.picks_label.hide()
        self.picks_values_label.setText(f"Values from: {rev.get('values_from')}" if rev.get("values_from") else "")
        self.picks_values_label.setVisible(bool(rev.get("values_from")))
        self.picks_note_label.setText(str(rev.get("note") or ""))
        self.picks_note_label.setVisible(bool(rev.get("note")))
        ev = self.selected_event()
        sc = str(rev.get("set_code") or (ev.get("set") if ev else "") or "").upper()
        pending = (
            bool(rev.get("deck_help_pending"))
            and bool(sc)
            and getattr(self.api, "ensure_deck_help", None) is not None
            and sc not in self._help_failed
            and sc not in self._help_busy
        )
        self.picks_help_label.setVisible(pending)
        if pending:
            self._start_deck_help(sc)
        self._pick_rows = rows
        fill_pick_table(self.picks_table, rows)
        self.picks_table.show()

    def _start_deck_help(self, set_code: str) -> None:
        sc = str(set_code or "").upper()
        fn = getattr(self.api, "ensure_deck_help", None)
        if not sc or fn is None or sc in self._help_failed or sc in self._help_busy:
            return
        if self.help_task.running:
            if self._help_set != sc:
                self._help_want = sc
            return
        self._help_set = sc
        self._help_want = None

        def job(progress=None, cancel=None):
            try:
                ok = bool(fn(sc, progress=progress, cancel=cancel))
                return dict(set_code=sc, done=ok, busy=False)
            except SetBusy:
                return dict(set_code=sc, done=False, busy=True)

        self.help_task.run(job, label=f"deck help {sc}")

    def _on_help_result(self, res: Any) -> None:
        if not isinstance(res, dict):
            return
        sc = str(res.get("set_code") or "").upper()
        if not sc:
            return
        ev = self.selected_event()
        cur_sc = str((ev or {}).get("set") or "").upper()
        if res.get("busy"):
            self._help_busy.add(sc)
            if cur_sc == sc:
                self.picks_help_label.hide()
            return
        if not res.get("done"):
            self._help_failed.add(sc)
            if cur_sc == sc:
                self.picks_help_label.hide()
            return
        self._help_failed.discard(sc)
        self._help_busy.discard(sc)
        # Drop cached reviews for this set so opening or refreshing Picks gets the new scores with help.
        ev_by_key = {str(e.get("key")): str(e.get("set") or "").upper() for e in self.events}
        for k in list(self._reviews):
            rv_sc = str((self._reviews[k] or {}).get("set_code") or ev_by_key.get(k, "")).upper()
            if rv_sc == sc:
                self._reviews.pop(k, None)
        if cur_sc == sc:
            self.picks_help_label.hide()
            if self.stack.currentIndex() == 1 and self._want_review is not None:
                self._show_review()

    def _on_help_error(self, tb: str) -> None:
        sc = self._help_set or ""
        if sc:
            self._help_failed.add(sc)
        log.warning("deck help for %s failed: %s", sc, tb)
        ev = self.selected_event()
        if str((ev or {}).get("set") or "").upper() == sc:
            self.picks_help_label.hide()

    def _on_help_ended(self) -> None:
        self._help_set = None
        if self._help_want:
            nxt = self._help_want
            self._help_want = None
            self._start_deck_help(nxt)

    def open_in_builder(self) -> None:
        ev = self.selected_event()
        text = ev.get("builder_text") or ev.get("pool_text") if ev else ""
        if ev is None or not text or not ev.get("set"):
            return
        # the event's own format ("bo1" / "bo3" / "dbo1" / "dbo3"): the window switches to Sealed or Draft mode and the Deck Builder maps
        # it to the formats the set has (MainWindow.open_event_in_builder)
        fmt = str(ev.get("fmt") or "bo1")
        self.openInBuilderRequested.emit(str(ev["set"]), fmt, str(text))
        self.statusMessage.emit(f"Opened {ev['set']} pool in Deck Builder")

    def wait(self, ms: int = 8000) -> None:
        self.task.wait(ms)
        self.review_task.wait(ms)
        self.help_task.wait(ms)
