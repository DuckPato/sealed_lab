"""Live draft pick helper UI (`LivePickPanel` + `LivePickHelperDialog`).

Reads the current active draft pack from MTG Arena's `Player.log` (or ranks a manually
pasted pack) and shows its cards as pictures, most recommended first.  Under each card: its
win rate when drawn (all decks, and decks of your colors), its score and its color fit.  The
card under the mouse has its details and its win rate by deck colors in the panel at the right.

Honesty constraint: always shows a prominent note that this is plain card value +
color fit: a guide, tested in simulated drafts only.
"""
from __future__ import annotations

import logging
import math
from html import escape
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from sealed_lab import card_winrates as CW
from sealed_lab import deck_help
from sealed_lab import live_pick
from sealed_lab.deck import arenalog
from sealed_lab.my_events import event_label
from sealed_lab.types import SetBusy

from .card_grid import CardGrid, WinrateChart, winrate_lines
from .deckbuilder import ImageStore
from .widgets import (
    MTG_COLORS, CardPreview, Collapsible, ElidedLabel, FlowLayout, SetCombo, Splitter, WarningBox, apply_page_layout,
    heading_font, help_button, is_dark, muted, new_settings, primary_button, remember_splitter, semantic, short_error, sized_font,
)
from .workers import TaskController

log = logging.getLogger(__name__)

WATCH_POLL_MS = 5000
MISSING_TOOLTIP = (
    "Cards the other drafters took from this pack since you last saw it (an 8-player pod: the pack you see at "
    "pick N came back from pick N\u22128). A hint of which colors the others are taking; not a pick recommendation."
)
WINRATE_ORDER = "winrate"
# The Order box: (stored word, name, what it does in a few words (shown beside the box), its tooltip, how it was tested (tooltip of the few words)).
ORDERS = (
    (live_pick.SORT_COLORS, "Recommended: score, then my colors", live_pick.COLORS_SHORT_NOTE,
     "Use this one if you are not sure. It starts with the Score: how strong a card is and how much it usually helps mana and curve, minus a "
     f"penalty for cards outside your colors. Once your two colors are clear (pick {live_pick.CLEAR_PICKS + 1} or later, at least "
     f"{live_pick.CLEAR_CARDS} cards of each, no real third color), cards that fit them come first, by win rate in decks of those colors.",
     live_pick.COLORS_DISCLAIMER),
    (live_pick.SORT_MINE, "Best win rate in my colors", "Win rate when drawn, in decks of your best two colors so far.",
     "How often decks of exactly your best two colors win when they draw the card. It starts as soon as your picks show two colors (until then: by "
     "Score), so the order can jump when your colors change.",
     "Tested only once your colors are clear, which is when the recommended order switches to it. Lands and cards that do not fit follow by Score. "
     "Cards with few games are pulled toward the average."),
    (WINRATE_ORDER, "Best win rate when drawn (all decks)", "Win rate when drawn, over all decks. Your colors do not count.",
     "How often decks of any colors win when they draw the card: 17Lands' win rate. It ignores your colors, so a card you cannot play can come first.",
     "This order was not tested. Better players and stronger decks raise a card's win rate too. Cards with few games are pulled toward the average."),
)
ORDER_TIP = "<br><br>".join(f"<b>{name}</b><br>{story}" for _word, name, _short, story, _tested in ORDERS)       # (rich text: Qt wraps it)
ORDER_KEY = "livepick/order2"                # (up to 1.2.1 "livepick/order": a stored "color_penalty" was the default then, not a choice against this one)
LOW_DATA = "\u26a0 Low data (< 2,000 card-games): its value is pulled toward average."
CLOSE_CALL_CARD_NOTE = live_pick.CLOSE_CALL_CARD_NOTE
PREVIEW_MIN_SIDE = 430                       # a lower details panel leaves the picture out: the chart needs the room, and the pack shows the card
FIT_TONE = {"On-color": "good", "Colorless / Land": "accent", "Partial / Splash": "warn", "Off-color": "muted"}


def _extract_comeback_index(payload: Any) -> dict[str, dict[Any, Any]] | None:
    """Index `comeback` lists and card nonland colors from a `draft_stats` payload."""
    if not isinstance(payload, dict) or not payload.get("available"):
        return None
    by_id: dict[int, list[float | None]] = {}
    by_name: dict[str, list[float | None]] = {}
    comeback_map: dict[Any, list[float | None]] = {}
    colors_map: dict[Any, str] = {}
    for c in payload.get("cards") or []:
        if not isinstance(c, dict):
            continue
        cid = c.get("card_id")
        cid_int: int | None = None
        if cid is not None and not isinstance(cid, bool):
            try:
                cid_int = int(cid)
            except (TypeError, ValueError):
                cid_int = None
        nm = str(c.get("name") or "").strip()
        col = "" if bool(c.get("is_land")) else str(c.get("colors") or "")
        if cid_int is not None:
            colors_map[cid_int] = col
        if nm:
            colors_map[nm] = col
            colors_map[nm.casefold()] = col
            if " // " in nm:
                front = nm.split(" // ", 1)[0].strip()
                colors_map.setdefault(front, col)
                colors_map.setdefault(front.casefold(), col)

        cb = c.get("comeback")
        if not isinstance(cb, (list, tuple)) or not any(x is not None for x in cb):
            continue
        cb_list = list(cb)
        if cid_int is not None:
            by_id[cid_int] = cb_list
            comeback_map[cid_int] = cb_list
        if nm:
            by_name[nm.casefold()] = cb_list
            comeback_map[nm] = cb_list
            comeback_map[nm.casefold()] = cb_list
            if " // " in nm:
                front = nm.split(" // ", 1)[0].strip()
                by_name.setdefault(front.casefold(), cb_list)
                comeback_map.setdefault(front, cb_list)
                comeback_map.setdefault(front.casefold(), cb_list)
    if not (by_id or by_name):
        return None
    return dict(by_id=by_id, by_name=by_name, comeback_map=comeback_map, colors_map=colors_map)


class PickedColorBar(QFrame):
    """Compact horizontal bar showing W/U/B/R/G counts across already-picked cards and current top colors."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setProperty("card", True)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(8)
        self._chips: dict[str, QLabel] = {}
        for c in live_pick.COLORS:
            chip = QLabel(f"{c} 0")
            chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
            chip.setMinimumWidth(38)
            bg = MTG_COLORS[c]
            fg = "#222222" if c == "W" else "#ffffff"
            chip.setStyleSheet(
                f"QLabel {{ background-color: {bg}; color: {fg}; border-radius: 9px; "
                f"padding: 2px 7px; font-weight: 600; }}"
            )
            chip.setToolTip(f"{live_pick.COLOR_NAMES[c]} cards picked so far")
            self._chips[c] = chip
            lay.addWidget(chip)
        self.summary_label = ElidedLabel("No picks recorded yet — pool is open", min_chars=16)
        self.summary_label.setFont(sized_font(self.font(), 0, bold=False))
        lay.addWidget(self.summary_label, 1)
        self._last_summary: dict[str, Any] | None = None
        self.set_summary(None)

    def _on_theme_changed(self) -> None:
        self.set_summary(self._last_summary)

    def set_summary(self, pool_summary: dict[str, Any] | None) -> None:
        self._last_summary = pool_summary
        if not pool_summary:
            for c, chip in self._chips.items():
                chip.setText(f"{c} 0")
                chip.setEnabled(False)
            self.summary_label.setText("No picks recorded yet — pool is open")
            return
        counts = pool_summary.get("counts") or {}
        pips = pool_summary.get("pips") or {}
        top = set(pool_summary.get("top_colors") or [])
        for c, chip in self._chips.items():
            cnt = int(counts.get(c, 0))
            pip = int(pips.get(c, 0))
            chip.setText(f"{c} {cnt}")
            chip.setEnabled(cnt > 0)
            bg = MTG_COLORS[c]
            fg = "#222222" if c == "W" else "#ffffff"
            border = "2px solid #2f6fd6" if c in top else "1px solid rgba(0,0,0,0.22)"
            opacity_bg = bg if cnt > 0 else "rgba(128,128,128,0.22)"
            opacity_fg = fg if cnt > 0 else "rgba(128,128,128,0.85)"
            chip.setStyleSheet(
                f"QLabel {{ background-color: {opacity_bg}; color: {opacity_fg}; border: {border}; "
                f"border-radius: 9px; padding: 2px 7px; font-weight: 600; }}"
            )
            chip.setToolTip(f"{live_pick.COLOR_NAMES[c]}: {cnt} card(s), {pip} colored pip(s)")
        self.summary_label.setText(str(pool_summary.get("label") or ""))


def draft_state_format(state: dict[str, Any] | None) -> str:
    """"bo1" / "bo3" of the draft in a `live_draft_state` payload, from its event name; "" when there is no draft."""
    if not state or not state.get("available"):
        return ""
    return {"dbo1": "bo1", "dbo3": "bo3"}.get(arenalog.draft_format_of(str(state.get("event_name") or "")), "")


def draft_state_key(state: dict[str, Any] | None) -> str:
    """Names one draft in progress, so its format is chosen once; "" for no draft, a finished one or an event that is no draft."""
    if not draft_state_format(state) or state.get("completed"):
        return ""
    return f"{state.get('event_name')}|{state.get('draft_id') or ''}"


WATCH_KEY = "livepick/watch"          # the Draft Assistant's Watch Arena box (on unless the user turned it off)

class LivePickPanel(QWidget):
    """Reusable live draft pick helper widget (reads Arena Player.log or manual paste)."""

    DISCLAIMER_TEXT = live_pick.COLORS_SHORT_NOTE

    errorOccurred = Signal(str, str)
    statusMessage = Signal(str)
    packUpdated = Signal(dict)
    draftStateChanged = Signal(dict)

    def __init__(
        self,
        api: Any,
        parent: QWidget | None = None,
        log_path: str | Path | None = None,
        *,
        embedded: bool = False,
    ):
        super().__init__(parent)
        self.api = api
        self._embedded = bool(embedded)
        self._log_path = str(log_path) if log_path is not None else None
        self.statuses: dict[str, Any] = {}
        self._external_set: str | None = None
        self.draft_state: dict[str, Any] | None = None
        self.last_result: dict[str, Any] | None = None
        self._active_pack: list[str | int] = []
        self._active_picked: list[str | int] = []
        self._active_source: str = ""  # "arena" | "manual" | ""
        self._last_log_stat: tuple[int, int] | None = None
        self._rank_key: tuple[Any, ...] | None = None
        self._running_rank_key: tuple[Any, ...] | None = None
        self._pending_rank: tuple[str, list[str | int], list[str | int]] | None = None
        self._followed_draft = ""                               # the draft whose format was already chosen (standalone panel)
        self._winrates: dict[str, Any] = {}                      # the `card_winrates` payload of the pack shown
        self._shown: dict[str, Any] | None = None                # the card in the details panel
        self._shown_cards: list[dict[str, Any]] = []             # pack cards currently rendered in `self.grid`
        self._close_call_ids: set[int] = set()                   # `id(card)` for firm close-call cards (thin mark)
        self._unsure_ids: set[int] = set()                       # `id(card)` for "too few games to judge" cards (warn score line)
        self._close_call_msg: str = ""
        self._has_lane_tag: bool = False
        self._comeback_by_set: dict[str, dict[str, dict[Any, Any]] | None] = {}
        self._stats_want: tuple[str, tuple[Any, ...]] | None = None
        self._stats_req_key: tuple[Any, ...] | None = None
        self._help_set: str | None = None                        # set whose deck_help background job is running
        self._help_want: str | None = None                       # next set to compute deck_help for once current job ends
        self._help_failed: set[str] = set()
        self._help_busy: set[str] = set()

        self.log_task = TaskController(self)
        self.log_task.result.connect(self._on_log_result)
        self.log_task.error.connect(self._on_log_error)
        self.log_task.ended.connect(self._update_controls)

        self.rank_task = TaskController(self)
        self.rank_task.result.connect(self._on_rank_result)
        self.rank_task.error.connect(self._on_rank_error)
        self.rank_task.ended.connect(self._on_rank_ended)

        self.help_task = TaskController(self)
        self.help_task.result.connect(self._on_help_result)
        self.help_task.error.connect(self._on_help_error)
        self.help_task.ended.connect(self._on_help_ended)

        self.stats_task = TaskController(self)
        self.stats_task.result.connect(self._on_stats_result)
        self.stats_task.error.connect(self._on_stats_error)
        self.stats_task.ended.connect(self._on_stats_ended)

        self.watch_timer = QTimer(self)
        self.watch_timer.setInterval(WATCH_POLL_MS)
        self.watch_timer.timeout.connect(self._poll_log_file)

        self._build_ui()
        self.waiting_box.setVisible(True)                     # no pack yet: the waiting page, not an empty grid
        self.grid.setVisible(False)
        self._update_watch_status()

    # ------------------------------------------------------------------ UI construction
    def _build_ui(self) -> None:
        root = apply_page_layout(QVBoxLayout(self))
        if self._embedded:
            root.setContentsMargins(0, 0, 0, 0)               # the tab around it has the page margin

        # Controls bar
        ctrl = FlowLayout(spacing=8)
        self.read_log_btn = primary_button("Read Arena log")
        self.read_log_btn.setToolTip(
            "Read the latest active draft pack and picks from MTG Arena's Player.log "
            "(requires Options > Account > 'Detailed Logs (Plugin Support)' in Arena)"
        )
        self.read_log_btn.clicked.connect(lambda: self.read_arena_log(quiet=False))
        ctrl.addWidget(self.read_log_btn)

        self.auto_watch_cb = QCheckBox("Watch Arena")
        self.auto_watch_cb.setToolTip("Read Arena's log by itself whenever it changes, so each new pack appears here without a click.\n"
                                      "Untick to stop watching.")
        # In the Draft Assistant the watch is on unless the user turned it off (remembered); the stand-alone panel starts off.
        self.auto_watch_cb.setChecked(self._embedded and str(new_settings().value(WATCH_KEY, "true")).lower() != "false")
        self.auto_watch_cb.toggled.connect(self._on_auto_watch_toggled)
        ctrl.addWidget(self.auto_watch_cb)
        self.watch_status = muted(QLabel(""))
        self.watch_status.setObjectName("watchStatus")
        ctrl.addWidget(self.watch_status)

        set_box = QWidget()
        self._set_box = set_box
        sbl = QHBoxLayout(set_box)
        sbl.setContentsMargins(0, 0, 0, 0)
        sbl.setSpacing(4)
        sbl.addWidget(QLabel("Set:"))
        self.set_combo = SetCombo(self.api)
        self.set_combo.setMinimumWidth(90)
        self.set_combo.currentIndexChanged.connect(self._on_option_changed)
        sbl.addWidget(self.set_combo)
        if not self._embedded:
            ctrl.addWidget(set_box)
        else:
            set_box.setVisible(False)

        fmt_box = QWidget()
        self._fmt_box = fmt_box
        fbl = QHBoxLayout(fmt_box)
        fbl.setContentsMargins(0, 0, 0, 0)
        fbl.setSpacing(6)
        fbl.addWidget(QLabel("Format:"))
        self.fmt_bo1 = QRadioButton("Bo1")
        self.fmt_bo3 = QRadioButton("Bo3")
        self.fmt_group = QButtonGroup(self)
        self.fmt_group.addButton(self.fmt_bo1)
        self.fmt_group.addButton(self.fmt_bo3)
        self.fmt_bo1.setChecked(True)
        self.fmt_bo1.toggled.connect(self._on_fmt_toggled)
        self.fmt_bo3.toggled.connect(self._on_fmt_toggled)
        fbl.addWidget(self.fmt_bo1)
        fbl.addWidget(self.fmt_bo3)
        if not self._embedded:
            ctrl.addWidget(fmt_box)
        else:
            fmt_box.setVisible(False)

        # how the order is made, always in sight (its tooltip: how it was tested)
        note_box = QWidget()
        nbl = QHBoxLayout(note_box)
        nbl.setContentsMargins(0, 0, 0, 0)
        nbl.setSpacing(6)
        self.disclaimer_label = muted(QLabel(escape(self.DISCLAIMER_TEXT)))
        self.disclaimer_label.setTextFormat(Qt.TextFormat.RichText)
        self.disclaimer_detail = muted(QLabel(live_pick.DISCLAIMER))
        self.disclaimer_detail.setWordWrap(True)
        self.disclaimer_detail.setVisible(False)
        nbl.addWidget(self.disclaimer_label)
        nbl.addWidget(self.disclaimer_detail)

        sort_box = QWidget()
        rbl = QHBoxLayout(sort_box)
        rbl.setContentsMargins(0, 0, 0, 0)
        rbl.setSpacing(4)
        rbl.addWidget(QLabel("Order:"))
        self.sort_combo = QComboBox()
        for word, name, _short, story, _tested in ORDERS:
            self.sort_combo.addItem(name, word)
            self.sort_combo.setItemData(self.sort_combo.count() - 1, f"<b>{name}</b><br>{story}", Qt.ItemDataRole.ToolTipRole)
        self.sort_combo.setToolTip(ORDER_TIP)
        # Default "Recommended" (docs/pair_score/RESULT_2.md; the score: docs/deck_help, docs/soft_color). The choice is remembered
        # in ORDER_KEY. Of the older keys only the win-rate order counts as a choice; a stored order that left the box ("Color fit first" in
        # 1.0, "Score only" and "Plain value" in 1.3) gets the default.
        st = new_settings()
        old = str(st.value("livepick/order", st.value("livepick/sort", "")))
        i = self.sort_combo.findData(str(st.value(ORDER_KEY, old if old == WINRATE_ORDER else live_pick.SORT_COLORS)))
        self.sort_combo.setCurrentIndex(i if i >= 0 else self.sort_combo.findData(live_pick.SORT_COLORS))
        self.sort_combo.currentIndexChanged.connect(self._on_option_changed)
        self.sort_combo.currentIndexChanged.connect(lambda *_: self._show_order_note())
        self._show_order_note()
        self.sort_combo.currentIndexChanged.connect(
            lambda *_: new_settings().setValue(ORDER_KEY, self.sort_mode()))
        rbl.addWidget(self.sort_combo)
        self.order_help = help_button(ORDER_TIP)
        rbl.addWidget(self.order_help)
        ctrl.addWidget(sort_box)
        ctrl.addWidget(note_box)

        root.addLayout(ctrl)

        # Pack header + provisional banner + notes + picked color bar
        self.pack_header = QLabel("No pack yet")
        self.pack_header.setFont(heading_font(self.font(), 2))
        self.pack_header.setWordWrap(True)
        store = ImageStore.for_api(self.api)
        self.grid = CardGrid(store, "livepick/card_w", 130)
        self.grid.hovered.connect(self._on_card_hovered)
        self.grid.widthChanged.connect(self._on_grid_size_changed)
        head = QHBoxLayout()
        head.setSpacing(10)
        head.addWidget(self.pack_header, 1)
        head.addWidget(self.grid.size_control())
        root.addLayout(head)

        self.prov_banner = QLabel(
            "Provisional model (17Lands pick data only — no game results yet): values are rougher than a full model."
        )
        self.prov_banner.setWordWrap(True)
        self.prov_banner.setVisible(False)
        root.addWidget(self.prov_banner)

        self.help_label = muted(QLabel(deck_help.WORKING_NOTE))
        self.help_label.setWordWrap(True)
        self.help_label.setVisible(False)
        root.addWidget(self.help_label)

        self.warn_box = WarningBox("Notes", compact=True)
        root.addWidget(self.warn_box)

        self.color_bar = PickedColorBar()
        root.addWidget(self.color_bar)

        # Missing cards (wheel picks): what the other drafters took from this pack since you last saw it
        self.missing_box = QFrame()
        self.missing_box.setFrameShape(QFrame.Shape.StyledPanel)
        self.missing_box.setProperty("card", True)
        mbl = QVBoxLayout(self.missing_box)
        mbl.setContentsMargins(10, 6, 10, 6)
        mbl.setSpacing(4)
        self.missing_header = QLabel("")
        self.missing_header.setFont(sized_font(self.font(), 0, bold=True))
        self.missing_header.setWordWrap(True)
        self.missing_header.setToolTip(MISSING_TOOLTIP)
        self.missing_grid = CardGrid(store, "livepick/missing_w", 90)
        self.missing_grid.hovered.connect(self._on_missing_hovered)
        self.missing_grid.slider.valueChanged.connect(self._on_missing_size)
        mhead = QHBoxLayout()
        mhead.setSpacing(10)
        mhead.addWidget(self.missing_header, 1)
        mhead.addWidget(self.missing_grid.size_control())
        mbl.addLayout(mhead)
        self.missing_colors_label = muted(QLabel(""))
        mbl.addWidget(self.missing_colors_label)
        mbl.addWidget(self.missing_grid, 1)
        self.missing_box.setVisible(False)
        self.missing_box.setMinimumHeight(self.missing_box.minimumSizeHint().height())
        # the missing-cards box above, the pack area (pictures | details) below: a handle between them while the box is shown
        self.vsplit = Splitter(Qt.Orientation.Vertical)
        self.vsplit.setChildrenCollapsible(False)
        self.vsplit.addWidget(self.missing_box)
        root.addWidget(self.vsplit, 1)

        # Main splitter: the pack's pictures (with optional close-call line above) + the details of one card
        pack_pane = QWidget()
        ppl = QVBoxLayout(pack_pane)
        ppl.setContentsMargins(0, 0, 0, 0)
        ppl.setSpacing(4)
        self.close_call_label = QLabel("")
        self.close_call_label.setWordWrap(True)
        self.close_call_label.setVisible(False)
        self._style_close_call_label()
        ppl.addWidget(self.close_call_label)
        ppl.addWidget(self._build_waiting_box())
        ppl.addWidget(self.grid, 1)

        split = Splitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        self.split = split
        split.addWidget(pack_pane)
        split.addWidget(self._build_details(store))
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([700, 340])
        remember_splitter(split, "livepick/h")
        self.vsplit.addWidget(split)
        self.vsplit.setStretchFactor(0, 0)
        self.vsplit.setStretchFactor(1, 1)
        self._missing_h: int | None = None                       # the height the user gave the missing-cards box
        try:
            self._missing_h = int(new_settings().value("livepick/missing_h", 0)) or None
        except (TypeError, ValueError):
            pass
        remember_splitter(self.vsplit, "livepick/v", on_reset=self._reset_missing_h)
        self.vsplit.splitterMoved.connect(self._on_vsplit_moved)

        # Collapsible manual pack input
        manual_host = QWidget()
        ml = QVBoxLayout(manual_host)
        ml.setContentsMargins(0, 4, 0, 0)
        ml.setSpacing(6)
        edits = QHBoxLayout()
        edits.setSpacing(8)

        pack_col = QVBoxLayout()
        pack_col.addWidget(QLabel("Pack cards (one card per line):"))
        self.manual_pack_edit = QPlainTextEdit()
        self.manual_pack_edit.setPlaceholderText("Dawn Knight\nTide Ghoul\nFire // Ice\nScoured Crossroads")
        self.manual_pack_edit.setMaximumHeight(110)
        pack_col.addWidget(self.manual_pack_edit)
        edits.addLayout(pack_col, 1)

        picked_col = QVBoxLayout()
        picked_col.addWidget(QLabel("Picked so far (optional, one per line):"))
        self.manual_picked_edit = QPlainTextEdit()
        self.manual_picked_edit.setPlaceholderText("Dawn Drake\nDawn Goblin\nTide Bolt")
        self.manual_picked_edit.setMaximumHeight(110)
        picked_col.addWidget(self.manual_picked_edit)
        edits.addLayout(picked_col, 1)

        ml.addLayout(edits)
        mrow = QHBoxLayout()
        self.rank_manual_btn = QPushButton("Rank manual pack")
        self.rank_manual_btn.clicked.connect(self.rank_manual_pack)
        mrow.addWidget(self.rank_manual_btn)
        mrow.addStretch(1)
        ml.addLayout(mrow)

        self.manual_section = Collapsible("Paste pack / test manually", manual_host, expanded=False)
        root.addWidget(self.manual_section)

    def _build_details(self, store: ImageStore) -> QWidget:
        """The panel at the right: the card under the mouse, its figures and its win rate by deck colors."""
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(8, 0, 0, 0)
        sl.setSpacing(6)
        self.preview = CardPreview(store)
        self.preview.set_min_art_height(110)
        sl.addWidget(self.preview, 1)
        self.details = QLabel("")
        self.details.setTextFormat(Qt.TextFormat.RichText)
        self.details.setWordWrap(True)
        self.details.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.chart: WinrateChart | None = None
        self.chart_title = QLabel("")
        self.chart_title.setWordWrap(True)
        self.chart_title.setFont(sized_font(self.font(), 0, bold=True))
        self.chart_note = muted(QLabel(""))
        self.chart_note.setWordWrap(True)
        info = QWidget()
        self._info_lay = QVBoxLayout(info)
        self._info_lay.setContentsMargins(0, 0, 4, 0)
        self._info_lay.setSpacing(4)
        for w in (self.details, self.chart_title, self.chart_note):
            self._info_lay.addWidget(w)
        self._info_lay.addStretch(1)
        self.info_scroll = QScrollArea()                          # a low window scrolls the details instead of squeezing the card away
        self.info_scroll.setWidgetResizable(True)
        self.info_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.info_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.info_scroll.setWidget(info)
        self.info_scroll.setMinimumHeight(110)
        self.info_scroll.setStyleSheet("QScrollArea { background: transparent; } QScrollArea > QWidget > QWidget { background: transparent; }")
        sl.addWidget(self.info_scroll, 2)
        side.setMinimumWidth(328)
        self._side = side
        side.installEventFilter(self)
        return side

    def _style_close_call_label(self) -> None:
        warn = semantic()["accent" if self._by_pair_rate() else "warn"]           # (which order is in use is not a warning)
        bg = QColor(warn)
        bg.setAlpha(36 if is_dark() else 26)
        self.close_call_label.setStyleSheet(
            f"QLabel {{ background-color: rgba({bg.red()}, {bg.green()}, {bg.blue()}, {bg.alpha()}); "
            f"border-left: 3px solid {warn.name()}; border-radius: 3px; padding: 4px 8px; }}"
        )

    def _on_theme_changed(self) -> None:
        self._style_close_call_label()
        self.grid._on_theme_changed()
        self.missing_grid._on_theme_changed()
        for lbl in (self.disclaimer_label, self.disclaimer_detail, self.help_label, self.missing_colors_label, self.chart_note):
            muted(lbl)
            lbl.update()

    def eventFilter(self, obj, event) -> bool:
        if obj is getattr(self, "_side", None) and event.type() == QEvent.Type.Resize:
            self.preview.setVisible(event.size().height() >= PREVIEW_MIN_SIDE)
        return super().eventFilter(obj, event)

    def _show_order_note(self) -> None:
        head, detail = next((short, tested) for word, _name, short, _story, tested in ORDERS if word == self.sort_mode())
        self.disclaimer_label.setText(escape(head))
        self.disclaimer_detail.setText(detail)
        self.disclaimer_label.setToolTip(f"<qt>{escape(detail)}</qt>")

    # ------------------------------------------------------------------ state helpers
    def draft_format(self) -> str:
        """"bo1" or "bo3" of the draft read from the Arena log (Traditional Draft is Best of 3), "" when no draft was read."""
        return draft_state_format(self.draft_state)

    def current_picks(self) -> list[str]:
        """Names of the cards picked so far: the pasted picks of a manual pack, else the draft read from Arena (also for a set
        without a model). A card Arena's log names only by its number is left out."""
        if self._active_source == "manual":
            picks = list(self._active_picked)
        else:
            st = self.draft_state or {}
            picks = list(st.get("picked_cards") or []) if st.get("available") else []
        return [str(p) for p in picks if not str(p).isdigit()]

    def picks_from_arena(self) -> bool:
        return self._active_source != "manual"

    def _follow_draft_format(self) -> None:
        """Standalone panel: choose the draft's format once per draft; a later click on the other format is kept for that draft.
        (Inside the Draft Assistant, its header does this for all three sub-tabs.)"""
        key = draft_state_key(self.draft_state)
        if self._embedded or not key or key == self._followed_draft:
            return
        self._followed_draft = key
        self.fmt_bo1.blockSignals(True)
        self.fmt_bo3.blockSignals(True)
        (self.fmt_bo3 if self.draft_format() == "bo3" else self.fmt_bo1).setChecked(True)
        self.fmt_bo1.blockSignals(False)
        self.fmt_bo3.blockSignals(False)

    def _rates_format(self, set_code: str, fmt: str) -> str:
        """Format of the win rates shown. They come from draft games, so a set without Sealed values in the draft's format (SOS, TDM
        and ECL have no regular Best of 1 Sealed) still shows the draft's own win rates."""
        want = self.draft_format() if self._active_source == "arena" else ""
        have = list(getattr(self.statuses.get(set_code), "formats", []) or [])
        return want if want and have and want not in have else fmt

    def fmt(self) -> str:
        return "bo3" if self.fmt_bo3.isChecked() else "bo1"

    def sort_mode(self) -> str:
        return str(self.sort_combo.currentData() or live_pick.SORT_COLORS)

    def _by_pair_rate(self) -> bool:
        """Is the pack shown ordered by win rate in your colors (the recommended order once they are clear, or your own choice)?"""
        return (self.last_result or {}).get("sort") == live_pick.PAIR_RATE

    def _shows_score(self) -> bool:
        """Do the tiles show the Score (else the plain value)?"""
        return (self.last_result or {}).get("sort") in (live_pick.SORT_DEFAULT, live_pick.PAIR_RATE) and not self._ordered_by_rate()

    def selected_set(self) -> str | None:
        if self._embedded and self._external_set is not None:
            return self._external_set if self._external_set in self.statuses else None
        d = self.set_combo.currentData()
        return str(d) if d else None

    def set_external_selection(self, set_code: str | None, fmt: str) -> None:
        """Synchronize the panel's active set and format from a parent DraftAssistantTab header."""
        sc_norm = set_code.upper() if set_code else None
        self._external_set = sc_norm
        self.set_combo.blockSignals(True)
        if sc_norm and sc_norm in self.statuses:
            idx = self.set_combo.findData(sc_norm)
            if idx >= 0:
                self.set_combo.setCurrentIndex(idx)
        self.set_combo.blockSignals(False)

        self.fmt_bo1.blockSignals(True)
        self.fmt_bo3.blockSignals(True)
        (self.fmt_bo3 if fmt == "bo3" else self.fmt_bo1).setChecked(True)
        self.fmt_bo1.blockSignals(False)
        self.fmt_bo3.blockSignals(False)
        self._sync_format_buttons()
        self._update_controls()

        # Re-rank any active pack/picks when the parent set or format changes.
        if self._active_pack or self._active_picked:
            # If the Arena log named a specific set, keep using that set (Task J item 2);
            # otherwise follow the parent tab's set selection.
            detected = (self.draft_state or {}).get("set_code") if self._active_source == "arena" else None
            target = detected if detected else self.selected_set()
            if target and target in self.statuses:
                self._run_ranking(target, self._active_pack, self._active_picked)
            elif sc_norm and sc_norm not in self.statuses and not detected:
                self._clear_rank_state()
                self._show_cards([])
                self._hide_missing()
                self.pack_header.setText(f"No model is calculated for {sc_norm} yet.")
        elif sc_norm and sc_norm not in self.statuses and not self._active_source:
            self._clear_rank_state()
            self._hide_missing()
            self.pack_header.setText(
                f"No model is calculated for {sc_norm} yet. Read the Arena log or select a calculated set to rank packs."
            )

    def _clear_rank_state(self) -> None:
        self._rank_key = None
        self._pending_rank = None
        self._shown_cards = []
        self._close_call_ids = set()
        self._unsure_ids = set()
        self._close_call_msg = ""
        self._has_lane_tag = False
        self.close_call_label.setText("")
        self.close_call_label.setVisible(False)
        self._stats_want = None
        self._stats_req_key = None
        self.help_label.setVisible(False)
        if self.rank_task.running:
            self.rank_task.cancel()

    def _target_set_for_active(self) -> str | None:
        if self._active_source == "arena":
            detected = (self.draft_state or {}).get("set_code")
            if detected:
                return str(detected).upper()
        return self.selected_set()

    def refresh_sets(self, statuses: list[Any]) -> None:
        """Populate the set selector from sets that have a calculated model."""
        self.statuses = {s.set_code: s for s in statuses if getattr(s, "has_model", False)}
        self._help_busy.clear()
        self._help_failed.clear()
        self._comeback_by_set.clear()
        cur = self.selected_set()
        self.set_combo.set_codes(list(self.statuses), keep=cur, default_index=0 if self.statuses else None)
        self._sync_format_buttons()
        self._update_controls()

    def _sync_format_buttons(self) -> None:
        sc = self.selected_set()
        st = self.statuses.get(sc) if sc else None
        fmts = set(getattr(st, "formats", []) or ["bo1", "bo3"])
        self.fmt_bo1.setEnabled("bo1" in fmts)
        self.fmt_bo3.setEnabled("bo3" in fmts)
        gone = dict(getattr(st, "no_sealed", None) or {})        # (a themed Sealed event left out: say why the format is off)
        self.fmt_bo1.setToolTip(gone.get("bo1", ""))
        self.fmt_bo3.setToolTip(gone.get("bo3", ""))
        if self.fmt() not in fmts:
            if "bo1" in fmts:
                self.fmt_bo1.setChecked(True)
            elif "bo3" in fmts:
                self.fmt_bo3.setChecked(True)

    def _update_controls(self) -> None:
        busy = self.log_task.running or self.rank_task.running
        self.read_log_btn.setEnabled(not busy)
        self.rank_manual_btn.setEnabled(not busy and self.selected_set() is not None)

    def _on_fmt_toggled(self, checked: bool) -> None:
        if checked:
            self._on_option_changed()

    def _on_option_changed(self, *_args) -> None:
        self._sync_format_buttons()
        if self._active_pack or self._active_picked:
            target = self._target_set_for_active()
            if target and target in self.statuses:
                self._run_ranking(target, self._active_pack, self._active_picked)

    # ------------------------------------------------------------------ Arena log reading & watch
    def _on_auto_watch_toggled(self, on: bool) -> None:
        if self._embedded:
            new_settings().setValue(WATCH_KEY, "true" if on else "false")
        if on:
            self._last_log_stat = self._current_log_stat()
            self.watch_timer.start()
        else:
            self.watch_timer.stop()
        self._update_watch_status()

    def _update_watch_status(self) -> None:
        """One plain line beside the Watch Arena box: watching, or why nothing can be read."""
        if not self.auto_watch_cb.isChecked():
            self.watch_status.setText("Not watching: click Read Arena log, or tick Watch Arena")
        elif self._current_log_stat() is None:
            self.watch_status.setText("Arena's log not found yet: start MTG Arena (Options > Account > Detailed Logs on)")
        else:
            self.watch_status.setText("● Watching Arena: each new pack appears here by itself")

    def _build_waiting_box(self) -> QFrame:
        """What the pack area shows before there is a pack: what will happen, and the other ways in."""
        box = QFrame()
        box.setObjectName("liveWaiting")
        box.setFrameShape(QFrame.Shape.StyledPanel)
        box.setProperty("card", True)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(6)
        title = QLabel("Waiting for a draft")
        title.setFont(heading_font(self.font(), 2))
        lay.addWidget(title)
        for text in (
            "Open MTG Arena and start a draft: your pack and its best picks appear here by itself while Watch Arena is ticked.",
            "Arena has to write a detailed log: in Arena, Options > Account > Detailed Logs (Plugin Support).",
            "No Arena at hand? Paste a pack under \"Paste pack / test manually\" below. Past drafts are in My Events (Pick by pick).",
        ):
            lab = QLabel(text)
            lab.setWordWrap(True)
            lay.addWidget(lab)
        lay.addStretch(1)
        self.waiting_box = box
        return box

    def stop_watching(self) -> None:
        self.watch_timer.stop()
        if self.auto_watch_cb.isChecked():
            self.auto_watch_cb.blockSignals(True)
            self.auto_watch_cb.setChecked(False)
            self.auto_watch_cb.blockSignals(False)

    def _current_log_stat(self) -> tuple[int, int] | None:
        p = Path(self._log_path) if self._log_path else arenalog.find_log()
        if p is None:
            return None
        if p.is_dir():
            p = arenalog.find_log(p)
        if p is None:
            return None
        try:
            st = p.stat()
            return st.st_mtime_ns, st.st_size
        except OSError:
            return None

    def _poll_log_file(self) -> None:
        if self.log_task.running or self.rank_task.running:
            return
        cur = self._current_log_stat()
        if cur is not None and cur != self._last_log_stat:
            self._last_log_stat = cur
            self.read_arena_log(quiet=True)

    def read_arena_log(self, quiet: bool = False) -> None:
        """Read MTG Arena's Player.log in a background worker and rank the current pack if present."""
        if self.log_task.running:
            return
        self._quiet_read = quiet
        log_path = self._log_path

        def job(progress=None, cancel=None):
            return self.api.live_draft_state(log_path=log_path)

        self.log_task.run(job, label="read live draft log")
        self._update_controls()

    def _on_log_result(self, state: dict) -> None:
        self.draft_state = dict(state or {})
        self._last_log_stat = self._current_log_stat()
        self.draftStateChanged.emit(self.draft_state)
        if not self.draft_state.get("available"):
            reason = str(self.draft_state.get("reason") or "No active draft pack found in Player.log.")
            self._clear_rank_state()
            self._active_pack = []
            self._active_picked = []
            self._active_source = ""
            self.last_result = None
            self.pack_header.setText(reason)
            self.color_bar.set_summary(None)
            self._show_cards([])
            self._hide_missing()
            self.warn_box.set_lines([])
            if not getattr(self, "_quiet_read", False):
                self.statusMessage.emit(reason)
            return

        detected = self.draft_state.get("set_code")
        if detected and detected in self.statuses:
            self.set_combo.blockSignals(True)
            self.set_combo.setCurrentIndex(self.set_combo.findData(detected))
            self.set_combo.blockSignals(False)
            self._follow_draft_format()
            self._sync_format_buttons()

        sc = detected if detected else self.selected_set()
        pack = list(self.draft_state.get("pack_cards") or self.draft_state.get("pack_grp_ids") or [])
        picked = list(self.draft_state.get("picked_cards") or self.draft_state.get("picked_grp_ids") or [])

        pnum = self.draft_state.get("pack_number") or 0
        knum = self.draft_state.get("pick_number") or 0
        ev = self.draft_state.get("event_name") or "Draft"
        done_tag = " · Draft completed" if self.draft_state.get("completed") else ""
        dfmt = {"bo1": " · Best of 1", "bo3": " · Best of 3"}.get(self.draft_format(), "")
        self.pack_header.setText(f"Pack {pnum}, Pick {knum} · {event_label(str(ev), sc or '?')}{dfmt}{done_tag}")

        if not sc or sc not in self.statuses:
            self._clear_rank_state()
            self._active_pack = []
            self._active_picked = []
            self._active_source = ""
            self.last_result = None
            self.color_bar.set_summary(None)
            msg = (
                f"Detected set {sc or '(unknown)'} from Arena log, but no model is calculated for it yet. "
                "Calculate the set on the Sets tab or choose another set."
            )
            self.warn_box.set_lines(list(self.draft_state.get("warnings") or []) + [msg])
            self._show_cards([])
            self._hide_missing()
            return

        self._active_pack = pack
        self._active_picked = picked
        self._active_source = "arena"

        if not pack and not picked:
            self._clear_rank_state()
            self.last_result = None
            self.color_bar.set_summary(None)
            self.warn_box.set_lines(
                list(self.draft_state.get("warnings") or []) + ["The latest draft entry has no remaining cards in the pack."]
            )
            self._show_cards([])
            self._hide_missing()
            return

        # Even when the pack is empty (e.g. completed draft), still compute the picks summary if picks exist.
        self._run_ranking(sc, pack, picked)

    def _on_log_error(self, tb: str) -> None:
        self.errorOccurred.emit(short_error(tb), tb)

    # ------------------------------------------------------------------ manual ranking
    def rank_manual_pack(self) -> None:
        sc = self.selected_set()
        if not sc:
            self.statusMessage.emit("Select a set with a calculated model first.")
            return
        pack = [ln.strip() for ln in self.manual_pack_edit.toPlainText().splitlines() if ln.strip()]
        picked = [ln.strip() for ln in self.manual_picked_edit.toPlainText().splitlines() if ln.strip()]
        if not pack:
            self.statusMessage.emit("Paste at least one card in the pack box.")
            return
        self._active_pack = pack
        self._active_picked = picked
        self._active_source = "manual"
        self._hide_missing()
        self.pack_header.setText(f"Manual pack ({len(pack)} cards, {len(picked)} picked) · {sc}")
        self._run_ranking(sc, pack, picked)

    # ------------------------------------------------------------------ ranking execution & display
    def _effective_format(self, set_code: str) -> str:
        """Clamp the requested format to one `set_code` actually has (avoiding error dialogs on Bo1-only sets)."""
        want = self.fmt()
        st = self.statuses.get(set_code)
        fmts = list(getattr(st, "formats", []) or []) if st is not None else []
        if fmts and want not in fmts:
            return "bo1" if "bo1" in fmts else str(fmts[0])
        return want

    def _run_ranking(self, set_code: str, pack: list[str | int], picked: list[str | int]) -> None:
        fmt = self._effective_format(set_code)
        rates_fmt = self._rates_format(set_code, fmt)
        sort_mode = self.sort_mode()
        pack_copy = list(pack)
        picked_copy = list(picked)
        missing_copy: list[str | int] = []
        seen_pick = 0
        if self._active_source == "arena" and self.draft_state:
            missing_copy = list(self.draft_state.get("missing_cards") or [])
            seen_pick = int(self.draft_state.get("missing_seen_pick") or 0)
        own_known = bool((self.draft_state or {}).get("missing_own_pick_known", True))
        ds = self.draft_state if (self._active_source == "arena" and self.draft_state) else {}
        pack_ctx = (
            self._active_source,
            str(ds.get("draft_id") or ""),
            int(ds.get("pack_number") or 0),
            int(ds.get("pick_number") or 0),
            str(ds.get("event_name") or ""),
            str(ds.get("kind") or ""),
            len(ds.get("pack_grp_ids") or ds.get("pack_cards") or []),
            len(ds.get("pick_history") or []),
            bool(ds.get("completed")),
        )
        req_key = (set_code, fmt, sort_mode, tuple(pack_copy), tuple(picked_copy), tuple(missing_copy), seen_pick, own_known,
                   rates_fmt, pack_ctx)
        self._rank_key = req_key
        if self.rank_task.running:
            self._pending_rank = (set_code, pack_copy, picked_copy)
            self.rank_task.cancel()
            return
        self._pending_rank = None
        self._running_rank_key = req_key

        def job(progress=None, cancel=None):
            res = self.api.rank_draft_pack(set_code, pack_copy, picked_copy, fmt=fmt,
                                           sort=live_pick.SORT_DEFAULT if sort_mode == WINRATE_ORDER else sort_mode)
            res_missing = None
            if missing_copy:
                res_missing = self.api.rank_draft_pack(set_code, missing_copy, picked_copy, fmt=fmt, sort="value")
            rates: dict[str, Any] = {}
            try:
                rates = self.api.card_winrates(set_code, rates_fmt)
            except Exception:  # noqa: BLE001 - the ranking does not need them
                log.warning("win rates of %s %s not available", set_code, rates_fmt, exc_info=True)
            return dict(_rank_key=req_key, payload=res, missing=res_missing, winrates=rates)

        self.rank_task.run(job, label=f"rank pack {set_code} {fmt}")
        self._update_controls()

    def _on_rank_result(self, res: dict) -> None:
        missing_res = None
        if isinstance(res, dict) and "_rank_key" in res and "payload" in res:
            if res["_rank_key"] != self._rank_key:
                return  # stale result from an earlier option/pack
            missing_res = res.get("missing")
            self._winrates = res.get("winrates") or {}
            key = res["_rank_key"]
            missing_info = (int(key[6]), bool(key[7])) if isinstance(key, tuple) and len(key) >= 8 else (0, True)
            res = res["payload"]
        else:
            missing_info = (0, True)
        self.last_result = dict(res or {})
        self.prov_banner.setVisible(bool(self.last_result.get("provisional")))
        sc = str(self.last_result.get("set_code") or self._target_set_for_active() or "").upper()
        pending = (
            bool(self.last_result.get("deck_help_pending"))
            and not bool(self.last_result.get("provisional"))
            and self.sort_mode() in (live_pick.SORT_COLORS, live_pick.SORT_MINE)
            and bool(sc)
            and getattr(self.api, "ensure_deck_help", None) is not None
            and sc not in self._help_failed
            and sc not in self._help_busy
        )
        self.help_label.setVisible(pending)
        if pending:
            self._start_deck_help(sc)
        self.color_bar.set_summary(self.last_result.get("pool_summary"))

        warns: list[str] = []
        if self._active_source == "arena" and self.draft_state:
            warns.extend(self.draft_state.get("warnings") or [])
            if not self._active_pack:
                warns.append("The latest draft entry has no remaining cards in the pack.")
            used = str(self.last_result.get("fmt") or "")
            if used and self._rates_format(sc, used) != used:
                names = {"bo1": "Best of 1", "bo3": "Best of 3"}
                want = names[self.draft_format()]
                warns.append(f"{sc} has no {want} card values, so the values are {names.get(used, used)}. The win rates are {want}, like your draft.")
        unmatched = self.last_result.get("unmatched") or []
        if unmatched:
            warns.append(f"{len(unmatched)} card(s) not found in {self.last_result.get('set_code')}: " + ", ".join(unmatched[:6]))

        cards = [
            c for c in (self.last_result.get("cards") or [])
            if not live_pick.is_basic_land(c, str(c.get("name") or ""))
        ]
        only_basics = bool(self.last_result.get("only_basics_left")) or (
            not cards and int(self.last_result.get("skipped_basics") or 0) > 0
        )
        if only_basics:
            warns.append("Only basic lands left")
            self.statusMessage.emit("Only basic lands left")
        if self.sort_mode() == WINRATE_ORDER and cards:
            if self._ordered_by_rate():
                cards = self._by_winrate(cards)
            else:
                warns.append("No win rates for this set and format: the cards are ordered by Score.")
        self.warn_box.set_lines(warns)

        by_score = (self.last_result or {}).get("sort") == live_pick.SORT_DEFAULT and not self._ordered_by_rate()
        if by_score:
            groups = live_pick.close_call_groups(
                {
                    "sort": live_pick.SORT_DEFAULT,
                    "cards": cards,
                    "typical_se_pp": (self.last_result or {}).get("typical_se_pp"),
                }
            )
            firm_ids = {id(c) for c in groups["firm"]}
            unsure_ids: set[int] = set()
            if groups["unsure"]:
                if groups["first_unsure"] and cards:
                    unsure_ids.add(id(cards[0]))
                    typ = live_pick._finite_float((self.last_result or {}).get("typical_se_pp"))
                    first_ss = live_pick._card_score_se(cards[0])
                    if typ is not None and typ > 0.0 and first_ss is not None:
                        s0, se0 = first_ss
                        se0_cap = min(se0, typ)
                        for c in groups["unsure"]:
                            ss = live_pick._card_score_se(c)
                            if ss is not None and abs(s0 - ss[0]) / math.hypot(se0_cap, ss[1]) < live_pick.CLOSE_CALL_Z:
                                unsure_ids.add(id(c))
                else:
                    unsure_ids = {id(c) for c in groups["unsure"]}
            self._unsure_ids = unsure_ids
            self._close_call_ids = firm_ids - unsure_ids
            self._close_call_msg = live_pick.close_call_text(groups, cards)
        else:
            self._close_call_ids = set()
            self._unsure_ids = set()
            self._close_call_msg = ""
        line = "" if self._ordered_by_rate() else str((self.last_result or {}).get("order_line") or "")
        self._close_call_msg = " ".join(x for x in (line, self._close_call_msg) if x)
        self._style_close_call_label()
        self.close_call_label.setText(self._close_call_msg)
        self.close_call_label.setVisible(bool(self._close_call_msg))

        self._show_cards(cards)
        if missing_res and self._active_source == "arena":
            self._populate_missing(missing_res, missing_info[0], missing_info[1])
        else:
            self._hide_missing()
        if self.grid.tiles:
            self._on_card_hovered(self.grid.tiles[0].card)
        self.packUpdated.emit(self.last_result)
        if sc and cards and self._comeback_context() is not None and sc not in self._comeback_by_set:
            self._start_comeback_load(sc, self._rank_key)

    def _on_rank_ended(self) -> None:
        self._update_controls()
        if self._pending_rank is not None and not self.rank_task.running:
            sc, pk, pd = self._pending_rank
            self._pending_rank = None
            self._run_ranking(sc, pk, pd)

    def _on_rank_error(self, tb: str) -> None:
        if self._rank_key is None or self._running_rank_key != self._rank_key or self._pending_rank is not None:
            return  # ignore errors from superseded or cancelled rank jobs
        self.errorOccurred.emit(short_error(tb), tb)

    # ------------------------------------------------------------------ lazy mana-and-curve help job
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
        if res.get("busy"):
            self._help_busy.add(sc)
            cur = str((self.last_result or {}).get("set_code") or self._target_set_for_active() or "").upper()
            if cur == sc:
                self.help_label.setVisible(False)
            return
        if not res.get("done"):
            self._help_failed.add(sc)
            cur = str((self.last_result or {}).get("set_code") or self._target_set_for_active() or "").upper()
            if cur == sc:
                self.help_label.setVisible(False)
            return
        self._help_failed.discard(sc)
        self._help_busy.discard(sc)
        cur = str((self.last_result or {}).get("set_code") or self._target_set_for_active() or "").upper()
        if cur == sc:
            self.help_label.setVisible(False)
            if self._active_pack or self._active_picked:
                self._run_ranking(sc, self._active_pack, self._active_picked)

    def _on_help_error(self, tb: str) -> None:
        sc = self._help_set or ""
        if sc:
            self._help_failed.add(sc)
        log.warning("deck help for %s failed: %s", sc, tb)
        cur = str((self.last_result or {}).get("set_code") or self._target_set_for_active() or "").upper()
        if cur == sc:
            self.help_label.setVisible(False)

    def _on_help_ended(self) -> None:
        self._help_set = None
        if self._help_want:
            nxt = self._help_want
            self._help_want = None
            self._start_deck_help(nxt)

    # ------------------------------------------------------------------ background comeback statistics job
    def _comeback_context(self) -> tuple[int, int, int, str, str] | None:
        """Return `(pack_number, raw_pack_size, pick_number, event_name, kind)` when comeback stats apply."""
        if self._active_source != "arena" or not isinstance(self.draft_state, dict):
            return None
        if not self.draft_state.get("available") or self.draft_state.get("completed"):
            return None
        raw_pack = self.draft_state.get("pack_grp_ids") or self.draft_state.get("pack_cards") or []
        pnum = int(self.draft_state.get("pack_number") or 0)
        ps = len(raw_pack)
        pk = int(self.draft_state.get("pick_number") or 0)
        ev = str(self.draft_state.get("event_name") or "")
        kind = str(self.draft_state.get("kind") or "")
        if not live_pick.comeback_eligible(ps, pk, event_name=ev, kind=kind):
            return None
        return pnum, ps, pk, ev, kind

    def _current_lanes(self, set_code: str) -> dict[str, float]:
        ctx = self._comeback_context()
        if ctx is None or ctx[0] not in live_pick.LANE_WEIGHTS:
            return {}
        idx = self._comeback_by_set.get(str(set_code or "").upper())
        if not idx:
            return {}
        history = (self.draft_state or {}).get("pick_history") or []
        if not history:
            return {}
        return live_pick.open_lanes(history, idx["comeback_map"], idx["colors_map"], pack_number=ctx[0])

    def _card_comeback_info(
        self,
        set_code: str,
        card: dict[str, Any],
        *,
        lanes: dict[str, float] | None = None,
    ) -> tuple[float | None, float | None, float | None, str]:
        ctx = self._comeback_context()
        if ctx is None:
            return None, None, None, ""
        idx = self._comeback_by_set.get(str(set_code or "").upper())
        if not idx:
            return None, None, None, ""
        by_id, by_name = idx["by_id"], idx["by_name"]
        cb = None
        cid = card.get("card_id")
        if cid is not None and not isinstance(cid, bool):
            try:
                cb = by_id.get(int(cid))
            except (TypeError, ValueError):
                cb = None
        if cb is None:
            nm = str(card.get("name") or "").strip()
            if nm:
                cb = by_name.get(nm.casefold())
                if cb is None and " // " in nm:
                    cb = by_name.get(nm.split(" // ", 1)[0].strip().casefold())
        use_lanes = self._current_lanes(set_code) if lanes is None else lanes
        return live_pick.comeback_with_lane(
            cb,
            ctx[1],
            ctx[2],
            pack_number=ctx[0],
            colors=card.get("colors") or "",
            is_land=bool(card.get("is_land")),
            lanes=use_lanes,
            event_name=ctx[3],
            kind=ctx[4],
        )

    def _comeback_tile_lines(self, cb_line: str, lane_tag: str) -> list[tuple[str, str]]:
        if not cb_line:
            return []
        fm, avail = self.grid.fontMetrics(), self.grid.card_w - 2
        if lane_tag:
            combined = f"{cb_line}, {lane_tag}"
            if fm.horizontalAdvance(combined) <= avail:
                return [(combined, "muted")]
        head, _sep, pct = cb_line.partition(": ")
        base = [(cb_line, "muted")] if (fm.horizontalAdvance(cb_line) <= avail or not pct) else [(head + ":", "muted"), (pct, "muted")]
        return base + ([(lane_tag, "muted")] if lane_tag else [])     # a wide font (Linux, 1.25x) wraps rather than cuts the line

    def _on_grid_size_changed(self, *_a) -> None:
        if self._shown_cards:
            prev = self._shown
            self._show_cards(self._shown_cards, keep_scroll=True)
            if prev is not None and any(t.card is prev for t in self.grid.tiles):
                self.grid.set_active(prev)

    def _start_comeback_load(self, set_code: str, rank_key: tuple[Any, ...] | None) -> None:
        sc = str(set_code or "").upper()
        fn = getattr(self.api, "draft_stats", None)
        if not sc or fn is None or rank_key is None or sc in self._comeback_by_set:
            return
        if self.stats_task.running:
            self._stats_want = (sc, rank_key)
            return
        self._stats_want = None
        self._stats_req_key = rank_key

        def job(progress=None, cancel=None):
            try:
                payload = fn(sc, "bo1")
                return dict(set_code=sc, rank_key=rank_key, payload=payload, busy=False)
            except SetBusy:
                return dict(set_code=sc, rank_key=rank_key, payload=None, busy=True)

        self.stats_task.run(job, label=f"draft stats {sc}")

    def _on_stats_result(self, res: Any) -> None:
        if not isinstance(res, dict):
            return
        if res.get("rank_key") != self._rank_key:
            return  # late result for an earlier pack dropped
        if res.get("busy"):
            return
        sc = str(res.get("set_code") or "").upper()
        if not sc:
            return
        idx = _extract_comeback_index(res.get("payload"))
        self._comeback_by_set[sc] = idx
        if idx is None or not self._shown_cards or self._comeback_context() is None:
            return
        lanes = self._current_lanes(sc)
        if not any(self._card_comeback_info(sc, c, lanes=lanes)[0] is not None for c in self._shown_cards):
            return
        prev = self._shown
        self._show_cards(self._shown_cards, keep_scroll=True)
        if prev is not None and any(t.card is prev for t in self.grid.tiles):
            self._shown = None
            self._on_card_hovered(prev)
        elif prev is not None and any(t.card is prev for t in self.missing_grid.tiles):
            self._shown = None
            self._on_missing_hovered(prev)
        elif self.grid.tiles:
            self._shown = None
            self._on_card_hovered(self.grid.tiles[0].card)

    def _on_stats_error(self, tb: str) -> None:
        log.warning("draft stats for live pick comeback failed: %s", tb)

    def _on_stats_ended(self) -> None:
        self._stats_req_key = None
        if self._stats_want is not None:
            sc, rk = self._stats_want
            self._stats_want = None
            if rk == self._rank_key and self._comeback_context() is not None and sc not in self._comeback_by_set:
                self._start_comeback_load(sc, rk)

    # ------------------------------------------------------------------ pictures and their lines
    def _rec(self, card: dict[str, Any] | None) -> dict | None:
        cid = (card or {}).get("card_id")
        return (self._winrates.get("cards") or {}).get(str(cid)) if self._winrates.get("available") and cid is not None else None

    def _my_colors(self) -> str:
        """Your two colors as a deck-colors key ("WU"), or "" until your picks show two."""
        top = ((self.last_result or {}).get("pool_summary") or {}).get("top_colors") or []
        key = "".join(c for c in live_pick.COLORS if c in top)
        return key if len(key) == 2 else ""

    def _ordered_by_rate(self) -> bool:
        return self.sort_mode() == WINRATE_ORDER and bool(self._winrates.get("available"))

    def _by_winrate(self, cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
        avg = float(self._winrates.get("card_wr") or 0.0)
        rate = {id(c): CW.order_rate(self._rec(c), avg) for c in cards}
        out = sorted(cards, key=lambda c: (rate[id(c)] is None, -(rate[id(c)] or 0.0), str(c.get("name") or "")))
        return [dict(c, rank=i) for i, c in enumerate(out, 1)]

    def _rate_lines(self, card: dict[str, Any]) -> list[tuple[str, str]]:
        """The win rate in all decks, and in decks of your colors (before you have two, or without games there: where it was drawn most)."""
        own = card.get("pair_rate") if self._by_pair_rate() else None      # the number this order goes by
        mine_line = None
        if own:
            up = own["rate"] - own["average"]
            mine_line = (f"{own['pair']} {own['rate']:.1f}%", "good" if up >= 1.5 else "bad" if up <= -1.5 else "bold")
        if not self._winrates.get("available"):
            return [mine_line] if mine_line else []
        rec = self._rec(card)
        if not rec:
            return [("No win rate", "muted"), mine_line or ("", "")]
        d = rec["wr"] - float(self._winrates.get("card_wr") or rec["wr"])
        few = " \u26a0" if rec["n"] < CW.FEW_GAMES else ""
        mine = self._my_colors()
        row = (CW.row_for(rec, mine) if mine else None) or next((r for r in rec["rows"] if r["n"] >= 100), None)
        if mine_line:
            return [(f"All {rec['wr']:.1f}%{few}", "muted"), mine_line]
        return [(f"All {rec['wr']:.1f}%{few}", "good" if d >= 1.5 else "bad" if d <= -1.5 else "bold"),
                (f"{row['key']} {row['wr']:.1f}%", "") if row else ("", "")]

    def _rate_tip(self, card: dict[str, Any]) -> str:
        rec = self._rec(card)
        if not rec:
            return ""
        how = "times drawn" if self._winrates.get("measure") == "drawn" else "games in the deck"
        tip = f"Win rate {rec['wr']:.1f}% over {rec['n']:,} {how} (average card: {self._winrates['card_wr']:.1f}%)."
        if rec["n"] < CW.FEW_GAMES:
            tip += f" \u26a0 Fewer than {CW.FEW_GAMES}: luck can move it by several points."
        return tip

    def _unsure_card_note(self, card: dict[str, Any]) -> str:
        rng = live_pick.score_range_text(card, decimals=1)
        if not rng:
            return ""
        return f"Too few games to judge: its score could be anywhere from {rng}, so it may be better or worse than its place."

    def _few_games_note(self, card: dict[str, Any]) -> str:
        if not card.get("low_data"):
            return ""
        fmt = str((self.last_result or {}).get("fmt") or self.fmt() or "bo1").lower()
        queue = "Draft" if fmt.startswith("d") else "Sealed"
        fmt_lbl = "Bo3" if fmt.endswith("3") else "Bo1"
        expo = live_pick._finite_float(card.get("exposure"))
        if expo is None or expo <= 0.0:
            if card.get("value_pp") is None:
                return ""
            return f"Few games: fewer than 10 {queue} card-games in {fmt_lbl}, so its value is pulled toward average."
        rounded = int(round(expo / 10.0) * 10)
        if rounded < 10:
            return f"Few games: fewer than 10 {queue} card-games in {fmt_lbl}, so its value is pulled toward average."
        return f"Few games: about {rounded:,} {queue} card-games in {fmt_lbl}, so its value is pulled toward average."

    def _score_tile_lines(
        self,
        word: str,
        v: Any,
        hw: float | None,
        *,
        tone: str = "",
        show_pm: bool = True,
    ) -> list[tuple[str, str]]:
        """Format the Score/Value line (with optional `±` half-width), wrapping cleanly before elision."""
        if v is None:
            return [(f"{word} \u2014", tone)]
        val_s = f"{float(v):+.2f}"
        pm_s = f"\u00b1{hw:.2f}" if (show_pm and hw is not None) else ""
        fm = self.grid.fontMetrics()
        avail = self.grid.card_w
        if pm_s:
            one = f"{word} {val_s} {pm_s}"
            if fm.horizontalAdvance(one) <= avail:
                return [(one, tone)]
            left = f"{word} {val_s}"
            if fm.horizontalAdvance(left) <= avail and fm.horizontalAdvance(pm_s) <= avail:
                return [(left, tone), (pm_s, tone)]
            right = f"{val_s} {pm_s}"
            if fm.horizontalAdvance(word) <= avail and fm.horizontalAdvance(right) <= avail:
                return [(word, tone), (right, tone)]
            return [(word, tone), (val_s, tone), (pm_s, tone)]
        one = f"{word} {val_s}"
        if fm.horizontalAdvance(one) <= avail:
            return [(one, tone)]
        return [(word, tone), (val_s, tone)]

    def _show_cards(self, cards: list[dict[str, Any]], *, keep_scroll: bool = False) -> None:
        """The pack as pictures, in the given order."""
        scroll_v = self.grid.verticalScrollBar().value() if keep_scroll else 0
        sc = str((self.last_result or {}).get("set_code") or self.selected_set() or "")
        cards = [c for c in cards if not live_pick.is_basic_land(c, str(c.get("name") or ""))]
        self._shown_cards = list(cards)
        if hasattr(self, "waiting_box"):
            self.waiting_box.setVisible(not cards)
            self.grid.setVisible(bool(cards))
        if not cards:
            self._close_call_ids = set()
            self._unsure_ids = set()
            self._close_call_msg = ""
            self.close_call_label.setText("")
            self.close_call_label.setVisible(False)
        ordered_by_rate = self._ordered_by_rate()
        by_score = self._shows_score()
        by_pair = self._by_pair_rate()
        lanes = self._current_lanes(sc)
        self._has_lane_tag = False
        items = []
        for i, c in enumerate(cards, 1):
            v = c.get("rank_value_pp") if by_score else c.get("value_pp")
            word = "Score" if by_score else "Value"
            fit = str(c.get("color_fit") or "")
            is_close = id(c) in self._close_call_ids
            is_unsure = id(c) in self._unsure_ids
            hw = None if ordered_by_rate else live_pick.card_half_width_pp(c)
            score_lines = self._score_tile_lines(
                word,
                v,
                hw,
                tone="warn" if is_unsure else "",
                show_pm=not ordered_by_rate,
            )
            lines = self._rate_lines(c) + score_lines + [(fit, FIT_TONE.get(fit, "muted"))]
            shown_p, old_p, lane_v, pair = self._card_comeback_info(sc, c, lanes=lanes)
            cb_line, lane_tag, cb_tip = live_pick.format_comeback_with_lane(shown_p, old_p, lane_v, pair)
            if lane_tag:
                self._has_lane_tag = True
            lines.extend(self._comeback_tile_lines(cb_line, lane_tag))
            close_tip = CLOSE_CALL_CARD_NOTE if is_close else ""
            unsure_tip = self._unsure_card_note(c) if is_unsure else ""
            few_tip = self._few_games_note(c)
            tip = (
                str(c.get("name") or ""),
                str(c.get("order_note") or "") if by_pair else "",
                self._rate_tip(c),
                str(c.get("rank_note") or "") if by_score else "",
                close_tip,
                unsure_tip,
                cb_tip,
                few_tip,
                str(c.get("color_fit_detail") or ""),
                "Click to see the card full size.",
            )
            items.append(
                dict(
                    card=c,
                    lines=lines,
                    badge=str(c.get("rank", i)),
                    tooltip="\n".join(x for x in tip if x),
                    border_tone="warn" if is_close else "",
                )
            )
        self.grid.set_tiles(sc, items)
        if keep_scroll:
            self.grid.verticalScrollBar().setValue(scroll_v)
        if not cards:
            self._clear_details()

    def _clear_details(self) -> None:
        self._shown = None
        self.preview.clear()
        self.details.setText("")
        self._set_chart(None)

    def _set_chart(self, card: dict[str, Any] | None) -> None:
        if self.chart is not None:
            self._info_lay.removeWidget(self.chart)
            self.chart.hide()
            self.chart.deleteLater()
            self.chart = None
        data = self._winrates
        self.chart_title.setVisible(card is not None)
        self.chart_note.setVisible(card is not None)
        if card is None:
            return
        got = winrate_lines(self._rec(card), data, self._my_colors())
        if got is None:
            self.chart_title.setText("No win rate for this card" if data.get("available") else "No win rates for this set and format")
            self.chart_note.setText(str(data.get("reason") or ""))
            self.chart_note.setVisible(bool(data.get("reason")))
            return
        drawn = data.get("measure") == "drawn"
        self.chart_title.setText("Win rate when drawn, by deck colors" if drawn else "Win rate of decks with it, by deck colors")
        self.chart = WinrateChart(*got)
        self.chart.setAccessibleName("; ".join(f"{ln['label']} {ln['text']}" for ln in got[0]))
        self._info_lay.insertWidget(2, self.chart)
        # the chart's least width grows with the font (Linux, 1.25x): widen the panel so nothing in it is cut off
        m = self._info_lay.contentsMargins()
        need = self.chart.minimumWidth() + m.left() + m.right() + self.info_scroll.verticalScrollBar().sizeHint().width()
        self._side.setMinimumWidth(max(328, need + self._side.layout().contentsMargins().left()))
        self.chart_note.setText(
            f"Number under each bar: {'times drawn' if drawn else 'games'}. Grey dot: all decks of those colors. \u201c+\u201d: with a splash. "
            f"17Lands public data, {CW.EVENT_LABEL.get(str(data.get('event')), 'Draft')}, {data.get('games', 0):,} games.")

    # ------------------------------------------------------------------ cards missing from a pack that came back
    def _natural_missing_h(self) -> int:
        """The missing box at its natural height: one row of pictures."""
        g = self.missing_grid
        m = self.missing_box.layout().contentsMargins()
        head = self.missing_header                                  # (a wrapping label's hint is for a narrow column: ask at its real width)
        head_h = head.heightForWidth(head.width()) if head.wordWrap() and head.width() > 0 else head.sizeHint().height()
        above = max(head_h, g.slider.sizeHint().height()) + self.missing_colors_label.sizeHint().height()
        return max(above + g.row_height() + m.top() + m.bottom() + 2 * self.missing_box.layout().spacing() + 4, self.missing_box.minimumHeight())

    def _on_missing_size(self, *_a) -> None:
        if not self.missing_box.isHidden() and self._missing_h is None:
            self._apply_missing_h(None)

    def _apply_missing_h(self, h: int | None) -> None:
        """Give the shown missing box `h` px (None: its natural height) and the pack area the rest."""
        if self.missing_box.isHidden():
            return
        total = self.vsplit.height() - self.vsplit.handleWidth()
        if h is None:                                             # its own height, but the pack keeps the larger share of a low window
            h = min(self._natural_missing_h(), int(0.45 * total))
        lo = self.missing_box.minimumHeight()
        hi = max(lo, total - self.split.minimumSizeHint().height())
        h = min(max(h, lo), hi)
        self.vsplit.setSizes([h, max(total - h, 1)])

    def _reset_missing_h(self) -> None:
        self._missing_h = None
        new_settings().remove("livepick/missing_h")
        self._apply_missing_h(None)

    def _on_vsplit_moved(self, *_a) -> None:
        if not self.missing_box.isHidden():
            self._missing_h = self.vsplit.sizes()[0]
            new_settings().setValue("livepick/missing_h", self._missing_h)

    def _hide_missing(self) -> None:
        self.missing_grid.set_tiles("", [])
        self.missing_header.setText("")
        self.missing_colors_label.setText("")
        self.missing_box.setVisible(False)

    def _populate_missing(self, res: dict[str, Any], seen_pick: int, own_known: bool) -> None:
        """Show the cards the other drafters took from this pack (wheel pick), best value first."""
        cards = [
            c for c in (res.get("cards") or [])
            if not live_pick.is_basic_land(c, str(c.get("name") or ""))
        ]
        cards.sort(key=lambda c: (c.get("value_pp") is None, -(c.get("value_pp") or 0.0)))
        if not cards:
            self._hide_missing()
            return
        n = len(cards)
        head = f"Missing from this pack: {n} card{'' if n == 1 else 's'} taken since you saw it at pick {seen_pick}"
        if not own_known:
            head += " (your own pick from then could not be read, so it is in the list)"
        self.missing_header.setText(head)
        counts = {c: 0 for c in live_pick.COLORS}
        colorless = 0
        for c in cards:
            cols = [ch for ch in str(c.get("colors") or "") if ch in counts]
            for ch in cols:
                counts[ch] += 1
            if not cols and c.get("card_id") is not None and not c.get("is_land"):
                colorless += 1
        self.missing_colors_label.setText(
            "Taken: " + " \u00b7 ".join(f"{ch} {counts[ch]}" for ch in live_pick.COLORS) + f" \u00b7 colorless {colorless}"
        )
        items = []
        for c in cards:
            v = c.get("value_pp")
            lines = self._rate_lines(c)[:1] + [("Value \u2014" if v is None else f"Value {v:+.2f}", "")]
            tip = (str(c.get("name") or ""), self._rate_tip(c), self._few_games_note(c), "Taken by another drafter.")
            items.append(dict(card=c, lines=lines, tooltip="\n".join(x for x in tip if x)))
        self.missing_grid.set_tiles(str((self.last_result or {}).get("set_code") or self.selected_set() or ""), items)
        was_hidden = self.missing_box.isHidden()
        self.missing_box.setVisible(True)
        if was_hidden:
            self._apply_missing_h(self._missing_h)
            QTimer.singleShot(0, lambda: self._apply_missing_h(self._missing_h))      # again once the splitter has laid out the new pane

    # ------------------------------------------------------------------ details of one card
    def _on_missing_hovered(self, card: dict[str, Any]) -> None:
        parts = ["Taken by another drafter"]
        few = self._few_games_note(card)
        if few:
            parts.append(escape(few))
        self._show_details(card, parts)

    def _on_card_hovered(self, card: dict[str, Any]) -> None:
        parts = []
        by_score = (self.last_result or {}).get("sort") == live_pick.SORT_DEFAULT and not self._ordered_by_rate()
        if by_score:
            sr = live_pick.score_range_text(card, decimals=1)
            if sr:
                parts.append(escape(f"Score range {sr}"))
        if self._by_pair_rate() and card.get("order_note"):
            parts.append(f"<b>{escape(str(card['order_note']))}</b>")
        has_adj = (
            card.get("rank_value_pp") not in (None, card.get("value_pp"))
            or abs(float(card.get("help_pp") or 0.0)) >= 0.005
            or bool(card.get("penalty_pp"))
        )
        if not self._ordered_by_rate() and has_adj and card.get("rank_note"):
            parts.append(escape(str(card.get("rank_note") or "")))             # (how the score differs from the value)
        if id(card) in self._close_call_ids:
            parts.append(escape(CLOSE_CALL_CARD_NOTE))
        if id(card) in self._unsure_ids:
            unote = self._unsure_card_note(card)
            if unote:
                parts.append(escape(unote))
        sc = str((self.last_result or {}).get("set_code") or self.selected_set() or "")
        shown_p, old_p, lane_v, pair = self._card_comeback_info(sc, card)
        cb_line, lane_tag, cb_tip = live_pick.format_comeback_with_lane(shown_p, old_p, lane_v, pair)
        if cb_tip:
            head_cb = f"{cb_line}, {lane_tag}" if lane_tag else cb_line
            parts.append(escape(f"{head_cb} \u2014 {cb_tip}"))
        fit = escape(str(card.get("color_fit") or ""))
        if card.get("color_fit_detail"):
            fit += ": " + escape(str(card["color_fit_detail"]))
        parts.append(fit)
        few = self._few_games_note(card)
        if few:
            parts.append(escape(few))
        self._show_details(card, parts)

    def _show_details(self, card: dict[str, Any], parts: list[str]) -> None:
        if not isinstance(card, dict) or card is self._shown:
            return
        self._shown = card
        self.grid.set_active(card)
        self.missing_grid.set_active(card)
        name = str(card.get("name") or "")
        vpp = card.get("value_pp")
        vtxt = "No value" if vpp is None else f"Value {vpp:+.2f} points (95% range {card.get('ci_text') or chr(8212)})"
        self.preview.show_card(str((self.last_result or {}).get("set_code") or self.selected_set() or ""), name)
        self.details.setText("<br>".join([f"<b>{escape(name)}</b>", escape(vtxt), *[p for p in parts if p]]))
        self._set_chart(card)

    def wait(self, ms: int = 5000) -> None:
        self.stop_watching()
        self.log_task.wait(ms)
        self.rank_task.wait(ms)
        self.help_task.wait(ms)
        self.stats_task.wait(ms)


class LivePickHelperDialog(QDialog):
    """Modeless dialog hosting `LivePickPanel` so users can keep it beside MTG Arena."""

    def __init__(self, api: Any, parent: QWidget | None = None, statuses: list[Any] | None = None):
        super().__init__(parent)
        self.setWindowTitle("Live draft pick helper — Limited Lab")
        self.setModal(False)
        self.resize(1040, 720)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.panel = LivePickPanel(api, self)
        lay.addWidget(self.panel)
        if statuses is not None:
            self.panel.refresh_sets(statuses)

    def closeEvent(self, event) -> None:
        self.panel.wait(3000)
        super().closeEvent(event)
