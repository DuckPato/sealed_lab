"""My events tab: the player's own Sealed and Draft events from Arena's log (kept in a journal, see sealed_lab/my_events.py)."""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sealed_lab import deck_help
from sealed_lab.types import SetBusy

from .widgets import resizable_columns
from .widgets import (
    RESULT_TONE_ROLE,
    ResultBadge,
    ResultBadgeDelegate,
    Splitter,
    TabHeader,
    apply_page_layout,
    bulk_fill,
    empty_state,
    heading_font,
    muted,
    primary_button,
    remember_splitter,
    result_badge_tone,
    row_height,
    short_error,
)
from .workers import TaskController

log = logging.getLogger(__name__)

COLUMNS = ["Date", "Event", "Format", "Record", "Model score", "Cards"]
FILTERS = [("All", None), ("Sealed", "sealed"), ("Draft", "draft")]
FORMAT_NAMES = {"bo1": "Sealed Bo1", "bo3": "Sealed Bo3", "dbo1": "Draft Bo1", "dbo3": "Draft Bo3"}
EMPTY_NO_LOG = "No Arena log found. Start Arena once, then press Refresh."
EMPTY_DETAILED_OFF = ("Arena is not writing detailed logs, so events cannot be read. Turn them on in Arena: Options > Account > "
                      "Detailed Logs (Plugin Support), restart Arena, then press Refresh.")
EMPTY_NO_EVENTS = "No Sealed or Draft events yet. Play or open one in Arena, then press Refresh."
PICK_COLUMNS = ["Pick", "Picked", "Value (pp)", "Best in pack", "Rank in pack", "Color fit"]
MISS_PP = 2.0                                          # a pick this far (pp) below the pack's best is marked
PICK_TIPS = {3: "The card Live pick's default order puts first for your picks so far: value, mana and curve help, color fit, and land adjustment",
             4: "Where your card stood in that order",
             5: "How the card fitted the colors of your earlier picks"}
PICKS_LOADING = "Loading the pick-by-pick review..."
CLOSED_TIP = ("This event is over: Arena no longer lists it. Its last matches are in no log on this computer, so the final result is "
              "not known.")
MODEL_TIP = "The set model's score of this deck (0-100: 50 is an average real build, 90 the top 10%)."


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


def pick_label(r: dict) -> str:
    return f"P{r.get('pack', 0)}p{r.get('pick', 0)}"


def value_text(v) -> str:
    return "—" if v is None else f"{v:+.1f}"


def best_text(r: dict) -> str:
    if r.get("best_card") is None:
        return "—"
    return f"{r['best_card']} ({value_text(r.get('best_value_pp'))})"


def rank_text(r: dict) -> str:
    """"2 of 14", or "2 of 4 known" when part of the pack has no model value; "—" when the picked card has no value."""
    rk, size = r.get("rank_in_pack"), int(r.get("pack_size") or 0)
    if rk is None or not size:
        return "—"
    unk = int(r.get("n_unknown") or 0)
    return f"{rk} of {size - unk} known" if unk else f"{rk} of {size}"


def missed(r: dict) -> bool:
    d = r.get("value_diff_pp")
    return d is not None and d <= -MISS_PP


def when_text(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%b %d, %Y %H:%M")
    except (TypeError, ValueError):
        return "never"


DECK_MIN_W = 150                    # px: the narrowest Deck / Rest of the pool list
SIDE_MIN_W = 170                    # px: the narrowest details column


class MyEventsTab(QWidget):
    errorOccurred = Signal(str, str)                      # (short message, full traceback)
    logMessage = Signal(str)
    statusMessage = Signal(str)
    openInBuilderRequested = Signal(str, str, str)        # (set_code, fmt, arena_text)

    def __init__(self, api: Any, parent: QWidget | None = None):
        super().__init__(parent)
        self.api = api
        self.events: list[dict] = []                      # every journal event, newest first
        self.shown: list[dict] = []                       # the rows of the table
        self._info: dict = {}                             # result of the last refresh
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
        self.info_label = self.header.status                  # the header's muted status line

        self.empty_label = empty_state("")
        self.empty_label.hide()

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(row_height(self.table.font(), 28))
        self.table.setItemDelegate(ResultBadgeDelegate(self.table))
        resizable_columns(self.table, "my_events_list", flex=1, pad={3: ResultBadgeDelegate.PAD_H})
        self.table.itemSelectionChanged.connect(self._show_details)

        self.deck_title = QLabel("Deck")
        self.deck_list = QListWidget()
        self.rest_title = QLabel("Rest of the pool")
        self.rest_list = QListWidget()
        self.detail_head = QLabel("")
        self.detail_head.setFont(heading_font(self.font(), 2))
        self.detail_head.setWordWrap(True)
        self.detail_badge = ResultBadge("", "neutral")
        self.detail_badge.hide()
        self.view_deck_btn = QPushButton("Deck")
        self.view_picks_btn = QPushButton("Picks")
        for b in (self.view_deck_btn, self.view_picks_btn):
            b.setCheckable(True)
            b.setAutoExclusive(True)
        self.view_deck_btn.setChecked(True)
        self.view_deck_btn.clicked.connect(self._switch_view)
        self.view_picks_btn.clicked.connect(self._switch_view)
        self.picks_values_label = muted(QLabel(""))
        self.picks_values_label.setWordWrap(True)
        self.picks_note_label = muted(QLabel(""))
        self.picks_note_label.setWordWrap(True)
        self.picks_help_label = muted(QLabel(deck_help.WORKING_NOTE))
        self.picks_help_label.setWordWrap(True)
        self.picks_help_label.hide()
        self.picks_label = muted(QLabel(""))                # the reason when there is no review (empty state)
        self.picks_label.setWordWrap(True)
        self.picks_table = QTableWidget(0, len(PICK_COLUMNS))
        self.picks_table.setHorizontalHeaderLabels(PICK_COLUMNS)
        for c, tip in PICK_TIPS.items():
            self.picks_table.horizontalHeaderItem(c).setToolTip(tip)
        self.picks_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.picks_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.picks_table.verticalHeader().setVisible(False)
        resizable_columns(self.picks_table, "my_events_picks", flex=(1, 3), pad={5: 16})     # (room beside the longest text of column 5, "Colorless / Land")
        self.warn_label = muted(QLabel(""))
        self.warn_label.setWordWrap(True)
        self.builder_btn = QPushButton("Open in Deck Builder")
        self.builder_btn.clicked.connect(self.open_in_builder)
        self.builder_btn.setEnabled(False)

        deck_pane = QWidget()
        deck_col = QVBoxLayout(deck_pane)
        deck_col.setContentsMargins(0, 0, 0, 0)
        deck_col.addWidget(self.deck_title)
        deck_col.addWidget(self.deck_list)
        rest_pane = QWidget()
        rest_col = QVBoxLayout(rest_pane)
        rest_col.setContentsMargins(0, 0, 0, 0)
        rest_col.addWidget(self.rest_title)
        rest_col.addWidget(self.rest_list)
        deck_pane.setMinimumWidth(DECK_MIN_W)
        rest_pane.setMinimumWidth(DECK_MIN_W)
        self.deck_split = Splitter(Qt.Orientation.Horizontal)         # Deck | Rest of the pool
        self.deck_split.setChildrenCollapsible(False)
        self.deck_split.addWidget(deck_pane)
        self.deck_split.addWidget(rest_pane)
        self.deck_split.setSizes([1, 1])
        remember_splitter(self.deck_split, "myevents/h")
        deck_page = self.deck_split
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
        self.stack.addWidget(deck_page)
        self.stack.addWidget(picks_page)
        view_row = QHBoxLayout()
        view_row.setContentsMargins(0, 0, 0, 0)
        view_row.addWidget(self.view_deck_btn)
        view_row.addWidget(self.view_picks_btn)
        view_row.addStretch(1)
        self.view_bar = QWidget()
        self.view_bar.setLayout(view_row)
        main_col = QVBoxLayout()
        main_col.setContentsMargins(0, 0, 0, 0)
        main_col.addWidget(self.view_bar)
        main_col.addWidget(self.stack, 1)
        main_w = QWidget()
        main_w.setLayout(main_col)
        main_w.setMinimumWidth(2 * DECK_MIN_W + 10)
        side_col = QVBoxLayout()
        side_col.setContentsMargins(0, 0, 0, 0)
        side_col.setSpacing(6)
        side_col.addWidget(self.detail_head)
        side_col.addWidget(self.detail_badge, 0, Qt.AlignmentFlag.AlignLeft)
        side_col.addWidget(self.warn_label)
        side_col.addStretch(1)
        side_col.addWidget(self.builder_btn)
        side_w = QWidget()
        side_w.setLayout(side_col)
        side_w.setMinimumWidth(SIDE_MIN_W)
        self.detail_split = Splitter(Qt.Orientation.Horizontal)       # (Deck | Rest, or the picks) | the event's details
        self.detail_split.setChildrenCollapsible(False)
        self.detail_split.addWidget(main_w)
        self.detail_split.addWidget(side_w)
        self.detail_split.setStretchFactor(0, 5)
        self.detail_split.setStretchFactor(1, 2)
        self.detail_split.setSizes([1000, 400])
        remember_splitter(self.detail_split, "myevents/h2")
        details = self.detail_split

        split = Splitter(Qt.Orientation.Vertical)
        split.setChildrenCollapsible(False)
        split.addWidget(self.table)
        split.addWidget(details)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        self.table.setMinimumHeight(80)
        details.setMinimumHeight(120)
        split.setSizes([2, 3])
        remember_splitter(split, "myevents/v")
        self.split = split

        lay = apply_page_layout(QVBoxLayout(self))
        lay.addWidget(self.header)
        lay.addWidget(self.empty_label, 1)
        lay.addWidget(split, 1)
        self._show_details()

    def _on_theme_changed(self) -> None:
        self.table.viewport().update()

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
            return dict(info=info, events=api.my_events())
        if not self.task.run(job, label="my events"):
            self._again = True
            return
        self.refresh_btn.setEnabled(False)
        self.header.set_status("Reading the Arena log...")

    def _on_result(self, res: Any) -> None:
        self._info = dict(res.get("info") or {})
        self.events = list(res.get("events") or [])
        self._reviews.clear()                              # a refresh may have stored more picks
        self._review_failed.clear()
        self._help_busy.clear()
        self._help_failed.clear()
        for w in self._info.get("warnings") or []:
            self.logMessage.emit(f"My events: {w}")
        i = self._info
        if i.get("added") or i.get("updated"):
            self.statusMessage.emit(f"My events: {i.get('added', 0)} new, {i.get('updated', 0)} updated")
        self._fill_table()

    def _on_error(self, tb: str) -> None:
        self.header.set_status("The Arena log could not be read.")
        self.errorOccurred.emit(short_error(tb), tb)

    def _on_ended(self) -> None:
        self.refresh_btn.setEnabled(True)
        if self._again:
            self._again = False
            self.refresh()

    # ------------------------------------------------------------------ table
    @bulk_fill('table')
    def _fill_table(self) -> None:
        kind = self.filter_combo.currentData()
        keep = self.selected_key()
        self.shown = [e for e in self.events if kind is None or e.get("kind") == kind]
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.shown))
        for r, ev in enumerate(self.shown):
            score = ev.get("model_score")
            cells = [date_text(ev.get("first_seen", "")), ev.get("label") or ev.get("event", ""), FORMAT_NAMES.get(ev.get("fmt"), ev.get("fmt", "")),
                     record_text(ev), "—" if score is None else f"{score:.0f}", str(ev.get("n_cards", len(ev.get("pool") or [])))]
            tone = result_badge_tone(
                ev.get("wins"),
                ev.get("losses"),
                completed=bool(ev.get("completed")),
                fmt=str(ev.get("fmt") or ""),
            )
            for c, text in enumerate(cells):
                it = QTableWidgetItem(text)
                if c >= 3:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if c == 3:
                    it.setData(RESULT_TONE_ROLE, tone)
                    if ev.get("closed") and not ev.get("completed"):
                        it.setToolTip(CLOSED_TIP)
                if c == 4:
                    it.setToolTip(MODEL_TIP)
                self.table.setItem(r, c, it)
        self.table.blockSignals(False)
        row = next((i for i, e in enumerate(self.shown) if e.get("key") == keep), 0 if self.shown else -1)
        if row >= 0:
            self.table.selectRow(row)
        self._show_details()
        self._update_status()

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
            msg = "No events of this kind yet."
        self.empty_label.setText(msg)
        self.empty_label.setVisible(bool(msg))
        self.split.setVisible(bool(self.shown))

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

    def _show_details(self) -> None:
        ev = self.selected_event()
        if ev is None:
            self._fill_list(self.deck_list, [])
            self._fill_list(self.rest_list, [])
            self.deck_title.setText("Deck")
            self.rest_title.setText("Rest of the pool")
            self.detail_head.setText("")
            self.detail_badge.hide()
            self._want_review = None
            self.view_bar.hide()
            self.stack.setCurrentIndex(0)
            self.warn_label.setText("")
            self.builder_btn.setEnabled(False)
            return
        nm = self._fill_list(self.deck_list, ev.get("main_cards") or [])
        nr = self._fill_list(self.rest_list, ev.get("rest_cards") or [])
        self.deck_title.setText(f"Deck ({nm} cards)" if nm else "Deck")
        self.rest_title.setText(f"Rest of the pool ({nr} cards)" if nr else "Rest of the pool")
        tone = result_badge_tone(
            ev.get("wins"),
            ev.get("losses"),
            completed=bool(ev.get("completed")),
            fmt=str(ev.get("fmt") or ""),
        )
        self.detail_head.setText(str(ev.get("label", "")))
        self.detail_badge.set_result(record_text(ev), tone)
        self.detail_badge.show()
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
        self.builder_btn.setEnabled(can)

    # ------------------------------------------------------------------ pick-by-pick review
    def _switch_view(self) -> None:
        picks = self.view_picks_btn.isChecked() and not self.view_bar.isHidden()
        self.stack.setCurrentIndex(1 if picks else 0)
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
        t = self.picks_table
        t.setRowCount(len(rows))
        muted_brush = QBrush(QColor(150, 150, 150))
        for r, row in enumerate(rows):
            cells = [pick_label(row), row.get("picked_name") or "—", value_text(row.get("picked_value_pp")), best_text(row),
                     rank_text(row), row.get("color_fit") or "—"]
            for c, text in enumerate(cells):
                it = QTableWidgetItem(text)
                if c in (0, 2, 4):
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if missed(row):
                    it.setForeground(muted_brush)
                    it.setToolTip(f"{abs(row['value_diff_pp']):.1f} points below the best card of the pack (score includes help, land adjustment, and color penalty)")
                elif c == 5 and row.get("color_fit_detail"):
                    it.setToolTip(str(row["color_fit_detail"]))
                t.setItem(r, c, it)
        t.show()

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
