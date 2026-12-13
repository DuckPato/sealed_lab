"""Live draft pick helper UI (`LivePickPanel` + `LivePickHelperDialog`).

Reads the current active draft pack from MTG Arena's `Player.log` (or ranks a manually
pasted pack) and displays plain model card value (pp), 95% CI, rarity, mana value,
color, transparent color-fit badge relative to picks so far, and low-data indicators.

Honesty constraint: always shows a prominent note that this is plain card value +
color fit: a guide, tested in simulated drafts only.
"""
from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sealed_lab import live_pick
from sealed_lab.deck import arenalog

from .deckbuilder import ImageStore
from .widgets import resizable_columns
from .widgets import (
    bulk_fill,
    MTG_COLORS,
    CardPreview,
    Collapsible,
    ElidedCombo,
    ElidedLabel,
    FlowLayout,
    WarningBox,
    make_table,
    muted,
    new_settings,
    primary_button,
    remember_splitter,
    semantic,
    Splitter,
    short_error,
    sized_font,
)
from .workers import TaskController

WATCH_POLL_MS = 5000
MISSING_COLUMNS = ["Card", "Color", "Rarity", "Value (pp)"]
MISSING_TOOLTIP = (
    "Cards the other drafters took from this pack since you last saw it (an 8-player pod: the pack you see at "
    "pick N came back from pick N\u22128). A hint of which colors the others are taking; not a pick recommendation."
)
TABLE_COLUMNS = ["#", "Card", "Color", "MV", "Rarity", "Value (pp)", "95% CI", "Color fit", "Score", "Data"]
SCORE_COL = TABLE_COLUMNS.index("Score")         # shown in the "color_penalty" order only
SCORE_TIP = (
    f"What the pack is ordered by: the card's value minus a color penalty. The penalty grows with your picks: after "
    f"{live_pick.PENALTY_FULL_PICKS} picks an off-color card loses {live_pick.PENALTY_PP:g} points and a partly matching one "
    f"{live_pick.PENALTY_PP / 2:g}. Lands are also ranked a little lower. Hover a score to see how it adds up."
)
ORDER_TIP = (
    "Value minus color penalty: the default. A much better off-color card can still come first.\n"
    "Color fit first: every card in your colors comes before every other card.\n"
    "Plain value: ignores your colors, except for ties."
)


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
        self.set_summary(None)

    def set_summary(self, pool_summary: dict[str, Any] | None) -> None:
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


class LivePickPanel(QWidget):
    """Reusable live draft pick helper widget (reads Arena Player.log or manual paste)."""

    DISCLAIMER_TEXT = live_pick.UI_SHORT_NOTE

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

        self.log_task = TaskController(self)
        self.log_task.result.connect(self._on_log_result)
        self.log_task.error.connect(self._on_log_error)
        self.log_task.ended.connect(self._update_controls)

        self.rank_task = TaskController(self)
        self.rank_task.result.connect(self._on_rank_result)
        self.rank_task.error.connect(self._on_rank_error)
        self.rank_task.ended.connect(self._on_rank_ended)

        self.watch_timer = QTimer(self)
        self.watch_timer.setInterval(WATCH_POLL_MS)
        self.watch_timer.timeout.connect(self._poll_log_file)

        self._build_ui()

    # ------------------------------------------------------------------ UI construction
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Prominent honest framing banner
        self.disclaimer_banner = QFrame()
        self.disclaimer_banner.setFrameShape(QFrame.Shape.StyledPanel)
        self.disclaimer_banner.setProperty("card", True)
        dl = QVBoxLayout(self.disclaimer_banner)
        dl.setContentsMargins(10, 6, 10, 6)
        dl.setSpacing(2)
        self.disclaimer_label = QLabel(f"<b>{escape(self.DISCLAIMER_TEXT)}</b>")
        self.disclaimer_label.setTextFormat(Qt.TextFormat.RichText)
        self.disclaimer_label.setWordWrap(True)
        self.disclaimer_detail = muted(QLabel(live_pick.DISCLAIMER))
        self.disclaimer_detail.setWordWrap(True)
        dl.addWidget(self.disclaimer_label)
        dl.addWidget(self.disclaimer_detail)
        root.addWidget(self.disclaimer_banner)

        # Controls bar
        ctrl = FlowLayout(spacing=8)
        self.read_log_btn = primary_button("Read Arena log")
        self.read_log_btn.setToolTip(
            "Read the latest active draft pack and picks from MTG Arena's Player.log "
            "(requires Options > Account > 'Detailed Logs (Plugin Support)' in Arena)"
        )
        self.read_log_btn.clicked.connect(lambda: self.read_arena_log(quiet=False))
        ctrl.addWidget(self.read_log_btn)

        self.auto_watch_cb = QCheckBox("Auto-watch Player.log")
        self.auto_watch_cb.setToolTip("Automatically re-read Arena's Player.log whenever it changes on disk")
        self.auto_watch_cb.setChecked(False)
        self.auto_watch_cb.toggled.connect(self._on_auto_watch_toggled)
        ctrl.addWidget(self.auto_watch_cb)

        set_box = QWidget()
        self._set_box = set_box
        sbl = QHBoxLayout(set_box)
        sbl.setContentsMargins(0, 0, 0, 0)
        sbl.setSpacing(4)
        sbl.addWidget(QLabel("Set:"))
        self.set_combo = ElidedCombo()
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

        sort_box = QWidget()
        rbl = QHBoxLayout(sort_box)
        rbl.setContentsMargins(0, 0, 0, 0)
        rbl.setSpacing(4)
        rbl.addWidget(QLabel("Order:"))
        self.sort_combo = QComboBox()
        self.sort_combo.addItem("Value minus color penalty", "color_penalty")
        self.sort_combo.addItem("Color fit first, then value", "color_fit")
        self.sort_combo.addItem("Plain value (color fit tiebreak)", "value")
        self.sort_combo.setToolTip(ORDER_TIP)
        # Default "Value minus color penalty" (docs/soft_color). The choice is remembered in "livepick/order"; of the older
        # "livepick/sort" only "value" was ever a choice against the default, so a stored "color_fit" gets the new default.
        st = new_settings()
        old = "value" if str(st.value("livepick/sort", "")) == "value" else live_pick.SORT_DEFAULT
        i = self.sort_combo.findData(str(st.value("livepick/order", old)))
        self.sort_combo.setCurrentIndex(i if i >= 0 else self.sort_combo.findData(live_pick.SORT_DEFAULT))
        self.sort_combo.currentIndexChanged.connect(self._on_option_changed)
        self.sort_combo.currentIndexChanged.connect(
            lambda *_: new_settings().setValue("livepick/order", self.sort_mode()))
        rbl.addWidget(self.sort_combo)
        ctrl.addWidget(sort_box)

        root.addLayout(ctrl)

        # Pack header + provisional banner + notes + picked color bar
        self.pack_header = QLabel("Click 'Read Arena log' to load your current draft pack, or paste a pack below.")
        self.pack_header.setFont(sized_font(self.font(), 1, bold=True))
        self.pack_header.setWordWrap(True)
        root.addWidget(self.pack_header)

        self.prov_banner = QLabel(
            "Provisional model (17Lands pick data only — no game results yet): values are rougher than a full model."
        )
        self.prov_banner.setWordWrap(True)
        self.prov_banner.setVisible(False)
        root.addWidget(self.prov_banner)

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
        mbl.addWidget(self.missing_header)
        self.missing_colors_label = muted(QLabel(""))
        mbl.addWidget(self.missing_colors_label)
        self.missing_table = make_table(MISSING_COLUMNS)
        self.missing_table.setMouseTracking(True)
        self.missing_table.viewport().setMouseTracking(True)
        resizable_columns(self.missing_table, "live_pick_missing", flex=0)
        self.missing_table.cellEntered.connect(self._on_missing_hovered)
        self.missing_table.currentCellChanged.connect(lambda r, _c, _pr, _pc: self._on_missing_hovered(r, 0))
        mbl.addWidget(self.missing_table)
        self.missing_box.setVisible(False)
        self.missing_box.setMinimumHeight(self.missing_box.minimumSizeHint().height())
        # the missing-cards box above, the pack area (table | card) below: a handle between them while the box is shown
        self.vsplit = Splitter(Qt.Orientation.Vertical)
        self.vsplit.setChildrenCollapsible(False)
        self.vsplit.addWidget(self.missing_box)
        root.addWidget(self.vsplit, 1)

        # Main splitter: ranked pack table + card preview
        split = Splitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        self.split = split

        self.table = make_table(TABLE_COLUMNS)
        self.table.setMouseTracking(True)
        self.table.viewport().setMouseTracking(True)
        self.table.horizontalHeaderItem(SCORE_COL).setToolTip(SCORE_TIP)
        resizable_columns(self.table, "live_pick_score", flex=1)
        self._show_score(self.sort_mode() == "color_penalty")
        self.table.cellEntered.connect(self._on_row_hovered)
        self.table.currentCellChanged.connect(lambda r, _c, _pr, _pc: self._on_row_hovered(r, 0))
        split.addWidget(self.table)

        self.preview = CardPreview(ImageStore.for_api(self.api))
        self.preview.setMinimumWidth(220)
        split.addWidget(self.preview)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([720, 260])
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

    # ------------------------------------------------------------------ state helpers
    def fmt(self) -> str:
        return "bo3" if self.fmt_bo3.isChecked() else "bo1"

    def sort_mode(self) -> str:
        return str(self.sort_combo.currentData() or live_pick.SORT_DEFAULT)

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
                self.table.setRowCount(0)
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
        cur = self.selected_set()
        self.set_combo.blockSignals(True)
        self.set_combo.clear()
        for code in self.statuses:  # preserve Sets-tab order (newest first)
            self.set_combo.addItem(code, code)
        if cur and cur in self.statuses:
            self.set_combo.setCurrentIndex(self.set_combo.findData(cur))
        elif self.set_combo.count() > 0:
            self.set_combo.setCurrentIndex(0)
        self.set_combo.blockSignals(False)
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
        if on:
            self._last_log_stat = self._current_log_stat()
            self.watch_timer.start()
        else:
            self.watch_timer.stop()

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
            self.table.setRowCount(0)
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
            self._sync_format_buttons()

        sc = detected if detected else self.selected_set()
        pack = list(self.draft_state.get("pack_cards") or self.draft_state.get("pack_grp_ids") or [])
        picked = list(self.draft_state.get("picked_cards") or self.draft_state.get("picked_grp_ids") or [])

        pnum = self.draft_state.get("pack_number") or 0
        knum = self.draft_state.get("pick_number") or 0
        ev = self.draft_state.get("event_name") or "Draft"
        done_tag = " · Draft completed" if self.draft_state.get("completed") else ""
        self.pack_header.setText(f"Pack {pnum}, Pick {knum} · {sc or '?'} · {ev}{done_tag}")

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
            self.table.setRowCount(0)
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
            self.table.setRowCount(0)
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
        sort_mode = self.sort_mode()
        pack_copy = list(pack)
        picked_copy = list(picked)
        missing_copy: list[str | int] = []
        seen_pick = 0
        if self._active_source == "arena" and self.draft_state:
            missing_copy = list(self.draft_state.get("missing_cards") or [])
            seen_pick = int(self.draft_state.get("missing_seen_pick") or 0)
        own_known = bool((self.draft_state or {}).get("missing_own_pick_known", True))
        req_key = (set_code, fmt, sort_mode, tuple(pack_copy), tuple(picked_copy), tuple(missing_copy), seen_pick, own_known)
        self._rank_key = req_key
        if self.rank_task.running:
            self._pending_rank = (set_code, pack_copy, picked_copy)
            self.rank_task.cancel()
            return
        self._pending_rank = None
        self._running_rank_key = req_key

        def job(progress=None, cancel=None):
            res = self.api.rank_draft_pack(set_code, pack_copy, picked_copy, fmt=fmt, sort=sort_mode)
            res_missing = None
            if missing_copy:
                res_missing = self.api.rank_draft_pack(set_code, missing_copy, picked_copy, fmt=fmt, sort="value")
            return dict(_rank_key=req_key, payload=res, missing=res_missing)

        self.rank_task.run(job, label=f"rank pack {set_code} {fmt}")
        self._update_controls()

    def _on_rank_result(self, res: dict) -> None:
        missing_res = None
        if isinstance(res, dict) and "_rank_key" in res and "payload" in res:
            if res["_rank_key"] != self._rank_key:
                return  # stale result from an earlier option/pack
            missing_res = res.get("missing")
            key = res["_rank_key"]
            missing_info = (int(key[6]), bool(key[7])) if isinstance(key, tuple) and len(key) >= 8 else (0, True)
            res = res["payload"]
        else:
            missing_info = (0, True)
        self.last_result = dict(res or {})
        self.prov_banner.setVisible(bool(self.last_result.get("provisional")))
        self.color_bar.set_summary(self.last_result.get("pool_summary"))

        warns: list[str] = []
        if self._active_source == "arena" and self.draft_state:
            warns.extend(self.draft_state.get("warnings") or [])
            if not self._active_pack:
                warns.append("The latest draft entry has no remaining cards in the pack.")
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
        self.warn_box.set_lines(warns)

        self._show_score(self.last_result.get("sort") == "color_penalty")
        self._populate_table(cards)
        if missing_res and self._active_source == "arena":
            self._populate_missing(missing_res, missing_info[0], missing_info[1])
        else:
            self._hide_missing()
        if cards:
            self._on_row_hovered(0, 0)
        self.packUpdated.emit(self.last_result)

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

    def _show_score(self, on: bool) -> None:
        """The Score column belongs to the "color_penalty" order; each of the two column sets keeps its own widths."""
        if self.table.isColumnHidden(SCORE_COL) == on:
            self.table.setColumnHidden(SCORE_COL, not on)
            self.table._col_sizer.reconfigure("live_pick_score" if on else "live_pick_pack")

    @bulk_fill('table')
    def _populate_table(self, cards: list[dict[str, Any]]) -> None:
        sem = semantic()
        cards = [c for c in cards if not live_pick.is_basic_land(c, str(c.get("name") or ""))]
        self.table.setRowCount(len(cards))
        for r, c in enumerate(cards):
            rank_it = QTableWidgetItem(str(c.get("rank", r + 1)))
            rank_it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            name_it = QTableWidgetItem(str(c.get("name") or ""))
            name_it.setData(Qt.ItemDataRole.UserRole, c)

            cols_txt = str(c.get("colors") or "") or ("Land" if c.get("is_land") else "C")
            col_it = QTableWidgetItem(cols_txt)
            col_it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            mv = c.get("mana_value")
            mv_txt = "—" if mv is None else (f"{mv:.0f}" if float(mv).is_integer() else f"{mv:.1f}")
            mv_it = QTableWidgetItem(mv_txt)
            mv_it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            rar_raw = str(c.get("rarity") or "")
            rar_it = QTableWidgetItem(rar_raw[:1].upper() + rar_raw[1:] if rar_raw else "—")

            vpp = c.get("value_pp")
            val_it = QTableWidgetItem("—" if vpp is None else f"{vpp:+.2f}")
            val_it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if vpp is not None:
                val_it.setForeground(QBrush(sem["good"] if vpp > 0 else sem["bad"] if vpp < 0 else self.palette().text().color()))
            if c.get("rank_note"):
                val_it.setToolTip(str(c["rank_note"]))

            ci_it = QTableWidgetItem(str(c.get("ci_text") or "—"))
            ci_it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            fit_label = str(c.get("color_fit") or "")
            fit_it = QTableWidgetItem(fit_label)
            fit_it.setToolTip(str(c.get("color_fit_detail") or ""))
            if fit_label == "On-color":
                fit_it.setForeground(QBrush(sem["good"]))
            elif fit_label == "Colorless / Land":
                fit_it.setForeground(QBrush(sem["accent"]))
            elif fit_label == "Partial / Splash":
                fit_it.setForeground(QBrush(sem["warn"]))
            elif fit_label == "Off-color":
                fit_it.setForeground(QBrush(QColor(145, 150, 158)))

            sc_v = c.get("rank_value_pp")
            score_it = QTableWidgetItem("—" if sc_v is None else f"{sc_v:+.2f}")
            score_it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if c.get("rank_note"):
                score_it.setToolTip(str(c["rank_note"]))

            low = bool(c.get("low_data"))
            expo = float(c.get("exposure") or 0.0)
            data_it = QTableWidgetItem("⚠ Low data" if low else "")
            if low:
                data_it.setForeground(QBrush(sem["warn"]))
                data_it.setToolTip(f"Exposure: {expo:,.0f} (< {int(live_pick.LOW_DATA_EXPOSURE):,}; estimate leans on prior)")
            else:
                data_it.setToolTip(f"Exposure: {expo:,.0f}")

            for col_idx, it in enumerate((rank_it, name_it, col_it, mv_it, rar_it, val_it, ci_it, fit_it, score_it, data_it)):
                self.table.setItem(r, col_idx, it)

    def _natural_missing_h(self) -> int:
        """The missing box at its natural height: its table shows its rows, up to about 210 px."""
        t = self.missing_table
        want = t.horizontalHeader().height() + sum(t.rowHeight(i) for i in range(t.rowCount())) + 4
        want = min(max(want, 60), 210)
        return max(self.missing_box.sizeHint().height() - t.sizeHint().height() + want, self.missing_box.minimumHeight())

    def _apply_missing_h(self, h: int | None) -> None:
        """Give the shown missing box `h` px (None: its natural height) and the pack area the rest."""
        if self.missing_box.isHidden():
            return
        total = self.vsplit.height() - self.vsplit.handleWidth()
        h = self._natural_missing_h() if h is None else h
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
        self.missing_table.setRowCount(0)
        self.missing_header.setText("")
        self.missing_colors_label.setText("")
        self.missing_box.setVisible(False)

    @bulk_fill('missing_table')
    def _populate_missing(self, res: dict[str, Any], seen_pick: int, own_known: bool) -> None:
        """Show the cards the other drafters took from this pack (wheel pick), best value first."""
        sem = semantic()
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
        self.missing_table.setRowCount(n)
        for r, c in enumerate(cards):
            name_it = QTableWidgetItem(str(c.get("name") or ""))
            name_it.setData(Qt.ItemDataRole.UserRole, c)
            cols_txt = str(c.get("colors") or "") or ("Land" if c.get("is_land") else ("C" if c.get("card_id") is not None else "—"))
            col_it = QTableWidgetItem(cols_txt)
            col_it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            rar_raw = str(c.get("rarity") or "")
            rar_it = QTableWidgetItem(rar_raw[:1].upper() + rar_raw[1:] if rar_raw else "\u2014")
            vpp = c.get("value_pp")
            val_it = QTableWidgetItem("\u2014" if vpp is None else f"{vpp:+.2f}")
            val_it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if vpp is not None:
                val_it.setForeground(QBrush(sem["good"] if vpp > 0 else sem["bad"] if vpp < 0 else self.palette().text().color()))
            for col_idx, it in enumerate((name_it, col_it, rar_it, val_it)):
                self.missing_table.setItem(r, col_idx, it)
        was_hidden = self.missing_box.isHidden()
        self.missing_box.setVisible(True)
        if was_hidden:
            self._apply_missing_h(self._missing_h)
            QTimer.singleShot(0, lambda: self._apply_missing_h(self._missing_h))      # again once the splitter has laid out the new pane

    def _on_missing_hovered(self, row: int, _col: int) -> None:
        if row < 0 or row >= self.missing_table.rowCount():
            return
        it = self.missing_table.item(row, 0)
        card = it.data(Qt.ItemDataRole.UserRole) if it is not None else None
        if not isinstance(card, dict):
            return
        sc = (self.last_result or {}).get("set_code") or self.selected_set() or ""
        name = str(card.get("name") or "")
        vpp = card.get("value_pp")
        ci = card.get("ci_text") or "\u2014"
        vtxt = "\u2014" if vpp is None else f"{vpp:+.2f} pp (95% CI: {ci})"
        self.preview.show_card(sc, name, f"<b>{escape(name)}</b><br>{escape(vtxt)}<br>Taken by another drafter")

    def _on_row_hovered(self, row: int, _col: int) -> None:
        if row < 0 or row >= self.table.rowCount():
            return
        it = self.table.item(row, 1)
        if it is None:
            return
        card = it.data(Qt.ItemDataRole.UserRole)
        if not isinstance(card, dict):
            return
        sc = (self.last_result or {}).get("set_code") or self.selected_set() or ""
        name = str(card.get("name") or "")
        vpp = card.get("value_pp")
        ci = card.get("ci_text") or "—"
        vtxt = "—" if vpp is None else f"{vpp:+.2f} pp (95% CI: {ci})"
        parts = [f"<b>{escape(name)}</b>", escape(vtxt), f"Color fit: {escape(str(card.get('color_fit') or ''))}"]
        if card.get("color_fit_detail"):
            parts.append(escape(str(card["color_fit_detail"])))
        if card.get("penalty_pp") is not None and card.get("rank_value_pp") is not None:
            parts.append(f"Score: {card['rank_value_pp']:+.2f}")
        if card.get("low_data"):
            parts.append("⚠ Low data (&lt; 2,000 exposure)")
        self.preview.show_card(sc, name, "<br>".join(parts))

    def wait(self, ms: int = 5000) -> None:
        self.stop_watching()
        self.log_task.wait(ms)
        self.rank_task.wait(ms)


class LivePickHelperDialog(QDialog):
    """Modeless dialog hosting `LivePickPanel` so users can keep it beside MTG Arena."""

    def __init__(self, api: Any, parent: QWidget | None = None, statuses: list[Any] | None = None):
        super().__init__(parent)
        self.setWindowTitle("Live draft pick helper — sealed_lab")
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
