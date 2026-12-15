"""The "Draft Assistant" tab for Limited Lab: Live pick, Pick list, and Colors so far.

Combines three draft tools under one shared set picker (newest first) and Bo1 / Bo3 switch:
  1. Live pick     — embedded `LivePickPanel` (value, mana and curve help and color fit in one score, or another order).
  2. Pick list     — shared `PickListPanel` from `draft_tab.py` (value, ATA, TWS by band, wheel %, flags).
  3. Colors so far — live color-fit breakdown of the user's picks so far (card counts, colored pips,
                     and plain model card values per color in the selected format).

Note: `color_commitment_panel.py` shows set-level PremierDraft commitment statistics across all
17Lands drafters, so it belongs in the Report tab's Draft mode rather than inside Draft Assistant.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QBrush
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QRadioButton,
    QTabWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sealed_lab import live_pick
from sealed_lab.deck.arena import arena_name
from sealed_lab.deck.arenalog import MIN_DRAFT_POOL, pool_to_text

from .draft_tab import PickListPanel
from .live_pick_panel import LivePickPanel, PickedColorBar, draft_state_format, draft_state_key
from .widgets import resizable_columns
from .widgets import (
    bulk_fill,
    ElidedCombo,
    SetCombo,
    SetInfoStore,
    UI_HEADER_GAP,
    apply_page_layout,
    heading_font,
    help_button,
    make_table,
    muted,
    new_settings,
    remember_splitter,
    semantic,
    sized_font,
    Splitter,
)

_FMT_BO1_TIP = "Best-of-1 draft card values"
_FMT_BO3_TIP = "Best-of-3 (Traditional) draft card values"
_EMPTY_DRAFT_MSG = "No draft in progress. Read the Arena log or paste your picks on the Live pick tab to track your colors so far."
_COLOR_COLS = ["Color", "Cards", "Pips", "Pip share", "Total value (pp)", "Avg value (pp)", "Role"]
_PICKED_COLS = ["#", "Card", "Color", "MV", "Rarity", "Value (pp)"]


def _signed_pp(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:+.2f}".replace("-", "−")


COLORS_TABLE_H = 240                # default height of the color table (it used to be its maximum)


class ColorsSoFarPanel(QWidget):
    """Displays the user's live picked-color commitment: per-color card counts, pips, and card values."""

    _STATIC_NOTE = (
        "Shows card values and color counts for your current picks only. Your top colors are the ones Live pick ranks "
        "the pack with."
    )

    def __init__(self, parent: QWidget | None = None, api: Any = None):
        super().__init__(parent)
        self._set_code: str = ""
        self._fmt: str = "bo1"
        self._rank_result: dict[str, Any] | None = None
        self._draft_state: dict[str, Any] | None = None
        self._modelled_sets: set[str] = set()
        self._set_store = SetInfoStore.for_api(api) if api is not None else None
        if self._set_store is not None:
            self._set_store.updated.connect(self._render)

        root = apply_page_layout(QVBoxLayout(self))

        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(0, 0, 0, 0)
        hdr_row.setSpacing(6)
        self.header_label = QLabel("")
        self.header_label.setFont(heading_font(self.font(), 2))
        self.header_label.setWordWrap(True)
        hdr_row.addWidget(self.header_label, 1)
        self.note_help = help_button(self._STATIC_NOTE)
        hdr_row.addWidget(self.note_help)
        root.addLayout(hdr_row)

        self.empty_label = muted(QLabel(_EMPTY_DRAFT_MSG))
        self.empty_label.setWordWrap(True)
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self.empty_label, 1)

        self.content = QWidget()
        cl = QVBoxLayout(self.content)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(8)

        self.color_bar = PickedColorBar()
        cl.addWidget(self.color_bar)

        self.color_table = make_table(_COLOR_COLS)
        resizable_columns(self.color_table, "draft_assistant_colors", flex=0)
        self.color_table.setMinimumHeight(70)

        picks_part = QWidget()                                   # heading + table: one pane of the vertical splitter
        pl = QVBoxLayout(picks_part)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(8)
        picks_head = QLabel("<b>Picks made so far</b>")
        picks_head.setTextFormat(Qt.TextFormat.RichText)
        pl.addWidget(picks_head)

        self.picks_table = make_table(_PICKED_COLS)
        resizable_columns(self.picks_table, "draft_assistant_picks", flex=1)
        self.picks_table.setMinimumHeight(70)
        pl.addWidget(self.picks_table, 1)
        self.colors_split = Splitter(Qt.Orientation.Vertical)
        self.colors_split.setChildrenCollapsible(False)
        self.colors_split.addWidget(self.color_table)
        self.colors_split.addWidget(picks_part)
        self.colors_split.setStretchFactor(0, 0)                 # extra height goes to the picks
        self.colors_split.setStretchFactor(1, 1)
        self.colors_split.setSizes([COLORS_TABLE_H, 400])
        remember_splitter(self.colors_split, "draft/colors_v", fixed={0: COLORS_TABLE_H})
        cl.addWidget(self.colors_split, 1)

        self.note_label = muted(QLabel(""))
        self.note_label.setWordWrap(True)
        self.note_label.setFont(sized_font(self.font(), -1))
        self.note_label.setVisible(False)
        cl.addWidget(self.note_label)

        root.addWidget(self.content, 1)
        self._render()

    def set_context(self, set_code: str, fmt: str) -> None:
        self._set_code = str(set_code or "").upper()
        self._fmt = "bo3" if fmt == "bo3" else "bo1"
        self._render()

    def set_draft_state(self, state: dict[str, Any] | None) -> None:
        prev = self._draft_state
        new_state = dict(state) if isinstance(state, dict) else None
        self._draft_state = new_state
        if not new_state or not new_state.get("available"):
            self._rank_result = None
        else:
            prev_id = (
                (prev or {}).get("draft_id") or "",
                (prev or {}).get("event_name") or "",
                ((prev or {}).get("set_code") or "").upper(),
            )
            new_id = (
                new_state.get("draft_id") or "",
                new_state.get("event_name") or "",
                (new_state.get("set_code") or "").upper(),
            )
            if prev is not None and new_id != prev_id:
                self._rank_result = None
            elif self._rank_result is not None:
                # If the new state belongs to a different set than the cached rank result, clear stale result.
                res_sc = str(self._rank_result.get("set_code") or "").upper()
                new_sc = (new_state.get("set_code") or "").upper()
                if new_sc and res_sc and new_sc != res_sc:
                    self._rank_result = None
        self._render()

    def set_modelled_sets(self, codes) -> None:
        """Sets that have a draft model (from the tab's statuses); used only for the fallback label wording."""
        self._modelled_sets = {str(c).upper() for c in codes}

    def set_rank_result(self, result: dict[str, Any] | None) -> None:
        self._rank_result = dict(result) if isinstance(result, dict) else None
        if self._rank_result:
            sc = self._rank_result.get("set_code")
            fm = self._rank_result.get("fmt")
            if sc:
                self._set_code = str(sc).upper()
            if fm:
                self._fmt = str(fm)
        self._render()

    def _fallback_pool_from_draft_state(self) -> dict[str, Any] | None:
        """Build a picks-only summary from `_draft_state` when no model rank result is available (e.g. unmodelled set)."""
        st = self._draft_state
        if not st or not st.get("available"):
            return None
        picked = list(st.get("picked_cards") or st.get("picked_grp_ids") or [])
        if not picked:
            return None
        picked_cards = [
            {
                "name": str(item),
                "colors": "",
                "is_land": False,
                "mana_value": None,
                "rarity": "",
                "value_pp": None,
            }
            for item in picked
        ]
        sc_fb = str(st.get("set_code") or self._set_code or "").upper()
        why = "ranking in progress" if sc_fb in self._modelled_sets else "no model for this set yet"
        return {
            "n_picked": len(picked_cards),
            "n_colored": 0,
            "counts": {c: 0 for c in live_pick.COLORS},
            "pips": {c: 0 for c in live_pick.COLORS},
            "shares": {c: 0.0 for c in live_pick.COLORS},
            "values_pp": {c: 0.0 for c in live_pick.COLORS},
            "mean_values_pp": {c: None for c in live_pick.COLORS},
            "colorless_count": 0,
            "colorless_value_pp": 0.0,
            "land_count": 0,
            "land_value_pp": 0.0,
            "total_value_pp": None,
            "picked_cards": picked_cards,
            "top_colors": [],
            "pool_open": True,
            "label": f"{len(picked_cards)} pick{'s' if len(picked_cards) != 1 else ''} recorded ({why})",
            "_unmodelled": True,
        }

    @bulk_fill('color_table', 'picks_table')
    def _render(self) -> None:
        res = self._rank_result
        pool = (res or {}).get("pool_summary") if isinstance(res, dict) else None
        is_fallback = False
        if not pool or int(pool.get("n_picked") or 0) == 0:
            fb = self._fallback_pool_from_draft_state()
            if fb is not None:
                pool = fb
                is_fallback = True
        n_picked = int((pool or {}).get("n_picked") or 0)
        fmt_lbl = "Best of 3" if self._fmt == "bo3" else "Best of 1"
        state_sc = str((self._draft_state or {}).get("set_code") or "").upper()
        sc_lbl = (state_sc if is_fallback and state_sc else self._set_code) or "—"
        sc_disp = self._set_store.label(sc_lbl) if (self._set_store is not None and sc_lbl != "—") else sc_lbl

        if not pool or n_picked == 0:
            self.header_label.setText(f"Colors so far · {sc_disp} ({fmt_lbl})")
            if self._draft_state and self._draft_state.get("available"):
                pnum = self._draft_state.get("pack_number") or 0
                knum = self._draft_state.get("pick_number") or 0
                ev = self._draft_state.get("event_name") or "Draft"
                d_sc = state_sc or sc_lbl
                self.empty_label.setText(
                    f"Draft in progress (Pack {pnum}, Pick {knum} · {d_sc} · {ev}) — no picks recorded yet."
                )
            elif self._draft_state and not self._draft_state.get("available") and self._draft_state.get("reason"):
                self.empty_label.setText(f"No draft in progress ({self._draft_state['reason']})")
            else:
                self.empty_label.setText(_EMPTY_DRAFT_MSG)
            self.empty_label.setVisible(True)
            self.content.setVisible(False)
            return

        self.empty_label.setVisible(False)
        self.content.setVisible(True)
        tot_v = pool.get("total_value_pp")
        tot_s = f" · total {_signed_pp(tot_v)} pp" if tot_v is not None else ""
        ctx_lbl = f"{sc_disp} (no model yet)" if is_fallback else f"{sc_disp} ({fmt_lbl})"
        self.header_label.setText(
            f"Colors so far · {ctx_lbl} · {n_picked} pick{'s' if n_picked != 1 else ''}{tot_s}"
        )
        self.color_bar.set_summary(pool)
        self.color_table.setVisible(not is_fallback)
        if is_fallback:
            self.note_label.setText(
                f"No model is calculated for {sc_disp} yet — showing picked card names without model values or color counts."
            )
            self.note_label.setVisible(True)
        else:
            self.note_label.setText("")
            self.note_label.setVisible(False)

        counts = pool.get("counts") or {}
        pips = pool.get("pips") or {}
        shares = pool.get("shares") or {}
        vals = pool.get("values_pp") or {}
        means = pool.get("mean_values_pp") or {}
        top_set = set(pool.get("top_colors") or [])
        sem = semantic()

        rows_spec: list[tuple[str, int, str, str, float | None, float | None, str]] = []
        for c in live_pick.COLORS:
            cnt = int(counts.get(c, 0))
            pip = int(pips.get(c, 0))
            sh = float(shares.get(c, 0.0))
            v_sum = vals.get(c) if cnt > 0 else None
            v_avg = means.get(c) if cnt > 0 else None
            role = "Top color" if c in top_set else ("Open" if pool.get("pool_open") and cnt > 0 else ("Other" if cnt > 0 else ""))
            rows_spec.append(
                (
                    f"{live_pick.COLOR_NAMES[c]} ({c})",
                    cnt,
                    str(pip),
                    f"{sh * 100:.0f}%" if pip > 0 else "0%",
                    v_sum,
                    v_avg,
                    role,
                )
            )
        c_cnt = int(pool.get("colorless_count") or 0)
        if c_cnt > 0:
            c_val = float(pool.get("colorless_value_pp") or 0.0)
            rows_spec.append(("Colorless", c_cnt, "—", "—", c_val, round(c_val / c_cnt, 2), "Fits any"))
        l_cnt = int(pool.get("land_count") or 0)
        if l_cnt > 0:
            l_val = float(pool.get("land_value_pp") or 0.0)
            rows_spec.append(("Lands", l_cnt, "—", "—", l_val, round(l_val / l_cnt, 2), "Fixing / mana"))

        self.color_table.setRowCount(len(rows_spec))
        for r_i, (label, cnt, pip_s, sh_s, v_sum, v_avg, role) in enumerate(rows_spec):
            items = [
                QTableWidgetItem(label),
                QTableWidgetItem(str(cnt)),
                QTableWidgetItem(pip_s),
                QTableWidgetItem(sh_s),
                QTableWidgetItem(_signed_pp(v_sum)),
                QTableWidgetItem(_signed_pp(v_avg)),
                QTableWidgetItem(role),
            ]
            for ci in (1, 2, 3, 4, 5):
                items[ci].setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if role == "Top color":
                items[0].setForeground(QBrush(sem["good"]))
                items[6].setForeground(QBrush(sem["good"]))
            if v_sum is not None:
                items[4].setForeground(QBrush(sem["good"] if v_sum > 0 else sem["bad"] if v_sum < 0 else self.palette().text().color()))
            for ci, it in enumerate(items):
                self.color_table.setItem(r_i, ci, it)

        picked_cards = list(pool.get("picked_cards") or [])
        self.picks_table.setRowCount(len(picked_cards))
        for idx, card in enumerate(picked_cards):
            mv = card.get("mana_value")
            mv_txt = "—" if mv is None or card.get("is_land") else (f"{mv:.0f}" if float(mv).is_integer() else f"{mv:.1f}")
            cols_txt = str(card.get("colors") or "") or ("Land" if card.get("is_land") else "C")
            rar = str(card.get("rarity") or "")
            rar_txt = rar[:1].upper() + rar[1:] if rar else "—"
            vpp = card.get("value_pp")
            items = [
                QTableWidgetItem(str(idx + 1)),
                QTableWidgetItem(str(card.get("name") or "")),
                QTableWidgetItem(cols_txt),
                QTableWidgetItem(mv_txt),
                QTableWidgetItem(rar_txt),
                QTableWidgetItem(_signed_pp(vpp)),
            ]
            for ci in (0, 3, 5):
                items[ci].setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            items[2].setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if vpp is not None:
                items[5].setForeground(QBrush(sem["good"] if vpp > 0 else sem["bad"] if vpp < 0 else self.palette().text().color()))
            for ci, it in enumerate(items):
                self.picks_table.setItem(idx, ci, it)


class DraftAssistantTab(QWidget):
    """Top-level Draft Assistant tab with one shared set/format header and three sub-tabs."""

    logMessage = Signal(str)
    statusMessage = Signal(str)
    errorOccurred = Signal(str, str)
    openInBuilderRequested = Signal(str, str, str, bool)   # set, format ("dbo1" / "dbo3"), pool text, build at once (a full draft)

    def __init__(self, api: Any, parent: QWidget | None = None, log_path: str | Path | None = None):
        super().__init__(parent)
        self.api = api
        self.statuses: dict[str, Any] = {}
        self.calculating: set[str] = set()
        self._built: dict[str, tuple[str | None, tuple[str, ...]]] = {}
        self._fmt_user: dict[str, str] = {}
        self._draft_key = ""                 # the draft in progress read from Arena, and the format in use for it: the draft's own,
        self._draft_fmt = ""                 # or the one clicked during that draft ("" when no draft is in progress)

        root = apply_page_layout(QVBoxLayout(self))

        # ---- Shared top header bar (one set & format for the whole tab)
        head = QHBoxLayout()
        head.setSpacing(UI_HEADER_GAP)
        title = QLabel("Draft Assistant")
        title.setFont(heading_font(self.font(), 1))
        head.addWidget(title)
        head.addSpacing(4)
        head.addWidget(QLabel("Set"))
        self.set_combo = SetCombo(self.api)
        self.set_combo.setToolTip("Choose a set for Live pick, Pick list, and Colors so far (newest first)")
        self.set_combo.activated.connect(self._on_set_chosen)
        head.addWidget(self.set_combo)
        head.addSpacing(8)

        self.fmt_bo1 = QRadioButton("Best of 1")
        self.fmt_bo3 = QRadioButton("Best of 3")
        self.fmt_bo1.setToolTip(_FMT_BO1_TIP)
        self.fmt_bo3.setToolTip(_FMT_BO3_TIP)
        self.fmt_group = QButtonGroup(self)
        for rb in (self.fmt_bo1, self.fmt_bo3):
            self.fmt_group.addButton(rb)
            head.addWidget(rb)
        self.fmt_bo1.setChecked(True)
        self.fmt_bo1.clicked.connect(lambda: self._on_format_clicked("bo1"))
        self.fmt_bo3.clicked.connect(lambda: self._on_format_clicked("bo3"))

        head.addStretch(1)
        self._picks_action = ""                # "open" / "copy": waits for Arena's log to be read again
        self.copy_pool_btn = QPushButton("Copy pool")
        self.copy_pool_btn.setToolTip("Copy the cards you have picked as text, to paste into Arena, a website or a message")
        self.copy_pool_btn.clicked.connect(lambda: self._use_picks("copy"))
        head.addWidget(self.copy_pool_btn)
        self.open_builder_btn = QPushButton("Open in Deck Builder")
        self.open_builder_btn.setToolTip("Open the Deck Builder with the cards you have picked. After a full draft it starts building at once.")
        self.open_builder_btn.clicked.connect(lambda: self._use_picks("open"))
        head.addWidget(self.open_builder_btn)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setToolTip("Refresh pick statistics for the selected set")
        self.refresh_btn.clicked.connect(lambda: self._sync_selection(refresh=True))
        head.addWidget(self.refresh_btn)
        root.addLayout(head)

        # ---- Three nested sub-tabs: Live pick, Pick list, Colors so far
        self.tabs = QTabWidget()
        self.live_panel = LivePickPanel(api, self, log_path=log_path, embedded=True)
        self.pick_list_panel = PickListPanel(api, self)
        self.colors_panel = ColorsSoFarPanel(self, api=api)

        self.tabs.addTab(self.live_panel, "Live pick")
        self.tabs.addTab(self.pick_list_panel, "Pick list")
        self.tabs.addTab(self.colors_panel, "Colors so far")
        root.addWidget(self.tabs, 1)
        # the pick list loads only while visible: load it when its sub-tab is opened (the tab opens on Live pick)
        self.tabs.currentChanged.connect(
            lambda _i: QTimer.singleShot(0, self.pick_list_panel.load) if self.tabs.currentWidget() is self.pick_list_panel else None)

        # ---- Wire sub-panel signals
        self.live_panel.errorOccurred.connect(self.errorOccurred)
        self.live_panel.statusMessage.connect(self.statusMessage)
        self.live_panel.packUpdated.connect(self.colors_panel.set_rank_result)
        self.live_panel.draftStateChanged.connect(self._on_live_draft_state)
        self.live_panel.log_task.ended.connect(self._finish_picks_action)

        self.pick_list_panel.errorOccurred.connect(self.errorOccurred)
        self.pick_list_panel.statusMessage.connect(self.statusMessage)
        self.pick_list_panel.task.started.connect(self._update_controls)
        self.pick_list_panel.task.ended.connect(self._update_controls)

        self._update_controls()

    # ------------------------------------------------------------------ state helpers
    def fmt(self) -> str:
        return "bo1" if self.fmt_bo1.isChecked() else "bo3"

    def set_code(self) -> str:
        return str(self.set_combo.currentData() or "")

    def key(self) -> tuple[str, str] | None:
        sc = self.set_code()
        return (sc, self.fmt()) if sc else None

    def _update_controls(self) -> None:
        sc = self.set_code()
        st = self.statuses.get(sc)
        have = set(getattr(st, "formats", []) or []) if st is not None else set()
        if not have and self.pick_list_panel.current is not None and self.pick_list_panel.current.get("set_code") == sc:
            have = set(self.pick_list_panel.current.get("available_formats") or [])
        gone = dict(getattr(st, "no_sealed", None) or {}) if st is not None else {}
        for f, rb in (("bo1", self.fmt_bo1), ("bo3", self.fmt_bo3)):
            rb.setEnabled(bool(sc) and (not have or f in have))
            rb.setToolTip(gone.get(f) or (_FMT_BO1_TIP if f == "bo1" else _FMT_BO3_TIP))                       # (a themed Sealed event left out: say why the format is off)
        self.refresh_btn.setEnabled(bool(sc) and not self.pick_list_panel.task.running and sc not in self.calculating)

    # ------------------------------------------------------------------ sets & lifecycle
    def refresh_sets(self, statuses: list[Any]) -> None:
        """Populate the set selector in Sets-tab order (newest first) and propagate to all three sub-tabs."""
        self.statuses = {st.set_code: st for st in statuses}
        for code, st in self.statuses.items():
            pick_fps = tuple(
                sorted(
                    str(f.fingerprint)
                    for f in (getattr(st, "files", None) or [])
                    if getattr(f, "kind", "") == "draft" and getattr(f, "event", "") == "PremierDraft"
                )
            )
            stamp = (getattr(st, "built_at", None), pick_fps)
            if code in self._built and self._built[code] != stamp:
                self.pick_list_panel.invalidate_set(code)
            self._built[code] = stamp

        # Propagate statuses to LivePickPanel (keeps newest-first order for modelled sets)
        self.live_panel.refresh_sets(list(statuses))
        self.colors_panel.set_modelled_sets(
            c for c, st in self.statuses.items() if getattr(st, "has_model", False)
        )

        prev = self.set_code() or str(new_settings().value("draft_assistant/set", "") or "")
        self.set_combo.set_codes(list(self.statuses), keep=prev, default_index=0 if self.statuses else None)
        self._pick_format()
        self._sync_selection(refresh=False, load_pick_list=self.isVisible())
        self._update_controls()

    def set_calculating(self, sets: set[str]) -> None:
        self.calculating = {s.upper() for s in sets}
        self.pick_list_panel.set_calculating(self.calculating)
        self._update_controls()

    def _pick_format(self) -> None:
        sc = self.set_code()
        st = self.statuses.get(sc)
        have = list(getattr(st, "formats", []) or []) if st is not None else []
        want = self._draft_fmt or self._fmt_user.get(sc) or str(new_settings().value(f"draft_assistant/fmt/{sc}", "") or "") or "bo1"
        if have and want not in have:
            want = "bo1" if "bo1" in have else have[0]
        self.fmt_bo1.blockSignals(True)
        self.fmt_bo3.blockSignals(True)
        (self.fmt_bo1 if want == "bo1" else self.fmt_bo3).setChecked(True)
        self.fmt_bo1.blockSignals(False)
        self.fmt_bo3.blockSignals(False)

    def _sync_selection(self, *, refresh: bool = False, load_pick_list: bool = True) -> None:
        sc = self.set_code()
        fm = self.fmt()
        self.live_panel.set_external_selection(sc or None, fm)
        self.pick_list_panel.set_selection(sc, fm, load_now=load_pick_list, refresh=refresh)
        self.colors_panel.set_context(sc, fm)
        self._update_controls()

    def _on_set_chosen(self, _i: int) -> None:
        self._apply_set()

    def _apply_set(self) -> None:
        sc = self.set_code()
        if sc:
            new_settings().setValue("draft_assistant/set", sc)
        self._pick_format()
        self._sync_selection(refresh=False, load_pick_list=True)

    def select_set(self, code: str) -> None:
        """Select a set programmatically."""
        i = self.set_combo.findData(code.upper())
        if i < 0 or i == self.set_combo.currentIndex():
            return
        self.set_combo.blockSignals(True)
        self.set_combo.setCurrentIndex(i)
        self.set_combo.blockSignals(False)
        self._apply_set()

    def _on_format_clicked(self, f: str) -> None:
        sc = self.set_code()
        if sc:
            self._fmt_user[sc] = f
            new_settings().setValue(f"draft_assistant/fmt/{sc}", f)
        if self._draft_key:
            self._draft_fmt = f
        self._sync_selection(refresh=False, load_pick_list=True)

    def _on_live_draft_state(self, state: dict) -> None:
        self.colors_panel.set_draft_state(state)
        self._follow_draft_format(state)

    # ------------------------------------------------------------------ the picked cards: to the Deck Builder or the clipboard
    def _use_picks(self, action: str) -> None:
        """Arena's log is read again first, so the last picks are in (a pasted pack is used as it is)."""
        self._picks_action = action
        if not self.live_panel.picks_from_arena():
            self._finish_picks_action()
        elif not self.live_panel.log_task.running:
            self.live_panel.read_arena_log(quiet=True)

    def _finish_picks_action(self) -> None:
        action, self._picks_action = self._picks_action, ""
        if not action:
            return
        panel = self.live_panel
        picks = panel.current_picks()
        state = panel.draft_state or {}
        arena = panel.picks_from_arena()
        if not picks:
            why = str(state.get("reason") or "") if arena else ""
            self.statusMessage.emit(why or "No picks yet: draft in Arena, or paste your picks on the Live pick tab.")
            return
        counts: dict[str, int] = {}
        for name in picks:
            counts[arena_name(name)] = counts.get(arena_name(name), 0) + 1
        text = pool_to_text(counts)
        left_out = len(state.get("picked_cards") or []) - len(picks) if arena else 0
        note = f" {left_out} could not be named and {'is' if left_out == 1 else 'are'} missing." if left_out > 0 else ""
        cards = f"{len(picks)} card{'' if len(picks) == 1 else 's'}"
        if action == "copy":
            QApplication.clipboard().setText(text)
            self.statusMessage.emit(f"Copied your pool ({cards}) to the clipboard.{note}")
            return
        code = str((state.get("set_code") if arena else "") or self.set_code() or "").upper()
        fmt = (draft_state_format(state) if arena else "") or self.fmt()
        full = len(picks) >= MIN_DRAFT_POOL or (arena and bool(state.get("completed")))
        self.statusMessage.emit(f"Opened your pool ({cards}) in the Deck Builder.{note}")
        self.openInBuilderRequested.emit(code, "d" + fmt, text, full)

    def _follow_draft_format(self, state: dict) -> None:
        """Choose the format of the draft being played, once per draft: a later click on the other format is kept for that draft.
        When no draft is in progress the format remembered for the set comes back with the next set change."""
        key = draft_state_key(state)
        if key == self._draft_key:
            return
        self._draft_key = key
        self._draft_fmt = draft_state_format(state) if key else ""
        if not key:
            return
        before = self.fmt()
        self._pick_format()
        if self.fmt() != before:
            self._sync_selection(load_pick_list=self.isVisible())
            self.statusMessage.emit(f"Your draft is Best of {self.fmt()[-1]}: the Draft Assistant now uses Best of {self.fmt()[-1]}.")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.live_panel.auto_watch_cb.isChecked() and not self.live_panel.watch_timer.isActive():
            # Keep the old stat so changes made while hidden are seen: poll once now, then resume the timer.
            self.live_panel._poll_log_file()
            self.live_panel.watch_timer.start()
        QTimer.singleShot(0, self.pick_list_panel.load)

    def hideEvent(self, event) -> None:
        self.live_panel.watch_timer.stop()
        self.pick_list_panel.hover_popup.hide()
        super().hideEvent(event)

    def wait(self, ms: int = 8000) -> None:
        self.live_panel.wait(ms)
        self.pick_list_panel.wait(ms)
