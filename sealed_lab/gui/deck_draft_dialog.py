"""Modeless 'Show draft' window opened from Deck Search: shows one player's pick-by-pick draft and each pack as pictures."""
from __future__ import annotations

import logging
from collections import Counter
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from sealed_lab import deck_draft as DD, deck_help
from sealed_lab.deck_search import event_label
from sealed_lab.types import SetBusy

from .card_grid import CardGrid
from .deckbuilder import ImageStore
from .pick_review_table import (
    best_text,
    fill_pick_table,
    make_pick_table,
    pick_label,
    picked_text,
    recolor_pick_table,
)
from .widgets import (
    BusyStrip,
    ElidedLabel,
    FlowLayout,
    ResultBadge,
    SetBadge,
    Splitter,
    apply_page_layout,
    bulk_fill,
    empty_state,
    muted,
    remember_splitter,
    result_badge_tone,
    short_error,
    sized_font,
)
from .workers import TaskController

log = logging.getLogger(__name__)


def _format_pack_tiles(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Build `CardGrid` tile specs for one pick-review row, naming both taken card(s) and Live pick choice(s) in words."""
    cards = list(row.get("pack_ranked") or [])
    is_pick_two = bool(row.get("pick_two"))
    if is_pick_two:
        raw_picks = [str(n) for n in (row.get("picks") or row.get("picked_names") or []) if n]
        live_limit = 2
    else:
        raw_picks = [str(n) for n in (row.get("picks") or ([row.get("picked_name")] if row.get("picked_name") else [])) if n]
        live_limit = 1

    # Track remaining picked copies (exact first, then casefolded) so duplicate copies in a pack mark only what was taken
    taken_exact = Counter(raw_picks)
    taken_cf = Counter(n.casefold() for n in raw_picks)

    def _consume_taken(name: str) -> bool:
        if taken_exact.get(name, 0) > 0:
            taken_exact[name] -= 1
            taken_cf[name.casefold()] -= 1
            return True
        cf = name.casefold()
        if taken_cf.get(cf, 0) > 0:
            taken_cf[cf] -= 1
            return True
        return False

    items: list[dict[str, Any]] = []
    live_rank_seen = 0
    for c in cards:
        name = str(c.get("name") or "")
        known = bool(c.get("known")) and c.get("value_pp") is not None
        rk = int(c.get("rank") or 0)
        is_basic = bool(c.get("is_basic"))
        is_taken = _consume_taken(name)

        live_pos = 0
        if known and live_rank_seen < live_limit:
            live_rank_seen += 1
            live_pos = live_rank_seen

        if is_taken and live_pos > 0:
            role_line = (f"Taken \u00b7 Live #{live_pos}", "good")
            border_tone = "good"
            role_tip = f"Taken by the player and Live pick's #{live_pos} choice."
        elif is_taken:
            role_line = ("Taken by player", "accent")
            border_tone = "accent"
            role_tip = "Taken by the player."
        elif live_pos > 0:
            role_line = (f"Live pick #{live_pos}", "good")
            border_tone = ""
            role_tip = f"Live pick's #{live_pos} choice."
        elif is_basic:
            role_line = ("Basic land", "muted")
            border_tone = ""
            role_tip = "Basic land in the pack."
        elif known and rk > 0:
            role_line = (f"Rank #{rk}", "muted")
            border_tone = ""
            role_tip = f"Ranked #{rk} in Live pick's default order."
        else:
            role_line = ("No value", "muted")
            border_tone = ""
            role_tip = "No model value for this card."

        score = c.get("rank_value_pp")
        val = c.get("value_pp")
        if score is not None:
            val_line = (f"Score {float(score):+.2f}", "bold" if (is_taken or live_pos > 0) else "")
        elif val is not None:
            val_line = (f"Value {float(val):+.2f}", "bold" if (is_taken or live_pos > 0) else "")
        else:
            val_line = ("No value", "muted")

        fit_str = str(c.get("color_fit") or "")
        fit_line = (fit_str or "\u2014", "muted")

        tip_parts = [name, role_tip]
        if c.get("rank_note"):
            tip_parts.append(str(c["rank_note"]))
        elif val is not None:
            tip_parts.append(f"Value {float(val):+.2f} pp.")
        if c.get("order_note"):
            tip_parts.append(str(c["order_note"]))
        if c.get("color_fit_detail"):
            tip_parts.append(f"{fit_str}: {c['color_fit_detail']}" if fit_str else str(c["color_fit_detail"]))

        badge = str(rk) if (known and rk > 0) else ""
        items.append(
            {
                "card": c,
                "lines": [role_line, val_line, fit_line],
                "badge": badge,
                "tooltip": "\n".join(x for x in tip_parts if x),
                "border_tone": border_tone,
            }
        )
    return items


class DeckDraftDialog(QDialog):
    """Shows one drafted deck's pick-by-pick review and full packs as pictures (`CardGrid`)."""

    def __init__(self, api: Any, store: ImageStore | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.api = api
        self.store = store if store is not None else ImageStore.for_api(api)
        self.setModal(False)
        self.setWindowTitle("Draft picks \u2014 Limited Lab")
        self.resize(1024, 700)
        self.setMinimumSize(780, 520)

        self._req_id = 0
        self._pending_req: tuple[int, str, str, str, dict[str, Any]] | None = None
        self._current_key: tuple[str, str, str] | None = None
        self._current_meta: dict[str, Any] = {}
        self._review: dict[str, Any] | None = None
        self._rows: list[dict[str, Any]] = []
        self._help_failed: set[str] = set()
        self._help_busy: set[str] = set()
        self._help_set: str | None = None

        self.task = TaskController(self)
        self.task.result.connect(self._on_result)
        self.task.error.connect(self._on_error)
        self.task.cancelled.connect(self._on_cancelled)
        self.task.ended.connect(self._on_ended)

        self.help_task = TaskController(self)
        self.help_task.result.connect(self._on_help_result)
        self.help_task.error.connect(self._on_help_error)
        self.help_task.ended.connect(self._on_help_ended)

        # Header: set badge + event + record badge + rank + win-rate range
        header_host = QWidget()
        header_flow = FlowLayout(header_host, spacing=10)
        self.set_badge = SetBadge(api, heading=True)
        header_flow.addWidget(self.set_badge)
        self.event_label = muted(QLabel(""))
        header_flow.addWidget(self.event_label)
        self.record_badge = ResultBadge("", "neutral")
        self.record_badge.hide()
        header_flow.addWidget(self.record_badge)
        self.rank_label = QLabel("")
        self.rank_label.hide()
        header_flow.addWidget(self.rank_label)
        self.wr_label = QLabel("")
        self.wr_label.hide()
        header_flow.addWidget(self.wr_label)

        self.busy_strip = BusyStrip(cancellable=True, parent=self)
        self.busy_strip.cancelRequested.connect(self.cancel)

        self.disclaimer_label = muted(QLabel(DD.DECK_DRAFT_DISCLAIMER))
        self.disclaimer_label.setWordWrap(True)
        self.values_label = muted(QLabel(""))
        self.values_label.setWordWrap(True)
        self.values_label.hide()
        self.help_label = muted(QLabel(deck_help.WORKING_NOTE))
        self.help_label.setWordWrap(True)
        self.help_label.hide()

        self.empty_label = empty_state("")
        self.empty_label.hide()

        # Top pane: shared pick-review table (full width so all 6 columns fit cleanly at 1024x700)
        self.picks_table = make_pick_table("deck_draft_picks")
        self.picks_table.setMinimumHeight(140)
        self.picks_table.itemSelectionChanged.connect(self._on_pick_selected)

        # Bottom pane: selected pick's pack as pictures (full width: ~7-8 cards per row)
        pack_pane = QWidget()
        pack_pane.setMinimumHeight(190)
        rl = QVBoxLayout(pack_pane)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(6)

        self.pack_grid = CardGrid(self.store, "deckdraft/card_w", default_w=108, parent=pack_pane)

        top_pack = QHBoxLayout()
        top_pack.setContentsMargins(0, 0, 0, 0)
        top_pack.setSpacing(8)
        self.pack_head = ElidedLabel("Select a pick to see the pack.")
        self.pack_head.setFont(sized_font(self.font(), 1, bold=True))
        top_pack.addWidget(self.pack_head, 1)
        top_pack.addWidget(self.pack_grid.size_control("Picture size"))
        rl.addLayout(top_pack)

        self.pack_summary = QLabel("")
        self.pack_summary.setWordWrap(True)
        self.pack_summary.hide()
        rl.addWidget(self.pack_summary)
        rl.addWidget(self.pack_grid, 1)

        self.split = Splitter(Qt.Orientation.Vertical)
        self.split.setChildrenCollapsible(False)
        self.split.addWidget(self.picks_table)
        self.split.addWidget(pack_pane)
        self.split.setStretchFactor(0, 4)
        self.split.setStretchFactor(1, 5)
        self.split.setSizes([240, 320])
        remember_splitter(self.split, "deckdraft/v")
        self.split.hide()

        root = apply_page_layout(QVBoxLayout(self))
        root.addWidget(header_host)
        root.addWidget(self.busy_strip)
        root.addWidget(self.disclaimer_label)
        root.addWidget(self.values_label)
        root.addWidget(self.help_label)
        root.addWidget(self.empty_label, 1)
        root.addWidget(self.split, 1)

    # ------------------------------------------------------------------ public API
    def load_draft(self, set_code: str, event: str, draft_id: str, meta: dict[str, Any] | None = None) -> None:
        """Load one draft off the GUI thread; cancels any earlier in-flight load and drops late results."""
        sc = str(set_code or "").strip().upper()
        ev = str(event or "").strip()
        did = str(draft_id or "").strip()
        self._req_id += 1
        req_id = self._req_id
        self._current_key = (sc, ev, did)
        self._current_meta = dict(meta or {})
        self._review = None
        self._rows = []

        self.set_badge.set_code(sc)
        self.event_label.setText(str(self._current_meta.get("event_label") or event_label(ev)))
        self._apply_player_meta(
            rank=str(self._current_meta.get("rank") or ""),
            record=str(self._current_meta.get("record") or ""),
            wins=self._current_meta.get("wins"),
            losses=self._current_meta.get("losses"),
            win_rate_range=(
                DD.format_win_rate_range(self._current_meta.get("skill"))
                if self._current_meta.get("skill") is not None
                else ""
            ),
            event=ev,
        )
        self.setWindowTitle(f"Draft picks \u2014 {sc} {event_label(ev)}")
        self.values_label.hide()
        self.help_label.hide()
        self.empty_label.hide()
        self.picks_table.setRowCount(0)
        self.pack_grid.set_tiles(sc, [])
        self.pack_head.setText("Loading draft picks\u2026")
        self.pack_summary.hide()
        self.split.hide()
        self.busy_strip.begin("Reading draft picks from local 17Lands file\u2026")

        if self.task.running:
            self._pending_req = (req_id, sc, ev, did, dict(self._current_meta))
            self.task.cancel()
            return
        self._pending_req = None
        self._start_job(req_id, sc, ev, did)

    def cancel(self) -> None:
        self._pending_req = None
        if self.task.running:
            self.task.cancel()
            self.busy_strip.begin("Cancelling\u2026")
            self.busy_strip.cancel_btn.setEnabled(False)
        else:
            self.busy_strip.end("")

    def selected_row_index(self) -> int:
        rows = self.picks_table.selectionModel().selectedRows() if self.picks_table.selectionModel() else []
        if not rows:
            return -1
        return rows[0].row()

    def wait(self, ms: int = 5000) -> None:
        self.task.wait(ms)
        self.help_task.wait(ms)

    # ------------------------------------------------------------------ background task
    def _start_job(self, req_id: int, sc: str, ev: str, did: str) -> None:
        api = self.api

        def job(progress, cancel):
            fn = getattr(api, "deck_draft", None)
            if fn is None:
                return dict(req_id=req_id, review=DD._empty_result(sc, ev, did, "Draft lookup is not available."))
            return dict(req_id=req_id, review=fn(sc, ev, did, cancel=cancel))

        self.task.run(job, label=f"deck draft {sc} {ev}")

    def _on_result(self, res: Any) -> None:
        if not isinstance(res, dict) or res.get("req_id") != self._req_id:
            return                                     # late result for another deck: drop
        self.busy_strip.end("")
        rev = dict(res.get("review") or {})
        self._review = rev
        self._apply_review(rev)

    def _on_error(self, tb: str) -> None:
        if self._pending_req is not None:
            return
        self.busy_strip.end("")
        log.info("deck draft load failed: %s", tb)
        self._show_unavailable(f"Could not read this draft: {short_error(tb)}")

    def _on_cancelled(self) -> None:
        if self._pending_req is not None:
            return
        self.busy_strip.end("")
        if not self._rows:
            self._show_unavailable("Cancelled.")

    def _on_ended(self) -> None:
        if self._pending_req is not None:
            req_id, sc, ev, did, _meta = self._pending_req
            self._pending_req = None
            if req_id == self._req_id:
                self._start_job(req_id, sc, ev, did)

    # ------------------------------------------------------------------ rendering
    def _apply_player_meta(
        self,
        *,
        rank: str,
        record: str,
        wins: int | None,
        losses: int | None,
        win_rate_range: str,
        event: str,
    ) -> None:
        fmt = "dbo3" if event == "TradDraft" else "dbo1"
        if record:
            tone = result_badge_tone(wins, losses, completed=True, fmt=fmt)
            self.record_badge.set_result(record, tone)
            self.record_badge.show()
        else:
            self.record_badge.hide()
        if rank:
            self.rank_label.setText(f"Rank: {rank}")
            self.rank_label.show()
        else:
            self.rank_label.hide()
        if win_rate_range:
            self.wr_label.setText(f"Win-rate range: {win_rate_range}")
            self.wr_label.show()
        else:
            self.wr_label.hide()

    def _show_unavailable(self, reason: str) -> None:
        self._rows = []
        self.picks_table.setRowCount(0)
        self.pack_grid.set_tiles("", [])
        self.values_label.hide()
        self.help_label.hide()
        self.split.hide()
        self.empty_label.setText(reason or "No picks to show.")
        self.empty_label.show()

    @bulk_fill("picks_table")
    def _apply_review(self, rev: dict[str, Any]) -> None:
        ev = str(rev.get("event") or (self._current_key[1] if self._current_key else ""))
        rank = str(rev.get("rank") or self._current_meta.get("rank") or "")
        record = str(rev.get("record") or self._current_meta.get("record") or "")
        wins = rev.get("wins") if rev.get("wins") is not None else self._current_meta.get("wins")
        losses = rev.get("losses") if rev.get("losses") is not None else self._current_meta.get("losses")
        wr = str(rev.get("win_rate_range") or "")
        if not wr and self._current_meta.get("skill") is not None:
            wr = DD.format_win_rate_range(self._current_meta.get("skill"))
        self._apply_player_meta(rank=rank, record=record, wins=wins, losses=losses, win_rate_range=wr, event=ev)

        if rev.get("disclaimer"):
            self.disclaimer_label.setText(str(rev["disclaimer"]))

        rows = list(rev.get("rows") or [])
        if not rev.get("available") or not rows:
            self._show_unavailable(str(rev.get("reason") or "No picks to show."))
            return

        self.empty_label.hide()
        vf = str(rev.get("values_from") or "")
        note = str(rev.get("note") or "")
        bits = [f"Values from: {vf}" if vf else "", note]
        info_txt = " \u00b7 ".join(b for b in bits if b)
        self.values_label.setText(info_txt)
        self.values_label.setVisible(bool(info_txt))

        sc = str(rev.get("set_code") or (self._current_key[0] if self._current_key else "")).upper()
        pending = (
            bool(rev.get("deck_help_pending"))
            and bool(sc)
            and getattr(self.api, "ensure_deck_help", None) is not None
            and sc not in self._help_failed
            and sc not in self._help_busy
        )
        self.help_label.setVisible(pending)
        if pending:
            self._start_deck_help(sc)

        self._rows = rows
        fill_pick_table(self.picks_table, rows)
        self.split.show()
        if hasattr(self.picks_table, "_col_sizer"):
            self.picks_table._col_sizer.refit_now()
        self.picks_table.selectRow(0)
        self._render_selected_pack()
        self.picks_table.setFocus()

    def _on_pick_selected(self) -> None:
        self._render_selected_pack()

    def _render_selected_pack(self) -> None:
        idx = self.selected_row_index()
        if idx < 0 or idx >= len(self._rows):
            self.pack_grid.set_tiles("", [])
            self.pack_head.setText("Select a pick to see the pack.")
            self.pack_summary.hide()
            return
        row = self._rows[idx]
        sc = str((self._review or {}).get("set_code") or (self._current_key[0] if self._current_key else "")).upper()
        n_cards = len(row.get("pack_cards") or row.get("pack_ranked") or [])
        self.pack_head.setText(f"{pick_label(row)} \u00b7 {n_cards} card{'s' if n_cards != 1 else ''} in pack")

        taken_s = picked_text(row)
        best_s = best_text(row)
        if row.get("pick_two"):
            self.pack_summary.setText(f"Taken by player: {taken_s}   \u00b7   Live pick top 2: {best_s}")
        else:
            same = (
                row.get("picked_name")
                and row.get("best_card")
                and str(row["picked_name"]).casefold() == str(row["best_card"]).casefold()
            )
            if same:
                self.pack_summary.setText(f"Taken by player: {taken_s} (Live pick #1)")
            else:
                self.pack_summary.setText(f"Taken by player: {taken_s}   \u00b7   Live pick #1: {best_s}")
        self.pack_summary.show()

        tiles = _format_pack_tiles(row)
        self.pack_grid.set_tiles(sc, tiles)

    # ------------------------------------------------------------------ lazy deck help
    def _start_deck_help(self, set_code: str) -> None:
        sc = str(set_code or "").upper()
        fn = getattr(self.api, "ensure_deck_help", None)
        if not sc or fn is None or self.help_task.running or sc in self._help_failed or sc in self._help_busy:
            return
        self._help_set = sc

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
            self.help_label.hide()
            return
        if not res.get("done"):
            self._help_failed.add(sc)
            self.help_label.hide()
            return
        self.help_label.hide()
        DD.forget(sc)
        if self._current_key is not None and self._current_key[0] == sc and self.isVisible():
            cur_sc, cur_ev, cur_did = self._current_key
            self.load_draft(cur_sc, cur_ev, cur_did, meta=self._current_meta)

    def _on_help_error(self, tb: str) -> None:
        if self._help_set:
            self._help_failed.add(self._help_set)
        self.help_label.hide()

    def _on_help_ended(self) -> None:
        self._help_set = None

    # ------------------------------------------------------------------ keyboard, theme, teardown
    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down) and self._rows and not self.picks_table.hasFocus():
            cur = self.selected_row_index()
            if cur < 0:
                nxt = 0
            else:
                nxt = max(0, min(len(self._rows) - 1, cur + (-1 if key == Qt.Key.Key_Up else 1)))
            self.picks_table.selectRow(nxt)
            self.picks_table.scrollToItem(self.picks_table.item(nxt, 0))
            event.accept()
            return
        super().keyPressEvent(event)

    def _on_theme_changed(self) -> None:
        for lbl in (self.event_label, self.disclaimer_label, self.values_label, self.help_label):
            muted(lbl)
        if hasattr(self.set_badge, "_on_theme_changed"):
            self.set_badge._on_theme_changed()
        if hasattr(self.record_badge, "_on_theme_changed"):
            self.record_badge._on_theme_changed()
        if self._rows:
            recolor_pick_table(self.picks_table, self._rows)
            self.picks_table.viewport().update()
        self.pack_grid._on_theme_changed()

    def _stop(self) -> None:
        """Cancel without waiting: one file read can't be interrupted, and waiting for it here would freeze the app."""
        self._pending_req = None
        self._req_id += 1                                  # what still arrives belongs to a closed window: drop it
        self.task.cancel()
        self.help_task.cancel()

    def reject(self) -> None:                              # (Esc comes here without a close event)
        self._stop()
        super().reject()

    def closeEvent(self, event) -> None:
        self._stop()
        super().closeEvent(event)
