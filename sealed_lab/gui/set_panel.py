"""Details panel of the Sets tab: summary of the selected set first (games, dates, best cards, warnings, Open report,
draft models option), with all technical model statistics and files unchanged inside a closed 'Technical details' section.
Also shows the panel for a set that is not added yet.
"""
from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import helptext as H
from .datasets_ui import human_size
from .widgets import resizable_columns
from .widgets import (
    Collapsible,
    FlowLayout,
    SetBadge,
    UI_CARD_PAD_H,
    UI_CARD_PAD_V,
    UI_CONTROL_GAP,
    UI_SECTION_GAP,
    empty_state,
    heading_font,
    help_button,
    make_table,
    semantic,
)

DATA_INTRO = ("Real games from MTG Arena that players shared with 17Lands. The more games, the more reliable every number in the app; "
              "card values and findings are on the Report tab.")
FORMAT_NAMES = {"draft": "Draft (Premier / Trad)", "bo1": "Bo1 Sealed", "bo3": "Bo3 Traditional Sealed",
                "dbo1": "Draft Bo1 (Premier Draft)", "dbo3": "Draft Bo3 (Traditional Draft)", "bo1c": "Arena Direct / Qualifier"}
FILE_COLS = ["File", "Kind", "Event", "Size", "Date", "State"]


def fmt_time(s: str | None) -> str:
    """ISO time (UTC or naive) -> local 'YYYY-MM-DD HH:MM'; the text itself when it cannot be read."""
    if not s:
        return "—"
    try:
        d = datetime.fromisoformat(str(s))
        if d.tzinfo is not None:
            d = d.astimezone()
        return d.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return str(s)


def fmt_short_date(s: str | None) -> str:
    """ISO time -> short date like 'Dec 13'; empty string when absent."""
    if not s:
        return ""
    try:
        d = datetime.fromisoformat(str(s))
        if d.tzinfo is not None:
            d = d.astimezone()
        return f"{d.strftime('%b')} {d.day}"
    except ValueError:
        return str(s)[:10]


def fmt_duration(sec: float | None) -> str:
    if not sec:
        return "—"
    sec = int(round(sec))
    if sec < 60:
        return f"{sec} s"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{m} min {s:02d} s"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"


def _signed(x: float | None, digits: int = 4) -> str:
    return "—" if x is None else f"{x:+.{digits}f}"


def _muted_hex() -> str:
    return QApplication.palette().color(QPalette.ColorRole.PlaceholderText).name()


def verdict(v: dict) -> tuple[str, str]:
    """(text, color role) of one format's hold-out result against the baseline that uses no deck information (B0)."""
    if v.get("status") != "ok":
        return f"hold-out not run ({v.get('reason') or v.get('status') or 'too little data'})", "warn"
    g, lo, hi = v.get("gain_vs_B0"), v.get("lo_vs_B0"), v.get("hi_vs_B0")
    if g is None or lo is None or hi is None:
        return "hold-out ran; no comparison with the no-deck-information baseline stored", "warn"
    ci = f"{_signed(g)} log loss per game (95% CI {_signed(lo)} to {_signed(hi)})"
    if lo > 0:
        return f"beats the no-deck-information baseline: {ci}", "good"
    if hi < 0:
        return f"WORSE than the no-deck-information baseline: {ci}", "bad"
    return f"cannot be told from the no-deck-information baseline: {ci}", "warn"


class _Box(QFrame):
    def __init__(self, title: str, parent: QWidget | None = None, *, help_tip: str = ""):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setProperty("card", True)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(UI_CARD_PAD_H, UI_CARD_PAD_V, UI_CARD_PAD_H, UI_CARD_PAD_V + 2)
        self.lay.setSpacing(4)
        self.title = QLabel(title)
        self.title.setFont(heading_font(self.font(), 2))
        self.help_btn = None
        if help_tip:
            hdr = QHBoxLayout()
            hdr.setContentsMargins(0, 0, 0, 0)
            hdr.setSpacing(4)
            hdr.addWidget(self.title)
            self.help_btn = help_button(help_tip)
            hdr.addWidget(self.help_btn)
            hdr.addStretch(1)
            self.lay.addLayout(hdr)
        else:
            self.lay.addWidget(self.title)

    def add_label(self, wrap: bool = True) -> QLabel:
        lab = QLabel("")
        lab.setTextFormat(Qt.TextFormat.RichText)
        lab.setWordWrap(wrap)
        lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lay.addWidget(lab)
        return lab


class SetPanel(QScrollArea):
    """Right-hand side of the Sets tab."""

    openReportRequested = Signal(str)       # open the HTML report of this set
    addRequested = Signal(str)              # add an unadded set (download / read folder -> calculate -> Ready)
    trackRequested = Signal(str)            # compatibility alias for adding from disk
    chooseFolderRequested = Signal(str)     # pick a folder for the set
    downloadRequested = Signal(str)         # compatibility alias
    rescanRequested = Signal()
    draftOptionChanged = Signal(str, bool)  # set, "Also build draft models" switched

    def __init__(self, api: Any = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.api = api
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.code = ""
        self._last_view: tuple | None = None
        self._pill_state: tuple[str, str | None] = ("", None)
        body = QWidget()
        self.lay = QVBoxLayout(body)
        self.lay.setContentsMargins(6, 0, 6, 6)
        self.lay.setSpacing(UI_SECTION_GAP)
        self.setWidget(body)

        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(0, 0, 0, 0)
        hdr_row.setSpacing(UI_CONTROL_GAP)
        self.set_badge = SetBadge(api, heading=True)
        self.set_badge.setVisible(False)
        hdr_row.addWidget(self.set_badge)
        self.header = QLabel("")
        self.header.setTextFormat(Qt.TextFormat.RichText)
        self.header.setWordWrap(True)
        hdr_row.addWidget(self.header, 1)
        self.lay.addLayout(hdr_row)

        # Primary summary action right below the set heading (never collides with long set names)
        act_row = QHBoxLayout()
        act_row.setContentsMargins(0, 0, 0, 0)
        act_row.setSpacing(UI_CONTROL_GAP)
        self.report_btn = QPushButton("Open report")
        self.report_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.report_btn.setToolTip("Open the saved HTML report for this set")
        self.report_btn.clicked.connect(lambda: self.openReportRequested.emit(self.code))
        self.report_btn.setVisible(False)
        act_row.addWidget(self.report_btn)
        act_row.addStretch(1)
        self.lay.addLayout(act_row)

        self.empty = empty_state("")                      # "no sets yet" (see show_empty)
        self.empty.setVisible(False)
        self.lay.addWidget(self.empty)

        self.failed_box = _Box("Last update failed")
        self.failed_label = self.failed_box.add_label()
        self.trace = QPlainTextEdit()
        self.trace.setReadOnly(True)
        self.trace.setMinimumHeight(120)
        self.trace.setMaximumHeight(220)
        self.trace.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.failed_box.lay.addWidget(self.trace)
        self.lay.addWidget(self.failed_box)

        self.held_box = _Box("New data set aside")
        self.held_label = self.held_box.add_label()
        self.lay.addWidget(self.held_box)

        self.left_box = _Box("Left out of the data")             # games of themed Sealed events (config.THEMED_SEALED)
        self.left_label = self.left_box.add_label()
        self.lay.addWidget(self.left_box)

        self.pending_box = _Box("Update available")
        self.pending_label = self.pending_box.add_label()
        self.lay.addWidget(self.pending_box)

        self.warn_box = _Box("Warnings")
        self.warn_label = self.warn_box.add_label()
        self.lay.addWidget(self.warn_box)

        # The data only (card values are in the Report): which games the set has, then the draft models switch
        self.data_box = _Box("Games and dates")
        self.data_intro = self.data_box.add_label()
        self.data_intro.setText(DATA_INTRO)
        self.data_intro.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self.data_label = self.data_box.add_label()
        self.lay.addWidget(self.data_box)

        self.draft_box = _Box("Draft models", help_tip=H.DRAFT_FORMATS_NOTE)
        self.draft_cb = QCheckBox(H.DRAFT_OPTION_LABEL)
        self.draft_cb.setToolTip(H.DRAFT_OPTION_TIP)
        self.draft_box.lay.addWidget(self.draft_cb)
        self.draft_label = self.draft_box.add_label()
        self.lay.addWidget(self.draft_box)
        self._draft_opt: tuple[str, bool, bool] | None = None      # (set, option value, can be changed now): set by the Sets tab
        self.draft_cb.toggled.connect(lambda on: self.draftOptionChanged.emit(self.code, bool(on)))

        # Technical details (closed by default): all model statistics + files unchanged
        tech_host = QWidget()
        tech_lay = QVBoxLayout(tech_host)
        tech_lay.setContentsMargins(0, 4, 0, 0)
        tech_lay.setSpacing(UI_SECTION_GAP)

        self.notes_box = _Box("Notes on the data")                 # the model's data notes (decks not 40 cards and the like)
        self.notes_label = self.notes_box.add_label()
        tech_lay.addWidget(self.notes_box)

        self.model_box = _Box("Sealed model")
        self.model_label = self.model_box.add_label()
        tech_lay.addWidget(self.model_box)

        self.files_table = make_table(FILE_COLS)
        resizable_columns(self.files_table, "set_panel_files", flex=len(FILE_COLS) - 1, floor={0: 200}, ceil={0: 420})
        self.files_table.setMinimumHeight(140)
        self.files = Collapsible("Files", self.files_table, expanded=False)
        tech_lay.addWidget(self.files)

        self.tech_details = Collapsible("Technical details", tech_host, expanded=False)
        self.lay.addWidget(self.tech_details)

        # Not added yet
        self.untracked_box = _Box("Not added")
        self.untracked_label = self.untracked_box.add_label()
        row = FlowLayout()                       # wraps to a second row in a narrow panel
        self.add_btn = QPushButton("Add")
        self.add_btn.setToolTip("Download any missing files, read this set's data and build its model")
        self.choose_btn = QPushButton("Choose folder for this set…")
        self.choose_btn.setToolTip("Pick a folder on disk holding 17Lands files for this set")
        # Compatibility aliases (use_btn / download_btn point to the unified Add action when needed)
        self.use_btn = self.add_btn
        self.download_btn = self.add_btn
        for b in (self.add_btn, self.choose_btn):
            row.addWidget(b)
        self.untracked_box.lay.addLayout(row)
        self.lay.addWidget(self.untracked_box)
        self.add_btn.clicked.connect(lambda: self.addRequested.emit(self.code))
        self.choose_btn.clicked.connect(lambda: self.chooseFolderRequested.emit(self.code))
        self.lay.addStretch(1)
        self.clear()

    # ------------------------------------------------------------------
    def fit_width(self) -> None:
        """The panel is never narrower than its widest unwrappable content so dragging the splitter never clips."""
        body = self.widget()
        need = body.minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width() + 2 * self.frameWidth() + 2
        self.setMinimumWidth(max(320, 40 * self.fontMetrics().horizontalAdvance("0"), need))

    def clear(self) -> None:
        self.code = ""
        self._last_view = None
        self._pill_state = ("", None)
        self.empty.setVisible(False)
        self.set_badge.set_code("")
        self.set_badge.setVisible(False)
        self.report_btn.setVisible(False)
        self.report_btn.setEnabled(False)
        self.header.setText(f"<span style='color:{_muted_hex()}'>Select a set.</span>")
        for w in (self.held_box, self.left_box, self.pending_box, self.failed_box, self.warn_box, self.notes_box, self.data_box, self.model_box,
                  self.draft_box, self.files, self.tech_details, self.untracked_box):
            w.setVisible(False)

    def show_empty(self, text: str) -> None:
        """The empty state: no set is listed at all (the text says what to do)."""
        self.clear()
        self._last_view = ("empty", text)
        self.header.setText("")
        self.empty.setText(text)
        self.empty.setVisible(True)

    def set_status_pill(self, text: str, role: str | None) -> None:
        """Update only the status next to the set heading (progress ticks)."""
        self._pill_state = (text, role)
        if self.code:
            self.header.setText(self._pill(text, role))

    def _pill(self, text: str, role: str | None) -> str:
        col = semantic().get(role).name() if role and role in semantic() else _muted_hex()
        return f"<span style='color:{col}; font-weight:600'>{escape(text)}</span>"

    def focus_failure(self) -> None:
        """Scroll the panel so the failure details box is in view."""
        if self.failed_box.isVisible():
            self.ensureWidgetVisible(self.failed_box)

    def _on_theme_changed(self) -> None:
        """Re-apply every theme-dependent color in HTML and tables so switched-to-night matches opened-in-night."""
        self.set_badge._on_theme_changed()
        view = self._last_view
        if view is None:
            if not self.code:
                self.header.setText(f"<span style='color:{_muted_hex()}'>Select a set.</span>")
            return
        tech_open = self.tech_details.toggle.isChecked()
        files_open = self.files.toggle.isChecked()
        vpos = self.verticalScrollBar().value()
        kind = view[0]
        if kind == "empty":
            self.show_empty(view[1])
        elif kind == "unadded":
            _k, entry, root, can_download, size_bytes, busy, failed = view
            self.show_untracked(entry, root, can_download, download_bytes=size_bytes, busy=busy, failed=failed)
        elif kind == "set":
            _k, st, ov, state, remote_items = view
            pill = self._pill_state
            self._show_set(st, ov, state, remote_items=remote_items)
            if pill[0]:
                self.set_status_pill(pill[0], pill[1])
        self.tech_details.set_expanded(tech_open)
        self.files.set_expanded(files_open)
        self.verticalScrollBar().setValue(vpos)

    # ------------------------------------------------------------------ a set not added yet
    def show_untracked(self, entry: dict, root: str, can_download: bool, *, download_bytes: int = 0, busy: bool = False,
                       failed: tuple[str, str] | None = None) -> None:
        self.clear()
        self._last_view = ("unadded", dict(entry), root, bool(can_download), int(download_bytes), bool(busy), failed)
        self.code = entry["set_code"]
        self.set_badge.set_code(self.code)
        self.set_badge.setVisible(True)
        self.header.setText(self._pill("Failed", "bad") if failed else self._pill("Not added", None))
        if failed:
            self.failed_label.setText(
                f"<span style='color:{semantic()['bad'].name()}'><b>{escape(failed[0])}</b></span><br>"
                "The full details are also in <b>logs/errors.log</b> of the app folder."
            )
            self.trace.setPlainText(failed[1])
            self.failed_box.setVisible(True)
        bits = []
        folder = entry.get("folder") or ""
        if folder:
            bits.append(f"The folder <b>{escape(folder)}</b> holds {entry.get('n_local', 0)} 17Lands file(s) for this set.")
        if entry.get("n_remote"):
            ev = ", ".join(entry.get("events") or [])
            bits.append(f"17Lands lists {entry['n_remote']} file(s) for this set" + (f" ({escape(ev)})." if ev else "."))
        if not bits:
            bits.append("This set has not been added to the app yet.")
        bits.append(f"Added sets are read from <b>{escape(root)}</b>/&lt;SET&gt; (or from a folder you choose for the set).")
        self.untracked_label.setText("<br>".join(bits))
        can_add = bool(folder or can_download)
        self.add_btn.setVisible(can_add)
        self.add_btn.setEnabled(can_add and not busy)
        self.add_btn.setText(f"Add ({human_size(download_bytes)})" if download_bytes > 0 else "Add")
        self.add_btn.setToolTip(
            folder if (folder and not download_bytes)
            else "Download missing files, read this set's data and build its model"
        )
        self.choose_btn.setEnabled(not busy)
        self.untracked_box.setVisible(True)

    # ------------------------------------------------------------------ an added set
    def set_draft_option(self, code: str, value: bool | None, editable: bool = True) -> None:
        """The value of 'Also build draft models' for `code` (None: the backend has no per-set options, the box stays hidden). Call it
        before `show_set`."""
        self._draft_opt = None if value is None else (code, bool(value), bool(editable))

    def _fill_draft(self, st: Any) -> None:
        opt = self._draft_opt
        if opt is None or opt[0] != st.set_code:
            return
        _code, on, editable = opt
        self.draft_cb.blockSignals(True)
        self.draft_cb.setChecked(on)
        self.draft_cb.blockSignals(False)
        prov = bool(getattr(st, "provisional", False))
        self.draft_cb.setEnabled(editable and not prov)
        have = [f for f in (st.formats or []) if f in ("dbo1", "dbo3")]
        if prov:
            text = "Needs game data: this set has pick data only."
        elif have:
            text = ("Built: " + ", ".join(FORMAT_NAMES[f] for f in have) + ".  The Deck Builder uses them in Draft mode.")
        elif on and st.has_model:
            text = "Not built yet: press Update."
        elif on:
            text = "They are built with the next update."
        else:
            text = "Off: only the Sealed model is built. Draft mode in the Deck Builder then uses the Sealed model."
        self.draft_label.setText(escape(text))
        self.draft_box.setVisible(True)

    def show_set(self, st: Any, ov: dict | None, state: dict | None, *, remote_items: list | None = None) -> None:
        self._show_set(st, ov, state, remote_items=remote_items)
        self.fit_width()

    def _show_set(self, st: Any, ov: dict | None, state: dict | None, *, remote_items: list | None = None) -> None:
        """`st` SetStatus, `ov` api.set_overview (None while loading), `state` the GUI's state of the set."""
        same_set = (self.code == st.set_code)
        tech_open = self.tech_details.toggle.isChecked() if same_set else False
        files_open = self.files.toggle.isChecked() if same_set else False
        self.clear()
        self._last_view = ("set", st, ov, dict(state or {}), list(remote_items or []))
        self.code = st.set_code
        state = state or {}
        self.set_badge.set_code(self.code)
        self.set_badge.setVisible(True)
        self._pill_state = (state.get("text", ""), state.get("role"))
        self.header.setText(self._pill(*self._pill_state))
        self.report_btn.setVisible(True)
        self.report_btn.setEnabled(bool(st.has_model))
        self.report_btn.setToolTip(
            "Open the saved HTML report for this set" if st.has_model else "Update this set first to build its report"
        )

        # Actionable alerts
        fail = state.get("failed")
        if fail:
            self.failed_label.setText(
                f"<span style='color:{semantic()['bad'].name()}'><b>{escape(fail[0])}</b></span><br>"
                "The full details are also in <b>logs/errors.log</b> of the app folder."
            )
            self.trace.setPlainText(fail[1])
            self.failed_box.setVisible(True)

        if getattr(st, "held_back", ""):
            self.held_label.setText(f"<span style='color:{semantic()['warn'].name()}'>{escape(st.held_back)}</span>")
            self.held_box.setVisible(True)
        if getattr(st, "left_out", None):
            self.left_label.setText("<br>".join(escape(x) for x in st.left_out))
            self.left_box.setVisible(True)

        # Update available details (remote 17Lands updates and/or local pending changes)
        rem = list(remote_items or [])
        active_key = state.get("key")
        if (st.stale or rem) and active_key not in ("running", "downloading", "waiting"):
            reasons: list[str] = []
            if rem:
                dl_items = [i for i in rem if getattr(i, "needs_download", True)]
                total_sz = sum(i.size or 0 for i in dl_items)
                needed = [i for i in rem if getattr(i, "status", "") == "needed"]        # a ready-made set: not newer, but the calculation needs them
                news = [i for i in rem if i not in needed]
                names = ", ".join(i.name for i in news[:2]) + (" …" if len(news) > 2 else "")
                sz_txt = f" ({human_size(total_sz)})" if total_sz > 0 else ""
                if news:
                    reasons.append(f"{len(news)} new or updated file{'s' if len(news) != 1 else ''} on 17Lands{'' if needed else sz_txt}: {names}")
                if needed:
                    reasons.append(f"updating a ready-made set calculates it on your computer from all its files{sz_txt}")
            if st.stale:
                for x in (st.pending or ["the data changed since the model was last updated"]):
                    clean = str(x).replace("Calculate", "Update").replace("calculate again", "update")
                    if clean not in reasons:
                        reasons.append(clean)
            act_hint = "Press <b>Update</b> to download the files and update the model." if rem else "Press <b>Update</b> to update the model."
            self.pending_label.setText(
                "<ul style='margin:0 0 0 -18px'>" + "".join(f"<li>{escape(x)}</li>" for x in reasons) + f"</ul>{act_hint}"
            )
            self.pending_box.setVisible(True)

        notes = [str(w).replace("Calculate again", "Update the set") for w in st.warnings]
        if notes:                                                    # technical: under Technical details, not on top of a newcomer's page
            self.notes_label.setText("<ul style='margin:0 0 0 -18px'>" + "".join(f"<li>{escape(w)}</li>" for w in notes) + "</ul>")
            self.notes_box.setVisible(True)
        warns: list[str] = []
        if getattr(st, "provisional", False):
            from sealed_lab import provisional as _pv
            if _pv.BANNER not in warns:
                warns.insert(0, _pv.BANNER)
        if st.missing:
            warns.append(
                f"{len(st.missing)} file(s) used by this set are no longer on disk (the current model stays usable; "
                "a new update needs them): " + ", ".join(Path(p).name for p in st.missing[:3])
            )
        if warns:
            self.warn_label.setText("<ul style='margin:0 0 0 -18px'>" + "".join(f"<li>{escape(w)}</li>" for w in warns) + "</ul>")
            self.warn_box.setVisible(True)

        if ov is None:
            self.data_label.setText(f"<span style='color:{_muted_hex()}'>Reading the set…</span>")
            self.data_box.setVisible(True)
            self._fill_draft(st)
            return

        self._fill_data(st, ov)
        self._fill_draft(st)
        self._fill_model(st, ov)
        self._fill_files(ov)
        self.tech_details.setVisible(True)
        self.tech_details.set_expanded(tech_open)
        self.files.set_expanded(files_open)

    def _fill_data(self, st: Any, ov: dict) -> None:
        mcol = _muted_hex()
        games, events, rng = ov.get("games") or {}, ov.get("events") or {}, ov.get("date_range") or {}
        rows = []
        for f in ("draft", "bo1", "bo3", "bo1c"):
            if f in games or f in events:
                r = rng.get(f)
                ev = f"{int(events[f]):,}" if f in events else "—"
                dates = f"{escape(r[0])} – {escape(r[1])}" if r else "—"
                rows.append(
                    f"<tr><td><b>{FORMAT_NAMES[f]}</b></td><td align='right'>{int(games.get(f, 0)):,}</td>"
                    f"<td align='right'>{ev}</td><td>&nbsp;&nbsp;{dates}</td></tr>"
                )
        if ov.get("replay_games"):
            rows.append(f"<tr><td><b>Replay games</b> (turn by turn)</td><td align='right'>{int(ov['replay_games']):,}</td><td></td><td></td></tr>")
        if not rows:
            self.data_label.setText(f"<span style='color:{mcol}'>No game data has been read yet: press Update to read the files and build the model.</span>")
        else:
            head = (
                f"<tr style='color:{mcol}'><td>Format</td><td align='right'>Games</td><td align='right'>Events</td>"
                "<td>&nbsp;&nbsp;Dates of the games</td></tr>"
            )
            n = ov.get("n_cards")
            self.data_label.setText(
                "<table cellspacing='4'>" + head + "".join(rows) + "</table>"
                + (f"<br>Cards in the set: <b>{int(n)}</b>" if n else "")
            )
        self.data_box.setVisible(True)

    def _fill_model(self, st: Any, ov: dict) -> None:
        mcol = _muted_hex()
        m = ov.get("model")
        if not m:
            self.model_label.setText(f"<span style='color:{mcol}'>No model yet: press Update.</span>")
            self.model_box.setVisible(True)
            return
        sem = {k: v.name() for k, v in semantic().items()}
        lines = []
        pv = m.get("provisional")
        if pv or getattr(st, "provisional", False):
            from sealed_lab import provisional as _pv

            n = f" ({int((pv or {}).get('n_runs') or 0):,} drafted decks, {int((pv or {}).get('n_games') or 0):,} games)" if pv else ""
            lines.append(f"<b>Provisional model</b>{escape(n)}: <span style='color:{sem['warn']}'>{escape(_pv.BANNER)}</span>")
        sig = ("matches the current files" if not st.stale else "differs from the current files (update available)")
        sigc = sem["good"] if not st.stale else sem["warn"]
        lines.append(
            f"Updated <b>{escape(fmt_time(m.get('built_at')))}</b> · took <b>{fmt_duration(m.get('seconds'))}</b> · "
            f"{m.get('n_boot') or '?'} bootstrap replicates{' · quick calculation' if m.get('quick') else ''} · "
            f"data signature <span style='color:{sigc}'><b>{sig}</b></span>"
        )
        comp = m.get("components") or []
        if comp:
            chips = []
            for c in comp:
                if c.get("applied") or c["key"] == "castability" and (m.get("castability") or {}).get("applied"):
                    pooled = [f for f, s_ in (c.get("source") or {}).items() if s_ == "pooled"]
                    tag = f" (pooled: {', '.join(pooled)})" if pooled else ""
                    chips.append(f"<span style='color:{sem['good']}'>✔&nbsp;{escape(c['label'] + tag).replace(' ', '&nbsp;')}</span>")
                else:
                    chips.append(f"<span style='color:{mcol}'>✘&nbsp;{escape(c['label']).replace(' ', '&nbsp;')}</span>")
            lines.append("<b>Optional components</b> (✔ = passed its hold-out test and is applied): " + " &nbsp; ".join(chips))
        for f in m.get("formats", []):
            v = (m.get("validation") or {}).get(f)
            if not v:
                continue
            text, role = verdict(v)
            extra = []
            if v.get("calibration_slope") is not None:
                extra.append(f"calibration slope {v['calibration_slope']:.2f}")
            if v.get("level_pp") is not None:
                extra.append(f"absolute level {v['level_pp']:+.1f} pp (observed − predicted on the newest games)")
            if v.get("gain_vs_B1") is not None and v.get("ci_vs_B1"):
                lo, hi = v["ci_vs_B1"]
                extra.append(f"vs the card-win-rate baseline {_signed(v['gain_vs_B1'])} [{_signed(lo)}, {_signed(hi)}]")
            lines.append(
                f"<b>{FORMAT_NAMES.get(f, f)} hold-out:</b> <span style='color:{sem[role]}'>{escape(text)}</span>"
                + (f"<br><span style='color:{mcol}'>{escape(' · '.join(extra))}</span>" if extra else "")
            )
        cast = m.get("castability")
        if cast:
            lines.append(
                "<b>Castability:</b> " + (f"<span style='color:{sem['good']}'>applied</span>" if cast.get("applied") else "not applied")
                + (f" <span style='color:{mcol}'>— {escape(cast.get('reason') or '')}</span>" if cast.get("reason") else "")
            )
        dep = m.get("deployed")
        if dep:
            if dep.get("components"):
                per = []
                for f, o in (dep.get("formats") or {}).items():
                    if o.get("status") == "ok":
                        per.append(f"{f} {_signed(o['gain'])} [{_signed(o['lo'])}, {_signed(o['hi'])}]")
                col = sem["bad"] if dep.get("fallback") else sem["good"]
                lines.append(
                    f"<b>Deployed combination</b> ({', '.join(dep['components'])}): <span style='color:{col}'>"
                    f"{escape(dep.get('reason') or '')}</span>"
                    + (f"<br><span style='color:{mcol}'>gain over the plain chain, log loss per game: {escape('; '.join(per))}</span>" if per else "")
                )
            else:
                lines.append("<b>Deployed combination:</b> none of the optional components was applied: the plain chain is deployed.")
        lam = []
        names = {"bo1": "Bo1", "bo3": "Bo3", "draft": "Draft", "bo1c": "Arena Direct / Qualifier"}
        for stage in ("bo1", "bo3", "bo1c"):
            info = (m.get("lam") or {}).get(stage)
            if info and info.get("source"):
                if info.get("lam") is not None:
                    se = f" ± {info['lam_se']:.2f}" if info.get("lam_se") is not None else ""
                    lam.append(f"{names[info['source']]} → {names[stage]}: λ = {info['lam']:.2f}{se}")
                else:
                    lam.append(f"{names[info['source']]} → {names[stage]}: λ not estimated (prior used as it is)")
        if lam:
            lines.append("<b>Transfer from the previous stage</b> (how much of the earlier estimate carries over): " + " · ".join(lam))
        if m.get("degraded"):
            lines.append(f"<span style='color:{sem['warn']}'><b>Degraded:</b> {escape('; '.join(m['degraded']))}</span>")
        self.model_label.setToolTip(
            H.tip(
                "Optional components",
                *[
                    f"<b>{escape(c['label'])}:</b> {'applied' if c.get('applied') else 'not applied'}"
                    f"{' — ' + escape(c['reason']) if c.get('reason') else ''}"
                    for c in comp
                ],
            )
            if comp
            else ""
        )
        self.model_label.setText("".join(f"<p style='margin:0 0 7px 0'>{ln}</p>" for ln in lines))
        self.model_box.setVisible(True)

    def _fill_files(self, ov: dict) -> None:
        files = ov.get("files") or []
        t = self.files_table
        t.setRowCount(len(files))
        sem = semantic()
        gone = sum(1 for f in files if f.get("missing"))
        self.files.set_title(f"Files ({len(files)})" + (f" — {gone} missing" if gone else ""))
        for r, f in enumerate(files):
            vals = [f["name"], f["kind"], f.get("event") or "", human_size(f.get("size")), f.get("date") or "",
                    "MISSING" if f.get("missing") else (f.get("note") or "")]
            for c, text in enumerate(vals):
                it = QTableWidgetItem(text)
                if c == 0:
                    it.setToolTip(f["path"])
                if c == 3:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if f.get("missing"):
                    it.setForeground(QBrush(sem["bad"]))
                t.setItem(r, c, it)
        t._col_sizer.refit_now()
        self.files.setVisible(True)
