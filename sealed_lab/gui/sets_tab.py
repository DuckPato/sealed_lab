"""Sets tab: one-button set list, unified Update/Add flow (download -> scan/register -> calculate -> Ready),
quiet folder row, summary panel on the right, and Advanced / Log drawers under More.
"""
from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QFileSystemWatcher, QRect, QSize, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices, QFont, QFontMetrics, QPainter, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStyle,
    QStyleOptionViewItem,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from sealed_lab.ingest.setinfo import order_sets
from sealed_lab.types import Cancelled, SetStatus

from . import helptext as H
from .datasets_ui import default_selected_items, human_size
from .set_panel import SetPanel, fmt_short_date, fmt_time
from .widgets import (
    ElidedLabel,
    FlowLayout,
    FullTextTipDelegate,
    LogPane,
    SET_CODE_ROLE,
    SET_ICON_H,
    SET_ICON_W,
    SetInfoStore,
    Splitter,
    TabHeader,
    UI_CARD_PAD_H,
    UI_CARD_PAD_V,
    UI_CONTROL_GAP,
    apply_page_layout,
    help_button,
    make_table,
    more_button,
    muted,
    new_settings,
    primary_button,
    remember_splitter,
    semantic,
    short_error,
    sized_font,
)
from .workers import TaskController, is_closing

EMPTY_NO_SETS = (
    "No sets yet. Download one from 17Lands (Data > Check for new 17Lands data), or put 17Lands files in the data folder "
    "above, one sub-folder per set."
)
RECENCY_ITEMS = [("Auto", "auto"), ("On", "on"), ("Off", "off")]
MATCHUPS_ITEMS = [("Pooled across sets", "pooled"), ("Auto (this set only)", "auto"), ("On", "on"), ("Off", "off")]
RESCAN_DEBOUNCE_MS = 2000       # a download writes many files: scan once after the folder has been quiet this long
ACTIVATE_RESCAN_S = 60.0        # look for new files when the window is activated again, at most this often

CALC_TIP = "Provisional model from pick data (no game data yet)"
PROVISIONAL_TIP = (
    "A provisional model built from 17Lands pick data only (no game results yet): card values are rougher and win rates "
    "read high (by up to about 4-5 points in testing). It is replaced automatically when game data arrives."
)
PROVISIONAL_NEW_TIP = (
    "No model yet. Update builds a provisional model from the pick data (no game data yet): quick, and replaced "
    "when game data arrives."
)

STATE_TEXT_ROLE = Qt.ItemDataRole.UserRole + 39
STATE_ROLE_ROLE = Qt.ItemDataRole.UserRole + 40
ADDED_ROLE = Qt.ItemDataRole.UserRole + 41

_DL_COUNT_RE = re.compile(r"\((\d+)/(\d+)\)")


def pick_only(st: Any) -> bool:
    """A set with a 17Lands PremierDraft pick file and no game file: builds a provisional model from the pick data."""
    fs = getattr(st, "files", None) or []
    return (not any(f.kind == "game" for f in fs)) and any(f.kind == "draft" and f.event == "PremierDraft" for f in fs)


def fmt_games(n_games: dict[str, int]) -> str:
    if not n_games:
        return "—"
    return " · ".join(f"{k} {v:,}" for k, v in n_games.items())


def fmt_dl_step(msg: str, total_files: int = 0) -> str:
    """Plain-word download step for the progress line, e.g. 'Downloading 2 of 3 files'."""
    m = _DL_COUNT_RE.search(msg or "")
    if m:
        k, n = int(m.group(1)), int(m.group(2))
        return f"Downloading {k} of {n} files" if n > 1 else "Downloading 1 file"
    if total_files > 1:
        return f"Downloading 1 of {total_files} files"
    if total_files == 1:
        return "Downloading 1 file"
    clean = (msg or "").strip()
    return clean or "Downloading…"


class _SetRowDelegate(FullTextTipDelegate):
    """Two-line row delegate for the Sets list:
      Line 1: [symbol] Elided Full Name  CODE   (code always visible)
      Line 2: plain-word state in live theme color (Ready · Updated Dec 13 / Update available / Downloading 43% / ...)
    Reads QApplication.palette() and semantic() at paint time so Day/Night switching is exact.
    """

    def __init__(self, store: SetInfoStore, parent: QWidget | None = None):
        super().__init__(parent)
        self._store = store

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        if index.column() != 0:
            opt = QStyleOptionViewItem(option)
            self.initStyleOption(opt, index)
            opt.text = ""
            style = opt.widget.style() if opt.widget else QApplication.style()
            style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)
            return

        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        opt.icon = opt.icon.__class__()
        style = opt.widget.style() if opt.widget else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)

        code = str(index.data(SET_CODE_ROLE) or index.data(Qt.ItemDataRole.UserRole) or "").strip().upper()
        if not code:
            return
        added = bool(index.data(ADDED_ROLE))
        state_text = str(index.data(STATE_TEXT_ROLE) or "")
        state_role = index.data(STATE_ROLE_ROLE)
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)

        pal = QApplication.palette()
        sem = semantic()
        text_col = pal.color(QPalette.ColorRole.HighlightedText) if selected else (
            pal.color(QPalette.ColorRole.Text) if added else pal.color(QPalette.ColorRole.PlaceholderText)
        )
        if selected:
            state_col = pal.color(QPalette.ColorRole.HighlightedText)
        elif state_role and state_role in sem:
            state_col = sem[state_role]
        else:
            state_col = pal.color(QPalette.ColorRole.PlaceholderText)

        painter.save()
        r = opt.rect.adjusted(10, 4, -8, -4)
        dpr = opt.widget.devicePixelRatioF() if opt.widget else 1.0
        pm = self._store.pixmap(code, color=text_col, size=QSize(SET_ICON_W, SET_ICON_H), dpr=dpr)
        ix = r.left()
        iy = r.top() + max((r.height() - SET_ICON_H) // 2, 0)
        painter.drawPixmap(ix, iy, pm)

        tx = ix + SET_ICON_W + 10
        tw = max(r.right() - tx, 16)

        f1 = sized_font(opt.font, 1, bold=True)
        if not added:
            f1.setItalic(True)
        fm1 = QFontMetrics(f1)
        f2 = QFont(opt.font)
        if not added:
            f2.setItalic(True)
        fm2 = QFontMetrics(f2)

        ls1 = fm1.lineSpacing()
        ls2 = fm2.lineSpacing()
        total_h = ls1 + 2 + ls2
        y0 = r.top() + max((r.height() - total_h) // 2, 0)

        label = self._store.label(code)
        suffix = f"  {code}"
        if label.endswith(suffix) and fm1.horizontalAdvance(label) > tw:
            head = label[: -len(suffix)]
            sw = fm1.horizontalAdvance(suffix)
            if tw > sw + fm1.horizontalAdvance("…"):
                line1 = fm1.elidedText(head, Qt.TextElideMode.ElideRight, tw - sw) + suffix
            else:
                line1 = fm1.elidedText(code, Qt.TextElideMode.ElideRight, tw)
        else:
            line1 = fm1.elidedText(label, Qt.TextElideMode.ElideRight, tw)

        painter.setFont(f1)
        painter.setPen(text_col)
        painter.drawText(QRect(tx, y0, tw, ls1), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, line1)

        line2 = fm2.elidedText(state_text, Qt.TextElideMode.ElideRight, tw)
        painter.setFont(f2)
        painter.setPen(state_col)
        painter.drawText(QRect(tx, y0 + ls1 + 2, tw, ls2), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, line2)
        painter.restore()


class QueueStrip(QWidget):
    """The active queue strip: the running set, then waiting sets in order, each with a remove button."""

    removeRequested = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.lay = FlowLayout(self)
        self.label = muted(QLabel("Queue:"))
        self.lay.addWidget(self.label)
        self.chips: dict[str, QFrame] = {}
        self.remove_buttons: dict[str, QToolButton] = {}
        self.empty = muted(QLabel("empty"))
        self.lay.addWidget(self.empty)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._sig: tuple | None = None
        self._run_label: QLabel | None = None

    def set_items(self, running: tuple[str, int] | None, queued: list[str], waiting_for: str = "") -> None:
        sig = (running[0] if running else None, tuple(queued), waiting_for)
        if sig == self._sig and running is not None and self._run_label is not None:
            self._run_label.setText(f"▶ {running[0]} {running[1]}%")
            return
        self._sig = sig
        self._run_label = None
        for w in list(self.chips.values()):
            self.lay.removeWidget(w)
            w.hide()
            w.setParent(None)
            w.deleteLater()
        self.chips, self.remove_buttons = {}, {}
        if running is not None:
            self.chips[running[0]] = self._chip(f"▶ {running[0]} {running[1]}%", None, "Running now")
            self._run_label = self.chips[running[0]].findChild(QLabel)
        for k, code in enumerate(queued):
            tip = f"Waiting for {waiting_for} (the Deck Builder is using it)" if code == waiting_for else f"Remove {code} from the queue"
            self.chips[code] = self._chip(f"{k + 1}. {code}", code, tip)
        for code, chip in self.chips.items():
            self.lay.addWidget(chip)
        self.empty.setVisible(not self.chips)
        self.lay.invalidate()
        self.updateGeometry()

    def _chip(self, text: str, removable: str | None, tip: str) -> QFrame:
        f = QFrame()
        f.setFrameShape(QFrame.Shape.StyledPanel)
        f.setProperty("card", True)
        h = QHBoxLayout(f)
        h.setContentsMargins(6, 0, 2, 0)
        h.setSpacing(2)
        lab = QLabel(text)
        lab.setToolTip(tip)
        h.addWidget(lab)
        if removable:
            b = QToolButton()
            b.setText("✕")
            b.setAutoRaise(True)
            b.setToolTip(f"Remove {removable} from the queue")
            b.clicked.connect(lambda _=False, c=removable: self.removeRequested.emit(c))
            h.addWidget(b)
            self.remove_buttons[removable] = b
        return f


class SetsTab(QWidget):
    setsChanged = Signal(list)                    # list[SetStatus]
    logMessage = Signal(str)
    errorOccurred = Signal(str, str)              # short message, full traceback
    busyChanged = Signal(bool)                    # something is downloading, calculating, queued or being scanned
    calcSetChanged = Signal(str)                  # the set being calculated right now ("" = none)
    setCalculated = Signal(str)                    # a calculation finished well
    reportMissing = Signal(str)
    dataDirChanged = Signal(str)
    downloadRequested = Signal(list)              # kept for compatibility
    remoteItemsConsumed = Signal(list, list)      # (done_urls, done_names) consumed by SetsTab's unified update
    statusMessage = Signal(str)

    def __init__(self, api: Any, parent: QWidget | None = None):
        super().__init__(parent)
        self.api = api
        self.statuses: list[SetStatus] = []
        self.untracked: list[dict] = []
        self.remote_items: dict[str, list] = {}          # set_code -> list[DatasetItem] from check_new_datasets
        # set_code -> list[DatasetItem] from dataset_files_for_set (cached, no network): sets not added, ready-made sets to be calculated
        self._untracked_items: dict[str, list] = {}
        self.release: dict[str, str] = {}                # set code -> release date (newest set first)
        self.overviews: dict[str, dict] = {}
        self._ov_sig: dict[str, tuple] = {}
        self.failed: dict[str, tuple[str, str]] = {}     # set -> (short message, details/traceback)
        self.queue: list[tuple[str, dict]] = []          # waiting sets in line (download + calc or calc only)
        self._pending_steps: dict[str, dict] = {}        # set -> pre-calc download/scan step metadata
        self.downloading: str | None = None              # set currently downloading / reading folder
        self.running: str | None = None                  # set currently calculating
        self.run_frac = 0.0
        self._dl_step: dict | None = None
        self._dl_opts: dict | None = None
        self._dl_total_files = 0
        self._dl_stage_text = ""
        self.pool_busy_set = ""                          # set the Deck Builder is using: its update waits
        self._saved_set = ""
        self._io_jobs: list[tuple[str, Any, Any, str]] = []
        self._io_handler = None
        self._ov_wanted = ""
        self._ov_code = ""
        self._rescan_after_calc = False
        self._last_pct = -1
        self._last_scan = 0.0
        self.scan_count = 0
        self._show_more_sets = False
        self._user_toggled_more = False
        self._row_widgets: dict[str, QWidget] = {}
        self._row_buttons: dict[str, dict[str, QPushButton]] = {}
        self._row_action_sigs: dict[str, tuple] = {}

        self.task = TaskController(self)                 # calculation (isolated calcproc)
        self.task.progress.connect(self._on_progress)
        self.task.log.connect(self.logMessage)
        self.task.result.connect(self._on_calc_result)
        self.task.error.connect(self._on_calc_error)
        self.task.cancelled.connect(self._on_calc_cancelled)
        self.task.ended.connect(self._on_calc_ended)

        self.dl_task = TaskController(self)              # download + scan step of unified Update / Add
        self.dl_task.progress.connect(self._on_dl_progress)
        self.dl_task.log.connect(self.logMessage)
        self.dl_task.result.connect(self._on_dl_result)
        self.dl_task.error.connect(self._on_dl_error)
        self.dl_task.cancelled.connect(self._on_dl_cancelled)
        self.dl_task.ended.connect(self._on_dl_ended)

        self.io_task = TaskController(self)              # listing, scanning, registering files
        self.io_task.result.connect(self._on_io_result)
        self.io_task.error.connect(self._on_io_error)
        self.io_task.ended.connect(self._on_io_ended)

        self.ov_task = TaskController(self)              # statistics of the selected set
        self.ov_task.result.connect(self._on_overview)
        self.ov_task.ended.connect(self._on_ov_ended)
        self.ov_task.error.connect(self._on_ov_error)

        self.watcher = QFileSystemWatcher(self)
        self.watcher.directoryChanged.connect(self._on_dir_changed)
        self.rescan_timer = QTimer(self)
        self.rescan_timer.setSingleShot(True)
        self.rescan_timer.setInterval(RESCAN_DEBOUNCE_MS)
        self.rescan_timer.timeout.connect(self._rescan_now)

        self.calc_box: QWidget | None = None
        self._fit_queued = False
        self._set_store = SetInfoStore.for_api(api)
        self._set_store.updated.connect(self._refresh_set_display)
        self._build_ui()
        self._load_settings()
        self._update_folder_label()

    # ------------------------------------------------------------------ UI
    def _row_h(self) -> int:
        f1 = sized_font(self.set_table.font(), 1, bold=True)
        ls1 = QFontMetrics(f1).lineSpacing()
        ls2 = QFontMetrics(self.set_table.font()).lineSpacing()
        btn_h = QPushButton("Update (999 MB)").sizeHint().height()
        return max(ls1 + ls2 + 16, btn_h + 12, 50)

    def _build_ui(self) -> None:
        root = apply_page_layout(QVBoxLayout(self))

        # Quiet header row: Sets | <folder path> [Folder…] [?] ... <status> [Update all] [More]
        self.header = TabHeader("Sets")
        self.folder_label = muted(ElidedLabel("", Qt.TextElideMode.ElideMiddle, min_chars=10))
        self.header.add(self.folder_label)

        self.folder_btn = QPushButton("Folder…")
        self.folder_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.folder_btn.setToolTip("Manage the 17Lands data folder")
        self.folder_menu = QMenu(self.folder_btn)
        self.folder_menu.setToolTipsVisible(True)
        self.change_action = self.folder_menu.addAction("Change folder…")
        self.change_action.setToolTip("Pick the folder the app follows (one sub-folder per set code)")
        self.change_action.triggered.connect(self.choose_folder)
        self.open_action = self.folder_menu.addAction("Open folder")
        self.open_action.setToolTip("Show the data folder in the file explorer")
        self.open_action.triggered.connect(self.open_folder)
        self.scan_action = self.folder_menu.addAction("Look for new files")
        self.scan_action.setToolTip("Look for new or changed 17Lands files in the folder now (also happens automatically)")
        self.scan_action.triggered.connect(lambda: self.rescan(manual=True))
        self.folder_btn.setMenu(self.folder_menu)
        self.header.add(self.folder_btn)

        self.folder_help = help_button("17Lands files placed in this folder are picked up automatically.")
        self.header.add(self.folder_help)

        self.scan_label = self.header.status

        self.update_all_btn = primary_button("Update all")
        self.update_all_btn.setVisible(False)
        self.update_all_btn.clicked.connect(self.update_all)
        self.header.add_right(self.update_all_btn)

        self.more_btn, self.more_menu = more_button("More", self)
        self.recalc_action = self.more_menu.addAction("Calculate again")
        self.recalc_action.setToolTip("Refit the selected set with the current Advanced settings")
        self.recalc_action.triggered.connect(self.calculate)
        self.set_folder_action = self.more_menu.addAction("Choose folder for this set…")
        self.set_folder_action.setToolTip("Read the selected set's 17Lands files from a folder of its own")
        self.set_folder_action.triggered.connect(self._choose_selected_set_folder)
        self.remove_action = self.more_menu.addAction("Remove set…")
        self.remove_action.setToolTip("Remove this set's model and app data; your 17Lands files on disk stay untouched")
        self.remove_action.triggered.connect(self.remove_set)
        self.more_menu.addSeparator()
        self.advanced_action = self.more_menu.addAction("Advanced")
        self.advanced_action.setCheckable(True)
        self.advanced_action.setToolTip("Show or hide calculation settings (workers, bootstrap replicates, hold-out options)")
        self.log_action = self.more_menu.addAction("Log")
        self.log_action.setCheckable(True)
        self.log_action.setToolTip("Show or hide the detailed activity log")
        self.header.add_right(self.more_btn)
        root.addWidget(self.header)

        # sets list | right-hand summary panel ----------------------------------
        hsplit = Splitter(Qt.Orientation.Horizontal)
        hsplit.setChildrenCollapsible(False)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 4, 0)
        ll.setSpacing(6)

        self.set_table = make_table(["Set", ""])
        t0 = self.set_table
        t0.setIconSize(QSize(SET_ICON_W, SET_ICON_H))
        t0.setItemDelegate(_SetRowDelegate(self._set_store, t0))
        t0.horizontalHeader().setVisible(False)
        t0.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        t0.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        t0.verticalHeader().setDefaultSectionSize(self._row_h())
        t0.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        t0.setVerticalScrollMode(t0.ScrollMode.ScrollPerPixel)
        t0.itemSelectionChanged.connect(self._on_set_selected)
        ll.addWidget(t0, 1)

        # Toggle line for sets not added yet ("Show 22 more sets")
        self.more_sets_btn = QToolButton()
        self.more_sets_btn.setObjectName("moreSetsToggle")
        self.more_sets_btn.setCheckable(True)
        self.more_sets_btn.setAutoRaise(True)
        self.more_sets_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more_sets_btn.setArrowType(Qt.ArrowType.RightArrow)
        self.more_sets_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.more_sets_btn.setToolTip("Show or hide sets found on disk or on 17Lands that are not added yet")
        self.more_sets_btn.toggled.connect(self._on_more_sets_toggled)
        self.more_sets_btn.setVisible(False)
        ll.addWidget(self.more_sets_btn, 0, Qt.AlignmentFlag.AlignLeft)

        left.setMinimumWidth(max(300, 34 * self.fontMetrics().horizontalAdvance("0")))
        hsplit.addWidget(left)

        self.panel = SetPanel(self.api)
        self.panel.fit_width()
        self.panel.openReportRequested.connect(lambda _c="": self.open_report())
        self.panel.addRequested.connect(self.update_set)
        self.panel.trackRequested.connect(self.update_set)
        self.panel.chooseFolderRequested.connect(self.choose_set_folder)
        self.panel.downloadRequested.connect(self.update_set)
        self.panel.draftOptionChanged.connect(self._on_draft_option)
        self.report_btn = self.panel.report_btn
        hsplit.addWidget(self.panel)
        hsplit.setStretchFactor(0, 5)
        hsplit.setStretchFactor(1, 5)
        hsplit.setSizes([640, 640])
        remember_splitter(hsplit, "sets/top_h3")

        self.vsplit = Splitter(Qt.Orientation.Vertical)
        self.vsplit.setChildrenCollapsible(False)
        self.vsplit.addWidget(hsplit)
        root.addWidget(self.vsplit, 1)

        # Bottom drawer: active progress line (only while running/queued) + Advanced + Log (opened from More)
        calc = QFrame()
        self.calc_box = calc
        calc.setFrameShape(QFrame.Shape.StyledPanel)
        calc.setProperty("card", True)
        cl = QVBoxLayout(calc)
        cl.setContentsMargins(UI_CARD_PAD_H, UI_CARD_PAD_V, UI_CARD_PAD_H, UI_CARD_PAD_V)
        cl.setSpacing(6)

        self._prog_slot = QWidget()
        psl = QHBoxLayout(self._prog_slot)
        psl.setContentsMargins(0, 0, 0, 0)
        psl.setSpacing(UI_CONTROL_GAP)
        self.progress = QProgressBar()
        self.progress.setObjectName("busyBar")
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        self.progress.setFixedHeight(max(16, self.fontMetrics().height() + 4))
        self.progress.setMinimumWidth(80)
        self.progress.setMaximumWidth(280)
        self.progress.setVisible(False)
        self.progress_label = muted(ElidedLabel("", min_chars=10))
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setToolTip("Cancel the step that is running now (the queue goes on with the next set)")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self.cancel_running)
        self.cancel_all_btn = QPushButton("Cancel all")
        self.cancel_all_btn.setToolTip("Cancel the active update and clear the queue")
        self.cancel_all_btn.setVisible(False)
        self.cancel_all_btn.clicked.connect(self.cancel_all)
        psl.addWidget(self.progress)
        psl.addWidget(self.progress_label, 1)
        psl.addWidget(self.cancel_btn)
        psl.addWidget(self.cancel_all_btn)
        self._prog_slot.setVisible(False)
        cl.addWidget(self._prog_slot)

        self.queue_strip = QueueStrip()
        self.queue_strip.removeRequested.connect(self.remove_from_queue)
        self.queue_strip.setVisible(False)
        cl.addWidget(self.queue_strip)

        self.advanced = QWidget()
        self._build_advanced(self.advanced)
        self.advanced.setVisible(False)
        cl.addWidget(self.advanced)

        self.log = LogPane()
        ls = self.log.fontMetrics().lineSpacing()
        self.log.setMinimumHeight(6 * ls + 10)
        self.log.setVisible(False)
        cl.addWidget(self.log)

        self.vsplit.addWidget(calc)
        self.vsplit.setStretchFactor(0, 1)
        self.vsplit.setStretchFactor(1, 0)
        self._calc_h: int | None = None
        try:
            self._calc_h = int(new_settings().value("sets/calc_h", 0)) or None
        except (TypeError, ValueError):
            pass
        remember_splitter(self.vsplit, "sets/v", on_reset=self._reset_calc_h)
        self.vsplit.splitterMoved.connect(self._on_vsplit_moved)
        self.logMessage.connect(self.log.append_line)

        self.advanced_action.toggled.connect(self._on_advanced_toggled)
        self.log_action.toggled.connect(self._on_log_toggled)
        self.queue_strip.set_items(None, [])
        self._update_buttons()
        self._sync_calc_box()
        calc.installEventFilter(self)

    def _on_advanced_toggled(self, on: bool) -> None:
        self.advanced.setVisible(bool(on))
        self._save("sets/advanced_open", bool(on))
        self._sync_calc_box()

    def _on_log_toggled(self, on: bool) -> None:
        self.log.setVisible(bool(on))
        self._save("sets/log_open", bool(on))
        self._sync_calc_box(log_opened=bool(on))

    def _on_more_sets_toggled(self, on: bool) -> None:
        self._user_toggled_more = True
        self._show_more_sets = bool(on)
        self.more_sets_btn.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self._update_more_sets_button()
        self._fill_set_table(self.selected_set())
        self._on_set_selected()

    def _update_more_sets_button(self) -> None:
        have = {s.set_code for s in self.statuses}
        active_or_failed = self.active_sets() | set(self.failed)
        hidden_unadded = [u for u in self.untracked if u["set_code"] not in have and u["set_code"] not in active_or_failed]
        n = len(hidden_unadded)
        if n == 0:
            self.more_sets_btn.setVisible(False)
            return
        # If there are no added sets yet and user has not collapsed the list, show them right away
        if not have and not self._user_toggled_more and not self._show_more_sets:
            self._show_more_sets = True
            self.more_sets_btn.blockSignals(True)
            self.more_sets_btn.setChecked(True)
            self.more_sets_btn.setArrowType(Qt.ArrowType.DownArrow)
            self.more_sets_btn.blockSignals(False)
        noun = "set" if n == 1 else "sets"
        verb = "Hide" if self._show_more_sets else "Show"
        self.more_sets_btn.setText(f"{verb} {n} more {noun}")
        self.more_sets_btn.setArrowType(Qt.ArrowType.DownArrow if self._show_more_sets else Qt.ArrowType.RightArrow)
        self.more_sets_btn.setVisible(True)

    def _calc_natural_h(self) -> int:
        box = self.calc_box
        box.layout().activate()
        return box.heightForWidth(box.width()) if box.hasHeightForWidth() else box.sizeHint().height()

    def _sync_calc_box(self, log_opened: bool = False) -> None:
        active = bool(self.running or self.downloading or self.queue)
        show_prog = active
        show_queue = (1 if (self.running or self.downloading) else 0) + len(self.queue) >= 2 or (
            bool(self.pool_busy_set) and self.pool_busy_set in self.queued()
        )
        self._prog_slot.setVisible(show_prog)
        self.queue_strip.setVisible(show_queue)
        need_box = show_prog or show_queue or self.advanced_action.isChecked() or self.log_action.isChecked()
        self.calc_box.setVisible(need_box)
        handle = self.vsplit.handle(1)
        if not need_box:
            handle.setEnabled(False)
            return
        self._fit_calc(opened=log_opened)

    def _fit_calc(self, opened: bool = False) -> None:
        box = self.calc_box
        if not box.isVisible():
            return
        handle = self.vsplit.handle(1)
        h = self._calc_natural_h()
        if self.log_action.isChecked():
            spare = max(self.log.sizeHint().height() - self.log.minimumHeight(), 0)
            lo = max(h - spare, box.minimumSizeHint().height() if not box.hasHeightForWidth() else 0)
            if box.minimumHeight() != lo or box.maximumHeight() != 16777215:
                box.setMaximumHeight(16777215)
                box.setMinimumHeight(lo)
            handle.setEnabled(True)
            if opened:
                self._apply_calc_h(self._calc_h)
                QTimer.singleShot(0, lambda: self._apply_calc_h(self._calc_h))
        else:
            if box.minimumHeight() != h or box.maximumHeight() != h:
                box.setFixedHeight(h)
            handle.setEnabled(False)

    def _refit(self) -> None:
        self._fit_queued = False
        if is_closing():
            return
        try:
            self._fit_calc()
        except RuntimeError:
            return

    def _apply_calc_h(self, h: int | None) -> None:
        if is_closing():
            return
        try:
            box = self.calc_box
            if not self.log_action.isChecked() or not self.vsplit.isVisible():
                return
            total = self.vsplit.height() - self.vsplit.handleWidth()
            h = self._calc_natural_h() if h is None else h
            h = min(max(h, box.minimumHeight()), max(box.minimumHeight(), total - 80))
            self.vsplit.setSizes([max(total - h, 1), h])
        except RuntimeError:
            return

    def _reset_calc_h(self) -> None:
        self._calc_h = None
        new_settings().remove("sets/calc_h")
        self._apply_calc_h(None)

    def _on_vsplit_moved(self, *_a) -> None:
        if self.log_action.isChecked():
            self._calc_h = self.vsplit.sizes()[1]
            new_settings().setValue("sets/calc_h", self._calc_h)

    def _build_advanced(self, host: QWidget) -> None:
        """Calculation settings kept out of the way under More > Advanced."""
        outer = FlowLayout(host, spacing=12)
        ncpu = os.cpu_count() or 1
        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(1, ncpu)
        self.workers_spin.setValue(ncpu)
        self.workers_spin.setToolTip("Parallel worker processes used for ingest and model fitting")
        self.quick_cb = QCheckBox("Quick calculation")
        self.quick_cb.setChecked(True)
        self.quick_cb.setToolTip(
            "Skips four hold-out tests (mana simulator v2, recency weighting, card-attribute prior, extra draft events) that have\n"
            "never changed a model in any set so far. About 40% faster; the model comes out the same.\n"
            "Untick to run every test. While ticked, those four settings below are set by Quick calculation (your choices are kept)."
        )
        self.boot_spin = QSpinBox()
        self.boot_spin.setRange(4, 100)
        self.boot_spin.setValue(16)
        self.boot_spin.setToolTip("Bootstrap replicates: more = smoother intervals, slower")
        self.recency_combo = QComboBox()
        for label, key in RECENCY_ITEMS:
            self.recency_combo.addItem(label, key)
        self.recency_combo.setToolTip(
            "Weight recent events more heavily than old ones (the format's metagame and players change).\n"
            "Auto: a half-life is chosen on older data and used only if it improves held-out predictions\n"
            "with a 95% interval above zero. The report shows the test either way."
        )
        self.attributes_combo = QComboBox()
        for label, key in RECENCY_ITEMS:
            self.attributes_combo.addItem(label, key)
        self.attributes_combo.setToolTip(
            "Card-attribute prior: shrink each card's effect towards what its mana value, rarity, types, keywords\n"
            "and rules-text tags predict, instead of towards the previous stage's estimate alone.\n"
            "Auto: used only if it improves held-out predictions with a 95% interval above zero.\n"
            "On: always used (the hold-out test still runs and is reported). The report shows the test either way."
        )
        self.manasim_combo = QComboBox()
        for label, key in (("Auto", "auto"), ("v2", "v2"), ("v1", "v1")):
            self.manasim_combo.addItem(label, key)
        self.manasim_combo.setToolTip(
            "Mana simulator behind the screw / flood / color / mana-spent features.\n"
            "v2 is calibrated to real play: the hand and draws of each queue (Arena's Bo1 hand smoother, land-balanced Sealed\n"
            "draws), the real keep rule, extra cards from draw and land-search spells.\n"
            "Auto: v2 is used only if refitting the whole model on it improves held-out predictions with a 95% interval\n"
            "above zero. The report shows the test either way."
        )
        self.cast_combo = QComboBox()
        for label, key in RECENCY_ITEMS:
            self.cast_combo.addItem(label, key)
        self.cast_combo.setToolTip(
            "Castability: card values depend on whether the deck's mana can cast the card on time (Karsten-style\n"
            "simulation), and uncastable cards are priced as dead cards. A safety constraint against decks of strong\n"
            "off-color cards: Auto ships it unless the hold-out test shows a material loss. On: always. Off: never."
        )
        self.extra_combo = QComboBox()
        for label, key in RECENCY_ITEMS:
            self.extra_combo.addItem(label, key)
        self.extra_combo.setToolTip(
            "Extra draft events: the draft games of PickTwo / QuickDraft / Contender events (the standard draft data are PremierDraft and\n"
            "TradDraft). Only sets that have such game files are affected.\n"
            "Auto: they are kept only if the model with them beats the model without them on the hold-out (decided first,\n"
            "with a 95% interval above zero, confirmed on the later half). On: always kept. Off: never."
        )
        self.matchups_combo = QComboBox()
        for label, key in MATCHUPS_ITEMS:
            self.matchups_combo.addItem(label, key)
        self.matchups_combo.setToolTip(
            "Opponent matchups: card values against the opponent's colors (sideboard advice only; the deck score and the builder\n"
            "never use them).\n"
            "Pooled across sets: used where this set's own hold-out test passes (Auto), and in each other format where the hold-out\n"
            "evidence pooled over the OTHER sets' latest models passes (at least 5 other sets) and this set's own numbers are not\n"
            "materially worse. Auto: this set's own test only. On: always. Off: never. The report shows the evidence either way."
        )
        self.fetch_cb = QCheckBox("Fetch card data from Scryfall")
        self.fetch_cb.setChecked(True)
        self.fetch_cb.setToolTip("Needs internet; without it card types and colors are inferred from the data")
        self._quick_combos = (self.recency_combo, self.attributes_combo, self.manasim_combo, self.extra_combo)
        self.quick_cb.toggled.connect(self._sync_quick)
        for widgets in (
            [("", self.quick_cb), ("CPU workers", self.workers_spin), ("Bootstrap replicates", self.boot_spin)],
            [("Recency weighting", self.recency_combo), ("Card-attribute prior", self.attributes_combo)],
            [("Mana simulator", self.manasim_combo), ("Castability", self.cast_combo)],
            [("Extra draft events", self.extra_combo), ("Opponent matchups", self.matchups_combo)],
            [("", self.fetch_cb)],
        ):
            grp = QWidget()
            form = QFormLayout(grp)
            form.setContentsMargins(0, 0, 0, 0)
            form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
            for lab, w in widgets:
                form.addRow(lab, w)
            outer.addWidget(grp)

    def _sync_quick(self, on: bool = True) -> None:
        for c in self._quick_combos:
            c.setEnabled(not on)
            tip = c.toolTip().removeprefix(self._QUICK_NOTE)
            c.setToolTip(self._QUICK_NOTE + tip if on else tip)

    _QUICK_NOTE = "Set by Quick calculation (untick it to choose).\n"

    def eventFilter(self, obj, event) -> bool:
        if obj is self.calc_box and event.type() in (QEvent.Type.LayoutRequest, QEvent.Type.Resize) and not self._fit_queued:
            if event.type() == QEvent.Type.LayoutRequest or event.size().width() != event.oldSize().width():
                self._fit_queued = True
                QTimer.singleShot(0, self._refit)
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------------ settings
    def _load_settings(self) -> None:
        s = new_settings()
        try:
            w = int(s.value("workers", self.workers_spin.value()))
            self.workers_spin.setValue(max(self.workers_spin.minimum(), min(self.workers_spin.maximum(), w)))
            self.boot_spin.setValue(int(s.value("n_boot", self.boot_spin.value())))
            self.fetch_cb.setChecked(str(s.value("fetch_scryfall", "true")).lower() in ("true", "1"))
            self.quick_cb.setChecked(str(s.value("quick_calc", "true")).lower() in ("true", "1"))
            for combo, key in (
                (self.recency_combo, "recency"),
                (self.attributes_combo, "attributes"),
                (self.manasim_combo, "manasim"),
                (self.cast_combo, "castability"),
                (self.extra_combo, "extra_draft"),
            ):
                combo.setCurrentIndex(max(combo.findData(str(s.value(key, "auto"))), 0))
            self.matchups_combo.setCurrentIndex(max(self.matchups_combo.findData(str(s.value("matchups", "pooled"))), 0))
        except (TypeError, ValueError):
            pass
        self._saved_set = str(s.value("last_set", "") or "")
        self.workers_spin.valueChanged.connect(lambda v: self._save("workers", v))
        self.boot_spin.valueChanged.connect(lambda v: self._save("n_boot", v))
        self.fetch_cb.toggled.connect(lambda v: self._save("fetch_scryfall", v))
        self.quick_cb.toggled.connect(lambda v: self._save("quick_calc", v))
        self._sync_quick(self.quick_cb.isChecked())
        self.recency_combo.currentIndexChanged.connect(lambda _i: self._save("recency", self.recency_combo.currentData()))
        self.attributes_combo.currentIndexChanged.connect(lambda _i: self._save("attributes", self.attributes_combo.currentData()))
        self.manasim_combo.currentIndexChanged.connect(lambda _i: self._save("manasim", self.manasim_combo.currentData()))
        self.cast_combo.currentIndexChanged.connect(lambda _i: self._save("castability", self.cast_combo.currentData()))
        self.extra_combo.currentIndexChanged.connect(lambda _i: self._save("extra_draft", self.extra_combo.currentData()))
        self.matchups_combo.currentIndexChanged.connect(lambda _i: self._save("matchups", self.matchups_combo.currentData()))
        if str(s.value("sets/advanced_open", "false")).lower() in ("true", "1"):
            self.advanced_action.setChecked(True)
        if str(s.value("sets/log_open", "false")).lower() in ("true", "1"):
            self.log_action.setChecked(True)

    @staticmethod
    def _save(key: str, value) -> None:
        new_settings().setValue(key, value)

    # ------------------------------------------------------------------ the data folder
    def data_dir(self) -> str:
        v = new_settings().value("datasets/data_dir", "")
        if v:
            return str(v)
        fn = getattr(self.api, "datasets_data_dir", None)
        return str(fn()) if fn is not None else ""

    def _update_folder_label(self) -> None:
        d = self.data_dir()
        ok = bool(d) and Path(d).is_dir()
        pal = QApplication.palette()
        lp = QPalette(pal)
        lp.setColor(
            self.folder_label.foregroundRole(),
            semantic()["bad"] if not ok else pal.color(QPalette.ColorRole.PlaceholderText),
        )
        self.folder_label.setPalette(lp)
        self.folder_label.setText((d or "(no folder set)") + ("" if ok else " — folder not found"))
        self.folder_label.setToolTip(d)
        self.open_action.setEnabled(ok)
        self._sync_watcher()

    def choose_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "17Lands data folder", self.data_dir())
        if d:
            self.set_data_dir(d)

    def set_data_dir(self, d: str, notify: bool = True) -> None:
        """Follow another folder: remembered, watched, scanned at once."""
        new_settings().setValue("datasets/data_dir", d)
        self._update_folder_label()
        if notify:
            self.dataDirChanged.emit(d)
        self.logMessage.emit(f"Data folder: {d}")
        self.rescan(manual=True)

    def open_folder(self) -> None:
        d = self.data_dir()
        if d and Path(d).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(d))

    def _watch_paths(self) -> list[str]:
        d = self.data_dir()
        out = []
        if d and Path(d).is_dir():
            out.append(d)
            for st in self.statuses:
                f = st.folder or str(Path(d) / st.set_code)
                if Path(f).is_dir():
                    out.append(f)
        return out

    def _sync_watcher(self) -> None:
        want = {os.path.normpath(p) for p in self._watch_paths()}
        have = {os.path.normpath(p) for p in self.watcher.directories()}
        if have - want:
            self.watcher.removePaths(sorted(have - want))
        if want - have:
            self.watcher.addPaths(sorted(want - have))

    def _on_dir_changed(self, _path: str) -> None:
        self.rescan_timer.start()

    def on_app_activated(self) -> None:
        if time.monotonic() - self._last_scan > ACTIVATE_RESCAN_S:
            self.rescan()

    # ------------------------------------------------------------------ state & remote items
    def set_remote_items(self, items: list) -> None:
        """Store offered DatasetItems from check_new_datasets so rows show 'Update available' and download size before a click."""
        by_set: dict[str, list] = {}
        for it in (items or []):
            code = str(getattr(it, "set_code", "") or "").upper()
            if code:
                by_set.setdefault(code, []).append(it)
        for sc in self.active_sets():
            if sc in self.remote_items:
                by_set[sc] = list(self.remote_items[sc])
            else:
                by_set.pop(sc, None)
        self.remote_items = by_set
        self._fill_set_table(self.selected_set())
        self._show_selected()
        self._update_buttons()

    def _default_remote_for(self, code: str) -> list:
        """Default-selected remote DatasetItems for `code` (same rule as the top strip: skip brand-new optional draft pick files)."""
        sc = code.upper()
        if sc in self.remote_items:
            return default_selected_items(self.remote_items[sc])
        st = self.status_for(sc)
        if (st is None or self._needs_files(st)) and sc in self._untracked_items:
            return default_selected_items(self._untracked_items[sc])
        return []

    @staticmethod
    def _needs_files(st: SetStatus) -> bool:
        """A ready-made set that is to be calculated on this computer: its 17Lands files have to be downloaded first."""
        return bool(getattr(st, "note", "") and st.stale)

    def _download_bytes_for(self, code: str) -> int:
        its = self._default_remote_for(code)
        return sum((i.size or 0) for i in its if getattr(i, "needs_download", True))

    def _has_update(self, code: str) -> bool:
        st = self.status_for(code)
        if st is None:
            return False
        if code == self.running or code == self.downloading or code in self.queued():
            return False
        if self._default_remote_for(code):
            return True
        if pick_only(st):
            return (not st.has_model) or bool(st.stale)
        if not any(f.kind == "game" for f in st.files):
            return False
        return bool(st.stale or not st.has_model)

    def selected_set(self) -> str | None:
        rows = self.set_table.selectionModel().selectedRows() if self.set_table.selectionModel() else []
        if rows:
            it = self.set_table.item(rows[0].row(), 0)
            if it is None:
                return None
            return str(it.data(Qt.ItemDataRole.UserRole) or it.text())
        return None

    def _select_code(self, code: str) -> None:
        t = self.set_table
        for r in range(t.rowCount()):
            it = t.item(r, 0)
            if it is not None and str(it.data(Qt.ItemDataRole.UserRole) or "") == code:
                t.selectRow(r)
                return

    def status_for(self, set_code: str | None) -> SetStatus | None:
        return next((s for s in self.statuses if s.set_code == set_code), None)

    def untracked_for(self, set_code: str | None) -> dict | None:
        return next((u for u in self.untracked if u["set_code"] == set_code), None)

    @property
    def busy(self) -> bool:
        return bool(
            self.running or self.downloading or self.queue
            or self.dl_task.running or self.io_task.running or self._io_jobs or self.ov_task.running
        )

    def queued(self) -> list[str]:
        return [c for c, _ in self.queue]

    def active_sets(self) -> set[str]:
        """Sets currently downloading, calculating, or waiting in the queue."""
        out = set(self.queued())
        if self.running:
            out.add(self.running)
        if self.downloading:
            out.add(self.downloading)
        return out

    def state_of(self, code: str) -> dict:
        """{key, text, role, tip, failed, action, size_bytes} of one set in plain words."""
        st = self.status_for(code)
        rem = self._default_remote_for(code)
        dl_bytes = sum((i.size or 0) for i in rem if getattr(i, "needs_download", True))

        if code == self.downloading:
            pct = int(self.run_frac * 100)
            step = self._dl_stage_text or (f"Downloading {pct}%" if self._dl_total_files else "Preparing…")
            txt = f"Downloading {pct}%" if self._dl_total_files else step
            return dict(key="downloading", text=txt, role="accent", tip=H.set_status_tip("downloading", step),
                        action="cancel", size_bytes=dl_bytes)

        if code == self.running:
            pct = int(self.run_frac * 100)
            return dict(key="running", text=f"Calculating {pct}%", role="accent", tip=H.set_status_tip("running"),
                        action="cancel", size_bytes=0)

        if code in self.queued():
            n = self.queued().index(code) + 1
            if code == self.pool_busy_set and not self.running and not self.downloading:
                detail = f"Waiting for the Deck Builder to finish with {code}."
            else:
                detail = f"Position {n} in the queue."
            return dict(key="waiting", text="Waiting", role="accent", tip=H.set_status_tip("waiting", detail),
                        action="cancel", size_bytes=dl_bytes)

        if code in self.failed:
            short = self.failed[code][0]
            return dict(key="failed", text="Failed", role="bad", tip=H.set_status_tip("failed", short),
                        failed=self.failed[code], action="retry", size_bytes=dl_bytes)

        if st is None:
            u = self.untracked_for(code) or {}
            bits = []
            if u.get("n_local"):
                bits.append(f"{u['n_local']} file(s) on disk")
            if u.get("n_remote"):
                bits.append(f"{u['n_remote']} on 17Lands")
            can_add = bool(u.get("folder") or u.get("n_remote") or rem)
            return dict(key="unadded", text="Not added", role=None,
                        tip=H.set_status_tip("unadded", " · ".join(bits)),
                        action="add" if can_add else None, size_bytes=dl_bytes)

        # Ready-made (bundled) set with no own game files: Ready unless new data is available
        if st.note and st.has_model and not st.stale and not any(f.kind == "game" for f in st.files):
            if rem:
                return dict(key="update", text="Update available", role="warn",
                            tip=H.set_status_tip("update", f"{len(rem)} file(s) available on 17Lands"),
                            action="update", size_bytes=dl_bytes)
            d = fmt_short_date(st.built_at)
            txt = f"Ready · Updated {d}" if d else "Ready"
            tip = st.note + (f"\nUpdated {fmt_time(st.built_at)}" if st.built_at else "")
            return dict(key="ready", text=txt, role="good", tip=tip, action=None, size_bytes=0)

        # Provisional set (PremierDraft pick data only)
        if pick_only(st):
            if rem:
                return dict(key="update", text="Update available", role="warn",
                            tip=H.set_status_tip("update", f"{len(rem)} file(s) available on 17Lands"),
                            action="update", size_bytes=dl_bytes)
            if st.has_model and getattr(st, "provisional", False) and not st.stale:
                d = fmt_short_date(st.built_at)
                txt = f"Provisional (pick data) · Updated {d}" if d else "Provisional (pick data)"
                return dict(key="provisional", text=txt, role="warn", tip=H.tip("Provisional model", PROVISIONAL_TIP),
                            action=None, size_bytes=0)
            if st.has_model and getattr(st, "provisional", False):
                detail = "<br>".join(st.pending) if st.pending else ""
                return dict(key="update", text="Update available", role="warn",
                            tip=H.set_status_tip("update", detail), action="update", size_bytes=dl_bytes)
            return dict(key="update", text="Provisional · Update available", role="warn",
                        tip=H.tip("Provisional model", PROVISIONAL_NEW_TIP), action="update", size_bytes=dl_bytes)

        # Added set without any game data
        if not any(f.kind == "game" for f in st.files):
            if rem:
                return dict(key="update", text="Update available", role="warn",
                            tip=H.set_status_tip("update", f"{len(rem)} file(s) available on 17Lands"),
                            action="update", size_bytes=dl_bytes)
            return dict(key="empty", text="No game data", role="warn",
                        tip="This set has no 17Lands game data file yet.", action=None, size_bytes=0)

        # Normal added set
        if rem or st.stale or not st.has_model:
            details: list[str] = []
            if rem:
                details.append(f"{len(rem)} new or updated file(s) on 17Lands")
            if st.pending:
                details.extend(str(p).replace("Calculate", "Update") for p in st.pending)
            return dict(key="update", text="Update available", role="warn",
                        tip=H.set_status_tip("update", "<br>".join(details)),
                        action="update", size_bytes=dl_bytes)

        d = fmt_short_date(st.built_at)
        txt = f"Ready · Updated {d}" if d else "Ready"
        detail = f"Updated {fmt_time(st.built_at)}" if st.built_at else ""
        return dict(key="ready", text=txt, role="good", tip=H.set_status_tip("ready", detail),
                    action=None, size_bytes=0)

    def row_state_text(self, code: str) -> str:
        """Plain-word state line currently displayed for `code` in the table."""
        t = self.set_table
        for r in range(t.rowCount()):
            it = t.item(r, 0)
            if it is not None and str(it.data(Qt.ItemDataRole.UserRole) or "") == code:
                return str(it.data(STATE_TEXT_ROLE) or "")
        return ""

    def row_action_buttons(self, code: str) -> dict[str, QPushButton]:
        """Inline action buttons currently shown for row `code` (keys: 'update', 'add', 'cancel', 'retry', 'details')."""
        return dict(self._row_buttons.get(code, {}))

    # ------------------------------------------------------------------ background I/O (listing, scanning, registering)
    def _io(self, name: str, fn, handler, label: str) -> None:
        if any(j[0] == name for j in self._io_jobs):
            return
        self._io_jobs.append((name, fn, handler, label))
        self._pump_io()

    def _pump_io(self) -> None:
        if self.io_task.running or not self._io_jobs:
            return
        _name, fn, handler, label = self._io_jobs.pop(0)
        self._io_handler = handler
        self.io_task.run(fn, label=label)

    def _on_io_result(self, res: object) -> None:
        h, self._io_handler = self._io_handler, None
        if h is not None:
            h(res)

    def _on_io_error(self, tb: str) -> None:
        self._io_handler = None
        self.errorOccurred.emit(short_error(tb), tb)

    def _on_io_ended(self) -> None:
        self._pump_io()
        if not self.io_task.running and not self._io_jobs:
            self.busyChanged.emit(self.busy)

    def _lists(self, api, dd: str) -> dict:
        out = {"sets": api.list_sets()}
        fn = getattr(api, "untracked_sets", None)
        untracked = fn(dd) if fn is not None else []
        out["untracked"] = untracked
        untracked_items: dict[str, list] = {}
        fn_for_set = getattr(api, "dataset_files_for_set", None)
        if fn_for_set is not None:
            # (a ready-made set comes without its 17Lands files: when something asks for a calculation, such as draft models, it needs them)
            for code in [u["set_code"] for u in untracked if u.get("n_remote")] + [s.set_code for s in out["sets"] if self._needs_files(s)]:
                try:
                    its = fn_for_set(code, dd)
                    if its:
                        untracked_items[code.upper()] = list(its)
                except Exception:  # noqa: BLE001 - optional metadata
                    logging.getLogger(__name__).warning("_lists: failed, carrying on without it", exc_info=True)
        out["untracked_items"] = untracked_items
        fn = getattr(api, "set_release_dates", None)
        codes = [s.set_code for s in out["sets"]] + [u["set_code"] for u in untracked]
        out["release"] = fn(codes) if fn is not None else {}
        return out

    def refresh(self) -> None:
        api, dd = self.api, self.data_dir()

        def job(progress, cancel):
            return self._lists(api, dd)
        self._io("refresh", job, self._apply_lists, "list sets")

    def start(self) -> None:
        self.refresh()
        self.rescan()

    def rescan(self, manual: bool = False) -> None:
        if manual:
            self.rescan_timer.stop()
            self._rescan_now(manual=True)
        else:
            self.rescan_timer.start()

    def _rescan_now(self, manual: bool = False, track: list[str] | None = None) -> None:
        fn = getattr(self.api, "scan_data_folders", None)
        if fn is None:
            self.refresh()
            return
        api, dd = self.api, self.data_dir()
        skip = [c for c in (self.running, self.downloading) if c]
        track = list(track or [])

        def job(progress, cancel):
            rep = fn(dd, track=track or None, skip_sets=skip or None, progress=progress, cancel=cancel)
            return dict(report=rep, **self._lists(api, dd))
        self._last_scan = time.monotonic()
        self.scan_count += 1
        if manual:
            self.statusMessage.emit("Looking for new files in the data folder…")
        self._io("scan", job, lambda res: self._on_scan(res, manual), "look for new files")

    def _on_scan(self, res: dict, manual: bool) -> None:
        rep = res["report"]
        if rep.added:
            names = ", ".join(sorted({Path(f.path).name for f in rep.added})[:3]) + (" …" if len(rep.added) > 3 else "")
            msg = f"Data folder: {len(rep.added)} new or changed file(s) found for {', '.join(rep.changed_sets) or 'shared data'}: {names}"
            self.logMessage.emit(msg)
            self.statusMessage.emit(msg)
            self.header.set_status(f"Folder checked {time.strftime('%H:%M')}: {len(rep.added)} new file(s) in {', '.join(rep.changed_sets)}")
        else:
            self.header.set_status(f"Folder checked {time.strftime('%H:%M')}: nothing new")
            if manual:
                self.statusMessage.emit("Looked for new files: nothing new")
        for n in rep.notes[:5]:
            self.logMessage.emit(f"Data folder: {n}")
        if rep.deferred and (self.running or self.downloading):
            self._rescan_after_calc = True
        self._apply_lists(res)

    def _apply_lists(self, res: dict) -> None:
        self.release = res.get("release") or self.release
        if "untracked_items" in res:
            self._untracked_items = dict(res["untracked_items"])
        self.set_statuses(res["sets"], res.get("untracked"))

    def set_statuses(self, statuses: list[SetStatus], untracked: list[dict] | None = None) -> None:
        keep = self.selected_set() or self._saved_set
        rank = {c: i for i, c in enumerate(order_sets([st.set_code for st in statuses], self.release))}
        self.statuses = sorted(statuses, key=lambda st: rank[st.set_code])
        if untracked is not None:
            self.untracked = list(untracked)
        for st in self.statuses:
            sig = (st.built_at, st.stale, tuple(sorted(f.fingerprint for f in st.files)), tuple(st.missing))
            if self._ov_sig.get(st.set_code) != sig:
                self.overviews.pop(st.set_code, None)
                self._ov_sig[st.set_code] = sig
        self._update_more_sets_button()
        self._fill_set_table(keep)
        self._sync_watcher()
        self._on_set_selected()
        self.setsChanged.emit(self.statuses)

    # ------------------------------------------------------------------ sets list & inline actions
    def _rows(self) -> list[tuple[str, bool]]:
        have = {s.set_code for s in self.statuses}
        active_or_failed = self.active_sets() | set(self.failed)
        rows = [(c, True) for c in have]
        extra_seen: set[str] = set()
        for u in self.untracked:
            c = u["set_code"]
            if c in have:
                continue
            if self._show_more_sets or c in active_or_failed:
                rows.append((c, False))
                extra_seen.add(c)
        for c in active_or_failed:
            if c not in have and c not in extra_seen:
                rows.append((c, False))
        rank = {c: i for i, c in enumerate(order_sets([c for c, _ in rows], self.release))}
        return sorted(rows, key=lambda r: (not r[1], rank[r[0]]))

    @staticmethod
    def _badge(state: dict) -> str:
        mark = {
            "ready": "●",
            "update": "●",
            "failed": "●",
            "running": "◔",
            "downloading": "◔",
            "waiting": "◔",
            "unadded": "○",
            "empty": "○",
            "provisional": "◐",
        }.get(state["key"], "●")
        return f"{mark} {state['text']}"

    def _primary_row_code(self) -> str | None:
        """At most one blue primary button on the Sets tab: if Update all is hidden and exactly one added set has an
        Update button, highlight that single button."""
        updatable = [st.set_code for st in self.statuses if self._has_update(st.set_code)]
        if len(updatable) == 1:
            return updatable[0]
        return None

    def _action_spec(self, code: str, state: dict, primary_code: str | None) -> tuple:
        act = state.get("action")
        sz = int(state.get("size_bytes") or 0)
        if act == "update":
            lbl = f"Update ({human_size(sz)})" if sz > 0 else "Update"
            return ("update", lbl, code == primary_code)
        if act == "add":
            lbl = f"Add ({human_size(sz)})" if sz > 0 else "Add"
            return ("add", lbl, False)
        if act == "cancel":
            return ("cancel", "Cancel", False)
        if act == "retry":
            return ("retry", "Try again", False)
        return ("none", "", False)

    def _make_action_widget(self, code: str, spec: tuple, state: dict) -> tuple[QWidget | None, dict[str, QPushButton]]:
        kind, lbl, is_primary = spec
        if kind == "none":
            return None, {}
        host = QWidget()
        host.setAutoFillBackground(False)
        host.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        lay = QHBoxLayout(host)
        lay.setContentsMargins(4, 0, 6, 0)
        lay.setSpacing(4)
        lay.addStretch(1)
        btns: dict[str, QPushButton] = {}

        if kind == "update":
            b = primary_button(lbl) if is_primary else QPushButton(lbl)
            b.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            st = self.status_for(code)
            if st is not None and pick_only(st) and not self._default_remote_for(code):
                b.setToolTip(f"{CALC_TIP}. Update builds a provisional model from the Premier Draft pick file.")
            elif state.get("size_bytes"):
                b.setToolTip(f"Download {human_size(state['size_bytes'])} from 17Lands and update {code}")
            else:
                b.setToolTip(f"Update {code} using the files on disk")
            b.clicked.connect(lambda _=False, c=code: (self._select_code(c), self.update_set(c)))
            lay.addWidget(b)
            btns["update"] = b
        elif kind == "add":
            b = QPushButton(lbl)
            b.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            if state.get("size_bytes"):
                b.setToolTip(f"Download {human_size(state['size_bytes'])} from 17Lands and add {code}")
            else:
                b.setToolTip(f"Read {code}'s files and add this set to the app")
            b.clicked.connect(lambda _=False, c=code: (self._select_code(c), self.update_set(c)))
            lay.addWidget(b)
            btns["add"] = b
        elif kind == "cancel":
            b = QPushButton("Cancel")
            b.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            b.setToolTip(f"Cancel updating {code}")
            b.clicked.connect(lambda _=False, c=code: self.cancel_set(c))
            lay.addWidget(b)
            btns["cancel"] = b
        elif kind == "retry":
            b1 = QPushButton("Try again")
            b1.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            b1.setToolTip(f"Resume updating {code} (completed downloads are kept)")
            b1.clicked.connect(lambda _=False, c=code: (self._select_code(c), self.update_set(c)))
            b2 = QPushButton("Details")
            b2.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            b2.setToolTip(f"Show why {code} failed")
            b2.clicked.connect(lambda _=False, c=code: self.show_failure_details(c))
            lay.addWidget(b1)
            lay.addWidget(b2)
            btns["retry"] = b1
            btns["details"] = b2
        return host, btns

    def _clear_cell_widget(self, r: int, code: str | None = None) -> None:
        old = self.set_table.cellWidget(r, 1)
        if old is not None:
            self.set_table.removeCellWidget(r, 1)
            old.hide()
            old.setParent(None)
            old.deleteLater()
        if code is not None:
            self._row_widgets.pop(code, None)
            self._row_buttons.pop(code, None)

    def _fit_action_column(self) -> None:
        t = self.set_table
        need = max((w.sizeHint().width() for w in self._row_widgets.values() if w is not None), default=0)
        if need <= 0:
            t.setColumnHidden(1, True)
        else:
            t.setColumnHidden(1, False)
            t.horizontalHeader().resizeSection(1, need + 8)

    def _fill_set_table(self, keep: str | None) -> None:
        t = self.set_table
        rows = self._rows()
        self._set_store.ensure_codes([c for c, _ in rows])
        primary_code = self._primary_row_code()

        t.blockSignals(True)
        for r in range(t.rowCount()):
            self._clear_cell_widget(r)
        self._row_widgets.clear()
        self._row_buttons.clear()
        self._row_action_sigs.clear()
        t.setRowCount(0)
        t.setRowCount(len(rows))
        t.verticalHeader().setDefaultSectionSize(self._row_h())

        for r, (code, added) in enumerate(rows):
            state = self.state_of(code)
            set_label = self._set_store.label(code)
            st = self.status_for(code)
            tip_extra = "\n".join(st.warnings) if st else ""
            badge = self._badge(state)

            it0 = QTableWidgetItem(set_label)
            it0.setData(Qt.ItemDataRole.UserRole, code)
            it0.setData(SET_CODE_ROLE, code)
            it0.setData(STATE_TEXT_ROLE, badge)
            it0.setData(STATE_ROLE_ROLE, state["role"])
            it0.setData(ADDED_ROLE, added)
            tip_lines = [set_label, state["text"]]
            if tip_extra:
                tip_lines.append(tip_extra)
            it0.setToolTip(state["tip"] if state.get("tip") else "\n".join(tip_lines))
            t.setItem(r, 0, it0)

            it1 = QTableWidgetItem("")
            it1.setFlags(it1.flags() & ~Qt.ItemFlag.ItemIsEditable)
            t.setItem(r, 1, it1)

            spec = self._action_spec(code, state, primary_code)
            self._row_action_sigs[code] = spec
            w, btns = self._make_action_widget(code, spec, state)
            if w is not None:
                t.setCellWidget(r, 1, w)
                self._row_widgets[code] = w
                self._row_buttons[code] = btns

        self._fit_action_column()
        t.blockSignals(False)

        codes = [c for c, _ in rows]
        target = keep if keep in codes else (codes[0] if codes else None)
        if target:
            t.selectRow(codes.index(target))
        else:
            t.clearSelection()

    def _refresh_set_display(self) -> None:
        """Refresh set names, icons, and live theme colors in place."""
        t = self.set_table
        t.blockSignals(True)
        for r in range(t.rowCount()):
            it = t.item(r, 0)
            if it is None:
                continue
            code = str(it.data(Qt.ItemDataRole.UserRole) or "")
            if code:
                it.setText(self._set_store.label(code))
        t.blockSignals(False)
        t.viewport().update()

    def _on_theme_changed(self) -> None:
        self._update_folder_label()
        self._refresh_set_display()

    def _update_row(self, code: str, *, rebuild_actions: bool = False) -> None:
        """Refresh one row in place; avoids recreating inline buttons during progress ticks."""
        t = self.set_table
        primary_code = self._primary_row_code()
        for r in range(t.rowCount()):
            it0 = t.item(r, 0)
            if it0 is not None and str(it0.data(Qt.ItemDataRole.UserRole) or "") == code:
                state = self.state_of(code)
                it0.setData(STATE_TEXT_ROLE, self._badge(state))
                it0.setData(STATE_ROLE_ROLE, state["role"])
                it0.setData(ADDED_ROLE, self.status_for(code) is not None)
                if state.get("tip"):
                    it0.setToolTip(state["tip"])
                if rebuild_actions:
                    spec = self._action_spec(code, state, primary_code)
                    if spec != self._row_action_sigs.get(code):
                        self._row_action_sigs[code] = spec
                        self._clear_cell_widget(r, code)
                        w, btns = self._make_action_widget(code, spec, state)
                        if w is not None:
                            t.setCellWidget(r, 1, w)
                            self._row_widgets[code] = w
                            self._row_buttons[code] = btns
                        self._fit_action_column()
                t.viewport().update()
                return

    def _on_set_selected(self) -> None:
        sc = self.selected_set()
        if sc:
            self._save("last_set", sc)
        self._show_selected()
        self._update_buttons()

    def _show_selected(self) -> None:
        sc = self.selected_set()
        st = self.status_for(sc)
        if sc is None:
            if self.set_table.rowCount() == 0:
                self.panel.show_empty(EMPTY_NO_SETS)
            else:
                self.panel.clear()
        elif st is not None:
            self._push_draft_option(sc)
            self.panel.show_set(st, self.overviews.get(sc), self.state_of(sc), remote_items=self._default_remote_for(sc))
            if sc not in self.overviews:
                self._load_overview(sc)
        else:
            u = self.untracked_for(sc) or dict(set_code=sc, folder="", n_local=0, n_remote=0, events=[])
            rem = self._default_remote_for(sc)
            dl_bytes = sum((i.size or 0) for i in rem if getattr(i, "needs_download", True))
            can_dl = bool(u.get("n_remote") or rem) and getattr(self.api, "download_datasets", None) is not None
            busy = sc in self.active_sets()
            self.panel.show_untracked(u, self.data_dir(), can_dl, download_bytes=dl_bytes, busy=busy, failed=self.failed.get(sc))

    def show_failure_details(self, code: str) -> None:
        self._select_code(code)
        self._show_selected()
        self.panel.focus_failure()

    # ------------------------------------------------------------------ per-set option: "Also build draft models"
    def draft_option(self, code: str) -> bool | None:
        fn = getattr(self.api, "get_option", None)
        if fn is None or getattr(self.api, "set_option", None) is None:
            return None
        try:
            return bool(fn(code, "draft_formats"))
        except Exception:  # noqa: BLE001 - cosmetic
            logging.getLogger(__name__).warning("draft_option: failed, carrying on without it", exc_info=True)
            return None

    def _push_draft_option(self, code: str) -> None:
        busy = code in self.active_sets()
        self.panel.set_draft_option(code, self.draft_option(code), editable=not busy)

    def _on_draft_option(self, code: str, on: bool) -> None:
        fn = getattr(self.api, "set_option", None)
        if fn is None or not code or code != self.selected_set():
            return
        api, dd = self.api, self.data_dir()

        def job(progress, cancel):
            fn(code, "draft_formats", bool(on))
            return self._lists(api, dd)
        self.logMessage.emit(f"{code}: draft models {'on' if on else 'off'}" + (" (press Update to build them)" if on else ""))
        self._io(f"option {code}", job, self._apply_lists, f"save the options of {code}")

    def _load_overview(self, code: str) -> None:
        fn = getattr(self.api, "set_overview", None)
        if fn is None:
            return
        if self.ov_task.running:
            self._ov_wanted = code
            return
        self._ov_code = code

        def job(progress, cancel):
            return fn(code)
        self.ov_task.run(job, label=f"read statistics of {code}")

    def _on_overview(self, res: object) -> None:
        if not isinstance(res, dict):
            return
        code = res.get("set_code") or self._ov_code
        self.overviews[code] = res
        if code == self.selected_set() and self.status_for(code) is not None:
            self._push_draft_option(code)
            self.panel.show_set(self.status_for(code), res, self.state_of(code), remote_items=self._default_remote_for(code))

    def _on_ov_error(self, tb: str) -> None:
        short = short_error(tb)
        self.logMessage.emit(f"Could not read the details of {self._ov_code}: {short}")
        self.errorOccurred.emit(f"Could not read the details of {self._ov_code}: {short}", tb)

    def _on_ov_ended(self) -> None:
        want, self._ov_wanted = self._ov_wanted, ""
        if want and want not in self.overviews and want == self.selected_set():
            self._load_overview(want)

    # ------------------------------------------------------------------ buttons, header & More menu
    def _update_buttons(self) -> None:
        sc = self.selected_set()
        st = self.status_for(sc)
        active = bool(self.running or self.downloading or self.queue)

        # Update all: ONLY when 2 or more added sets have updates available
        updatable = [s.set_code for s in self.statuses if self._has_update(s.set_code)]
        if len(updatable) >= 2:
            total_sz = sum(self._download_bytes_for(c) for c in updatable)
            self.update_all_btn.setText(f"Update all ({human_size(total_sz)})" if total_sz > 0 else "Update all")
            self.update_all_btn.setToolTip(f"Update {len(updatable)} sets in line: {', '.join(updatable)}")
            self.update_all_btn.setVisible(True)
            self.update_all_btn.setEnabled(True)
        else:
            self.update_all_btn.setVisible(False)

        # More menu actions
        in_progress = sc in self.active_sets() if sc else False
        can_recalc = st is not None and (any(f.kind == "game" for f in st.files) or pick_only(st)) and not in_progress
        self.recalc_action.setEnabled(can_recalc)
        if st is not None and in_progress:
            self.recalc_action.setToolTip(f"{sc} is already updating")
        elif st is not None and pick_only(st):
            self.recalc_action.setToolTip(
                f"{CALC_TIP}. {sc} has only a Premier Draft pick file: builds a provisional model until game data arrives."
            )
        elif st is not None and not any(f.kind == "game" for f in st.files):
            self.recalc_action.setToolTip(f"{sc} has no 17Lands game data file yet.")
        else:
            self.recalc_action.setToolTip("Refit the selected set with the current Advanced settings")

        self.set_folder_action.setEnabled(bool(sc) and not in_progress)
        self.remove_action.setEnabled(st is not None and not in_progress)
        self.report_btn.setEnabled(st is not None and st.has_model)

        self.cancel_btn.setVisible(self.running is not None or self.downloading is not None)
        self.cancel_btn.setEnabled(self.running is not None or self.downloading is not None)
        self.cancel_all_btn.setVisible(bool(self.queue) and (self.running is not None or self.downloading is not None or len(self.queue) > 1))
        self.cancel_all_btn.setEnabled(active)

        active_one = self.running or self.downloading
        self.queue_strip.set_items(
            (active_one, int(self.run_frac * 100)) if active_one else None,
            self.queued(),
            waiting_for=self.pool_busy_set if self.pool_busy_set in self.queued() and not active_one else "",
        )
        self._sync_calc_box()

    # ------------------------------------------------------------------ unified Update / Add & calculation queue
    def _options(self, code: str | None = None) -> dict:
        o = self._base_options()
        if code and self.draft_option(code):
            o["draft_formats"] = True
        return o

    def _base_options(self) -> dict:
        return dict(
            n_jobs=self.workers_spin.value(),
            n_boot=self.boot_spin.value(),
            fetch_scryfall=self.fetch_cb.isChecked(),
            recency=self.recency_combo.currentData() or "auto",
            attributes=self.attributes_combo.currentData() or "auto",
            manasim=self.manasim_combo.currentData() or "auto",
            castability=self.cast_combo.currentData() or "auto",
            extra_draft=self.extra_combo.currentData() or "auto",
            matchups=self.matchups_combo.currentData() or "pooled",
            quick=self.quick_cb.isChecked(),
        )

    def update_set(self, code: str, items: list | None = None) -> bool:
        """Unified one-click Update / Add: download missing files (if any), scan/register, calculate -> Ready."""
        sc = (code or "").strip().upper()
        if not sc or sc in self.active_sets():
            return False
        st = self.status_for(sc)
        u = self.untracked_for(sc) or {}
        is_unadded = st is None
        explicit = items is not None
        dl_items = list(items) if explicit else list(self._default_remote_for(sc))
        need_scan = bool(is_unadded and u.get("folder"))
        fetch_remote = bool(is_unadded and not dl_items and u.get("n_remote") and not explicit)

        if dl_items or need_scan or fetch_remote:
            self._pending_steps[sc] = dict(
                items=dl_items,
                need_scan=need_scan,
                track_folder=u.get("folder") or None,
                fetch_remote=fetch_remote,
                was_unadded=is_unadded,
                force_calc=False,
            )
            return self.enqueue(sc, allow_unadded=True)

        if st is None:
            return False
        return self.enqueue(sc)

    def update_from_items(self, items: list) -> None:
        """Start the unified Update flow for a list of DatasetItems (called by the top 'New 17lands data' strip)."""
        by_set: dict[str, list] = {}
        for it in (items or []):
            code = str(getattr(it, "set_code", "") or "").upper()
            if code:
                by_set.setdefault(code, []).append(it)
        if not by_set:
            return
        # Store these items so sizes / remaining items stay accurate on cancel or partial failure
        for sc, its in by_set.items():
            existing = {i.url: i for i in self.remote_items.get(sc, [])}
            for it in its:
                existing[it.url] = it
            self.remote_items[sc] = list(existing.values())
        ordered = order_sets(list(by_set), self.release)
        for sc in ordered:
            self.update_set(sc, items=by_set[sc])

    def update_all(self) -> None:
        """Queue every added set that currently has an update available, in display order."""
        updatable = [st.set_code for st in self.statuses if self._has_update(st.set_code)]
        for sc in updatable:
            self.update_set(sc)

    def calculate(self) -> None:
        """Calculate again (More > Calculate again) for the currently selected set."""
        sc = self.selected_set()
        if sc is not None:
            self.enqueue(sc)

    def enqueue(self, code: str, *, allow_unadded: bool = False) -> bool:
        """Add `code` to the queue (reuses existing queue, set lock and isolated calculation process)."""
        sc = code.upper()
        st = self.status_for(sc)
        if (st is None and not allow_unadded) or sc in self.active_sets():
            return False
        self.queue.append((sc, self._options(sc)))
        self.failed.pop(sc, None)
        pos = len(self.queue)
        self.logMessage.emit(f"Queued {sc}" + (f" (position {pos})" if (self.running or self.downloading or pos > 1) else ""))
        # Ensure row exists if it was hidden behind "Show N more sets"
        if not any(self.set_table.item(r, 0) and self.set_table.item(r, 0).data(Qt.ItemDataRole.UserRole) == sc
                   for r in range(self.set_table.rowCount())):
            self._fill_set_table(self.selected_set() or sc)
        else:
            self._update_row(sc, rebuild_actions=True)
        self._update_buttons()
        self._show_selected()
        self.busyChanged.emit(True)
        self._start_next()
        return True

    def cancel_set(self, code: str) -> None:
        """Cancel a set at ANY step: waiting, downloading, or calculating."""
        sc = code.upper()
        if sc == self.downloading:
            self.dl_task.cancel()
        elif sc == self.running:
            self.task.cancel()
        elif sc in self.queued():
            self.remove_from_queue(sc)

    def remove_from_queue(self, code: str) -> None:
        sc = code.upper()
        before = len(self.queue)
        self.queue = [(c, o) for c, o in self.queue if c != sc]
        self._pending_steps.pop(sc, None)
        if len(self.queue) != before:
            self.logMessage.emit(f"Removed {sc} from the queue")
            self._update_more_sets_button()
            self._fill_set_table(self.selected_set())
            self._update_buttons()
            self._show_selected()
            if not self.busy:
                self.busyChanged.emit(False)

    def cancel_running(self) -> None:
        if self.downloading is not None:
            self.dl_task.cancel()
        elif self.running is not None:
            self.task.cancel()

    def cancel_all(self) -> None:
        gone = self.queued()
        self.queue.clear()
        for c in gone:
            self._pending_steps.pop(c, None)
        self.dl_task.cancel()
        self.task.cancel()
        self._update_more_sets_button()
        self._fill_set_table(self.selected_set())
        self._update_buttons()
        if not self.running and not self.downloading:
            self.busyChanged.emit(self.busy)

    def set_pool_busy(self, code: str) -> None:
        """The Deck Builder is building on `code`: that set's update waits for it."""
        self.pool_busy_set = code or ""
        self._update_buttons()
        self._start_next()

    def _start_next(self) -> None:
        if self.running is not None or self.downloading is not None or not self.queue:
            return
        pick = next((i for i, (c, _o) in enumerate(self.queue) if c != self.pool_busy_set), None)
        if pick is None:
            self.progress.setVisible(False)
            self.progress_label.setText(f"Waiting for the Deck Builder to finish with {self.pool_busy_set}…")
            self._update_buttons()
            return
        sc, opts = self.queue.pop(pick)
        step = self._pending_steps.pop(sc, None)
        if step is not None:
            self._start_download_step(sc, opts, step)
        else:
            self._start_calc_step(sc, opts)

    # ------------------------------------------------------------------ Step A: download + scan/register
    def _start_download_step(self, sc: str, opts: dict, step: dict) -> None:
        self.downloading = sc
        self.run_frac = 0.0
        self._last_pct = -1
        self._dl_step = step
        self._dl_opts = opts
        todo_dl = [i for i in (step.get("items") or []) if getattr(i, "needs_download", True)]
        self._dl_total_files = len(todo_dl)
        self._dl_stage_text = (
            fmt_dl_step("", self._dl_total_files) if self._dl_total_files
            else ("Reading files…" if step.get("need_scan") else "Preparing…")
        )
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.progress_label.setText(f"{sc}: {self._dl_stage_text}")
        self.logMessage.emit(f"=== Update {sc}: {self._dl_stage_text} ===")
        api, dd = self.api, self.data_dir()

        def job(progress, cancel):
            dl_items = list(step.get("items") or [])
            if not dl_items and step.get("fetch_remote"):
                fn_for = getattr(api, "dataset_files_for_set", None)
                if fn_for is not None:
                    dl_items = default_selected_items(fn_for(sc, dd) or [])
            rep = None
            if dl_items:
                fn_dl = getattr(api, "download_datasets", None)
                if fn_dl is None:
                    raise RuntimeError("Downloading 17Lands files is not available.")
                rep = fn_dl(dl_items, dd, progress=progress, cancel=cancel)
                if getattr(rep, "cancelled", False) or (cancel is not None and cancel.is_set()):
                    return dict(cancelled=True, failed=[], report=rep, **self._lists(api, dd))
                if getattr(rep, "failed", None):
                    return dict(cancelled=False, failed=list(rep.failed), report=rep, **self._lists(api, dd))
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            scan_rep = None
            if step.get("need_scan") or (step.get("was_unadded") and getattr(api, "scan_data_folders", None) is not None):
                fn_sf = getattr(api, "set_set_folder", None)
                tf = step.get("track_folder")
                if tf and fn_sf is not None:
                    default = Path(dd) / sc
                    if os.path.normcase(os.path.abspath(tf)) != os.path.normcase(os.path.abspath(default)):
                        fn_sf(sc, tf)
                fn_scan = getattr(api, "scan_data_folders", None)
                if fn_scan is not None:
                    if progress:
                        progress(0.5, f"Reading files for {sc}")
                    scan_rep = fn_scan(dd, track=[sc], progress=progress, cancel=cancel)
            return dict(cancelled=False, failed=[], report=rep, scan=scan_rep, **self._lists(api, dd))

        self.dl_task.run(job, label=f"update {sc}")
        self._update_row(sc, rebuild_actions=True)
        self._update_buttons()
        self._show_selected()
        self.busyChanged.emit(True)

    def _on_dl_progress(self, frac: float, msg: str) -> None:
        if not self.downloading:
            return
        self.run_frac = max(0.0, min(1.0, frac))
        self.progress.setValue(int(self.run_frac * 1000))
        if msg and ("Downloading" in msg or _DL_COUNT_RE.search(msg)):
            self._dl_stage_text = fmt_dl_step(msg, self._dl_total_files)
            if self._dl_total_files == 0:
                m = _DL_COUNT_RE.search(msg)
                if m:
                    self._dl_total_files = int(m.group(2))
        elif msg:
            self._dl_stage_text = msg
        self.progress_label.setText(f"{self.downloading}: {self._dl_stage_text}")
        self._update_row(self.downloading, rebuild_actions=False)
        pct = int(self.run_frac * 100)
        if pct != self._last_pct:
            self._last_pct = pct
            self.queue_strip.set_items((self.downloading, pct), self.queued())
            if self.selected_set() == self.downloading:
                self.panel.set_status_pill(self.state_of(self.downloading)["text"], "accent")

    def _consume_report_items(self, sc: str, rep: object) -> None:
        if rep is None:
            return
        done_names = {Path(p).name for p in (getattr(rep, "downloaded", None) or [])}
        reg_paths = {
            os.path.normcase(os.path.abspath(f.path))
            for f in (getattr(rep, "registered", None) or [])
            if getattr(f, "path", "")
        }
        done_urls: set[str] = set()
        for store in (self.remote_items, self._untracked_items):
            lst = store.get(sc)
            if not lst:
                continue
            kept = []
            for it in lst:
                matched = (it.name in done_names) or (
                    getattr(it, "status", "") == "unregistered"
                    and getattr(it, "local_path", "")
                    and os.path.normcase(os.path.abspath(it.local_path)) in reg_paths
                )
                if matched:
                    done_urls.add(it.url)
                else:
                    kept.append(it)
            if kept:
                store[sc] = kept
            else:
                store.pop(sc, None)
        if done_urls or done_names:
            self.remoteItemsConsumed.emit(sorted(done_urls), sorted(done_names))

    def _on_dl_result(self, res: object) -> None:
        sc = self.downloading or ""
        if not isinstance(res, dict) or not sc:
            return
        rep = res.get("report")
        self._consume_report_items(sc, rep)
        self._apply_lists(res)

        if res.get("cancelled"):
            self.progress.setVisible(False)
            self.progress_label.setText(f"{sc}: cancelled")
            self.logMessage.emit(f"{sc}: cancelled (completed downloads stay on disk).")
            self.statusMessage.emit(f"{sc}: cancelled")
            return

        fails = res.get("failed") or []
        if fails:
            first_name, first_err = fails[0]
            short = f"Download failed ({first_name}: {first_err})"
            details = "\n".join(f"{name}: {err}" for name, err in fails)
            self.failed[sc] = (short, details)
            self.progress.setVisible(False)
            self.progress_label.setText(f"{sc}: failed — {short}")
            self.logMessage.emit(f"Download failed for {sc}: {details}")
            self.errorOccurred.emit(f"Updating {sc} failed: {short}", details)
            return

        st = self.status_for(sc)
        if st is None:
            msg = f"No 17Lands files found for {sc}"
            det = f"No 17Lands files for {sc} were found. Dataset files are called game_data_public.{sc}.<event>.csv.gz."
            self.failed[sc] = (msg, det)
            self.progress.setVisible(False)
            self.errorOccurred.emit(msg, "")
            return

        can_calc = any(f.kind == "game" for f in st.files) or pick_only(st)
        if can_calc and (st.stale or not st.has_model or (self._dl_step or {}).get("force_calc")):
            opts = self._dl_opts or self._options(sc)
            self.queue.insert(0, (sc, opts))  # continue straight into Calculating next
        else:
            self.progress.setValue(1000)
            self.progress.setVisible(False)
            self.statusMessage.emit(f"{sc} is ready" if st.has_model else f"{sc} added")

    def _on_dl_error(self, tb: str) -> None:
        sc = self.downloading or "?"
        short = short_error(tb)
        self.failed[sc] = (short, tb)
        self.progress.setVisible(False)
        self.progress_label.setText(f"{sc}: failed — {short}")
        self.errorOccurred.emit(f"Updating {sc} failed: {short}", tb)

    def _on_dl_cancelled(self) -> None:
        sc = self.downloading or ""
        self.progress.setValue(0)
        self.progress.setVisible(False)
        self.progress_label.setText(f"{sc}: cancelled".strip(": "))
        self.logMessage.emit(f"{sc}: cancelled by user.")

    def _on_dl_ended(self) -> None:
        done = self.downloading
        self.downloading = None
        self.run_frac = 0.0
        self._dl_step = None
        self._dl_opts = None
        self._dl_total_files = 0
        self._dl_stage_text = ""
        if is_closing():
            return
        if done:
            self._update_more_sets_button()
            self._fill_set_table(self.selected_set())
            self._update_buttons()
            self._show_selected()
        if self.queue:
            self._start_next()
            return
        self.refresh()
        self.busyChanged.emit(self.busy)

    # ------------------------------------------------------------------ Step B: calculate (isolated calcproc)
    def _start_calc_step(self, sc: str, o: dict) -> None:
        self.running, self.run_frac = sc, 0.0
        self._last_pct = -1
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.progress_label.setText(f"{sc}: Calculating…")
        self.logMessage.emit(
            f"=== Calculate {sc}: {o['n_jobs']} worker(s), {o['n_boot']} bootstrap replicates, "
            f"Scryfall {'on' if o['fetch_scryfall'] else 'off'}, "
            + (
                "quick calculation (recency weighting, card-attribute prior, mana simulator v2 and extra draft events skipped), "
                if o.get("quick")
                else f"recency weighting {o['recency']}, card-attribute prior {o['attributes']}, "
                f"mana simulator {o['manasim']}, extra draft events {o['extra_draft']}, "
            )
            + f"castability {o['castability']}, opponent matchups {o['matchups']}"
            + (", draft models on" if o.get("draft_formats") else "")
            + " ==="
        )
        api, dd = self.api, self.data_dir()
        calc = getattr(api, "calculate_set_isolated", None) or api.calculate_set

        def job(progress, cancel):
            st = calc(sc, progress=progress, cancel=cancel, **o)
            return {"status": st, **self._lists(api, dd)}

        self.task.run(job, label=f"calculate {sc}")
        self._update_row(sc, rebuild_actions=True)
        self._update_buttons()
        self._show_selected()
        self.calcSetChanged.emit(sc)
        self.busyChanged.emit(True)

    def _on_progress(self, frac: float, msg: str) -> None:
        self.run_frac = max(0.0, min(1.0, frac))
        self.progress.setValue(int(self.run_frac * 1000))
        if self.running:
            self.progress_label.setText(f"{self.running}: Calculating — {msg}" if msg else f"{self.running}: Calculating")
            self._update_row(self.running, rebuild_actions=False)
            pct = int(self.run_frac * 100)
            if pct != self._last_pct:
                self._last_pct = pct
                self.queue_strip.set_items((self.running, pct), self.queued())
                if self.selected_set() == self.running:
                    self.panel.set_status_pill(self.state_of(self.running)["text"], "accent")

    def _on_calc_result(self, res: object) -> None:
        st = res["status"]  # type: ignore[index]
        self.progress.setValue(1000)
        self.progress.setVisible(False)
        self.progress_label.setText(f"Done: {st.set_code} is ready")
        self.statusMessage.emit(f"{st.set_code} is ready")
        for w in st.warnings:
            self.logMessage.emit(f"WARNING {w}")
        if getattr(st, "held_back", ""):
            self.logMessage.emit(f"NOTE {st.held_back}")
        self.failed.pop(st.set_code, None)
        self.overviews.pop(st.set_code, None)
        self._apply_lists(res)  # type: ignore[arg-type]
        self.setCalculated.emit(st.set_code)

    def _on_calc_error(self, tb: str) -> None:
        sc = self.running or "?"
        short = short_error(tb)
        self.failed[sc] = (short, tb)
        self.progress.setVisible(False)
        self.progress_label.setText(f"{sc}: failed — {short}")
        self.errorOccurred.emit(f"Calculating {sc} failed: {short}", tb)

    def _on_calc_cancelled(self) -> None:
        self.progress.setValue(0)
        self.progress.setVisible(False)
        self.progress_label.setText(f"{self.running or ''}: cancelled".strip(": "))
        self.logMessage.emit("Cancelled by user.")

    def _on_calc_ended(self) -> None:
        done, self.running = self.running, None
        self.run_frac = 0.0
        if not self.queue:
            self.progress.setVisible(False)
        if is_closing():
            return
        if done:
            self._fill_set_table(self.selected_set())
        self.refresh()
        self._update_buttons()
        self._show_selected()
        self.calcSetChanged.emit("")
        if self.queue:
            self._start_next()
            return
        if self._rescan_after_calc:
            self._rescan_after_calc = False
            self.rescan()
        self.busyChanged.emit(self.busy)

    # ------------------------------------------------------------------ adding / removing sets, custom folder, drag & drop
    def track_set(self, code: str, folder: str | None = None) -> None:
        """Register a set's files from its folder (without auto-calculating unless invoked via update_set)."""
        api, dd, code = self.api, self.data_dir(), code.upper()
        set_folder = getattr(api, "set_set_folder", None)
        scan = getattr(api, "scan_data_folders", None)

        def job(progress, cancel):
            if folder and set_folder is not None:
                set_folder(code, folder)
            rep = scan(dd, track=[code], progress=progress, cancel=cancel) if scan is not None else None
            return dict(report=rep, **self._lists(api, dd))
        self.logMessage.emit(f"Adding {code}" + (f" from {folder}" if folder else ""))
        self._io(f"track {code}", job, lambda res, c=code: self._on_tracked(c, res), f"add set {code}")

    def _on_tracked(self, code: str, res: dict) -> None:
        rep = res.get("report")
        added = [f for f in (rep.added if rep else []) if (f.set_code or "").upper() == code]
        if added:
            self.logMessage.emit(f"{code}: {len(added)} file(s) registered; press Update to build its model")
            self.statusMessage.emit(f"{code} added ({len(added)} files)")
        else:
            self.logMessage.emit(f"{code}: no 17Lands files found")
            self.errorOccurred.emit(
                f"No 17Lands files for {code} were found in that folder. Dataset files are called "
                f"game_data_public.{code}.<event>.csv.gz.",
                "",
            )
        self._saved_set = code
        self._apply_lists(res)
        self.rescan_timer.stop()

    def _confirm_remove(self, code: str, st: SetStatus) -> bool:
        model = " its model," if st.has_model else ""
        text = (
            f"Remove {code} from the app?\n\n"
            f"Deleted from the app:{model} its processed data and its file list.\n"
            f"Kept on disk: your 17Lands files"
            + (f" in {st.folder}" if st.folder else "")
            + " are not touched, and you can add this set again later"
            + (" (it will rebuild its model)." if st.has_model else ".")
        )
        return (
            QMessageBox.question(
                self,
                "Remove set",
                text,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            == QMessageBox.StandardButton.Yes
        )

    def remove_set(self) -> None:
        sc = self.selected_set()
        st = self.status_for(sc)
        fn = getattr(self.api, "untrack_set", None)
        if st is None or fn is None or sc in self.active_sets() or not self._confirm_remove(sc, st):
            return
        api, dd = self.api, self.data_dir()

        def job(progress, cancel):
            fn(sc)
            return self._lists(api, dd)
        self.logMessage.emit(f"Removed {sc} from the app")
        self._io(f"untrack {sc}", job, lambda res, c=sc: self._on_removed(c, res), f"remove {sc}")

    stop_tracking = remove_set

    def _on_removed(self, code: str, res: dict) -> None:
        self.overviews.pop(code, None)
        self.failed.pop(code, None)
        self.statusMessage.emit(f"{code} removed")
        self._apply_lists(res)

    def _choose_selected_set_folder(self) -> None:
        sc = self.selected_set()
        if sc:
            self.choose_set_folder(sc)

    def choose_set_folder(self, code: str) -> None:
        d = QFileDialog.getExistingDirectory(self, f"Folder with the 17Lands files of {code}", self.data_dir())
        if d:
            self.track_set(code, d)

    def add_paths(self, paths: list[str]) -> None:
        """Dropped on the window. A folder becomes the set's folder (nothing is copied); files are registered."""
        paths = [os.path.normpath(str(p)) for p in paths]
        self.logMessage.emit(f"Reading {len(paths)} dropped path(s)…")
        self.statusMessage.emit("Reading dropped files…")
        dirs = [p for p in paths if Path(p).is_dir()]
        files = [p for p in paths if p not in dirs]
        api, dd = self.api, self.data_dir()

        def job(progress, cancel):
            added, folders_set = [], []
            codes_fn = getattr(api, "folder_set_codes", None)
            for d in dirs:
                codes = codes_fn(d) if codes_fn is not None else {}
                if len(codes) == 1:
                    code = next(iter(codes))
                    default = Path(dd) / code
                    if os.path.normcase(os.path.abspath(d)) != os.path.normcase(os.path.abspath(default)):
                        api.set_set_folder(code, d)
                    rep = api.scan_data_folders(dd, track=[code], progress=progress, cancel=cancel)
                    added += list(rep.added)
                    folders_set.append((code, d))
                else:
                    files.append(d)
            if files:
                added += list(api.add_files(files))
            return dict(added=added, folders_set=folders_set, **self._lists(api, dd))
        self._io("drop", job, self._on_dropped, "register dropped files")

    def _on_dropped(self, res: dict) -> None:
        added = res.get("added") or []
        for code, d in res.get("folders_set") or []:
            self.logMessage.emit(f"{code} is now read from {d}")
            self._saved_set = code
        if added:
            self.logMessage.emit(f"Added {len(added)} file(s): " + ", ".join(sorted({f"{f.set_code or '?'} {f.kind}" for f in added})))
        self._apply_lists(res)

    # ------------------------------------------------------------------ report & shutdown
    def open_report(self) -> None:
        sc = self.selected_set()
        if not sc:
            return
        try:
            p = self.api.report_path(sc)
        except Exception as exc:  # noqa: BLE001
            import traceback
            self.errorOccurred.emit(f"Could not locate the report: {exc}", traceback.format_exc())
            return
        if not p or not Path(p).exists():
            self.reportMissing.emit(sc)
            self.logMessage.emit(f"No report for {sc} yet – update the set first.")
            self.errorOccurred.emit(f"No report for {sc} yet. Update the set first.", "")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def wait(self, ms: int = 8000) -> None:
        """Stop everything (empties the queue, cancels active steps) and wait for the threads."""
        self.queue.clear()
        self._pending_steps.clear()
        self.rescan_timer.stop()
        self.dl_task.wait(ms)
        self.task.wait(ms)
        self.io_task.wait(ms)
        self.ov_task.wait(ms)
