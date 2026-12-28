"""Limited Lab (package sealed_lab) GUI entry point."""
from __future__ import annotations

import os
import sys
from typing import Any

from PySide6.QtCore import QFileSystemWatcher, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent, QPalette
from PySide6.QtWidgets import (QApplication, QButtonGroup, QHBoxLayout, QLabel, QMessageBox, QMainWindow, QTabWidget, QToolButton,
                               QVBoxLayout, QWidget)

from sealed_lab.attribution import CREDIT_TEXT, credit_html

from . import helptext as H
from .datasets_ui import DatasetPanel
from .deck_search_tab import DeckSearchTab
from .draft_assistant_tab import DraftAssistantTab
from .format_explorer import FormatExplorerTab
from .my_events_tab import MyEventsTab
from .page_preparer import PagePreparer
from .pool_tab import PoolTab
from .report_tab import ReportTab
from .sets_tab import SetsTab
from .update_ui import UpdateController
from .workers import TaskController, set_closing
from .widgets import (KEY_THEME, ElidedStatusBar, SetCombo, apply_theme, is_dark, new_settings, show_message, contrast_icon,
                      theme_mode)


def load_backend() -> Any:
    """Fake backend when SEALED_LAB_FAKE_API=1, else the real sealed_lab.api (imported lazily)."""
    if os.environ.get("SEALED_LAB_FAKE_API", "").strip().lower() in ("1", "true", "yes"):
        from . import fake_api as api
    else:
        from sealed_lab import api  # type: ignore[no-redef]
    return api


RECHECK_MS = 6 * 60 * 60 * 1000      # periodic 17lands re-check while the app is open


class _CreditLabel(QLabel):
    """The 17Lands credit at the top right of the window: switches to a shorter wording (still naming 17Lands with links) whenever room
    gets tight, so the credit never widens the window or crowds the bar it sits in."""

    def __init__(self, text: str, bar: QWidget | None = None, compact: str | None = None):
        super().__init__(text)
        self._bar = bar
        self._full = text
        self._compact = compact or text

    def _text_width(self, html: str) -> int:
        from PySide6.QtGui import QTextDocument

        doc = QTextDocument()
        doc.setDefaultFont(self.font())
        doc.setDocumentMargin(0)
        doc.setHtml(html)
        m = self.contentsMargins()
        return int(doc.idealWidth()) + m.left() + m.right() + 4

    def _available_room(self) -> int | None:
        from PySide6.QtGui import QFontMetrics
        from PySide6.QtWidgets import QMenuBar

        host = self.parentWidget()
        if isinstance(host, QTabWidget) and host.isVisible():
            left = host.cornerWidget(Qt.Corner.TopLeftCorner)
            bar_w = self._bar.sizeHint().width() if self._bar is not None else 0
            return host.width() - (left.sizeHint().width() if left is not None else 0) - bar_w
        if host is not None and isinstance(host.parentWidget(), QMenuBar):
            mb = host.parentWidget()
            if mb.isVisible():
                sibling_w = sum(
                    w.sizeHint().width()
                    for w in host.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly)
                    if w is not self and not w.isHidden()
                )
                fm = QFontMetrics(mb.font())
                menus_w = sum(fm.horizontalAdvance(a.text().replace("&", "")) + 24 for a in mb.actions() if a.isVisible())
                return mb.width() - menus_w - sibling_w - 24
        return None

    def sizeHint(self) -> QSize:
        w = self._text_width(self._full)
        room = self._available_room()
        if room is not None and room < w:
            w = self._text_width(self._compact)
        h = super().sizeHint().height()
        if self._bar is not None:
            h = max(h, self._bar.sizeHint().height())
        return QSize(w, h)

    def minimumSizeHint(self) -> QSize:
        h = super().minimumSizeHint().height()
        if self._bar is not None:
            h = max(h, self._bar.sizeHint().height())
        return QSize(self._text_width(self._compact), h)

    def resizeEvent(self, event) -> None:
        want = self._full if event.size().width() >= self._text_width(self._full) else self._compact
        if self.text() != want:
            self.setText(want)
        super().resizeEvent(event)


MODES = ("sealed", "draft")        # the window's Sealed | Draft switch
BOS = ("bo1", "bo3")               # the window's Best of 1 | Best of 3 switch


class _BoSwitch(QWidget):
    """Compact Best of 1 | Best of 3 toggle, styled like the Sealed | Draft switch."""
    changed = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("boSwitch")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons: dict[str, QToolButton] = {}
        for i, (key, label, tip) in enumerate((
            ("bo1", "Bo1", "Best of 1 (one game per match)"),
            ("bo3", "Bo3", "Best of 3 (traditional, with sideboard)"),
        )):
            b = QToolButton()
            b.setText(label)
            b.setCheckable(True)
            b.setAutoRaise(False)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setObjectName("boBo1" if key == "bo1" else "boBo3")
            b.setProperty("segment", "left" if i == 0 else "right")
            b.setToolTip(tip)
            self.group.addButton(b)
            self.buttons[key] = b
            lay.addWidget(b)
            b.clicked.connect(lambda _c=False, k=key: self.changed.emit(k))
        self.buttons["bo1"].setChecked(True)

    def bo(self) -> str:
        return "bo3" if self.buttons["bo3"].isChecked() else "bo1"

    def set_bo(self, bo: str) -> None:
        self.buttons["bo3" if bo == "bo3" else "bo1"].setChecked(True)

    def set_missing_tips(self, gone: dict[str, str] | None) -> None:
        gone = dict(gone or {})
        base = {
            "bo1": "Best of 1 (one game per match)",
            "bo3": "Best of 3 (traditional, with sideboard)",
        }
        for key, b in self.buttons.items():
            b.setToolTip(f"{base[key]}\n\n{gone[key]}" if key in gone else base[key])


class _ChoiceBar(QWidget):
    """The shared Set picker and Bo1 | Bo3 toggle at the top right of the tab bar.  Shrinks the set dropdown before any tab gets a
    scroll arrow, keeping the 3-letter set code visible."""

    setChosen = Signal(str)
    boChanged = Signal(str)

    def __init__(self, api: Any, bar: QWidget):
        super().__init__()
        self._bar = bar
        self.setObjectName("choiceBar")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 0, 10, 3)
        lay.setSpacing(8)
        self.set_combo = SetCombo(api)
        self.set_combo.setObjectName("sharedSetCombo")
        self.set_combo.setMinimumContentsLength(6)
        self.set_combo.setMaximumWidth(220)
        self.set_combo.setToolTip("Shared set for Report, Draft Assistant, Format Discovery, Pool trainer, and Deck Search's starting set (newest first)")
        self.set_combo.activated.connect(self._on_set_activated)
        lay.addWidget(self.set_combo)
        self.bo_switch = _BoSwitch(self)
        self.bo_switch.changed.connect(self.boChanged)
        keep = self.bo_switch.sizePolicy()
        keep.setRetainSizeWhenHidden(True)                 # hidden on My Events: the set picker beside it stays where it is
        self.bo_switch.setSizePolicy(keep)
        lay.addWidget(self.bo_switch)

    def _on_set_activated(self, _index: int) -> None:
        code = str(self.set_combo.currentData() or "").strip().upper()
        if code:
            self.setChosen.emit(code)

    def _ideal_width(self) -> int:
        m = self.layout().contentsMargins()
        return m.left() + m.right() + self.layout().spacing() + self.set_combo.sizeHint().width() + self.bo_switch.sizeHint().width()

    def _compact_width(self) -> int:
        m = self.layout().contentsMargins()
        min_combo = min(self.set_combo.sizeHint().width(), 116)
        return m.left() + m.right() + self.layout().spacing() + min_combo + self.bo_switch.sizeHint().width()

    def sizeHint(self) -> QSize:
        w = self._ideal_width()
        host = self.parentWidget()
        if isinstance(host, QTabWidget) and host.isVisible():
            left = host.cornerWidget(Qt.Corner.TopLeftCorner)
            room = host.width() - (left.sizeHint().width() if left is not None else 0) - self._bar.sizeHint().width() - 4
            if room < w:
                w = max(self._compact_width(), room)
        h = max(super().sizeHint().height(), self._bar.sizeHint().height())
        return QSize(w, h)

    def minimumSizeHint(self) -> QSize:
        h = max(super().minimumSizeHint().height(), self._bar.sizeHint().height())
        return QSize(self._compact_width(), h)


class MainWindow(QMainWindow):
    modeChanged = Signal(str)          # "sealed" | "draft"
    setChanged = Signal(str)           # shared set code (e.g. "TST" or "")
    boChanged = Signal(str)            # "bo1" | "bo3"

    def __init__(self, api: Any | None = None, auto_refresh: bool = True, auto_check: bool | None = None,
                 check_delay_ms: int = 800, updater: Any | None = None):
        """`auto_check`: look for new 17lands data in the background after the window shows (default: with `auto_refresh`,
        unless env SEALED_LAB_NO_DATASET_CHECK is set).  `updater`: the module behind Help > Check for updates (tests pass a fake).
        The automatic update check (at start, then every few hours) runs only with `auto_refresh` (and not with env SEALED_LAB_NO_UPDATE_CHECK)."""
        super().__init__()
        set_closing(False)
        self.api = api if api is not None else load_backend()
        self.last_error: tuple[str, str] | None = None
        self._dialogs: list = []
        self._statuses: dict[str, Any] = {}
        self._modelled_codes: list[str] = []
        self._set_code: str = ""
        self._bo: str = ""
        self._mode: str = ""
        self._saved_set: str = ""
        self.setWindowTitle("Limited Lab")
        self.resize(1400, 900)
        self._restore_geometry()
        self.setAcceptDrops(True)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setObjectName("mainTabs")
        self.tabs.tabBar().setDrawBase(False)                # its base line stopped where the corner widget begins
        self.sets_tab = SetsTab(self.api)
        self.pool_tab = PoolTab(self.api)
        self.tabs.addTab(self.sets_tab, "Sets")
        self.report_tab = ReportTab(self.api)
        self.tabs.addTab(self.report_tab, "Report")          # the written summary first, then the analysis
        self.tabs.addTab(self.pool_tab, "Deck Builder")
        self.deck_search_tab = DeckSearchTab(self.api)
        self.draft_assistant_tab = DraftAssistantTab(self.api)
        self.tabs.insertTab(self.tabs.indexOf(self.pool_tab) + 1, self.draft_assistant_tab, "Draft Assistant")   # live pick, pick list, colors so far
        self.format_explorer_tab = FormatExplorerTab(self.api, self.deck_search_tab)
        fd_idx = self.tabs.addTab(self.format_explorer_tab, "Format Discovery")
        self.tabs.setTabToolTip(fd_idx, H.FORMAT_DISCOVERY_TIP)
        self.my_events_tab = MyEventsTab(self.api)
        self.tabs.addTab(self.my_events_tab, "My Events")          # your own Sealed and Draft events, from the Arena log
        for choice in (self.pool_tab.mode_choice, self.report_tab.mode_choice, self.format_explorer_tab.mode_choice):
            choice.chosen.connect(self.set_mode)                  # each tab's Sealed / Draft dropdown sets the shared choice
        self.choice_bar = _ChoiceBar(self.api, self.tabs.tabBar())
        self.set_combo = self.choice_bar.set_combo
        self.bo_switch = self.choice_bar.bo_switch
        self.choice_bar.setChosen.connect(self.set_set)
        self.choice_bar.boChanged.connect(self.set_bo)
        self.tabs.setCornerWidget(self.choice_bar, Qt.Corner.TopRightCorner)
        self.credit = _CreditLabel(credit_html(short=True), None, credit_html(short="compact"))        # 17Lands credit (CC BY 4.0 + their usage guidelines): always visible
        self.credit.setObjectName("dataCredit")
        self.credit.setTextFormat(Qt.TextFormat.RichText)
        self.credit.setOpenExternalLinks(True)
        self.credit.setToolTip(CREDIT_TEXT)
        self.credit.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.credit.setContentsMargins(8, 0, 6, 0)
        self.datasets = DatasetPanel(self.api)
        central = QWidget()
        cl = QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        cl.addWidget(self.datasets)
        cl.addWidget(self.tabs, 1)
        self.setCentralWidget(central)
        menu = self.menuBar().addMenu("&Data")
        self.check_action = menu.addAction("Check for new 17Lands data")
        self.check_action.triggered.connect(lambda: self.check_datasets(manual=True))
        self.folder_action = menu.addAction("17Lands data folder…")
        self.folder_action.triggered.connect(self.sets_tab.choose_folder)

        self._install_theme_menu()
        self.updates = UpdateController(self, updater)
        self.updates.install_menu(self.menuBar())

        self.setStatusBar(ElidedStatusBar())                 # a long message is elided, not cut off
        self._status = QLabel("")
        self.statusBar().addPermanentWidget(self._status)
        # the slow pages (Draft report, Format Discovery) of the sets in use are worked out ahead, in the background
        self.preparer = PagePreparer(self.api, self)
        self.preparer.statusChanged.connect(self._status.setText)
        backend = "fake backend" if getattr(self.api, "IS_FAKE", False) else ""
        if backend:
            self._status.setText(backend)

        for tab in (self.sets_tab, self.pool_tab, self.report_tab, self.draft_assistant_tab, self.deck_search_tab, self.my_events_tab):
            tab.errorOccurred.connect(self.show_error)
        self.pool_tab.logMessage.connect(self.sets_tab.logMessage)
        self.pool_tab.statusMessage.connect(lambda m: self.statusBar().showMessage(m, 12000))
        self.report_tab.logMessage.connect(self.sets_tab.logMessage)
        self.deck_search_tab.logMessage.connect(self.sets_tab.logMessage)
        self.draft_assistant_tab.logMessage.connect(self.sets_tab.logMessage)
        self.deck_search_tab.statusMessage.connect(lambda m: self.statusBar().showMessage(m, 12000))
        self.report_tab.statusMessage.connect(lambda m: self.statusBar().showMessage(m, 12000))
        self.draft_assistant_tab.statusMessage.connect(lambda m: self.statusBar().showMessage(m, 12000))
        self.datasets.logMessage.connect(self.sets_tab.logMessage)
        self.updates.logMessage.connect(self.sets_tab.logMessage)
        self.datasets.errorOccurred.connect(self.show_error)
        self.datasets.statusMessage.connect(lambda m: self.statusBar().showMessage(m, 12000))
        self.sets_tab.statusMessage.connect(lambda m: self.statusBar().showMessage(m, 12000))
        self.datasets.filesRegistered.connect(self.sets_tab.refresh)
        self.datasets.set_delegated_update(True)
        self.datasets.checkCompleted.connect(self.sets_tab.set_remote_items)
        self.datasets.updateRequested.connect(self.sets_tab.update_from_items)
        self.sets_tab.remoteItemsConsumed.connect(self.datasets.consume_items)
        self.sets_tab.setsChanged.connect(self._on_sets_changed)
        self.pool_tab.modeRequested.connect(self.set_mode)
        self.pool_tab.boRequested.connect(self.set_bo)
        self.pool_tab.arenaEventLoaded.connect(self._on_arena_event)
        self.report_tab.boRequested.connect(self.set_bo)
        self.report_tab.setRequested.connect(lambda c: self.set_set(c, save=True))
        self.draft_assistant_tab.boRequested.connect(self.set_bo)
        self.draft_assistant_tab.setRequested.connect(lambda c: self.set_set(c, save=True))
        self.draft_assistant_tab.arenaDraftDetected.connect(self._on_arena_event)
        self.pool_tab.archetypeRequested.connect(self.show_archetype)
        self.report_tab.profileRequested.connect(self.show_discovery_profile)
        self.pool_tab.similarPoolsRequested.connect(self.show_similar_pools)
        self.pool_tab.openEventRequested.connect(self.open_event_in_builder)
        self.my_events_tab.eventsLoaded.connect(self.pool_tab.set_recent_events)
        self.pool_tab.poolChanged.connect(self.report_tab.set_pool)            # the Report tab shows what applies to the pool (a section and marks)
        self.pool_tab.poolChanged.connect(self.deck_search_tab.set_current_pool)
        self.pool_tab.bestDeckChanged.connect(self.report_tab.set_best_deck)
        self.deck_search_tab.openInBuilderRequested.connect(self.show_in_builder)
        self.my_events_tab.logMessage.connect(self.sets_tab.logMessage)
        self.my_events_tab.statusMessage.connect(lambda m: self.statusBar().showMessage(m, 12000))
        self.my_events_tab.openInBuilderRequested.connect(self.open_event_in_builder)
        self.draft_assistant_tab.openInBuilderRequested.connect(self.open_draft_in_builder)
        # per-set locking: a calculation blocks only its own set elsewhere (Pool tab builds, dataset downloads); a build of a
        # set holds back that set's calculation in the queue
        self.sets_tab.calcSetChanged.connect(self._on_calc_set)
        self.sets_tab.setCalculated.connect(self.preparer.set_calculated)
        for page in (self.report_tab, self.format_explorer_tab):
            for t in page.findChildren(TaskController):
                self.preparer.follow(t)
        self.pool_tab.busySetChanged.connect(self.sets_tab.set_pool_busy)
        # one data folder, shared by the Sets tab and the "new data" panel
        self.sets_tab.dataDirChanged.connect(lambda d: self.datasets.set_data_dir(d, notify=False))
        self.datasets.dataDirChanged.connect(lambda d: self.sets_tab.set_data_dir(d, notify=False))
        self.sets_tab.downloadRequested.connect(self._show_downloads)

        s = new_settings()
        saved_mode = str(s.value("mode", "sealed") or "sealed")
        saved_bo = str(s.value("bo", "bo1") or "bo1")
        saved_set = str(
            s.value("set_code", "")
            or s.value("report/set", "")
            or s.value("formatexplorer/set", "")
            or s.value("draft_assistant/set", "")
            or ""
        ).strip().upper()
        if saved_set == "ALL":
            saved_set = ""
        self._saved_set = saved_set
        self.set_shared_choice(
            mode=saved_mode if saved_mode in MODES else "sealed",
            bo=saved_bo if saved_bo in BOS else "bo1",
            save=False,
        )
        try:
            self.tabs.setCurrentIndex(min(int(s.value("tab", 0)), self.tabs.count() - 1))      # (an older version had one more tab)
        except (TypeError, ValueError):
            pass
        self.tabs.currentChanged.connect(lambda i: new_settings().setValue("tab", i))
        self.tabs.currentChanged.connect(lambda _i: self._sync_bo_visible())
        self._sync_bo_visible()

        if auto_refresh:
            QTimer.singleShot(0, self.sets_tab.start)
            app = QApplication.instance()
            if app is not None:
                app.applicationStateChanged.connect(self._on_app_state)
        if auto_refresh and not os.environ.get("SEALED_LAB_NO_UPDATE_CHECK"):
            self.updates.start_auto_checks()           # at start and every few hours; a new release opens the update prompt
        if auto_check is None:
            auto_check = auto_refresh and not os.environ.get("SEALED_LAB_NO_DATASET_CHECK")
        if auto_check:
            QTimer.singleShot(check_delay_ms, lambda: self.check_datasets(manual=False))
            self._recheck_timer = QTimer(self)                  # keep looking while the app stays open
            self._recheck_timer.setInterval(RECHECK_MS)
            self._recheck_timer.timeout.connect(lambda: self.check_datasets(manual=False))
            self._recheck_timer.start()

    # ------------------------------------------------------------------ day / night
    def _install_theme_menu(self) -> None:
        """View > Theme, and the 17Lands credit + day / night button at the right end of the menu bar."""
        menu = self.menuBar().addMenu("&View").addMenu("Theme")
        self.theme_group = QActionGroup(self)
        self.theme_actions: dict[str, QAction] = {}
        for key, label in (("light", "Day"), ("dark", "Night"), ("auto", "Same as the system")):
            a = menu.addAction(label)
            a.setCheckable(True)
            self.theme_group.addAction(a)
            self.theme_actions[key] = a
            a.triggered.connect(lambda _c=False, k=key: self.set_theme(k))
        self.theme_btn = QToolButton()
        self.theme_btn.setObjectName("themeSwitch")
        self.theme_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.theme_btn.clicked.connect(lambda: self.set_theme("light" if is_dark() else "dark"))
        self.theme_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)       # one plain symbol, the same in both looks
        ic = self.menuBar().fontMetrics().height()
        self.theme_btn.setIconSize(QSize(ic, ic))
        self._menu_corner = QWidget()
        self._menu_corner.setObjectName("menuRightCorner")
        mcl = QHBoxLayout(self._menu_corner)
        mcl.setContentsMargins(0, 0, 0, 0)
        mcl.setSpacing(6)
        mcl.addWidget(self.credit)
        mcl.addWidget(self.theme_btn)
        self.menuBar().setCornerWidget(self._menu_corner, Qt.Corner.TopRightCorner)
        self._sync_theme()

    def set_theme(self, mode: str) -> None:
        """Change the look now and keep it for the next start."""
        new_settings().setValue(KEY_THEME, mode)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            apply_theme(QApplication.instance(), mode)
        finally:
            QApplication.restoreOverrideCursor()
        self._sync_theme()

    def _sync_theme(self) -> None:
        self.theme_actions[theme_mode()].setChecked(True)
        dark = is_dark()
        self.theme_btn.setIcon(contrast_icon(QApplication.palette().color(QPalette.ColorRole.WindowText)))
        self.theme_btn.setToolTip(f"Switch to {'light (day)' if dark else 'dark (night)'} colors. More choices: View > Theme")
        self.theme_btn.setAccessibleName("Light or dark colors")

    def _on_theme_changed(self) -> None:
        if hasattr(self, "theme_btn"):
            self._sync_theme()                             # the system changed its look

    # ------------------------------------------------------------------ shared set, mode, Bo
    def mode(self) -> str:
        return self._mode

    def set_code(self) -> str:
        return self._set_code

    def bo(self) -> str:
        return self._bo

    def set_mode(self, mode: str, save: bool = True) -> None:
        """Switch the window between Sealed and Draft."""
        self.set_shared_choice(mode=mode if mode in MODES else "sealed", save=save)

    def set_set(self, code: str, save: bool = True) -> None:
        """Switch the shared set across following tabs."""
        sc = (code or "").strip().upper()
        if not sc or (self._modelled_codes and sc not in self._modelled_codes):
            return
        self.set_shared_choice(set_code=sc, save=save)

    def select_set(self, code: str, save: bool = True) -> None:
        """Alias for `set_set`."""
        self.set_set(code, save=save)

    def set_bo(self, bo: str, save: bool = True) -> None:
        """Switch the shared Best of 1 | Best of 3 format across following tabs."""
        self.set_shared_choice(bo=bo if bo in BOS else "bo1", save=save)

    def _sync_bo_visible(self) -> None:
        """Bo1 | Bo3 has no meaning in My Events (it lists every event of yours): hidden there."""
        self.bo_switch.setVisible(self.tabs.currentWidget() is not self.my_events_tab)

    def _sync_bo_tooltips(self) -> None:
        st = self._statuses.get(self._set_code)
        gone = dict(getattr(st, "no_sealed", None) or {}) if st is not None else {}
        self.bo_switch.set_missing_tips(gone)

    def _propagate_shared(self, *, set_changed: bool = False, mode_changed: bool = False, bo_changed: bool = False) -> None:
        sc, mode, bo = self._set_code, self._mode or "sealed", self._bo or "bo1"
        if mode_changed:
            self.pool_tab.set_mode(mode)
            self.report_tab.set_mode(mode)
        if set_changed or bo_changed:
            self.pool_tab.set_shared_choice(sc, bo)
            self.report_tab.set_shared_choice(sc, bo)
            self.draft_assistant_tab.set_shared_choice(sc, bo)
        if set_changed or mode_changed or bo_changed:
            self.format_explorer_tab.set_shared_choice(sc, mode, bo)
        if set_changed and sc:
            self.deck_search_tab.set_shared_set(sc)
            self.preparer.set_chosen(sc)
        self._sync_bo_tooltips()

    def set_shared_choice(self, set_code: str | None = None, mode: str | None = None, bo: str | None = None, *,
                          save: bool = True) -> None:
        """Update any subset of the shared (set_code, mode, bo) cleanly, persist them, and notify following tabs."""
        new_mode = self._mode or "sealed"
        if mode is not None:
            new_mode = mode if mode in MODES else "sealed"
        new_bo = self._bo or "bo1"
        if bo is not None:
            new_bo = bo if bo in BOS else "bo1"
        new_sc = self._set_code
        if set_code is not None:
            cand = str(set_code).strip().upper()
            if cand and (not self._modelled_codes or cand in self._modelled_codes):
                new_sc = cand

        mode_changed = new_mode != self._mode
        bo_changed = new_bo != self._bo
        set_changed = new_sc != self._set_code

        for choice in (self.pool_tab.mode_choice, self.report_tab.mode_choice, self.format_explorer_tab.mode_choice):
            choice.set_mode(new_mode)
        self.bo_switch.set_bo(new_bo)
        if new_sc:
            ix = self.set_combo.findData(new_sc)
            if ix >= 0 and self.set_combo.currentIndex() != ix:
                self.set_combo.blockSignals(True)
                self.set_combo.setCurrentIndex(ix)
                self.set_combo.blockSignals(False)
                self.set_combo._sync()

        if save:
            s = new_settings()
            if mode is not None:
                s.setValue("mode", new_mode)
            if bo is not None:
                s.setValue("bo", new_bo)
            if set_code is not None and new_sc:
                s.setValue("set_code", new_sc)

        if not (mode_changed or bo_changed or set_changed):
            return

        self._mode = new_mode
        self._bo = new_bo
        self._set_code = new_sc
        if new_sc:
            self._saved_set = new_sc

        self._propagate_shared(set_changed=set_changed, mode_changed=mode_changed, bo_changed=bo_changed)
        if mode_changed:
            self.modeChanged.emit(new_mode)
        if set_changed:
            self.setChanged.emit(new_sc)
        if bo_changed:
            self.boChanged.emit(new_bo)

    def _on_sets_changed(self, statuses: list) -> None:
        """Sets-tab list updated: refresh every tab first, then update the shared set dropdown (newest first) without
        jumping away from the current set while another set calculates."""
        self._statuses = {st.set_code: st for st in statuses}
        self._modelled_codes = [
            st.set_code for st in statuses
            if getattr(st, "has_model", False) or ReportTab._is_pick_only(st)
        ]

        self.pool_tab.refresh_sets(statuses)
        self.report_tab.refresh_sets(statuses)
        self.deck_search_tab.refresh_sets(statuses)
        self.format_explorer_tab.refresh_sets(statuses)
        self.draft_assistant_tab.refresh_sets(statuses)

        # Keep the current shared set if it is still available; otherwise restore saved set or pick newest.
        if self._set_code and self._set_code in self._modelled_codes:
            want = self._set_code
        elif self._saved_set and self._saved_set in self._modelled_codes:
            want = self._saved_set
        elif self._modelled_codes:
            want = self._modelled_codes[0]
        else:
            want = ""

        self.set_combo.set_codes(self._modelled_codes, keep=want, default_index=0 if self._modelled_codes else None)
        self.set_combo.setEnabled(bool(self._modelled_codes))

        prev = self._set_code
        self._set_code = want
        self._propagate_shared(set_changed=(want != prev or bool(want)), mode_changed=False, bo_changed=True)
        if want != prev:
            self.setChanged.emit(want)

    def _on_arena_event(self, code: str, mode: str, bo: str) -> None:
        """An Arena event was read (live draft or My Events / Arena Sealed import): set shared set, mode and Bo from it.
        Never change the shared choice while a calculation for another set runs in the Sets tab."""
        sc = (code or "").strip().upper()
        running = (self.sets_tab.running or "").strip().upper()
        if running and (not sc or running != sc):
            return
        target_sc = sc if (sc and sc in self._modelled_codes) else None
        self.set_shared_choice(
            set_code=target_sc,
            mode=mode if mode in MODES else None,
            bo=bo if bo in BOS else None,
            save=True,
        )

    # ------------------------------------------------------------------ new 17lands data
    def check_datasets(self, manual: bool = True) -> None:
        """Look for new / updated 17lands files (background; the panel at the top appears only if there is something)."""
        from .workers import is_closing

        if is_closing():
            return
        if not manual and (self.sets_tab.downloading or self.sets_tab.running):
            return
        try:
            self.datasets.run_check(force=manual, manual=manual)
        except RuntimeError:
            return

    # ------------------------------------------------------------------ locking, data folder
    def _on_calc_set(self, code: str) -> None:
        """The set being calculated changed: only that set is locked in the other places."""
        sets = {code} if code else set()
        self.pool_tab.set_calculating(sets)
        self.report_tab.set_calculating(sets)
        self.deck_search_tab.set_calculating(sets)
        self.format_explorer_tab.set_calculating(sets)
        self.draft_assistant_tab.set_calculating(sets)
        self.datasets.set_locked_sets(sets)
        self.preparer.set_calculating(bool(code))

    def show_archetype(self, code: str, fmt: str, pair: str) -> None:
        """The Deck Builder's "See in Report" link: Report tab, that set and format, that color pair's block."""
        sc = (code or "").strip().upper()
        self.set_shared_choice(
            set_code=sc if sc in self._modelled_codes else None,
            mode="sealed",
            bo=fmt if fmt in BOS else None,
            save=True,
        )
        self.tabs.setCurrentWidget(self.report_tab)
        self.report_tab.show_pair(code, fmt, pair)

    def show_discovery_profile(self, code: str, fmt: str, key: str) -> None:
        """The Report's archetype link: Format Discovery, that set and format, that archetype's profile."""
        sc = (code or "").strip().upper()
        self.set_shared_choice(
            set_code=sc if sc in self._modelled_codes else None,
            mode="draft" if fmt == "draft" else "sealed",
            bo=fmt if fmt in BOS else None,
            save=True,
        )
        self.tabs.setCurrentWidget(self.format_explorer_tab)
        self.format_explorer_tab.discovery_ctrl.set_choice(code, fmt)
        self.format_explorer_tab.show_archetype(key)

    def show_deck_search_tab(self) -> None:
        """The Format Explorer tab, on its Deck Search page."""
        self.tabs.setCurrentWidget(self.format_explorer_tab)
        self.format_explorer_tab.show_deck_search()

    def show_similar_pools(self, code: str, pool: dict) -> None:
        """Pool trainer's "Find similar pools" button: switch to Deck Search in Similar pools mode for that pool."""
        self.show_deck_search_tab()
        self.deck_search_tab.open_similar_for_pool(code, pool)

    def open_live_pick(self) -> None:
        """The Deck Builder's "Live pick" button: the Draft Assistant tab, on its Live pick part."""
        self.tabs.setCurrentWidget(self.draft_assistant_tab)

    def show_in_builder(self, code: str, fmt: str, text: str) -> None:
        """Deck Search's "Open in Deck Builder" button: switch to Deck Builder, paste the deck/pool and score it."""
        self.tabs.setCurrentWidget(self.pool_tab)
        ok = self.pool_tab.load_exported_deck(code, fmt, text, auto_score=True)
        if not ok:
            self.statusBar().showMessage(f"Loaded decklist into Deck Builder (no model calculated for {code} yet)", 10000)

    def open_event_in_builder(self, code: str, fmt: str, text: str) -> None:
        """My Events' "Open in Deck Builder": sets the shared set, mode and Bo from that event (unless another set is
        calculating in Sets), then opens the pool/deck in the Deck Builder."""
        draft = fmt in ("dbo1", "dbo3")
        bo = {"dbo1": "bo1", "dbo3": "bo3"}.get(fmt, fmt)
        if bo not in BOS:
            bo = "bo1"
        self._on_arena_event(code, "draft" if draft else "sealed", bo)
        self.show_in_builder(code, fmt if fmt == "bo1c" else bo, text)       # ("bo1c": Arena Direct / Qualifier)

    def open_draft_in_builder(self, code: str, fmt: str, text: str, build: bool) -> None:
        """The Draft Assistant's "Open in Deck Builder": sets shared choice from the draft event and loads picks."""
        bo = fmt[1:] if fmt in ("dbo1", "dbo3") else (fmt if fmt in BOS else "bo1")
        self._on_arena_event(code, "draft", bo)
        self.tabs.setCurrentWidget(self.pool_tab)
        if not self.pool_tab.load_exported_deck(code, bo, text, auto_score=False, source="from your draft"):
            self.statusBar().showMessage(f"Your picks are in the Deck Builder, but {code or 'this set'} has no model yet: "
                                         "calculate it on the Sets tab.", 10000)
        elif build:
            self.pool_tab.build_if_ready()

    def _show_downloads(self, items: list) -> None:
        self.datasets.show_items(items)

    def _on_app_state(self, state) -> None:
        if state == Qt.ApplicationState.ApplicationActive:
            self.sets_tab.on_app_activated()

    # ------------------------------------------------------------------ errors
    def show_error(self, short: str, details: str = "") -> None:
        self.last_error = (short, details)
        if details:
            self.sets_tab.logMessage.emit(details)
        else:
            self.sets_tab.logMessage.emit(f"ERROR {short}")
        box = show_message(self, "Limited Lab", short, details="")
        self._dialogs = [d for d in self._dialogs if d is not None][-4:] + [box]

    # ------------------------------------------------------------------ drag & drop anywhere
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            event.acceptProposedAction()
            self.tabs.setCurrentWidget(self.sets_tab)
            self.sets_tab.add_paths(paths)

    # ------------------------------------------------------------------ window size and position
    def _restore_geometry(self) -> None:
        """The size, position (and maximised state) of the last session; the default size when there is none or it is unusable."""
        geo = new_settings().value("window/geometry")
        if geo is None:
            return
        try:
            ok = self.restoreGeometry(geo)
        except TypeError:
            ok = False
        if not ok:
            self.resize(1400, 900)

    def save_geometry(self) -> None:
        new_settings().setValue("window/geometry", self.saveGeometry())

    def _confirm_close(self) -> bool:
        """Closing while an update runs cancels it: ask (not in the offscreen test platform)."""
        if not (self.sets_tab.running or self.sets_tab.downloading or self.sets_tab.queue):
            return True
        if QApplication.platformName() == "offscreen":
            return True
        ans = QMessageBox.question(self, "Limited Lab", "A set update is running. Closing now cancels it. Close anyway?",
                                   QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                   QMessageBox.StandardButton.No)
        return ans == QMessageBox.StandardButton.Yes

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._confirm_close():
            event.ignore()
            return
        self.save_geometry()
        set_closing(True)                                  # no new background work from here on
        self.sets_tab.queue.clear()
        for dlg in list(self._dialogs):
            try:
                dlg.close()
            except RuntimeError:
                pass
        self._dialogs.clear()
        for t in self.findChildren(QTimer):
            t.stop()
        for fw in self.findChildren(QFileSystemWatcher):
            paths = fw.directories() + fw.files()
            if paths:
                fw.removePaths(paths)
        ctrls = self.findChildren(TaskController)         # includes the Deck Builders' rebuild controllers
        for c in ctrls:
            c.cancel()
        for c in self.findChildren(TaskController):
            c.shutdown(8000)                               # a thread still running is detached, not destroyed
        self.sets_tab.wait(8000)
        self.pool_tab.wait(8000)
        self.report_tab.wait(8000)
        self.format_explorer_tab.wait(8000)                 # (the Deck Search page's tasks too)
        self.my_events_tab.wait(8000)
        self.draft_assistant_tab.wait(8000)
        self.datasets.wait(8000)
        self.updates.wait(8000)
        event.accept()


def _set_windows_app_id() -> None:
    """Own taskbar identity on Windows, so the taskbar shows the sealed_lab icon instead of Python's."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("sealed_lab.app")
    except Exception:  # noqa: BLE001 - cosmetic
        pass


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    _set_windows_app_id()
    app = QApplication.instance() or QApplication(argv)
    # The display name is "Limited Lab"; these two stay "sealed_lab": they key the saved settings (QSettings) and the app home.
    app.setApplicationName("sealed_lab")
    app.setOrganizationName("sealed_lab")
    if sys.platform.startswith("linux"):
        app.setDesktopFileName("sealed_lab")             # matches sealed_lab.desktop, so the dock shows the icon
    from . import gcguard
    from .icon import app_icon

    gcguard.install(app)                                 # parts of the window are never destroyed by a background task's thread
    app.setWindowIcon(app_icon())
    apply_theme(app)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":  # python -m sealed_lab.gui.app
    import multiprocessing

    multiprocessing.freeze_support()
    sys.exit(main())
