"""Limited Lab (package sealed_lab) GUI entry point."""
from __future__ import annotations

import os
import sys
from typing import Any

from PySide6.QtCore import QFileSystemWatcher, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent, QColor, QPalette
from PySide6.QtWidgets import (QApplication, QButtonGroup, QHBoxLayout, QLabel, QMessageBox, QMainWindow, QTabWidget, QToolButton,
                               QVBoxLayout, QWidget)

from sealed_lab.attribution import CREDIT_TEXT, credit_html

from . import helptext as H
from .datasets_ui import DatasetPanel
from .deck_search_tab import DeckSearchTab
from .draft_assistant_tab import DraftAssistantTab
from .format_explorer import FormatExplorerTab
from .my_events_tab import MyEventsTab
from .pool_tab import PoolTab
from .report_tab import ReportTab
from .sets_tab import SetsTab
from .update_ui import UpdateController
from .workers import TaskController, set_closing
from .widgets import KEY_THEME, ElidedStatusBar, apply_theme, is_dark, new_settings, show_message, theme_icon, theme_mode


def load_backend() -> Any:
    """Fake backend when SEALED_LAB_FAKE_API=1, else the real sealed_lab.api (imported lazily)."""
    if os.environ.get("SEALED_LAB_FAKE_API", "").strip().lower() in ("1", "true", "yes"):
        from . import fake_api as api
    else:
        from sealed_lab import api  # type: ignore[no-redef]
    return api


RECHECK_MS = 6 * 60 * 60 * 1000      # periodic 17lands re-check while the app is open


class _CreditLabel(QLabel):
    """The 17Lands credit beside the tabs: as tall as the tab bar (whatever the style sheet makes it), so its text is centred on the tab
    labels instead of sitting at the bottom edge of the corner.  Where the tabs would not fit beside it, it switches to a shorter wording (still
    naming 17Lands with links), so the credit never sets the window's minimum width."""

    def __init__(self, text: str, bar: QWidget, compact: str | None = None):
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

    def sizeHint(self) -> QSize:
        """The full wording only where every tab still fits beside it (the tab widget asks again at every resize): the tabs come first."""
        w = self._text_width(self._full)
        host = self.parentWidget()
        if isinstance(host, QTabWidget) and host.isVisible():
            left = host.cornerWidget(Qt.Corner.TopLeftCorner)
            room = host.width() - (left.sizeHint().width() if left is not None else 0) - self._bar.sizeHint().width()
            if room < w:
                w = self._text_width(self._compact)
        return QSize(w, max(super().sizeHint().height(), self._bar.sizeHint().height()))

    def minimumSizeHint(self) -> QSize:
        return QSize(self._text_width(self._compact), max(super().minimumSizeHint().height(), self._bar.sizeHint().height()))

    def resizeEvent(self, event) -> None:
        want = self._full if event.size().width() >= self._text_width(self._full) else self._compact
        if self.text() != want:
            self.setText(want)
        super().resizeEvent(event)


MODES = ("sealed", "draft")        # the window's Sealed | Draft switch


class _ModeSwitch(QWidget):
    """The Sealed | Draft switch: two exclusive checkable buttons, left of the tabs (the tab widget's top-left corner)."""
    changed = Signal(str)

    def __init__(self, bar: QWidget):
        super().__init__()
        self._bar = bar
        self.setObjectName("modeSwitch")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 0, 10, 3)
        lay.setSpacing(0)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons: dict[str, QToolButton] = {}
        for i, (key, label) in enumerate((("sealed", "Sealed"), ("draft", "Draft"))):
            b = QToolButton()
            b.setText(label)
            b.setCheckable(True)
            b.setAutoRaise(False)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setObjectName("modeSealed" if key == "sealed" else "modeDraft")
            b.setProperty("segment", "left" if i == 0 else "right")
            b.setToolTip("Sealed or Draft: decides what the Report, the Deck Builder and the Format Explorer chart show. Sets and Deck Search do not change.")
            self.group.addButton(b)
            self.buttons[key] = b
            lay.addWidget(b)
            b.clicked.connect(lambda _c=False, k=key: self.changed.emit(k))
        self.buttons["sealed"].setChecked(True)

    def mode(self) -> str:
        return "draft" if self.buttons["draft"].isChecked() else "sealed"

    def set_mode(self, mode: str) -> None:
        self.buttons[mode].setChecked(True)

    def sizeHint(self) -> QSize:
        s = super().sizeHint()
        return QSize(s.width(), max(s.height(), self._bar.sizeHint().height()))

    def minimumSizeHint(self) -> QSize:
        s = super().minimumSizeHint()
        return QSize(s.width(), max(s.height(), self._bar.sizeHint().height()))


class MainWindow(QMainWindow):
    modeChanged = Signal(str)          # "sealed" | "draft"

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
        self.setWindowTitle("Limited Lab")
        self.resize(1400, 900)
        self._restore_geometry()
        self.setAcceptDrops(True)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setObjectName("mainTabs")
        self.tabs.tabBar().setDrawBase(False)                # its base line stopped where the 17Lands credit (corner widget) begins                  # the style sheet makes these tabs larger than the nested ones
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
        self.mode_switch = _ModeSwitch(self.tabs.tabBar())
        self.mode_switch.changed.connect(self.set_mode)
        self.tabs.setCornerWidget(self.mode_switch, Qt.Corner.TopLeftCorner)
        self.credit = _CreditLabel(credit_html(short=True), self.tabs.tabBar(), credit_html(short="compact"))        # 17Lands credit (CC BY 4.0 + their usage guidelines): always visible
        self.credit.setObjectName("dataCredit")
        self.credit.setTextFormat(Qt.TextFormat.RichText)
        self.credit.setOpenExternalLinks(True)
        self.credit.setToolTip(CREDIT_TEXT)
        self.credit.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.credit.setContentsMargins(8, 0, 10, 3)           # (the selected tab's 3 px underline is not part of its text's box)
        self.tabs.setCornerWidget(self.credit, Qt.Corner.TopRightCorner)
        self.datasets = DatasetPanel(self.api)
        central = QWidget()
        cl = QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        cl.addWidget(self.datasets)
        cl.addWidget(self.tabs, 1)
        self.setCentralWidget(central)
        menu = self.menuBar().addMenu("&Data")
        self.check_action = menu.addAction("Check for new 17lands data")
        self.check_action.triggered.connect(lambda: self.check_datasets(manual=True))
        self.folder_action = menu.addAction("17lands data folder…")
        self.folder_action.triggered.connect(self.sets_tab.choose_folder)

        self._install_theme_menu()
        self.updates = UpdateController(self, updater)
        self.updates.install_menu(self.menuBar())

        self.setStatusBar(ElidedStatusBar())                 # a long message is elided, not cut off
        self._status = QLabel("")
        self.statusBar().addPermanentWidget(self._status)
        backend = "fake backend" if getattr(self.api, "IS_FAKE", False) else ""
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
        self.sets_tab.setsChanged.connect(self.pool_tab.refresh_sets)
        self.sets_tab.setsChanged.connect(self.report_tab.refresh_sets)
        self.sets_tab.setsChanged.connect(self.deck_search_tab.refresh_sets)
        self.sets_tab.setsChanged.connect(self.format_explorer_tab.refresh_sets)
        self.pool_tab.modeRequested.connect(self.set_mode)
        self.sets_tab.setsChanged.connect(self.draft_assistant_tab.refresh_sets)
        self.pool_tab.archetypeRequested.connect(self.show_archetype)
        self.report_tab.profileRequested.connect(self.show_discovery_profile)
        self.pool_tab.similarPoolsRequested.connect(self.show_similar_pools)
        self.pool_tab.livePickRequested.connect(self.open_live_pick)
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
        self.pool_tab.busySetChanged.connect(self.sets_tab.set_pool_busy)
        # one data folder, shared by the Sets tab and the "new data" panel
        self.sets_tab.dataDirChanged.connect(lambda d: self.datasets.set_data_dir(d, notify=False))
        self.datasets.dataDirChanged.connect(lambda d: self.sets_tab.set_data_dir(d, notify=False))
        self.sets_tab.downloadRequested.connect(self._show_downloads)

        s = new_settings()
        saved = str(s.value("mode", "sealed") or "sealed")
        self.set_mode(saved if saved in MODES else "sealed", save=False)
        try:
            self.tabs.setCurrentIndex(min(int(s.value("tab", 0)), self.tabs.count() - 1))      # (an older version had one more tab)
        except (TypeError, ValueError):
            pass
        self.tabs.currentChanged.connect(lambda i: new_settings().setValue("tab", i))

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

    # ------------------------------------------------------------------ Sealed | Draft
    # ------------------------------------------------------------------ day / night
    def _install_theme_menu(self) -> None:
        """View > Theme, and the day / night button at the right end of the menu bar."""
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
        self.theme_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        widest = []
        for text in ("Day", "Night"):                      # one width for both, so nothing moves with the label
            self.theme_btn.setIcon(theme_icon(True, QColor("gray")))
            self.theme_btn.setText(text)
            self.theme_btn.ensurePolished()
            widest.append(self.theme_btn.sizeHint().width())
        self.theme_btn.setMinimumWidth(max(widest))
        self.menuBar().setCornerWidget(self.theme_btn, Qt.Corner.TopRightCorner)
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
        self.theme_btn.setText("Day" if dark else "Night")
        self.theme_btn.setIcon(theme_icon(dark, QApplication.palette().color(QPalette.ColorRole.WindowText)))
        self.theme_btn.setToolTip(f"Switch to the {'day (light)' if dark else 'night (dark)'} colors")

    def _on_theme_changed(self) -> None:
        if hasattr(self, "theme_btn"):
            self._sync_theme()                             # the system changed its look

    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str, save: bool = True) -> None:
        """Switch the window between Sealed and Draft: the Report, the Deck Builder and the Format Explorer's chart follow it (Sets and Deck Search do not)."""
        if mode not in MODES:
            mode = "sealed"
        self.mode_switch.set_mode(mode)
        if save:
            new_settings().setValue("mode", mode)
        if mode == getattr(self, "_mode", None):
            return
        self._mode = mode
        self.pool_tab.set_mode(mode)
        self.report_tab.set_mode(mode)
        self.format_explorer_tab.set_mode(mode)                # (the Deck Search page does not follow it)
        self.modeChanged.emit(mode)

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

    def show_archetype(self, code: str, fmt: str, pair: str) -> None:
        """The Deck Builder's "See in Report" link: Report tab, that set and format, that color pair's block."""
        self.set_mode("sealed")                  # (the archetype blocks are Sealed sections)
        self.tabs.setCurrentWidget(self.report_tab)
        self.report_tab.show_pair(code, fmt, pair)

    def show_discovery_profile(self, code: str, fmt: str, key: str) -> None:
        """The Report's archetype link: Format Discovery, that set and format, that archetype's profile."""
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
        self.draft_assistant_tab.tabs.setCurrentWidget(self.draft_assistant_tab.live_panel)

    def show_in_builder(self, code: str, fmt: str, text: str) -> None:
        """Deck Search's "Open in Deck Builder" button: switch to Deck Builder, paste the deck/pool and score it."""
        self.tabs.setCurrentWidget(self.pool_tab)
        ok = self.pool_tab.load_exported_deck(code, fmt, text, auto_score=True)
        if not ok:
            self.statusBar().showMessage(f"Loaded decklist into Deck Builder (no model calculated for {code} yet)", 10000)

    def open_event_in_builder(self, code: str, fmt: str, text: str) -> None:
        """My Events' "Open in Deck Builder": a draft event switches the window to Draft mode, a Sealed one to Sealed; the Deck Builder
        takes the Sealed format of the same queue and, in Draft mode, uses the draft model when the set has one."""
        draft = fmt in ("dbo1", "dbo3")
        self.set_mode("draft" if draft else "sealed")
        self.show_in_builder(code, {"dbo1": "bo1", "dbo3": "bo3"}.get(fmt, fmt), text)

    def open_draft_in_builder(self, code: str, fmt: str, text: str, build: bool) -> None:
        """The Draft Assistant's "Open in Deck Builder": the picked cards in Draft mode; after a full draft the best decks are built at once."""
        self.set_mode("draft")
        self.tabs.setCurrentWidget(self.pool_tab)
        if not self.pool_tab.load_exported_deck(code, fmt[1:], text, auto_score=False, source="from your draft"):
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
    from .icon import app_icon

    app.setWindowIcon(app_icon())
    apply_theme(app)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":  # python -m sealed_lab.gui.app
    import multiprocessing

    multiprocessing.freeze_support()
    sys.exit(main())
