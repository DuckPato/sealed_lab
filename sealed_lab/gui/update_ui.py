"""Help menu and the update flow: check (manual, or automatic at every start and every few hours while the app is open), prompt, download + verify (signed manifest), stage, hand over to
apply_update.ps1 (Windows) / apply_update.sh (Linux).  Every GitHub request is anonymous; a token saved by an older version is deleted.

`UpdateController` takes the updater module as an argument (default `sealed_lab.updater`) so GUI tests can drive the whole flow with a
fake and no network.  All network and disk work runs in a TaskController worker; the dialogs are non-modal (`open()`), like the rest of
the app, so nothing here blocks the UI thread or a test.
"""
from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Callable

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QLabel, QMessageBox, QPlainTextEdit, QProgressDialog, QVBoxLayout,
                               QWidget)

from sealed_lab import __version__
from sealed_lab import updater as default_updater
from sealed_lab.attribution import CREDIT_TEXT, WOTC_DISCLAIMER
from sealed_lab.config import PROJECT_URL

from .widgets import new_settings, show_message
from .workers import TaskController

AUTO_CHECK_DELAY_MS = 5000                    # the check at start, a few seconds after the window shows
UPDATE_RECHECK_MS = 3 * 60 * 60 * 1000        # and again every 3 hours while the app stays open
KEY_AUTO, KEY_LAST, KEY_SKIPPED = "updates/auto_check", "updates/last_check", "updates/skipped"
LEGACY_KEY_TOKEN = "updates/token"         # 0.1.1-0.1.2 could store a GitHub token here: removed at start, never read


def _as_bool(v: Any, default: bool = True) -> bool:
    if v is None:
        return default
    return str(v).strip().lower() not in ("false", "0", "no", "")


class UpdatePrompt(QDialog):
    """"Version X is available": the release notes (plain text, scrollable) and Update now / Later / Skip this version."""

    closedByUser = Signal()

    def __init__(self, info: Any, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Limited Lab update")
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.resize(560, 420)
        lay = QVBoxLayout(self)
        self.heading = QLabel(f"<b>Limited Lab {info.latest}</b> is available (you have {info.current}).")
        lay.addWidget(self.heading)
        self.notes = QPlainTextEdit()
        self.notes.setReadOnly(True)
        self.notes.setPlainText(info.notes.strip() or "(no release notes)")
        lay.addWidget(self.notes, 1)
        row = QDialogButtonBox()
        self.update_btn = row.addButton("Update now", QDialogButtonBox.ButtonRole.AcceptRole)
        self.later_btn = row.addButton("Later", QDialogButtonBox.ButtonRole.RejectRole)
        self.skip_btn = row.addButton("Skip this version", QDialogButtonBox.ButtonRole.DestructiveRole)
        lay.addWidget(row)
        self.update_btn.setDefault(True)
        self.later_btn.clicked.connect(self.close)

    def closeEvent(self, event: Any) -> None:
        self.closedByUser.emit()
        super().closeEvent(event)


class UpdateController(QObject):
    """Owns the Help menu actions and the check / download / apply flow of one main window."""

    statusMessage = Signal(str)
    logMessage = Signal(str)

    def __init__(self, window: QWidget, updater: Any = None, quit_fn: Callable[[], None] | None = None,
                 opener: Callable[[str], Any] | None = None):
        super().__init__(window)
        self.window = window
        self.updater = updater or default_updater
        self.quit_fn = quit_fn or self._quit
        self.opener = opener or (lambda url: QDesktopServices.openUrl(QUrl(url)))
        self.info: Any = None
        self.prompt: UpdatePrompt | None = None
        self.progress_dialog: QProgressDialog | None = None
        self.confirm_box: QMessageBox | None = None
        self.last_box: QMessageBox | None = None
        self.launched: list = []                          # (staged, app_dir, pid) of each handover (tests read it)
        self._manual = False
        self._offered: set[str] = set()                 # versions the automatic check already offered in this run of the app
        self._recheck_timer: QTimer | None = None
        self.check_task = TaskController(self)
        self.check_task.result.connect(self._on_check_result)
        self.check_task.error.connect(self._on_check_error)
        self.download_task = TaskController(self)
        self.download_task.progress.connect(self._on_progress)
        self.download_task.result.connect(self._on_downloaded)
        self.download_task.error.connect(self._on_download_error)
        self.download_task.cancelled.connect(self._close_progress)
        self.statusMessage.connect(lambda m: window.statusBar().showMessage(m, 12000))
        forget_legacy_token()

    # ------------------------------------------------------------------ menu
    def install_menu(self, menubar) -> None:
        menu = menubar.addMenu("&Help")
        self.check_action = menu.addAction("Check for updates…")
        self.check_action.triggered.connect(lambda: self.check(manual=True))
        self.auto_action = QAction("Check for updates automatically", menu)
        self.auto_action.setCheckable(True)
        self.auto_action.setChecked(self.auto_enabled())
        self.auto_action.toggled.connect(lambda on: new_settings().setValue(KEY_AUTO, bool(on)))
        menu.addAction(self.auto_action)
        menu.addSeparator()
        self.log_action = menu.addAction("Open the error log")
        self.log_action.setToolTip("A text file with the errors the app met, for a bug report")
        self.log_action.triggered.connect(self.open_error_log)
        self.about_action = menu.addAction("About Limited Lab")
        self.about_action.triggered.connect(self.show_about)

    def auto_enabled(self) -> bool:
        return _as_bool(new_settings().value(KEY_AUTO), True)

    def open_error_log(self) -> None:
        from .export_ui import open_file
        from .workers import error_log_path

        p = error_log_path()
        if p.exists():
            open_file(str(p))
        else:
            self.last_box = show_message(self.window, "Error log", "No errors have been recorded.", icon=QMessageBox.Icon.Information)

    def show_about(self) -> None:
        self.last_box = show_message(self.window, "About Limited Lab", f"Limited Lab {__version__}\n{PROJECT_URL}\n\n{CREDIT_TEXT}\n\n{WOTC_DISCLAIMER}",
                                     icon=QMessageBox.Icon.Information)

    # ------------------------------------------------------------------ check
    def start_auto_checks(self) -> None:
        """Check a few seconds after the window shows, then every UPDATE_RECHECK_MS while the app stays open."""
        QTimer.singleShot(AUTO_CHECK_DELAY_MS, self.maybe_auto_check)
        self._recheck_timer = QTimer(self)
        self._recheck_timer.setInterval(UPDATE_RECHECK_MS)
        self._recheck_timer.timeout.connect(self.maybe_auto_check)
        self._recheck_timer.start()

    def maybe_auto_check(self) -> bool:
        """The automatic check (unless turned off in the Help menu, or by an env switch for tests / offline machines).  It runs at
        every start, so a new release is offered the next time the app opens, not up to a day later."""
        if os.environ.get("SEALED_LAB_NO_UPDATE_CHECK") or not self.auto_enabled():
            return False
        return self.check(manual=False)

    def check(self, manual: bool = True) -> bool:
        if self.check_task.running or self.download_task.running:
            return False
        self._manual = manual
        if manual:
            self.statusMessage.emit("Checking for a new version…")
        up = self.updater

        def job(progress, cancel):
            return up.check()
        return self.check_task.run(job, label="check for updates")

    def _on_check_error(self, tb: str) -> None:
        msg = (tb.strip().splitlines() or ["?"])[-1]
        self.logMessage.emit("Update check failed: " + msg)
        if self._manual:
            self.last_box = show_message(self.window, "Limited Lab update", f"The update check failed: {msg}")

    def _on_check_result(self, info: Any) -> None:
        self.info = info
        if info.error:
            self.logMessage.emit("Update check: " + info.error)
            if self._manual:
                self.statusMessage.emit("Could not check for updates")
                self.last_box = show_message(self.window, "Limited Lab update", info.error, icon=QMessageBox.Icon.Warning)
            return
        new_settings().setValue(KEY_LAST, datetime.now().isoformat(timespec="seconds"))
        if not info.available:
            self.logMessage.emit(f"Update check: {info.current} is the latest version")
            if self._manual:
                self.statusMessage.emit(f"You have the latest version ({info.current})")
                self.last_box = show_message(self.window, "Limited Lab update", f"You have the latest version ({info.current}).",
                                             icon=QMessageBox.Icon.Information)
            return
        self.logMessage.emit(f"Update check: version {info.latest} is available")
        if not self._manual:
            if str(new_settings().value(KEY_SKIPPED, "") or "") == info.latest:
                return                                  # "Skip this version"
            if info.latest in self._offered:
                return                                  # already offered in this run ("Later"): again at the next start
            self._offered.add(info.latest)
        self.show_prompt(info)

    # ------------------------------------------------------------------ prompt
    def show_prompt(self, info: Any) -> None:
        if self.prompt is not None:
            try:
                self.prompt.close()
            except RuntimeError:                        # already deleted (WA_DeleteOnClose)
                pass
            self.prompt = None
        dlg = UpdatePrompt(info, self.window)
        dlg.update_btn.clicked.connect(lambda: (dlg.close(), self.update_now()))
        dlg.skip_btn.clicked.connect(lambda: (self.skip(info.latest), dlg.close()))
        self.prompt = dlg
        dlg.closedByUser.connect(lambda: self._prompt_gone(dlg))
        dlg.destroyed.connect(lambda *_: self._prompt_gone(dlg))
        dlg.show()

    def _prompt_gone(self, dlg: Any) -> None:
        if self.prompt is dlg:
            self.prompt = None

    def skip(self, version: str) -> None:
        new_settings().setValue(KEY_SKIPPED, version)
        self.statusMessage.emit(f"Version {version} will not be offered again")

    # ------------------------------------------------------------------ update
    def update_now(self) -> None:
        info = self.info
        if info is None or self.download_task.running:
            return
        up = self.updater
        ok, why = up.can_self_update(up.app_dir())
        if ok and not getattr(info, "signed", False):
            ok, why = False, "This release is not signed, so the app will not install it by itself."
        if not ok:
            self._show_manual_update(info, why)
            return
        dlg = QProgressDialog(f"Downloading Limited Lab {info.latest}…", "Cancel", 0, 100, self.window)
        dlg.setWindowTitle("Limited Lab update")
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setMinimumDuration(0)
        dlg.canceled.connect(self.download_task.cancel)
        self.progress_dialog = dlg

        def job(progress, cancel):
            zip_path, payload = up.download(info, up.staging_root() / "download", progress=progress, cancel=cancel)
            return up.stage(zip_path, info.latest, payload["sha256"])
        self.download_task.run(job, label="download update")
        dlg.show()

    def _show_manual_update(self, info: Any, why: str) -> None:
        box = QMessageBox(QMessageBox.Icon.Information, "Limited Lab update",
                          f"This copy cannot update itself.\n\n{why}\n\nVersion {info.latest} is on the release page.",
                          QMessageBox.StandardButton.Close, self.window)
        btn = box.addButton("Open release page", QMessageBox.ButtonRole.ActionRole)
        page = self.updater.release_page(info) if hasattr(self.updater, "release_page") else info.html_url
        btn.clicked.connect(lambda: self.opener(page))
        box.setWindowModality(Qt.WindowModality.WindowModal)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.last_box = box
        self.open_button = btn
        box.open()

    def _on_progress(self, frac: float, msg: str) -> None:
        if self.progress_dialog is not None:
            self.progress_dialog.setValue(int(frac * 100))
            if msg:
                self.progress_dialog.setLabelText(msg)

    def _close_progress(self) -> None:
        dlg, self.progress_dialog = self.progress_dialog, None
        if dlg is not None:
            try:
                dlg.canceled.disconnect()
            except (RuntimeError, TypeError):
                pass
            dlg.close()
            dlg.deleteLater()

    def _on_download_error(self, tb: str) -> None:
        self._close_progress()
        msg = (tb.strip().splitlines() or ["?"])[-1]
        self.logMessage.emit("Update download failed: " + msg)
        self.last_box = show_message(self.window, "Limited Lab update", f"The update could not be downloaded:\n{msg}")

    def _on_downloaded(self, staged: Any) -> None:
        self._close_progress()
        box = QMessageBox(QMessageBox.Icon.Question, "Limited Lab update",
                          f"Limited Lab {self.info.latest} is ready.\n\nLimited Lab will close, update and reopen.",
                          QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, self.window)
        box.button(QMessageBox.StandardButton.Yes).setText("Update and restart")
        box.button(QMessageBox.StandardButton.No).setText("Not now")
        box.setWindowModality(Qt.WindowModality.WindowModal)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        box.button(QMessageBox.StandardButton.Yes).clicked.connect(lambda: self.apply(staged))
        self.confirm_box = box
        box.open()

    def apply(self, staged: Any) -> None:
        up = self.updater
        try:
            up.launch_apply(staged, up.app_dir(), os.getpid())
        except Exception as exc:  # noqa: BLE001
            self.logMessage.emit(f"Update could not be started: {exc}")
            self.last_box = show_message(self.window, "Limited Lab update", f"The update could not be started: {exc}")
            return
        self.launched.append((staged, up.app_dir(), os.getpid()))
        self.quit_fn()

    def _quit(self) -> None:
        self.window.close()
        QTimer.singleShot(0, QApplication.quit)

    def wait(self, ms: int = 8000) -> None:
        self.check_task.wait(ms)
        self.download_task.wait(ms)


def forget_legacy_token() -> None:
    """Delete a GitHub token an older version may have saved in the app's settings (they are plain text)."""
    try:
        st = new_settings()
        if st.contains(LEGACY_KEY_TOKEN):
            st.remove(LEGACY_KEY_TOKEN)
            st.sync()
    except Exception:  # noqa: BLE001 - never block the start over settings
        pass
