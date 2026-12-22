"""'New 17lands data' strip at the top of the main window.

The check runs on a worker thread after the window shows (and on demand from the Data menu). When new or updated files are found,
the strip shows one sentence ('New data for TRK and HOB (412 MB)') with Update, Not now, and Details (the file list with check
boxes, data folder and 'Don't ask again for these'). Clicking Update hands the selected files straight to the Sets tab's unified
Update path (download -> register -> calculate -> Ready).
"""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sealed_lab.ingest.setinfo import order_sets, release_dates

from .widgets import resizable_columns
from .widgets import (
    BusyStrip,
    ElidedLabel,
    FullTextTipDelegate,
    SET_ICON_H,
    SET_ICON_W,
    SetInfoStore,
    UI_CONTROL_GAP,
    new_settings,
    primary_button,
    row_height,
    sized_font,
)
from .workers import TaskController

STATUS_TEXT = {"new": "New", "updated": "Updated", "needed": "Needed", "unregistered": "On disk, not loaded"}


def human_size(n: int | None) -> str:
    if n is None:
        return "?"
    if n >= 1 << 30:
        return f"{n / (1 << 30):.1f} GB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.0f} MB"
    return f"{max(n, 0) / 1024:.0f} KB"


def is_default_selected(it: Any) -> bool:
    """Default file selection rule shared by the top strip and the Sets tab's one-click Update/Add:
    select every offered file EXCEPT brand-new optional (draft pick) files.
    Updated or already-on-disk optional draft pick files stay selected."""
    return not (bool(getattr(it, "optional", False)) and getattr(it, "status", "") == "new")


def default_selected_items(items: list) -> list:
    return [it for it in (items or []) if is_default_selected(it)]


def _join_codes(codes: list[str]) -> str:
    if not codes:
        return ""
    if len(codes) == 1:
        return codes[0]
    if len(codes) == 2:
        return f"{codes[0]} and {codes[1]}"
    if len(codes) <= 4:
        return ", ".join(codes[:-1]) + f" and {codes[-1]}"
    return f"{codes[0]}, {codes[1]} and {len(codes) - 2} more sets"


SEALED_EVENTS = ("Sealed", "TradSealed")
ANNOUNCED_KEY = "datasets/announced"


def _real_set(code: str) -> bool:
    c = (code or "").upper()
    return bool(c) and "CUBE" not in c and "_" not in c


def announcements(items: list, announced: set[str]) -> list[dict]:
    """What deserves a popup right away: a new set (not in the app yet) or the first Sealed data of a set.
    Returns dicts(key, keys, set_code, reason 'new_set'|'sealed', items); `keys` are all the keys this popup covers
    (a new set that already has Sealed data announces both at once). Keys already in `announced` are skipped."""
    by_set: dict[str, list] = {}
    for it in items:
        if getattr(it, "status", "") == "new" and _real_set(it.set_code) and not it.optional:
            by_set.setdefault(it.set_code, []).append(it)
    out = []
    for code, its in sorted(by_set.items()):
        sealed = [i for i in its if i.kind == "game" and i.event in SEALED_EVENTS]
        k_new, k_sealed = f"{code}:new_set", f"{code}:sealed"
        if not any(i.set_in_app for i in its) and k_new not in announced:
            out.append(dict(key=k_new, keys=[k_new] + ([k_sealed] if sealed else []), set_code=code, reason="new_set", items=its))
        elif sealed and k_sealed not in announced:
            out.append(dict(key=k_sealed, keys=[k_sealed], set_code=code, reason="sealed", items=sealed))
    return out


def announcement_text(a: dict) -> str:
    events = ", ".join(dict.fromkeys(i.event for i in a["items"]))
    total = human_size(sum(i.size or 0 for i in a["items"] if i.needs_download))
    what = (f"17Lands now has data for a new set: {a['set_code']}" if a["reason"] == "new_set"
            else f"Sealed data for {a['set_code']} is now on 17Lands")
    return f"{what} ({events}, {total} in total). Download it now?"


def ask(parent, title: str, text: str) -> bool:
    """Download / Later box (tests replace this)."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle(title)
    box.setText(text)
    yes = box.addButton("Update", QMessageBox.ButtonRole.AcceptRole)
    box.addButton("Later", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(yes)
    box.exec()
    return box.clickedButton() is yes


class DatasetPanel(QFrame):
    logMessage = Signal(str)
    errorOccurred = Signal(str, str)
    statusMessage = Signal(str)
    busyChanged = Signal(bool)
    filesRegistered = Signal()          # downloaded / loaded files were registered (fallback path)
    dataDirChanged = Signal(str)        # the user picked another data folder here (the Sets tab follows it)
    checkCompleted = Signal(list)       # list[DatasetItem] from the latest check / dismiss / update
    updateRequested = Signal(list)      # list[DatasetItem] to run through SetsTab's unified Update path

    def __init__(self, api: Any, parent=None):
        super().__init__(parent)
        self.api = api
        self.items: list = []
        self.locked_sets: set[str] = set()   # sets being calculated: their updates wait
        self.check = None                    # last DatasetCheck
        self._manual = False
        self._delegate_update = False        # set True by MainWindow when wired to SetsTab's unified path
        self.check_task = TaskController(self)
        self.check_task.result.connect(self._on_check_result)
        self.check_task.error.connect(self._on_check_error)
        self.dl_task = TaskController(self)  # fallback only when DatasetPanel is used standalone outside MainWindow
        self.dl_task.started.connect(lambda: self.busyChanged.emit(True))
        self.dl_task.ended.connect(lambda: self.busyChanged.emit(False))
        self.dl_task.ended.connect(self._update_buttons)
        self.dl_task.progress.connect(lambda f, m: self.strip.update_progress(f, m))
        self.dl_task.log.connect(self.logMessage)
        self.dl_task.result.connect(self._on_download_result)
        self.dl_task.error.connect(self._on_download_error)
        self.dl_task.cancelled.connect(lambda: self.strip.end("Cancelled"))

        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setProperty("card", True)
        self.setObjectName("datasetPanel")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(6)

        # Collapsed one-sentence top strip: "New data for TRK and HOB (412 MB)"  [Update] [Not now] [▶ Details]
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(UI_CONTROL_GAP)
        self.summary_label = ElidedLabel("", min_chars=12)
        self.summary_label.setFont(sized_font(self.font(), 0, bold=True))
        self.title = self.summary_label      # alias for code/tests reading the strip headline
        top_row.addWidget(self.summary_label, 1)

        self.update_btn = primary_button("Update")
        self.update_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.update_btn.clicked.connect(self.trigger_update)
        self.download_btn = self.update_btn  # compatibility alias
        self.later_btn = QPushButton("Not now")
        self.later_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.later_btn.clicked.connect(self.hide_panel)
        self.details_btn = QToolButton()
        self.details_btn.setText("Details")
        self.details_btn.setCheckable(True)
        self.details_btn.setArrowType(Qt.ArrowType.RightArrow)
        self.details_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.details_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.details_btn.setToolTip("Show the files to download, choose which ones to include, or hide these versions")
        self.details_btn.toggled.connect(self._on_details_toggled)

        for w in (self.update_btn, self.later_btn, self.details_btn):
            top_row.addWidget(w)
        lay.addLayout(top_row)

        # Expandable Details area (collapsed by default)
        self.details_box = QWidget()
        dl = QVBoxLayout(self.details_box)
        dl.setContentsMargins(0, 2, 0, 0)
        dl.setSpacing(6)

        self.tree = QTreeWidget()
        self.tree.setIconSize(QSize(SET_ICON_W, SET_ICON_H))
        self.tree.setColumnCount(5)
        self.tree.setHeaderLabels(["File", "Status", "Size", "Server date", "Note"])
        self.tree.setRootIsDecorated(True)
        self.tree.setUniformRowHeights(True)
        rh = row_height(self.tree.font(), 20)
        self._tree_max = max(210, 9 * rh)
        self.tree.setMaximumHeight(self._tree_max)
        self.tree.setMinimumHeight(max(90, 4 * rh))
        self.tree.setMinimumWidth(300)
        self.tree.setItemDelegate(FullTextTipDelegate(self.tree))
        resizable_columns(self.tree, "datasets_files", flex=4)
        self.tree.itemChanged.connect(lambda *_: self._update_buttons())
        dl.addWidget(self.tree)

        foot = QHBoxLayout()
        foot.setContentsMargins(0, 0, 0, 0)
        foot.setSpacing(UI_CONTROL_GAP)
        foot.addWidget(QLabel("Data folder:"))
        self.folder_label = ElidedLabel("", Qt.TextElideMode.ElideMiddle)
        foot.addWidget(self.folder_label, 1)
        self.folder_btn = QPushButton("Data folder…")
        self.folder_btn.setToolTip("Where 17Lands files are downloaded to (one sub-folder per set)")
        self.folder_btn.clicked.connect(self.choose_folder)
        foot.addWidget(self.folder_btn)
        self.never_btn = QPushButton("Don't ask again for these")
        self.never_btn.setToolTip("Hide these file versions in future checks (a newer upload is announced again)")
        self.never_btn.clicked.connect(self.dismiss)
        foot.addWidget(self.never_btn)
        dl.addLayout(foot)

        self.details_box.setVisible(False)
        lay.addWidget(self.details_box)

        self.result_label = QLabel("")
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.result_label.setVisible(False)
        lay.addWidget(self.result_label)

        self.strip = BusyStrip()
        self.strip.cancelRequested.connect(self.dl_task.cancel)
        self.strip.setVisible(False)
        lay.addWidget(self.strip)

        self.setVisible(False)
        self._set_store = SetInfoStore.for_api(api)
        self._set_store.updated.connect(self._refresh_set_headers)
        self._refresh_folder()

    # ------------------------------------------------------------------ state
    @property
    def busy(self) -> bool:
        return self.dl_task.running

    def set_delegated_update(self, on: bool) -> None:
        """When True, clicking Update hands off directly to SetsTab via `updateRequested`."""
        self._delegate_update = bool(on)

    def set_locked_sets(self, sets: set[str]) -> None:
        """Sets being calculated right now: updating those sets waits until they finish."""
        self.locked_sets = {s.upper() for s in sets}
        self._update_buttons()

    def show_items(self, items: list) -> None:
        """Show offered files in the top strip (collapsed to one sentence by default)."""
        self.populate(items)

    def consume_items(self, done_urls: list[str] | set[str], done_names: list[str] | set[str] | None = None) -> None:
        """Remove items that have been downloaded/registered by the Sets tab."""
        urls = set(done_urls or ())
        names = set(done_names or ())
        if not urls and not names:
            return
        before = len(self.items)
        self.items = [i for i in self.items if i.url not in urls and i.name not in names]
        if len(self.items) == before:
            return
        if self.items and any(is_default_selected(i) for i in self.items):
            was_vis = self.isVisible()
            was_det = self.details_btn.isChecked()
            self.populate(self.items, show=was_vis, keep_details=was_det)
        else:
            self.tree.clear()
            self.details_btn.setChecked(False)
            self.setVisible(False)

    def data_dir(self) -> str:
        v = new_settings().value("datasets/data_dir", "")
        if v:
            return str(v)
        fn = getattr(self.api, "datasets_data_dir", None)
        return str(fn()) if fn is not None else ""

    def _refresh_folder(self) -> None:
        self.folder_label.setText(self.data_dir())

    def choose_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "17Lands data folder", self.data_dir())
        if d:
            self.set_data_dir(d)

    def set_data_dir(self, d: str, notify: bool = True) -> None:
        new_settings().setValue("datasets/data_dir", d)
        self._refresh_folder()
        if notify:
            self.dataDirChanged.emit(d)
        self.run_check(force=False, manual=True)

    def _on_details_toggled(self, on: bool) -> None:
        self.details_btn.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self.details_box.setVisible(on)
        if on:
            self._fit_tree()

    # ------------------------------------------------------------------ check
    def run_check(self, force: bool = False, manual: bool = False) -> bool:
        fn = getattr(self.api, "check_new_datasets", None)
        if fn is None or self.check_task.running or self.dl_task.running:
            return False
        data_dir = self.data_dir() or None
        self._manual = manual
        if manual:
            self.statusMessage.emit("Checking 17Lands for new data…")

        def job(progress, cancel):
            return fn(data_dir=data_dir, force=force)
        self.check_task.run(job, label="check for new 17Lands data")
        return True

    def _on_check_error(self, tb: str) -> None:
        self.logMessage.emit("17Lands data check failed: " + (tb.strip().splitlines() or ["?"])[-1])
        if getattr(self, "_manual", False):
            self.statusMessage.emit("Could not check for new 17Lands data")

    def _on_check_result(self, res: object) -> None:
        self.check = res
        err = getattr(res, "error", "")
        items = list(getattr(res, "items", []) or [])
        manual = getattr(self, "_manual", False)
        if err:
            self.logMessage.emit(f"17Lands data check: {err}")
            if manual:
                self.statusMessage.emit(f"Could not check for new 17Lands data: {err}")
            return
        self.logMessage.emit(
            f"17Lands data check: {len(items)} new / updated file(s)"
            + (f", {res.n_dismissed} hidden by you" if getattr(res, "n_dismissed", 0) else "")
            + f" ({getattr(res, 'elapsed', 0.0):.1f} s)"
        )
        self.checkCompleted.emit(list(items))
        if not items:
            if manual:
                extra = f" ({res.n_dismissed} hidden by \"don't ask again\")" if getattr(res, "n_dismissed", 0) else ""
                self.statusMessage.emit(f"17Lands data is up to date{extra}")
            if not self.dl_task.running and not self.result_label.isVisible():
                self.setVisible(False)
            return
        self.populate(items)
        self.announce(items)

    def announce(self, items: list) -> None:
        """Popup for a new set / first Sealed data (once per set and reason, ever); confirming starts the unified Update path."""
        st = new_settings()
        seen = st.value(ANNOUNCED_KEY, [])
        seen = {seen} if isinstance(seen, str) else set(seen or [])
        todo = announcements(items, seen)
        if not todo:
            return
        for a in todo:
            seen.update(a["keys"])
        st.setValue(ANNOUNCED_KEY, sorted(seen))
        st.sync()
        chosen: list = []
        for a in todo:
            if ask(self.window(), "New 17Lands data", announcement_text(a)):
                chosen.extend(a["items"])
        if chosen:
            urls = {i.url for i in chosen}
            self.tree.blockSignals(True)
            for i in range(self.tree.topLevelItemCount()):
                top = self.tree.topLevelItem(i)
                for j in range(top.childCount()):
                    ch = top.child(j)
                    ch.setCheckState(
                        0,
                        Qt.CheckState.Checked if ch.data(0, Qt.ItemDataRole.UserRole).url in urls else Qt.CheckState.Unchecked,
                    )
            self.tree.blockSignals(False)
            self._update_buttons()
            self.trigger_update()

    # ------------------------------------------------------------------ list & one-sentence summary
    def populate(self, items: list, *, show: bool = True, keep_details: bool = False) -> None:
        self.items = list(items)
        self.tree.blockSignals(True)
        self.tree.clear()
        by_set: dict[str, list] = {}
        for it in items:
            by_set.setdefault(it.set_code, []).append(it)
        self._set_store.ensure_codes(by_set.keys())
        text_col = QApplication.palette().color(QPalette.ColorRole.Text)
        for code in order_sets(by_set, release_dates(by_set, fetch=False)):
            its = by_set[code]
            tag = " — in the app" if any(i.set_in_app for i in its) else " — not added yet"
            top = QTreeWidgetItem([f"{self._set_store.label(code)}{tag}", "", "", "", ""])
            top.setData(0, Qt.ItemDataRole.UserRole, (code, tag))
            top.setIcon(0, self._set_store.icon(code, color=text_col))
            top.setFlags(top.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate)
            top.setFont(0, sized_font(self.font(), 0, bold=True))
            self.tree.addTopLevelItem(top)
            for it in its:
                size = human_size(it.size) if it.needs_download else f"{human_size(it.local_size)} (local)"
                child = QTreeWidgetItem([it.name, STATUS_TEXT.get(it.status, it.status), size, (it.last_modified or "")[:10], it.reason])
                child.setFlags(child.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                child.setCheckState(0, Qt.CheckState.Checked if is_default_selected(it) else Qt.CheckState.Unchecked)
                child.setData(0, Qt.ItemDataRole.UserRole, it)
                child.setToolTip(4, it.reason)
                top.addChild(child)
            top.setExpanded(True)
        self.tree._col_sizer.refit_now()
        self.tree.blockSignals(False)
        self._fit_tree()
        self.result_label.setText("")
        self.result_label.setVisible(False)
        self.never_btn.setVisible(True)
        self.later_btn.setText("Not now")
        if not keep_details:
            self.details_btn.setChecked(False)
            self.details_box.setVisible(False)
        self._update_buttons()
        if show:
            self.setVisible(True)

    def _refresh_set_headers(self) -> None:
        text_col = QApplication.palette().color(QPalette.ColorRole.Text)
        self.tree.blockSignals(True)
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            meta = top.data(0, Qt.ItemDataRole.UserRole)
            if isinstance(meta, tuple) and len(meta) == 2:
                code, tag = meta
                top.setText(0, f"{self._set_store.label(code)}{tag}")
                top.setIcon(0, self._set_store.icon(code, color=text_col))
        self.tree.blockSignals(False)

    def _on_theme_changed(self) -> None:
        self._refresh_set_headers()

    def _fit_tree(self) -> None:
        rows = sum(1 + self.tree.topLevelItem(i).childCount() for i in range(self.tree.topLevelItemCount()))
        rh = max(self.tree.sizeHintForRow(0), 1)
        want = self.tree.header().sizeHint().height() + rows * rh + 2 * self.tree.frameWidth() + 4
        self.tree.setFixedHeight(max(2 * rh + self.tree.header().sizeHint().height(), min(want, self._tree_max)))

    def selected(self) -> list:
        out = []
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            for j in range(top.childCount()):
                ch = top.child(j)
                if ch.checkState(0) == Qt.CheckState.Checked:
                    out.append(ch.data(0, Qt.ItemDataRole.UserRole))
        return out

    def _summary_sentence(self, sel: list) -> str:
        """One plain sentence: 'New data for TRK and HOB (412 MB)'."""
        src = sel if sel else self.items
        if not src:
            return "17Lands data is up to date"
        codes_raw = list(dict.fromkeys(i.set_code for i in src))
        codes = order_sets(codes_raw, release_dates(codes_raw, fetch=False))
        dl_bytes = sum(i.size or 0 for i in sel if i.needs_download)
        if sel:
            if dl_bytes > 0:
                return f"New data for {_join_codes(codes)} ({human_size(dl_bytes)})"
            return f"New data for {_join_codes(codes)}"
        all_bytes = sum(i.size or 0 for i in self.items if i.needs_download)
        if all_bytes > 0:
            return f"New optional data for {_join_codes(codes)} ({human_size(all_bytes)})"
        return f"New data for {_join_codes(codes)}"

    def _update_buttons(self) -> None:
        sel = self.selected()
        sentence = self._summary_sentence(sel)
        self.summary_label.setText(sentence)
        all_codes = order_sets(list({i.set_code for i in (sel or self.items)}),
                               release_dates(list({i.set_code for i in (sel or self.items)}), fetch=False))
        self.summary_label.setToolTip(f"New 17Lands data for {', '.join(all_codes)}" if all_codes else "")

        blocked = sorted({i.set_code.upper() for i in sel} & self.locked_sets)
        free = not self.dl_task.running and not blocked
        self.update_btn.setText("Update")
        self.update_btn.setEnabled(free and bool(sel))
        if blocked:
            self.update_btn.setToolTip(f"{', '.join(blocked)} is being updated: wait for it to finish or untick it under Details")
        elif sel:
            n_dl = sum(1 for i in sel if i.needs_download)
            dl_bytes = sum(i.size or 0 for i in sel if i.needs_download)
            if n_dl:
                self.update_btn.setToolTip(f"Download {n_dl} file{'s' if n_dl != 1 else ''} ({human_size(dl_bytes)}) and update the set(s)")
            else:
                self.update_btn.setToolTip(f"Load {len(sel)} local file{'s' if len(sel) != 1 else ''} and update the set(s)")
        else:
            self.update_btn.setToolTip("Open Details and tick at least one file to update")
        self.never_btn.setEnabled(not self.dl_task.running and bool(self.items))
        self.later_btn.setEnabled(not self.dl_task.running)
        self.folder_btn.setEnabled(not self.dl_task.running)
        self.tree.setEnabled(not self.dl_task.running)

    def hide_panel(self) -> None:
        self.details_btn.setChecked(False)
        self.setVisible(False)
        self.result_label.setText("")
        self.result_label.setVisible(False)

    def dismiss(self) -> None:
        fn = getattr(self.api, "dismiss_datasets", None)
        if fn is not None and self.items:
            try:
                fn(self.items)
                self.logMessage.emit(f"17Lands data: {len(self.items)} file version(s) will not be announced again")
            except Exception as e:  # noqa: BLE001 - cosmetic
                self.logMessage.emit(f"could not remember the choice: {e}")
        self.items = []
        self.checkCompleted.emit([])
        self.hide_panel()

    # ------------------------------------------------------------------ update / download
    def trigger_update(self) -> None:
        """Start the unified Update flow for the ticked items (or fallback standalone download if not wired to SetsTab)."""
        sel = self.selected()
        if not sel or self.dl_task.running:
            return
        blocked = sorted({i.set_code.upper() for i in sel} & self.locked_sets)
        if blocked:
            return
        if self._delegate_update:
            sel_urls = {i.url for i in sel}
            self.items = [i for i in self.items if i.url not in sel_urls]
            self.details_btn.setChecked(False)
            self.setVisible(False)
            self.updateRequested.emit(list(sel))
            return
        self.download()

    def download(self) -> None:
        """Standalone download fallback (when DatasetPanel is used without SetsTab)."""
        if self._delegate_update:
            self.trigger_update()
            return
        fn = getattr(self.api, "download_datasets", None)
        sel = self.selected()
        if fn is None or not sel or self.dl_task.running:
            return
        data_dir = self.data_dir()
        self.logMessage.emit(f"=== Download 17Lands data into {data_dir} ===")
        self.strip.setVisible(True)
        self.strip.begin("Starting download…")
        self.result_label.setText("")
        self.result_label.setVisible(False)

        def job(progress, cancel):
            return fn(sel, data_dir, progress=progress, cancel=cancel)
        self.dl_task.run(job, label="download 17Lands data")
        self._update_buttons()

    def _on_download_error(self, tb: str) -> None:
        self.strip.end("Failed")
        self.strip.setVisible(False)
        self.errorOccurred.emit("Download failed: " + (tb.strip().splitlines() or ["?"])[-1], tb)

    def _on_download_result(self, rep: object) -> None:
        self.strip.end("Done" if not getattr(rep, "cancelled", False) else "Cancelled")
        self.strip.setVisible(False)
        parts = []
        if getattr(rep, "downloaded", None):
            parts.append(f"Downloaded {len(rep.downloaded)} file(s) ({getattr(rep, 'nbytes', 0) / 1e6:,.1f} MB)")
        if getattr(rep, "failed", None):
            parts.append(f"{len(rep.failed)} failed")
        if getattr(rep, "cancelled", False):
            parts.append("cancelled")
        msg = "; ".join(parts) or "Done"
        for name, err in getattr(rep, "failed", []):
            msg += f"\nFailed: {name}: {err}"
            self.logMessage.emit(f"Download failed: {name}: {err}")
        self.logMessage.emit(msg.splitlines()[0])
        done_names = {p.replace("\\", "/").rsplit("/", 1)[-1] for p in getattr(rep, "downloaded", [])}
        reg_only = {
            i.url for i in self.items
            if i.status == "unregistered" and i.local_path
            and any(f.path == i.local_path for f in getattr(rep, "registered", []))
        }
        self.items = [i for i in self.items if i.name not in done_names and i.url not in reg_only]
        if self.items:
            self.populate(self.items, show=True, keep_details=self.details_btn.isChecked())
        else:
            self.tree.clear()
            self.details_btn.setChecked(False)
            self.details_box.setVisible(False)
            self.never_btn.setVisible(False)
            self.later_btn.setText("Close")
            self.summary_label.setText("17Lands data")
        self.result_label.setText(msg)
        self.result_label.setVisible(bool(msg))
        self.statusMessage.emit(msg.splitlines()[0])
        if getattr(rep, "registered", None):
            self.filesRegistered.emit()
        self._update_buttons()

    def wait(self, ms: int = 8000) -> None:
        self.check_task.wait(ms)
        self.dl_task.wait(ms)
