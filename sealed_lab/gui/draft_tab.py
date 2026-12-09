"""The "Draft" tab: descriptive PremierDraft pick statistics paired with model card values.

Shows a sortable, filterable pick-list table per set:
  - Card name (with floating card preview on hover/click), Color, Rarity, MV
  - Model card value (pp) for Best of 1 or Best of 3
  - ATA (mean 1-based pick position)
  - Taken-when-seen (TWS) by pick band: P1-5, P6-9, P10-14
  - Wheel probability (share of opened packs still containing the card at pick 9)
  - Value vs Pick flag ("Drafted later" / "Drafted earlier")

All figures are descriptive/observed only; the deck builder never uses pick positions.
"""
from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import QAbstractTableModel, QEvent, QModelIndex, QSortFilterProxyModel, Qt, QTimer, Signal
from PySide6.QtGui import QBrush
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from . import helptext as H
from .deckbuilder import ImageStore
from .widgets import (
    BusyStrip,
    ElidedCombo,
    ElidedLabel,
    FloatingCardPreview,
    FullTextTipDelegate,
    muted,
    new_settings,
    semantic,
    short_error,
    sized_font,
)
from .workers import TaskController

log = logging.getLogger(__name__)

FORMATS = ("bo1", "bo3")
OBSERVED_NOTE = "Observed PremierDraft pick statistics and model card values only; the builder does not use pick positions."

RARITY_TITLE = {"common": "Common", "uncommon": "Uncommon", "rare": "Rare", "mythic": "Mythic"}
RARITY_ORDER = {"common": 0, "uncommon": 1, "rare": 2, "mythic": 3}

COLOR_GROUPS = [
    ("All colors", ""),
    ("White", "W"),
    ("Blue", "U"),
    ("Black", "B"),
    ("Red", "R"),
    ("Green", "G"),
    ("Multicolor", "gold"),
    ("Colorless", "colorless"),
    ("Land", "land"),
]
FLAG_FILTERS = [
    ("All cards", ""),
    ("Drafted later", "later"),
    ("Drafted earlier", "earlier"),
    ("Flagged (either)", "flagged"),
]

COL_CARD = 0
COL_COLOR = 1
COL_RARITY = 2
COL_MV = 3
COL_VALUE = 4
COL_ATA = 5
COL_TWS_1_5 = 6
COL_TWS_6_9 = 7
COL_TWS_10_14 = 8
COL_WHEEL = 9
COL_FLAG = 10

HEADERS = [
    "Card",
    "Color",
    "Rarity",
    "MV",
    "Value (pp)",
    "ATA",
    "P1–5 TWS",
    "P6–9 TWS",
    "P10–14 TWS",
    "Wheel %",
    "Value vs Pick",
]
HEADER_TIPS = [
    "Hover or click a card to preview it",
    "Card color identity / group",
    "Card rarity",
    "Mana value",
    "Model card value in percentage points of win rate per copy (selected format)",
    "Average Taken At: mean 1-based pick position when drafted in PremierDraft",
    "Taken-when-seen rate during picks 1–5 (taken / seen)",
    "Taken-when-seen rate during picks 6–9 (taken / seen)",
    "Taken-when-seen rate during picks 10–14 (taken / seen)",
    "Wheel probability: share of packs opening the card at pick 1 where it is still there at pick 9",
    "Flagged when model value clearly differs from the within-rarity isotonic value-vs-ATA curve",
]


def _pts(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "—"
    return f"{x:+.{digits}f}".replace("-", "−")


def _pct(x: float | None, digits: int = 0) -> str:
    if x is None:
        return "—"
    return f"{100.0 * x:.{digits}f}%"


def _color_group(row: dict) -> str:
    if row.get("is_land"):
        return "land"
    cols = str(row.get("colors") or "")
    if not cols:
        return "colorless"
    if len(cols) > 1:
        return "gold"
    return cols


def _color_display(row: dict) -> str:
    cols = str(row.get("colors") or "")
    if row.get("is_land"):
        return f"Land ({cols})" if cols else "Land"
    return cols or "C"


def _flag_label(flag: str) -> str:
    if flag == "later":
        return "Drafted later"
    if flag == "earlier":
        return "Drafted earlier"
    return ""


class DraftTableModel(QAbstractTableModel):
    """Table model for PremierDraft pick statistics + model card values."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows: list[dict] = []
        self.value_fmt: str | None = None

    def set_rows(self, rows: list[dict], value_fmt: str | None) -> None:
        self.beginResetModel()
        self.rows = list(rows)
        self.value_fmt = value_fmt
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(HEADERS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal:
            if role == Qt.ItemDataRole.DisplayRole:
                return HEADERS[section]
            if role == Qt.ItemDataRole.ToolTipRole:
                return HEADER_TIPS[section]
        return None

    def _display(self, r: dict, c: int) -> str:
        if c == COL_CARD:
            return str(r.get("name") or "")
        if c == COL_COLOR:
            return _color_display(r)
        if c == COL_RARITY:
            rar = str(r.get("rarity") or "").lower()
            return RARITY_TITLE.get(rar, rar.capitalize() if rar else "—")
        if c == COL_MV:
            if r.get("is_land"):
                return "—"
            mv = r.get("mana_value")
            if mv is None:
                return "—"
            return str(int(mv)) if float(mv).is_integer() else f"{float(mv):.1f}"
        if c == COL_VALUE:
            return _pts(r.get("value_pp"), 1)
        if c == COL_ATA:
            ata = r.get("ata")
            return "—" if ata is None else f"{float(ata):.2f}"
        if c == COL_TWS_1_5:
            return _pct(r.get("tws_p1_5"), 0)
        if c == COL_TWS_6_9:
            return _pct(r.get("tws_p6_9"), 0)
        if c == COL_TWS_10_14:
            return _pct(r.get("tws_p10_14"), 0)
        if c == COL_WHEEL:
            return _pct(r.get("wheel_prob"), 0)
        if c == COL_FLAG:
            return _flag_label(str(r.get("pick_flag") or ""))
        return ""

    def _sort_key(self, r: dict, c: int):
        if c == COL_CARD:
            return str(r.get("name") or "").casefold()
        if c == COL_COLOR:
            return _color_display(r).casefold()
        if c == COL_RARITY:
            rar = str(r.get("rarity") or "").lower()
            return RARITY_ORDER.get(rar, 9)
        if c == COL_MV:
            if r.get("is_land") or r.get("mana_value") is None:
                return None
            return float(r["mana_value"])
        if c == COL_VALUE:
            v = r.get("value_pp")
            return None if v is None else float(v)
        if c == COL_ATA:
            v = r.get("ata")
            return None if v is None else float(v)
        if c == COL_TWS_1_5:
            v = r.get("tws_p1_5")
            return None if v is None else float(v)
        if c == COL_TWS_6_9:
            v = r.get("tws_p6_9")
            return None if v is None else float(v)
        if c == COL_TWS_10_14:
            v = r.get("tws_p10_14")
            return None if v is None else float(v)
        if c == COL_WHEEL:
            v = r.get("wheel_prob")
            return None if v is None else float(v)
        if c == COL_FLAG:
            flag = str(r.get("pick_flag") or "")
            if not flag:
                return None
            res = r.get("resid_pp")
            # Sort "later" (positive residual) above "earlier" (negative residual) when descending
            if res is not None:
                return float(res)
            return 1.0 if flag == "later" else -1.0
        return None

    def _tooltip(self, r: dict, c: int) -> str | None:
        name = str(r.get("name") or "")
        if c == COL_VALUE:
            v = r.get("value_pp")
            if v is None:
                return f"{name}: no model card value available."
            se = r.get("se_pp")
            ex = r.get("exposure")
            fmt_s = (self.value_fmt or "").upper()
            parts = [f"{name}: {_pts(v, 2)} pp ({fmt_s})" if fmt_s else f"{name}: {_pts(v, 2)} pp"]
            if se is not None:
                parts.append(f"SE {float(se):.2f} pp")
            if ex is not None:
                parts.append(f"exposure {int(round(float(ex))):,}")
            return " · ".join(parts)
        if c == COL_ATA:
            ata = r.get("ata")
            takes = int(r.get("takes") or 0)
            seen = int(r.get("seen") or 0)
            tws = r.get("tws")
            tws_s = f" · overall TWS {_pct(tws, 1)}" if tws is not None else ""
            if ata is None:
                return f"{name}: {takes:,} takes / {seen:,} seen"
            return f"{name}: ATA {float(ata):.2f} ({takes:,} takes / {seen:,} seen{tws_s})"
        if c == COL_TWS_1_5:
            t, s = int(r.get("takes_p1_5") or 0), int(r.get("seen_p1_5") or 0)
            return f"Picks 1–5: {t:,} taken / {s:,} seen ({_pct(r.get('tws_p1_5'), 1)})"
        if c == COL_TWS_6_9:
            t, s = int(r.get("takes_p6_9") or 0), int(r.get("seen_p6_9") or 0)
            return f"Picks 6–9: {t:,} taken / {s:,} seen ({_pct(r.get('tws_p6_9'), 1)})"
        if c == COL_TWS_10_14:
            t, s = int(r.get("takes_p10_14") or 0), int(r.get("seen_p10_14") or 0)
            return f"Picks 10–14: {t:,} taken / {s:,} seen ({_pct(r.get('tws_p10_14'), 1)})"
        if c == COL_WHEEL:
            w, o = int(r.get("n_wheeled") or 0), int(r.get("n_opened") or 0)
            return f"Wheeled in {w:,} of {o:,} opened packs ({_pct(r.get('wheel_prob'), 1)})"
        if c == COL_FLAG:
            flag = str(r.get("pick_flag") or "")
            exp = r.get("expected_pp")
            res = r.get("resid_pp")
            z = r.get("z")
            if flag or res is not None:
                head = _flag_label(flag) or "Near expected value for its pick position"
                bits = [head]
                if r.get("value_pp") is not None and exp is not None:
                    bits.append(f"Value {_pts(r['value_pp'], 2)} pp vs expected {_pts(exp, 2)} pp")
                if res is not None:
                    zs = f" (z = {float(z):+.1f})" if z is not None else ""
                    bits.append(f"Gap {_pts(res, 2)} pp{zs}")
                return "\n".join(bits)
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        r, c = self.rows[index.row()], index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            return self._display(r, c)
        if role == Qt.ItemDataRole.UserRole:
            return self._sort_key(r, c)
        if role == Qt.ItemDataRole.TextAlignmentRole and c in (COL_MV, COL_VALUE, COL_ATA, COL_TWS_1_5, COL_TWS_6_9, COL_TWS_10_14, COL_WHEEL):
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.ForegroundRole:
            if c == COL_VALUE and r.get("value_pp") is not None:
                return QBrush(semantic()["good" if float(r["value_pp"]) >= 0.0 else "bad"])
            if c == COL_FLAG:
                flag = str(r.get("pick_flag") or "")
                if flag == "later":
                    return QBrush(semantic()["good"])
                if flag == "earlier":
                    return QBrush(semantic()["bad"])
        if role == Qt.ItemDataRole.ToolTipRole:
            return self._tooltip(r, c)
        return None


class DraftFilterProxy(QSortFilterProxyModel):
    """Filters by card name, color group, rarity, and value-vs-pick flag; sorts numerically with None always last."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.text = ""
        self.color = ""
        self.rarity = ""
        self.flag = ""
        self.setSortRole(Qt.ItemDataRole.UserRole)
        self.setSortCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)

    def set_filters(self, text: str, color: str, rarity: str, flag: str) -> None:
        self.text = text.strip().casefold()
        self.color = color
        self.rarity = rarity
        self.flag = flag
        self.invalidate()

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:
        r = self.sourceModel().rows[source_row]
        if self.text and self.text not in str(r.get("name") or "").casefold():
            return False
        if self.color and _color_group(r) != self.color:
            return False
        if self.rarity and str(r.get("rarity") or "").lower() != self.rarity:
            return False
        if self.flag:
            pf = str(r.get("pick_flag") or "")
            if self.flag == "flagged":
                if not pf:
                    return False
            elif pf != self.flag:
                return False
        return True

    def lessThan(self, left: QModelIndex, right: QModelIndex) -> bool:
        lv = self.sourceModel().data(left, Qt.ItemDataRole.UserRole)
        rv = self.sourceModel().data(right, Qt.ItemDataRole.UserRole)
        l_none = lv is None
        r_none = rv is None
        if l_none or r_none:
            if l_none and r_none:
                return False
            return r_none if self.sortOrder() == Qt.SortOrder.AscendingOrder else l_none
        return lv < rv


class PickListPanel(QWidget):
    """Reusable PremierDraft pick-list panel (sortable/filterable table + card preview + empty states).

    Shared by both `DraftTab` and `DraftAssistantTab` so there is one copy of the pick-list logic.
    """

    statusMessage = Signal(str)
    errorOccurred = Signal(str, str)
    loaded = Signal(dict)

    _BUSY_BACKOFF_MS = (2500, 5000, 10000, 30000)

    def __init__(self, api: Any, parent: QWidget | None = None):
        super().__init__(parent)
        self.api = api
        self.calculating: set[str] = set()
        self._cache: dict[tuple[str, str], dict] = {}
        self.current: dict | None = None
        self._set_code: str = ""
        self._fmt: str = "bo1"
        self._loaded_key: tuple[str, str] | None = None
        self._task_key: tuple[str, str] | None = None
        self._pending_req: tuple[tuple[str, str], bool] | None = None
        self._busy_key: tuple[str, str] | None = None
        self._busy_attempt: int = 0

        self._busy_timer = QTimer(self)
        self._busy_timer.setSingleShot(True)
        self._busy_timer.setInterval(self._BUSY_BACKOFF_MS[0])
        self._busy_timer.timeout.connect(self._retry_busy)

        self.task = TaskController(self)
        self.task.started.connect(self._on_started)
        self.task.progress.connect(lambda f, m: self.strip.update_progress(f, m))
        self.task.result.connect(self._on_result)
        self.task.error.connect(self._on_error)
        self.task.cancelled.connect(lambda: self.strip.end("Cancelled"))
        self.task.ended.connect(self._on_ended)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        # ---- Busy strip
        self.strip = BusyStrip()
        self.strip.cancelRequested.connect(self.task.cancel)
        root.addWidget(self.strip)

        # ---- Provisional notice (shown only for pick-only / provisional models)
        self.prov_banner = muted(
            QLabel("Provisional values — built from 17Lands pick data only (no game results yet); card values are rougher than full models.")
        )
        self.prov_banner.setWordWrap(True)
        self.prov_banner.setFont(sized_font(self.font(), -1))
        self.prov_banner.setVisible(False)
        root.addWidget(self.prov_banner)

        # ---- Filter row (hidden when no pick data is shown)
        self.filter_bar = QWidget()
        f_lay = QHBoxLayout(self.filter_bar)
        f_lay.setContentsMargins(0, 0, 0, 0)
        f_lay.setSpacing(8)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search a card by name")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setToolTip("Filter cards by name")
        f_lay.addWidget(self.search_edit, 1)

        self.color_combo = QComboBox()
        for label, val in COLOR_GROUPS:
            self.color_combo.addItem(label, val)
        self.color_combo.setToolTip("Filter by color group")
        f_lay.addWidget(self.color_combo)

        self.rarity_combo = QComboBox()
        self.rarity_combo.addItem("All rarities", "")
        for key, label in RARITY_TITLE.items():
            self.rarity_combo.addItem(label, key)
        self.rarity_combo.setToolTip("Filter by rarity")
        f_lay.addWidget(self.rarity_combo)

        self.flag_combo = QComboBox()
        for label, val in FLAG_FILTERS:
            self.flag_combo.addItem(label, val)
        self.flag_combo.setToolTip("Filter by value-vs-pick flag")
        f_lay.addWidget(self.flag_combo)

        self.count_label = muted(ElidedLabel(""))
        self.count_label.setFont(sized_font(self.font(), -1))
        f_lay.addWidget(self.count_label)
        root.addWidget(self.filter_bar)

        # ---- Plain message for missing pick data / no set / calculating
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        muted(self.message)
        root.addWidget(self.message, 1)

        # ---- Pick-list table
        self.model = DraftTableModel(self)
        self.proxy = DraftFilterProxy(self)
        self.proxy.setSourceModel(self.model)

        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setMouseTracking(True)
        self.table.viewport().installEventFilter(self)
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(False)
        self.table.setItemDelegate(FullTextTipDelegate(self.table))
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        hh = self.table.horizontalHeader()
        hh.setStretchLastSection(False)
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hh.setSectionResizeMode(COL_CARD, QHeaderView.ResizeMode.Stretch)
        hh.setMinimumSectionSize(44)
        fm = hh.fontMetrics()
        for col in range(1, len(HEADERS)):
            self.table.setColumnWidth(col, max(64, fm.horizontalAdvance(HEADERS[col]) + 36))
        self.table.setColumnWidth(COL_RARITY, max(64, fm.horizontalAdvance("Uncommon") + 28))      # ("Uncommon" is the longest rarity name)
        self.table.setColumnWidth(COL_FLAG, max(116, fm.horizontalAdvance("Drafted earlier") + 28))
        self.table.sortByColumn(COL_VALUE, Qt.SortOrder.DescendingOrder)
        root.addWidget(self.table, 1)

        # ---- Observed-only footer note
        self.note_label = muted(QLabel(OBSERVED_NOTE))
        self.note_label.setWordWrap(True)
        self.note_label.setFont(sized_font(self.font(), -1))
        root.addWidget(self.note_label)

        # ---- Floating card preview
        self.store = ImageStore.for_api(api)
        self.hover_popup = FloatingCardPreview(self.store, self)

        # ---- Wiring
        self.search_edit.textChanged.connect(self._apply_filters)
        self.color_combo.currentIndexChanged.connect(self._apply_filters)
        self.rarity_combo.currentIndexChanged.connect(self._apply_filters)
        self.flag_combo.currentIndexChanged.connect(self._apply_filters)
        self.table.entered.connect(self._on_card_hovered)
        self.table.clicked.connect(self._on_card_hovered)
        self.table.selectionModel().currentRowChanged.connect(lambda cur, _prev: self._on_card_hovered(cur))
        self.table.verticalScrollBar().valueChanged.connect(lambda _v: self.hover_popup.hide())

        self._show_message("Choose a set to view PremierDraft pick statistics.")

    def set_code(self) -> str:
        return self._set_code

    def fmt(self) -> str:
        return self._fmt

    def key(self) -> tuple[str, str] | None:
        return (self._set_code, self._fmt) if self._set_code else None

    def _reset_busy_backoff(self) -> None:
        self._busy_attempt = 0
        self._busy_timer.setInterval(self._BUSY_BACKOFF_MS[0])

    def set_selection(self, set_code: str, fmt: str, *, load_now: bool = True, refresh: bool = False) -> None:
        new_sc = str(set_code or "").upper()
        new_fm = "bo3" if fmt == "bo3" else "bo1"
        if (new_sc, new_fm) != (self._set_code, self._fmt):
            self._busy_key = None
            self._busy_timer.stop()
            self._reset_busy_backoff()
        self._set_code = new_sc
        self._fmt = new_fm
        if not self._set_code:
            self.current = None
            self._loaded_key = None
            self._show_message("No sets are tracked yet. Add a set on the Sets tab.")
            return
        if self._set_code in self.calculating:
            self._loaded_key = None
            self._show_message(f"{self._set_code} is being recalculated: draft statistics will be available when it finishes.")
            return
        if load_now:
            self.load(refresh=refresh)

    def invalidate_set(self, set_code: str) -> None:
        sc = set_code.upper()
        for k in [k for k in self._cache if k[0] == sc]:
            del self._cache[k]
        if self._loaded_key and self._loaded_key[0] == sc:
            self._loaded_key = None

    def set_calculating(self, sets: set[str]) -> None:
        self.calculating = {s.upper() for s in sets}
        if self._set_code in self.calculating:
            self._loaded_key = None
            self._busy_key = None
            self._busy_timer.stop()
            self._reset_busy_backoff()
            self._show_message(f"{self._set_code} is being recalculated: draft statistics will be available when it finishes.")
        elif self.isVisible():
            if self._busy_key and self._busy_key[0] not in self.calculating:
                self._busy_key = None
                self._busy_timer.stop()
                self._reset_busy_backoff()
            self.load()

    def _show_message(self, text: str) -> None:
        self.hover_popup.hide()
        self.prov_banner.setVisible(False)
        self.message.setText(text)
        self.message.setVisible(True)
        self.filter_bar.setVisible(False)
        self.table.setVisible(False)

    def _show_table(self) -> None:
        self.message.setVisible(False)
        self.filter_bar.setVisible(True)
        self.table.setVisible(True)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self.load)

    def hideEvent(self, event) -> None:
        self.hover_popup.hide()
        super().hideEvent(event)

    def eventFilter(self, obj, event) -> bool:
        if obj is self.table.viewport() and event.type() == QEvent.Type.Leave:
            self.hover_popup.hide()
        return super().eventFilter(obj, event)

    def wait(self, ms: int = 8000) -> None:
        self._busy_timer.stop()
        self.task.wait(ms)

    # ------------------------------------------------------------------ loading
    def load(self, refresh: bool = False) -> None:
        k = self.key()
        if k is None or k[0] in self.calculating:
            return
        if not refresh and k in self._cache:
            self.current = self._cache[k]
            if self._loaded_key != k:
                self._loaded_key = k
                self._render()
            return
        if self.task.running:
            if k != self._task_key or refresh:
                self._pending_req = (k, bool(refresh))
            return
        self._pending_req = None
        if refresh:
            for ck in [ck for ck in self._cache if ck[0] == k[0]]:
                del self._cache[ck]
            self._loaded_key = None
        sc, fm = k
        self._task_key = k

        def job(progress, cancel):
            _ = (progress, cancel)
            return self.api.draft_stats(sc, fmt=fm, refresh=refresh)

        self.task.run(job, label=f"draft stats {sc} {fm}")

    def _on_started(self) -> None:
        self.strip.begin("Loading PremierDraft pick statistics…")

    def _on_result(self, data: object) -> None:
        if not isinstance(data, dict):
            return
        sc = str(data.get("set_code") or (self._task_key[0] if self._task_key else ""))
        fm = str(data.get("fmt") or (self._task_key[1] if self._task_key else "bo1"))
        self._cache[(sc, fm)] = data
        if self._busy_key == (sc, fm):
            self._busy_key = None
            self._busy_timer.stop()
        self._reset_busy_backoff()
        self.strip.end("Ready")
        if self.key() == (sc, fm):
            self.current = data
            self._loaded_key = (sc, fm)
            self._render()
            self.loaded.emit(data)

    def _on_error(self, tb: str) -> None:
        if "SetBusy" in tb:
            self._busy_key = self._task_key
            if self._pending_req is not None and self._pending_req[0] == self._busy_key:
                self._pending_req = None
            self.strip.end("Waiting for the calculation")
            delay = self._BUSY_BACKOFF_MS[min(self._busy_attempt, len(self._BUSY_BACKOFF_MS) - 1)]
            self._busy_attempt = min(self._busy_attempt + 1, len(self._BUSY_BACKOFF_MS) - 1)
            self._busy_timer.setInterval(delay)
            self._busy_timer.start()
            return
        self.strip.end("Failed")
        if self._task_key is None or self._task_key == self.key():
            self._show_message("Draft statistics could not be loaded (see the error message).")
        self.errorOccurred.emit(short_error(tb), tb)

    def _retry_busy(self) -> None:
        k = self.key()
        self._busy_key = None
        if k is not None and k[0] not in self.calculating and self.isVisible() and not self.task.running:
            self.load()

    def _on_ended(self) -> None:
        if self._pending_req is not None and not self.task.running:
            req_key, req_refresh = self._pending_req
            self._pending_req = None
            if req_key == self.key() and req_key[0] not in self.calculating:
                self.load(refresh=req_refresh)
                return
        k = self.key()
        if k is not None and k in self._cache and self._loaded_key != k:
            self.load()
        elif k is not None and k not in self._cache and k[0] not in self.calculating and self.isVisible() and self._loaded_key != k:
            if k == self._busy_key:
                return  # wait for set_calculating or _busy_timer instead of spinning
            if not self.message.text().startswith("Draft statistics could not"):
                self.load()

    # ------------------------------------------------------------------ rendering & filtering
    def _render(self) -> None:
        data = self.current
        if data is None or not data.get("available") or not data.get("cards"):
            reason = (data or {}).get("reason") or f"No PremierDraft pick data is available for {self._set_code}."
            self.model.set_rows([], None)
            self._show_message(reason)
            return

        val_fmt = data.get("value_fmt")
        self.model.set_rows(data["cards"], val_fmt)
        self.prov_banner.setVisible(bool(data.get("provisional")))
        if val_fmt is None:
            self.table.sortByColumn(COL_ATA, Qt.SortOrder.AscendingOrder)
        self._apply_filters()
        self._show_table()

    def _apply_filters(self) -> None:
        self.proxy.set_filters(
            self.search_edit.text(),
            str(self.color_combo.currentData() or ""),
            str(self.rarity_combo.currentData() or ""),
            str(self.flag_combo.currentData() or ""),
        )
        self._update_count_label()

    def _update_count_label(self) -> None:
        shown = self.proxy.rowCount()
        total = self.model.rowCount()
        parts = [f"{shown} of {total} cards"]
        data = self.current or {}
        n_drafts = int(data.get("n_drafts") or 0)
        if n_drafts > 0:
            parts.append(f"{n_drafts:,} drafts")
        n_later = int(data.get("n_later") or 0)
        n_earlier = int(data.get("n_earlier") or 0)
        if n_later or n_earlier:
            parts.append(f"{n_later} later · {n_earlier} earlier")
        self.count_label.setText(" · ".join(parts))

    # ------------------------------------------------------------------ hover card preview
    def row_for(self, proxy_index: QModelIndex) -> dict | None:
        if not proxy_index.isValid():
            return None
        src = self.proxy.mapToSource(proxy_index)
        if not src.isValid() or not (0 <= src.row() < len(self.model.rows)):
            return None
        return self.model.rows[src.row()]

    def _on_card_hovered(self, idx: QModelIndex) -> None:
        if not self.isVisible():
            return
        r = self.row_for(idx)
        if r is None:
            self.hover_popup.hide()
            return
        sc = self._set_code
        if not sc:
            return
        name = str(r.get("name") or "")
        bits = [f"<b>{name}</b>"]
        line1 = []
        if r.get("value_pp") is not None:
            fmt_s = str((self.current or {}).get("value_fmt") or self._fmt).upper()
            line1.append(f"Value ({fmt_s}): {_pts(r['value_pp'], 1)} pp")
        if r.get("ata") is not None:
            line1.append(f"ATA: {float(r['ata']):.2f}")
        if r.get("wheel_prob") is not None:
            line1.append(f"Wheel: {_pct(r['wheel_prob'], 0)}")
        if line1:
            bits.append(" · ".join(line1))
        tws_bits = [
            f"P1–5 {_pct(r.get('tws_p1_5'), 0)}",
            f"P6–9 {_pct(r.get('tws_p6_9'), 0)}",
            f"P10–14 {_pct(r.get('tws_p10_14'), 0)}",
        ]
        bits.append("TWS: " + " · ".join(tws_bits))
        flag = str(r.get("pick_flag") or "")
        if flag:
            gap = f" ({_pts(r.get('resid_pp'), 1)} pp vs expected)" if r.get("resid_pp") is not None else ""
            bits.append(f"<i>{_flag_label(flag)}{gap}</i>")
        self.hover_popup.show_card(sc, name, "<br>".join(bits))


class DraftTab(QWidget):
    """Top-level Draft tab displaying PremierDraft pick statistics and model values."""

    logMessage = Signal(str)
    statusMessage = Signal(str)
    errorOccurred = Signal(str, str)

    def __init__(self, api: Any, parent: QWidget | None = None):
        super().__init__(parent)
        self.api = api
        self.statuses: dict[str, Any] = {}
        self.calculating: set[str] = set()
        self._built: dict[str, tuple[str | None, tuple[str, ...]]] = {}
        self._fmt_user: dict[str, str] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        # ---- Header bar
        head = QHBoxLayout()
        head.setSpacing(10)
        title = QLabel("Draft")
        title.setFont(sized_font(self.font(), 3, bold=True))
        head.addWidget(title)
        head.addSpacing(4)
        head.addWidget(QLabel("Set"))
        self.set_combo = ElidedCombo()
        self.set_combo.setToolTip("Choose a set to view its PremierDraft pick statistics")
        self.set_combo.activated.connect(self._on_set_chosen)
        head.addWidget(self.set_combo)
        head.addSpacing(8)
        self.fmt_bo1 = QRadioButton("Best of 1")
        self.fmt_bo3 = QRadioButton("Best of 3")
        self.fmt_bo1.setToolTip(H.FORMAT_BO1_LABEL)
        self.fmt_bo3.setToolTip(H.FORMAT_BO3_LABEL)
        self.fmt_group = QButtonGroup(self)
        for rb in (self.fmt_bo1, self.fmt_bo3):
            self.fmt_group.addButton(rb)
            head.addWidget(rb)
        self.fmt_bo1.setChecked(True)
        self.fmt_bo1.clicked.connect(lambda: self._on_format_clicked("bo1"))
        self.fmt_bo3.clicked.connect(lambda: self._on_format_clicked("bo3"))
        head.addStretch(1)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setToolTip("Recompute pick statistics from the PremierDraft pick file(s)")
        self.refresh_btn.clicked.connect(lambda: self.load(refresh=True))
        head.addWidget(self.refresh_btn)
        root.addLayout(head)

        # ---- Shared PickListPanel
        self.panel = PickListPanel(api, self)
        self.panel.errorOccurred.connect(self.errorOccurred)
        self.panel.statusMessage.connect(self.statusMessage)
        self.panel.task.started.connect(self._update_controls)
        self.panel.task.ended.connect(self._update_controls)
        root.addWidget(self.panel, 1)

        # Forward public widget/controller references for backwards compatibility with callers & tests
        self.strip = self.panel.strip
        self.task = self.panel.task
        self.filter_bar = self.panel.filter_bar
        self.search_edit = self.panel.search_edit
        self.color_combo = self.panel.color_combo
        self.rarity_combo = self.panel.rarity_combo
        self.flag_combo = self.panel.flag_combo
        self.count_label = self.panel.count_label
        self.message = self.panel.message
        self.model = self.panel.model
        self.proxy = self.panel.proxy
        self.table = self.panel.table
        self.note_label = self.panel.note_label
        self.store = self.panel.store
        self.hover_popup = self.panel.hover_popup
        self._cache = self.panel._cache
        self._busy_timer = self.panel._busy_timer

        self._update_controls()

    # Forward mutable state attributes to the shared PickListPanel
    @property
    def current(self) -> dict | None:
        return self.panel.current

    @current.setter
    def current(self, val: dict | None) -> None:
        self.panel.current = val

    @property
    def _loaded_key(self) -> tuple[str, str] | None:
        return self.panel._loaded_key

    @_loaded_key.setter
    def _loaded_key(self, val: tuple[str, str] | None) -> None:
        self.panel._loaded_key = val

    @property
    def _task_key(self) -> tuple[str, str] | None:
        return self.panel._task_key

    @_task_key.setter
    def _task_key(self, val: tuple[str, str] | None) -> None:
        self.panel._task_key = val

    @property
    def _busy_key(self) -> tuple[str, str] | None:
        return self.panel._busy_key

    @_busy_key.setter
    def _busy_key(self, val: tuple[str, str] | None) -> None:
        self.panel._busy_key = val

    # ------------------------------------------------------------------ state helpers
    def fmt(self) -> str:
        return "bo1" if self.fmt_bo1.isChecked() else "bo3"

    def set_code(self) -> str:
        return str(self.set_combo.currentData() or "")

    def key(self) -> tuple[str, str] | None:
        sc = self.set_code()
        return (sc, self.fmt()) if sc else None

    def _show_message(self, text: str) -> None:
        self.panel._show_message(text)
        self._update_controls()

    def _update_controls(self) -> None:
        sc = self.set_code()
        st = self.statuses.get(sc)
        have = set(getattr(st, "formats", []) or []) if st is not None else set()
        if not have and self.panel.current is not None and self.panel.current.get("set_code") == sc:
            have = set(self.panel.current.get("available_formats") or [])
        gone = dict(getattr(st, "no_sealed", None) or {}) if st is not None else {}
        for f, rb in (("bo1", self.fmt_bo1), ("bo3", self.fmt_bo3)):
            rb.setEnabled(bool(sc) and (not have or f in have))
            rb.setToolTip(gone.get(f) or (H.FORMAT_BO1_LABEL if f == "bo1" else H.FORMAT_BO3_LABEL))                       # (a themed Sealed event left out: say why the format is off)
        self.refresh_btn.setEnabled(bool(sc) and not self.panel.task.running and sc not in self.calculating)

    # ------------------------------------------------------------------ sets & lifecycle
    def refresh_sets(self, statuses: list) -> None:
        """Update the set selector from the Sets tab's statuses; drop caches for sets whose model or pick files changed."""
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
                self.panel.invalidate_set(code)
            self._built[code] = stamp

        prev = self.set_code() or str(new_settings().value("draft/set", "") or "")
        self.set_combo.blockSignals(True)
        self.set_combo.clear()
        for code in self.statuses:
            self.set_combo.addItem(code, code)
        idx = self.set_combo.findData(prev)
        if idx < 0 and self.statuses:
            best = 0
            for i, code in enumerate(self.statuses):
                st = self.statuses[code]
                if any(getattr(f, "kind", "") == "draft" and getattr(f, "event", "") == "PremierDraft"
                       for f in (getattr(st, "files", None) or [])):
                    best = i
                    break
            else:
                for i, code in enumerate(self.statuses):
                    if getattr(self.statuses[code], "has_model", False):
                        best = i
                        break
            idx = best
        self.set_combo.setCurrentIndex(idx)
        self.set_combo.blockSignals(False)
        self._pick_format()

        if not self.statuses:
            self.panel.set_selection("", "bo1", load_now=False)
        else:
            self.panel.set_selection(self.set_code(), self.fmt(), load_now=self.isVisible())
        self._update_controls()

    def set_calculating(self, sets: set[str]) -> None:
        self.calculating = {s.upper() for s in sets}
        self.panel.set_calculating(self.calculating)
        self._update_controls()

    def _pick_format(self) -> None:
        sc = self.set_code()
        st = self.statuses.get(sc)
        have = list(getattr(st, "formats", []) or []) if st is not None else []
        want = self._fmt_user.get(sc) or str(new_settings().value(f"draft/fmt/{sc}", "") or "") or "bo1"
        if have and want not in have:
            want = "bo1" if "bo1" in have else have[0]
        (self.fmt_bo1 if want == "bo1" else self.fmt_bo3).setChecked(True)

    def _on_set_chosen(self, _i: int) -> None:
        self._apply_set()

    def _apply_set(self) -> None:
        new_settings().setValue("draft/set", self.set_code())
        self._pick_format()
        self._update_controls()
        self.panel.set_selection(self.set_code(), self.fmt(), load_now=self.isVisible())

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
            new_settings().setValue(f"draft/fmt/{sc}", f)
        self.panel.set_selection(self.set_code(), self.fmt(), load_now=True)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self.load)

    def hideEvent(self, event) -> None:
        self.panel.hover_popup.hide()
        super().hideEvent(event)

    def wait(self, ms: int = 8000) -> None:
        self.panel.wait(ms)

    def load(self, refresh: bool = False) -> None:
        sc = self.set_code()
        if not sc:
            return
        self.panel.set_selection(sc, self.fmt(), load_now=True, refresh=refresh)

    def _on_error(self, tb: str) -> None:
        self.panel._on_error(tb)

    def _on_ended(self) -> None:
        self.panel._on_ended()
        self._update_controls()

    def row_for(self, proxy_index: QModelIndex) -> dict | None:
        return self.panel.row_for(proxy_index)

    def _on_card_hovered(self, idx: QModelIndex) -> None:
        self.panel._on_card_hovered(idx)
