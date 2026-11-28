"""Reusable Qt panel for Provisional Draft Insights (Stage 1 pick-only stats & Stage 2 provisional values/flags).

Displays:
  - A clear mode banner ("Pick data only (no model yet)" vs "Provisional values — built from 17Lands pick data only").
  - A search box and value-vs-pick flag filter (All / Drafted later / Drafted earlier).
  - A sortable table of Card, Rarity, Color, ATA, P1-5 / P6-9 / P10-14 TWS, Wheel %, and (when `values_available=True`)
    Provisional Value (pp), Expected (pp), Gap (pp), and Flag ("Drafted later" / "Drafted earlier").
"""
from __future__ import annotations

from PySide6.QtCore import QAbstractTableModel, QEvent, QModelIndex, QSortFilterProxyModel, Qt, Signal
from PySide6.QtGui import QBrush
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from .widgets import FullTextTipDelegate, muted, semantic, sized_font

RARITY_TITLE = {"common": "Common", "uncommon": "Uncommon", "rare": "Rare", "mythic": "Mythic"}
RARITY_RANK = {"common": 0, "uncommon": 1, "rare": 2, "mythic": 3}
FLAG_LABELS = {"later": "Drafted later", "earlier": "Drafted earlier", "": ""}

COL_CARD = 0
COL_RARITY = 1
COL_COLOR = 2
COL_ATA = 3
COL_TWS_1_5 = 4
COL_TWS_6_9 = 5
COL_TWS_10_14 = 6
COL_WHEEL = 7
COL_VALUE = 8
COL_EXPECTED = 9
COL_GAP = 10
COL_FLAG = 11
VALUE_COLS = (COL_VALUE, COL_EXPECTED, COL_GAP, COL_FLAG)

HEADERS_PROVISIONAL = [
    "Card", "Rarity", "Color", "ATA",
    "P1–5 TWS", "P6–9 TWS", "P10–14 TWS", "Wheel %",
    "Provisional Value", "Expected", "Gap", "Flag",
]
HEADERS_MODEL = [
    "Card", "Rarity", "Color", "ATA",
    "P1–5 TWS", "P6–9 TWS", "P10–14 TWS", "Wheel %",
    "Model Value", "Expected", "Gap", "Flag",
]
HEADER_TIPS = [
    "Card name (hover or click to preview)",
    "Card rarity",
    "Card color(s)",
    "Average Taken At: mean 1-based pick position within the pack",
    "Taken-when-seen rate on picks 1–5",
    "Taken-when-seen rate on picks 6–9",
    "Taken-when-seen rate on picks 10–14",
    "Estimated wheel probability: packs where the card was seen at pick 9 divided by packs where it was opened at pick 1",
    "Provisional per-copy card value in percentage points of win rate (built from pick data only)",
    "Within-rarity expected value (pp) for cards drafted at this ATA (decreasing isotonic curve)",
    "Value minus expected value (pp); hover a cell for its 95% confidence interval",
    "Value-vs-pick flag: Drafted later (positive gap, 95% CI above 0) or Drafted earlier (negative gap, 95% CI below 0)",
]


def _fmt_pp(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x:+.1f}".replace("-", "−")


def _fmt_pct(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x * 100.0:.0f}%"


class ProvisionalDraftModel(QAbstractTableModel):
    """Table model for provisional Draft insights; `Qt.UserRole` stores numeric sort keys."""

    def __init__(self, data: dict | None = None, parent=None):
        super().__init__(parent)
        self.rows: list[dict] = []
        self.values_available: bool = False
        self.provisional: bool = True
        if data is not None:
            self.set_data(data)

    def set_data(self, data: dict) -> None:
        self.beginResetModel()
        self.rows = list(data.get("cards") or [])
        self.values_available = bool(data.get("values_available"))
        self.provisional = bool(data.get("provisional", True))
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(HEADERS_PROVISIONAL)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal:
            headers = HEADERS_PROVISIONAL if self.provisional else HEADERS_MODEL
            if role == Qt.ItemDataRole.DisplayRole:
                return headers[section]
            if role == Qt.ItemDataRole.ToolTipRole:
                return HEADER_TIPS[section]
        return None

    def _display(self, r: dict, c: int) -> str:
        if c == COL_CARD:
            return str(r.get("name") or "")
        if c == COL_RARITY:
            rar = str(r.get("rarity") or "").lower()
            return RARITY_TITLE.get(rar, "—" if not rar else rar.capitalize())
        if c == COL_COLOR:
            return str(r.get("colors") or "—")
        if c == COL_ATA:
            return "—" if r.get("ata") is None else f"{float(r['ata']):.2f}"
        if c == COL_TWS_1_5:
            return _fmt_pct(r.get("tws_p1_5"))
        if c == COL_TWS_6_9:
            return _fmt_pct(r.get("tws_p6_9"))
        if c == COL_TWS_10_14:
            return _fmt_pct(r.get("tws_p10_14"))
        if c == COL_WHEEL:
            return _fmt_pct(r.get("wheel_prob"))
        if not self.values_available:
            return "—"
        if c == COL_VALUE:
            return _fmt_pp(r.get("value_pp"))
        if c == COL_EXPECTED:
            return _fmt_pp(r.get("expected_pp"))
        if c == COL_GAP:
            return _fmt_pp(r.get("resid_pp"))
        if c == COL_FLAG:
            return FLAG_LABELS.get(str(r.get("pick_flag") or ""), "")
        return ""

    def _sort_key(self, r: dict, c: int):
        if c == COL_CARD:
            return str(r.get("name") or "").casefold()
        if c == COL_RARITY:
            return RARITY_RANK.get(str(r.get("rarity") or "").lower(), 9)
        if c == COL_COLOR:
            return str(r.get("colors") or "ZZZ")
        if c == COL_FLAG:
            return {"later": 2, "earlier": 1, "": 0}.get(str(r.get("pick_flag") or ""), 0)
        key_map = {
            COL_ATA: r.get("ata"),
            COL_TWS_1_5: r.get("tws_p1_5"),
            COL_TWS_6_9: r.get("tws_p6_9"),
            COL_TWS_10_14: r.get("tws_p10_14"),
            COL_WHEEL: r.get("wheel_prob"),
            COL_VALUE: r.get("value_pp") if self.values_available else None,
            COL_EXPECTED: r.get("expected_pp") if self.values_available else None,
            COL_GAP: r.get("resid_pp") if self.values_available else None,
        }
        v = key_map.get(c)
        if v is None:
            return float("inf") if c == COL_ATA else float("-inf")
        return float(v)

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        r, c = self.rows[index.row()], index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            return self._display(r, c)
        if role == Qt.ItemDataRole.UserRole:
            return self._sort_key(r, c)
        if role == Qt.ItemDataRole.TextAlignmentRole and c in (
            COL_ATA, COL_TWS_1_5, COL_TWS_6_9, COL_TWS_10_14, COL_WHEEL, COL_VALUE, COL_EXPECTED, COL_GAP
        ):
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.ForegroundRole and self.values_available:
            if c in (COL_VALUE, COL_GAP):
                v = r.get("value_pp") if c == COL_VALUE else r.get("resid_pp")
                if v is not None:
                    return QBrush(semantic()["good" if float(v) >= 0 else "bad"])
            elif c == COL_FLAG:
                fl = r.get("pick_flag")
                if fl == "later":
                    return QBrush(semantic()["good"])
                if fl == "earlier":
                    return QBrush(semantic()["bad"])
        if role == Qt.ItemDataRole.ToolTipRole:
            if c == COL_WHEEL and r.get("n_opened"):
                return (
                    f"Opened at pick 1 in {int(r['n_opened']):,} packs; "
                    f"seen at pick 9 in {int(r.get('n_wheeled') or 0):,} packs."
                )
            if c in (COL_TWS_1_5, COL_TWS_6_9, COL_TWS_10_14, COL_ATA):
                return f"Taken {int(r.get('takes') or 0):,} times out of {int(r.get('seen') or 0):,} packs seen."
            if self.values_available and c == COL_VALUE and r.get("value_pp") is not None:
                lbl = "Provisional value" if self.provisional else "Model value"
                se = r.get("se_pp")
                expo = r.get("exposure")
                se_txt = f" ± {float(se):.2f} pp (SE)" if se is not None else ""
                ex_txt = f"; exposure {int(round(float(expo))):,} deck-games" if expo is not None else ""
                return f"{lbl}: {_fmt_pp(r['value_pp'])} pp{se_txt}{ex_txt}."
            if self.values_available and c in (COL_GAP, COL_FLAG) and r.get("resid_pp") is not None:
                lo, hi = r.get("gap_ci_lo"), r.get("gap_ci_hi")
                ci_txt = f" (95% CI [{_fmt_pp(lo)}, {_fmt_pp(hi)}] pp)" if lo is not None and hi is not None else ""
                return f"Gap vs within-rarity expected value at ATA: {_fmt_pp(r['resid_pp'])} pp{ci_txt}."
        return None


class ProvisionalDraftProxy(QSortFilterProxyModel):
    """Filters rows by card name substring and value-vs-pick flag."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.text = ""
        self.flag = ""
        self.setSortRole(Qt.ItemDataRole.UserRole)
        self.setSortCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)

    def set_filters(self, text: str, flag: str) -> None:
        self.text = text.strip().casefold()
        self.flag = flag
        self.invalidate()

    def filterAcceptsRow(self, row: int, parent: QModelIndex) -> bool:
        src = self.sourceModel()
        if src is None or row < 0 or row >= len(src.rows):
            return False
        r = src.rows[row]
        if self.text and self.text not in str(r.get("name") or "").casefold():
            return False
        if self.flag and str(r.get("pick_flag") or "") != self.flag:
            return False
        return True


class ProvisionalDraftPanel(QWidget):
    """Reusable widget displaying PremierDraft pick statistics and (once calculated) provisional value-vs-pick flags."""

    cardHovered = Signal(str, str)
    cardLeft = Signal()

    def __init__(self, data: dict | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self._data: dict = {}
        self.model = ProvisionalDraftModel(None, self)
        self.proxy = ProvisionalDraftProxy(self)
        self.proxy.setSourceModel(self.model)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        # Mode banner
        self.banner_frame = QFrame()
        self.banner_frame.setObjectName("provDraftBanner")
        bl = QVBoxLayout(self.banner_frame)
        bl.setContentsMargins(10, 8, 10, 8)
        bl.setSpacing(2)
        self.banner_title = QLabel("")
        self.banner_title.setFont(sized_font(self.font(), 0, bold=True))
        self.banner_title.setWordWrap(True)
        self.banner_detail = QLabel("")
        self.banner_detail.setWordWrap(True)
        self.banner_detail.setFont(sized_font(self.font(), -1))
        bl.addWidget(self.banner_title)
        bl.addWidget(self.banner_detail)
        root.addWidget(self.banner_frame)

        self.summary_label = muted(QLabel(""))
        self.summary_label.setFont(sized_font(self.font(), -1))
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)

        # Search + flag filter bar
        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search a card by name")
        self.search.setClearButtonEnabled(True)
        self.search.setToolTip("Filter cards by name")
        bar.addWidget(self.search, 1)

        self.flag_filter = QComboBox()
        self.flag_filter.addItem("All cards", "")
        self.flag_filter.addItem("Drafted later", "later")
        self.flag_filter.addItem("Drafted earlier", "earlier")
        self.flag_filter.setToolTip("Filter by value-vs-pick flag")
        bar.addWidget(self.flag_filter)
        root.addLayout(bar)

        self.count_label = muted(QLabel(""))
        self.count_label.setFont(sized_font(self.font(), -1))
        root.addWidget(self.count_label)

        # Sortable table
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
        self.table.setMinimumHeight(max(300, 12 * self.fontMetrics().height() + 20))
        self.table.setMaximumHeight(max(460, 20 * self.fontMetrics().height()))
        root.addWidget(self.table)

        self.search.textChanged.connect(self._apply_filters)
        self.flag_filter.currentIndexChanged.connect(self._apply_filters)
        self.table.entered.connect(self._emit_hover)
        self.table.clicked.connect(self._emit_hover)

        self._apply_banner_style()
        if data is not None:
            self.set_data(data)

    def _apply_banner_style(self) -> None:
        is_prov = bool(self._data.get("provisional", True))
        col = semantic()["warn" if is_prov else "accent"]
        r, g, b = col.red(), col.green(), col.blue()
        self.banner_frame.setStyleSheet(
            f"QFrame#provDraftBanner {{ background: rgba({r},{g},{b},36); "
            f"border: 1px solid rgb({r},{g},{b}); border-radius: 4px; }}"
        )

    def set_data(self, data: dict) -> None:
        self._data = dict(data or {})
        self.model.set_data(self._data)
        mode = str(self._data.get("mode") or "picks_only")
        values_avail = bool(self._data.get("values_available"))

        if mode == "picks_only" or not values_avail:
            self.banner_title.setText("Pick data only (no model yet)")
        elif bool(self._data.get("provisional", True)):
            self.banner_title.setText("Provisional values — built from 17Lands pick data only")
        else:
            self.banner_title.setText("Draft pick insights (model values)")
        self.banner_detail.setText(str(self._data.get("banner") or ""))
        self._apply_banner_style()

        parts = [f"{int(self._data.get('n_cards') or len(self.model.rows)):,} cards"]
        if self._data.get("n_drafts"):
            parts.append(f"{int(self._data['n_drafts']):,} drafts")
        if self._data.get("n_picks"):
            parts.append(f"{int(self._data['n_picks']):,} picks")
        if values_avail:
            parts.append(f"{int(self._data.get('n_flagged_later') or 0)} drafted later")
            parts.append(f"{int(self._data.get('n_flagged_earlier') or 0)} drafted earlier")
        if self._data.get("date_from") and self._data.get("date_to"):
            parts.append(f"{self._data['date_from']} to {self._data['date_to']}")
        self.summary_label.setText("  ·  ".join(parts))

        for col in VALUE_COLS:
            self.table.setColumnHidden(col, not values_avail)

        if not values_avail:
            self.flag_filter.blockSignals(True)
            self.flag_filter.setCurrentIndex(0)
            self.flag_filter.blockSignals(False)
            self.flag_filter.setEnabled(False)
            self.flag_filter.setToolTip("Calculate the provisional model on the Sets tab to enable value-vs-pick flags")
        else:
            self.flag_filter.setEnabled(True)
            self.flag_filter.setToolTip("Filter by value-vs-pick flag")

        fm = self.table.horizontalHeader().fontMetrics()
        headers = HEADERS_PROVISIONAL if self.model.provisional else HEADERS_MODEL
        for c in range(1, len(headers)):
            if not self.table.isColumnHidden(c):
                self.table.setColumnWidth(c, max(self.table.sizeHintForColumn(c), fm.horizontalAdvance(headers[c]) + 36))

        if values_avail:
            self.table.sortByColumn(COL_GAP, Qt.SortOrder.DescendingOrder)
        else:
            self.table.sortByColumn(COL_ATA, Qt.SortOrder.AscendingOrder)

        self._apply_filters()

    def _apply_filters(self) -> None:
        flag = str(self.flag_filter.currentData() or "") if self.flag_filter.isEnabled() else ""
        self.proxy.set_filters(self.search.text(), flag)
        self.count_label.setText(f"{self.proxy.rowCount()} of {self.model.rowCount()} cards")

    def row_for(self, proxy_index: QModelIndex) -> dict | None:
        if not proxy_index.isValid():
            return None
        return self.model.rows[self.proxy.mapToSource(proxy_index).row()]

    def _emit_hover(self, idx: QModelIndex) -> None:
        r = self.row_for(idx)
        if r is None:
            return
        ata_txt = "—" if r.get("ata") is None else f"{float(r['ata']):.2f}"
        wh_txt = _fmt_pct(r.get("wheel_prob"))
        cap = f"<b>{r['name']}</b><br>ATA {ata_txt} · Wheel {wh_txt}"
        if self.model.values_available and r.get("value_pp") is not None:
            lbl = "Provisional value" if self.model.provisional else "Model value"
            cap += f"<br>{lbl}: {_fmt_pp(r['value_pp'])} pp"
            if r.get("resid_pp") is not None:
                cap += f" (gap {_fmt_pp(r['resid_pp'])} pp)"
        self.cardHovered.emit(str(r["name"]), cap)

    def eventFilter(self, obj, event) -> bool:
        if obj is self.table.viewport() and event.type() == QEvent.Type.Leave:
            self.cardLeft.emit()
        return super().eventFilter(obj, event)
