"""Shared pick-by-pick review table helpers used by both My Events and Deck Search's 'Show draft' window."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPalette
from PySide6.QtWidgets import QAbstractItemView, QApplication, QTableWidget, QTableWidgetItem

from .widgets import resizable_columns

PICK_COLUMNS = ["Pick", "Picked", "Value (pp)", "Best in pack", "Rank in pack", "Color fit"]
MISS_PP = 2.0                                          # a pick this far (pp) below the pack's best is marked
PICK_TIPS = {
    3: "The card Live pick's default order puts first for your picks so far: value, mana and curve help, color fit, and land adjustment; "
       "once your two colors were clear, win rate in decks of those colors",
    4: "Where your card stood in that order",
    5: "How the card fitted the colors of your earlier picks",
}


def pick_label(r: dict) -> str:
    return f"P{r.get('pack', 0)}p{r.get('pick', 0)}"


def value_text(v) -> str:
    return "\u2014" if v is None else f"{v:+.1f}"


def picked_text(r: dict) -> str:
    if r.get("pick_two"):
        names = [str(n) for n in (r.get("picked_names") or []) if n]
        if names:
            return " + ".join(names)
    return str(r.get("picked_name") or "\u2014")


def picked_value_text(r: dict) -> str:
    if r.get("pick_two"):
        vals = list(r.get("picked_values_pp") or [])
        if vals:
            return " / ".join(value_text(v) for v in vals)
    return value_text(r.get("picked_value_pp"))


def best_text(r: dict) -> str:
    if r.get("pick_two"):
        cards = list(r.get("best_cards") or [])
        vals = list(r.get("best_values_pp") or [])
        if cards:
            return " + ".join(
                f"{c} ({value_text(vals[i] if i < len(vals) else None)})"
                for i, c in enumerate(cards)
            )
    if r.get("best_card") is None:
        return "\u2014"
    return f"{r['best_card']} ({value_text(r.get('best_value_pp'))})"


def rank_text(r: dict) -> str:
    """"2 of 14", or "2 of 4 known" when part of the pack has no model value; "—" when the picked card has no value."""
    size = int(r.get("pack_size") or 0)
    unk = int(r.get("n_unknown") or 0)
    if r.get("pick_two"):
        rks = [rk for rk in (r.get("ranks_in_pack") or []) if rk is not None]
        if not rks or not size:
            return "\u2014"
        head = ", ".join(str(x) for x in rks)
        return f"{head} of {size - unk} known" if unk else f"{head} of {size}"
    rk = r.get("rank_in_pack")
    if rk is None or not size:
        return "\u2014"
    return f"{rk} of {size - unk} known" if unk else f"{rk} of {size}"


def missed(r: dict) -> bool:
    d = r.get("value_diff_pp")
    return d is not None and d <= -MISS_PP


def _missed_brush() -> QBrush:
    app = QApplication.instance()
    if app is not None:
        c = app.palette().color(QPalette.ColorRole.PlaceholderText)
        if c.isValid():
            return QBrush(c)
    return QBrush(QColor(150, 150, 150))


def make_pick_table(settings_key: str) -> QTableWidget:
    """Create a pick-by-pick review table with the shared columns, tooltips, and column sizer."""
    t = QTableWidget(0, len(PICK_COLUMNS))
    t.setHorizontalHeaderLabels(PICK_COLUMNS)
    for c, tip in PICK_TIPS.items():
        hdr = t.horizontalHeaderItem(c)
        if hdr is not None:
            hdr.setToolTip(tip)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.verticalHeader().setVisible(False)
    resizable_columns(t, settings_key, flex=(1, 3), pad={5: 16})     # room beside longest col 5 ("Colorless / Land")
    return t


def fill_pick_table(table: QTableWidget, rows: list[dict]) -> None:
    """Fill `table` with pick-review rows (works for both 1-pick and Pick Two drafts)."""
    table.setRowCount(len(rows))
    muted_brush = _missed_brush()
    for r, row in enumerate(rows):
        cells = [
            pick_label(row),
            picked_text(row),
            picked_value_text(row),
            best_text(row),
            rank_text(row),
            str(row.get("color_fit") or "\u2014"),
        ]
        is_miss = missed(row)
        miss_tip = (
            f"{abs(row['value_diff_pp']):.1f} points below the best {'cards' if row.get('pick_two') else 'card'} of the pack "
            "(score includes help, land adjustment, and color penalty)"
            if is_miss
            else ""
        )
        for c, text in enumerate(cells):
            it = QTableWidgetItem(text)
            if c in (0, 2, 4):
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if is_miss:
                it.setForeground(muted_brush)
                it.setToolTip(miss_tip)
            elif c == 5 and row.get("color_fit_detail"):
                it.setToolTip(str(row["color_fit_detail"]))
            table.setItem(r, c, it)


def recolor_pick_table(table: QTableWidget, rows: list[dict]) -> None:
    """Re-apply missed-row foreground colors from the active Day/Night palette."""
    muted_brush = _missed_brush()
    n = min(table.rowCount(), len(rows))
    cols = table.columnCount()
    for r in range(n):
        is_miss = missed(rows[r])
        for c in range(cols):
            it = table.item(r, c)
            if it is None:
                continue
            if is_miss:
                it.setForeground(muted_brush)
            else:
                it.setForeground(QBrush())
