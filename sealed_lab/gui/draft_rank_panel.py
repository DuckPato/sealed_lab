"""Reusable Qt panel for purely descriptive Diamond+ vs Bronze–Gold PremierDraft picking patterns.

Embeddable in both the Report tab and the Draft tab. Always displays a prominent scientific caveat banner
explaining that higher-rank picking preferences describe drafting style only and do NOT predict undervalued cards.
"""
from __future__ import annotations

from html import escape
from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from sealed_lab.draft_rank_picks import DISCLAIMER, MIN_SEEN

from .widgets import ColorPips, ElidedLabel, muted, semantic, sized_font

_RARITY_SHORT = {"common": "C", "uncommon": "U", "rare": "R", "mythic": "M"}


def _rgba(c: QColor, alpha: int) -> str:
    return f"rgba({c.red()},{c.green()},{c.blue()},{alpha})"


class _HoverCardLink(ElidedLabel):
    """Lightweight clickable/hoverable card name for standalone use when no custom CardLink factory is supplied."""

    shown = Signal(str, str)
    left = Signal()

    def __init__(self, name: str, caption: str, parent: QWidget | None = None):
        super().__init__(name, parent=parent, min_chars=8)
        self.name = name
        self.caption = caption
        self._owned = 0
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        f = self.font()
        f.setBold(True)
        self.setFont(f)

    def set_owned(self, n: int) -> None:
        n = int(n or 0)
        if n == self._owned:
            return
        self._owned = n
        self.setText(("\u2605 " if n else "") + self.name)

    def enterEvent(self, event) -> None:
        self.shown.emit(self.name, self.caption)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.left.emit()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        self.shown.emit(self.name, self.caption)
        super().mousePressEvent(event)


def _format_ata(ata_low: float | None, ata_dp: float | None) -> str:
    if ata_low is None or ata_dp is None:
        return "–"
    return f"{ata_low:.1f} → {ata_dp:.1f}"


def _card_caption(r: dict) -> str:
    lines = [
        f"<b>{escape(str(r['name']))}</b>",
        f"Diamond+ vs Bronze–Gold odds ratio: <b>{r['or_mh']:.2f}×</b> "
        f"(95% CI {r['ci_lo']:.2f}–{r['ci_hi']:.2f}×)",
    ]
    if r.get("ata_low") is not None and r.get("ata_dp") is not None:
        da = r.get("d_ata")
        da_txt = f" ({da:+.2f})" if da is not None else ""
        lines.append(f"Average pick in pack: Bronze–Gold {r['ata_low']:.2f} → Diamond+ {r['ata_dp']:.2f}{da_txt}")
    lines.append(
        f"Sightings (taken): Diamond+ {r['seen_dp']:,} ({r.get('taken_dp', 0):,}), "
        f"Bronze–Gold {r['seen_low']:,} ({r.get('taken_low', 0):,})"
    )
    if r.get("log_or_h0") is not None and r.get("log_or_h1") is not None:
        lines.append(f"Split-half log-ORs: {r['log_or_h0']:+.2f} and {r['log_or_h1']:+.2f}")
    return "<br>".join(lines)


class DraftRankPicksPanel(QWidget):
    """Reusable descriptive widget showing Diamond+ vs Bronze–Gold picking differences."""

    cardHovered = Signal(str, str)
    cardLeft = Signal()

    def __init__(
        self,
        data: dict | None = None,
        parent: QWidget | None = None,
        *,
        link_factory: Callable[[str, str], QWidget] | None = None,
    ):
        super().__init__(parent)
        self._link_factory = link_factory
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(8)
        self._data: dict | None = None
        if data is not None:
            self.set_data(data)

    def _clear(self) -> None:
        while self._lay.count():
            it = self._lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.setParent(None)
                w.hide()
                w.deleteLater()

    def _make_link(self, name: str, caption: str) -> QWidget:
        if self._link_factory is not None:
            return self._link_factory(name, caption)
        link = _HoverCardLink(name, caption)
        link.shown.connect(self.cardHovered)
        link.left.connect(self.cardLeft)
        return link

    def _num(self, text: str, *, bold: bool = False, is_muted: bool = False, tip: str = "") -> QLabel:
        lab = QLabel(text)
        lab.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if bold:
            lab.setFont(sized_font(self.font(), 0, bold=True))
        if is_muted:
            muted(lab)
            lab.setFont(sized_font(self.font(), -1))
        if tip:
            lab.setToolTip(tip)
        return lab

    def _caveat_banner(self, disclaimer: str) -> QFrame:
        box = QFrame()
        box.setObjectName("draftRankCaveat")
        box.setFrameShape(QFrame.Shape.StyledPanel)
        warn = semantic().get("warn") or semantic()["accent"]
        pal = QApplication.palette()
        border = warn.name() if isinstance(warn, QColor) else pal.color(QPalette.ColorRole.Mid).name()
        fill = _rgba(warn, 28) if isinstance(warn, QColor) else "transparent"
        box.setStyleSheet(
            f"QFrame#draftRankCaveat {{ background: {fill}; border: 1px solid {border}; border-radius: 6px; }}"
        )
        bl = QVBoxLayout(box)
        bl.setContentsMargins(10, 8, 10, 8)
        bl.setSpacing(3)
        head = QLabel("<b>Observed drafting style only — does NOT predict undervalued cards</b>")
        head.setTextFormat(Qt.TextFormat.RichText)
        head.setWordWrap(True)
        bl.addWidget(head)
        body = QLabel(disclaimer or DISCLAIMER)
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bl.addWidget(body)
        return box

    def _build_table(self, title: str, rows: list[dict], direction_tip: str) -> QWidget:
        panel = QFrame()
        panel.setFrameShape(QFrame.Shape.NoFrame)
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(0, 2, 0, 2)
        pl.setSpacing(4)
        head = QLabel(f"<b>{title}</b>")
        head.setTextFormat(Qt.TextFormat.RichText)
        pl.addWidget(head)
        if not rows:
            pl.addWidget(muted(QLabel("No cards met the replication threshold in this direction.")))
            return panel

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(3)
        grid.setColumnStretch(0, 1)

        headers = (
            ("Card", ""),
            ("Rarity", "Card rarity (C = common, U = uncommon, R = rare, M = mythic)"),
            ("Odds ratio", direction_tip),
            ("95% CI", "95% confidence interval for the stratified Mantel-Haenszel odds ratio (inflated for within-draft correlation)"),
            ("Low → D+ ATA", "Average 1-based pick position within the pack: Bronze–Gold → Diamond+"),
            ("Sightings", "Pack sightings: Diamond+ / Bronze–Gold"),
        )
        for col, (text, tip) in enumerate(headers):
            h = muted(QLabel(text))
            h.setFont(sized_font(self.font(), -1))
            if tip:
                h.setToolTip(tip)
            if col >= 2:
                h.setAlignment(Qt.AlignmentFlag.AlignRight)
            grid.addWidget(h, 0, col)

        for r_i, r in enumerate(rows, start=1):
            cap = _card_caption(r)
            cell = QWidget()
            cl = QHBoxLayout(cell)
            cl.setContentsMargins(0, 0, 0, 0)
            cl.setSpacing(5)
            cols = str(r.get("colors") or "")
            if cols:
                pips = ColorPips()
                pips.set_colors(cols, "")
                cl.addWidget(pips)
            link = self._make_link(str(r["name"]), cap)
            cl.addWidget(link, 1)
            grid.addWidget(cell, r_i, 0)

            rar = str(r.get("rarity") or "").lower()
            rar_lab = muted(QLabel(_RARITY_SHORT.get(rar, rar[:1].upper() if rar else "–")))
            rar_lab.setFont(sized_font(self.font(), -1))
            if rar:
                rar_lab.setToolTip(rar.capitalize())
            grid.addWidget(rar_lab, r_i, 1)

            or_lab = self._num(f"{r['or_mh']:.2f}×", bold=True, tip=direction_tip)
            grid.addWidget(or_lab, r_i, 2)

            ci_lab = self._num(f"{r['ci_lo']:.2f}–{r['ci_hi']:.2f}×", is_muted=True)
            grid.addWidget(ci_lab, r_i, 3)

            da = r.get("d_ata")
            da_wk = r.get("d_ata_week_adj")
            ata_tip = ""
            if da is not None:
                ata_tip = f"Difference (Diamond+ minus Bronze–Gold): {da:+.2f} picks"
                if da_wk is not None:
                    ata_tip += f" (week-adjusted: {da_wk:+.2f})"
            ata_lab = self._num(_format_ata(r.get("ata_low"), r.get("ata_dp")), tip=ata_tip)
            grid.addWidget(ata_lab, r_i, 4)

            seen_tip = (
                f"Diamond+: {r['seen_dp']:,} seen, {r.get('taken_dp', 0):,} taken\n"
                f"Bronze–Gold: {r['seen_low']:,} seen, {r.get('taken_low', 0):,} taken"
            )
            seen_lab = self._num(f"{r['seen_dp']:,} / {r['seen_low']:,}", is_muted=True, tip=seen_tip)
            grid.addWidget(seen_lab, r_i, 5)

        wrap = QWidget()
        wrap.setLayout(grid)
        pl.addWidget(wrap)
        return panel

    def set_data(self, data: dict | None) -> None:
        self._data = data
        self._clear()
        if not data or not data.get("available"):
            reason = (data or {}).get("reason") or "No PremierDraft pick data is available for this set."
            msg = QLabel(f"{reason} Diamond+ picking patterns require a 17Lands PremierDraft pick file.")
            msg.setWordWrap(True)
            muted(msg)
            self._lay.addWidget(msg)
            return

        # 1. Prominent scientific caveat banner
        self._lay.addWidget(self._caveat_banner(str(data.get("disclaimer") or DISCLAIMER)))

        # 2. Sample & split-half reliability line
        nd = data.get("n_drafts") or {}
        n_dp = int(nd.get("dp", 0))
        n_lo = int(nd.get("low", 0))
        n_elig = int(data.get("n_eligible_cards", 0))
        min_seen = int(data.get("min_seen", MIN_SEEN))
        hc = data.get("half_corr")
        hc_txt = f" · split-half correlation {hc:.2f}" if hc is not None else ""
        summary = QLabel(
            f"Based on {n_dp:,} Diamond+ and {n_lo:,} Bronze–Gold PremierDrafts · "
            f"{n_elig} non-basic cards with at least {min_seen} sightings in both groups "
            f"(stratified by week × pack × pick band){hc_txt}."
        )
        summary.setWordWrap(True)
        self._lay.addWidget(summary)

        # 3. Group-level tendencies (creatures, non-creatures, lands, blue share)
        highlights = list((data.get("group_summary") or {}).get("highlights") or [])
        for h_txt in highlights:
            hl = QLabel("•  " + str(h_txt))
            hl.setWordWrap(True)
            hl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self._lay.addWidget(hl)

        # 4. Two tables: more readily & less readily
        more = list(data.get("more_readily") or [])
        less = list(data.get("less_readily") or [])
        if not more and not less:
            empty = muted(QLabel("No cards showed a replicated picking difference between Diamond+ and Bronze–Gold drafters."))
            empty.setWordWrap(True)
            self._lay.addWidget(empty)
        else:
            self._lay.addWidget(
                self._build_table(
                    "Taken more readily by Diamond+ drafters",
                    more,
                    "Mantel-Haenszel odds ratio > 1×: Diamond+ drafters take this card more often when seen in the same week, pack, and pick band.",
                )
            )
            self._lay.addWidget(
                self._build_table(
                    "Taken less readily by Diamond+ drafters",
                    less,
                    "Mantel-Haenszel odds ratio < 1×: Diamond+ drafters take this card less often when seen in the same week, pack, and pick band.",
                )
            )

        # 5. Method & non-builder note
        note = muted(
            QLabel(
                "Mantel-Haenszel odds ratios hold calendar week, pack, and pick band fixed (95% CIs inflated for "
                "within-draft correlation via split-half variance). Listed cards replicate in sign across both halves "
                "of the drafts (|log OR| ≥ 0.15, |z| ≥ 2.0). Purely descriptive: the deck builder does not use these figures."
            )
        )
        note.setWordWrap(True)
        note.setFont(sized_font(self.font(), -1))
        self._lay.addWidget(note)
