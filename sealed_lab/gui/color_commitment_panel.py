"""Reusable Qt panel displaying the observed PremierDraft color commitment curve and contrast."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from sealed_lab.color_commitment import OBSERVED_NOTE

from .widgets import muted, semantic, sized_font

BADGE_LABELS = {"strong": "Strong", "likely": "Likely", "weak": "Weak"}
VERDICT_LABELS = {
    "higher win rate observed with early commitment": "Higher win rate observed with early commitment",
    "higher win rate observed with staying open": "Higher win rate observed with staying open",
    "commit early": "Higher win rate observed with early commitment",
    "stay open": "Higher win rate observed with staying open",
    "no clear difference": "No clear difference",
}


def _signed_pts(x: float, digits: int = 1) -> str:
    return f"{x:+.{digits}f}".replace("-", "−")


def _rgba(c: QColor, alpha: int) -> str:
    return f"rgba({c.red()},{c.green()},{c.blue()},{alpha})"


class _CompactBadge(QLabel):
    """Self-contained Strong / Likely / Weak pill so this panel stays decoupled from report_tab."""

    def __init__(self, level: str, tip: str = "", parent: QWidget | None = None):
        super().__init__(BADGE_LABELS.get(level, "Weak"), parent)
        acc = semantic()["accent"]
        pal = QApplication.palette()
        if level == "strong":
            css = f"background: {_rgba(acc, 90)}; border: 1px solid {acc.name()};"
        elif level == "likely":
            css = f"background: {_rgba(acc, 36)}; border: 1px solid {_rgba(acc, 150)};"
        else:
            css = f"background: transparent; border: 1px solid {pal.color(QPalette.ColorRole.Mid).name()};"
        self.setStyleSheet(f"QLabel {{ {css} border-radius: 6px; padding: 0px 7px; }}")
        self.setFont(sized_font(self.font(), -1))
        if level == "weak":
            muted(self)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        if tip:
            self.setToolTip(tip)


class CommitmentCurveChart(QWidget):
    """Custom QPainter line chart for picks 1..N showing top-2 concentration C(t) with IQR band
    and final-pair lock-in L(t), with Pack 1 / Pack 2 / Pack 3 dividers."""

    def __init__(self, curve: list[dict] | None = None, picks_per_pack: int = 14, parent: QWidget | None = None):
        super().__init__(parent)
        self._curve: list[dict] = list(curve or [])
        self._ppp: int = max(int(picks_per_pack or 14), 1)
        self.setMinimumSize(320, 195)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(210)
        self.setToolTip(
            "Solid line: average top-2 color pip share C(t) with shaded middle-half (25th–75th percentile) band.\n"
            "Dashed line: share of picked pips belonging to the draft's final top-2 colors L(t)."
        )

    def set_curve(self, curve: list[dict], picks_per_pack: int = 14) -> None:
        self._curve = list(curve or [])
        self._ppp = max(int(picks_per_pack or 14), 1)
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(560, 210)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        pal = self.palette()
        text_col = pal.color(QPalette.ColorRole.WindowText)
        mid_col = pal.color(QPalette.ColorRole.Mid)
        sem = semantic()
        acc = QColor(sem["accent"])
        lock_col = QColor(sem["good"])

        left, right, top, bottom = 46.0, 14.0, 22.0, 28.0
        plot = QRectF(left, top, max(w - left - right, 20.0), max(h - top - bottom, 20.0))

        # Background frame
        bg_pen = QPen(mid_col, 1.0)
        p.setPen(bg_pen)
        p.setBrush(Qt.BrushStyle.NoBrush)

        # Y-axis range: 0.40 .. 1.00 (40% .. 100%) if all L(t) >= 0.40, else 0.00 .. 1.00
        l_vals = [r["l_mean"] for r in self._curve if r.get("l_mean") is not None]
        y_min = 0.0 if (l_vals and min(l_vals) < 0.38) else 0.40
        y_max = 1.00

        def map_y(val: float) -> float:
            clamped = max(y_min, min(y_max, float(val)))
            frac = (clamped - y_min) / max(y_max - y_min, 1e-6)
            return plot.bottom() - frac * plot.height()

        first = int(self._curve[0].get("pick") or 1) if self._curve else 1          # 2 when the files lack the first pick
        n_picks = int(self._curve[-1].get("pick") or len(self._curve)) if self._curve else 3 * self._ppp       # the last pick's number
        n_picks = max(n_picks, first + 1)

        def map_x(pick: int) -> float:
            frac = float(pick - first) / float(n_picks - first)
            return plot.left() + frac * plot.width()

        # Horizontal grid lines & Y labels
        small_font = sized_font(self.font(), -2)
        p.setFont(small_font)
        y_ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] if y_min < 0.1 else [0.4, 0.6, 0.8, 1.0]
        grid_col = QColor(mid_col)
        grid_col.setAlpha(90)
        for yt in y_ticks:
            yy = map_y(yt)
            p.setPen(QPen(grid_col, 1.0))
            p.drawLine(QPointF(plot.left(), yy), QPointF(plot.right(), yy))
            p.setPen(QPen(text_col, 1.0))
            p.drawText(
                QRectF(2.0, yy - 8.0, left - 8.0, 16.0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{int(round(yt * 100))}%",
            )

        # Pack 1 / 2 / 3 vertical dividers & pack header labels
        div_col = QColor(mid_col)
        div_col.setAlpha(180)
        div_pen = QPen(div_col, 1.0, Qt.PenStyle.DashLine)
        for pack_idx in (1, 2):
            boundary_pick = pack_idx * self._ppp
            if 1 <= boundary_pick < n_picks:
                bx = 0.5 * (map_x(boundary_pick) + map_x(boundary_pick + 1))
                p.setPen(div_pen)
                p.drawLine(QPointF(bx, plot.top()), QPointF(bx, plot.bottom()))

        p.setPen(QPen(text_col, 1.0))
        for pack_idx in range(3):
            p_start = max(pack_idx * self._ppp + 1, first)
            p_end = min((pack_idx + 1) * self._ppp, n_picks)
            if p_start <= n_picks:
                cx = 0.5 * (map_x(p_start) + map_x(p_end))
                p.drawText(
                    QRectF(cx - 32.0, 2.0, 64.0, top - 4.0),
                    Qt.AlignmentFlag.AlignCenter,
                    f"Pack {pack_idx + 1}",
                )

        # X-axis ticks (picks)
        x_ticks = sorted({first, 8, self._ppp, self._ppp + self._ppp // 2, 2 * self._ppp, n_picks})
        x_ticks = [t for t in x_ticks if first <= t <= n_picks]
        for xt in x_ticks:
            xx = map_x(xt)
            p.setPen(QPen(mid_col, 1.0))
            p.drawLine(QPointF(xx, plot.bottom()), QPointF(xx, plot.bottom() + 4.0))
            p.setPen(QPen(text_col, 1.0))
            p.drawText(
                QRectF(xx - 16.0, plot.bottom() + 5.0, 32.0, 16.0),
                Qt.AlignmentFlag.AlignCenter,
                str(xt),
            )

        # Plot border
        p.setPen(QPen(mid_col, 1.0))
        p.drawRect(plot)

        if not self._curve:
            p.end()
            return

        # Shaded IQR band (p25..p75) for C(t)
        upper: list[QPointF] = []
        lower: list[QPointF] = []
        for r in self._curve:
            if r.get("c_p25") is not None and r.get("c_p75") is not None:
                xx = map_x(r["pick"])
                upper.append(QPointF(xx, map_y(r["c_p75"])))
                lower.append(QPointF(xx, map_y(r["c_p25"])))
        if len(upper) >= 2:
            poly = QPolygonF(upper + list(reversed(lower)))
            fill = QColor(acc)
            fill.setAlpha(48)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(fill))
            p.drawPolygon(poly)

        # Dashed line for final-pair lock-in L(t)
        l_pts = [QPointF(map_x(r["pick"]), map_y(r["l_mean"])) for r in self._curve if r.get("l_mean") is not None]
        if len(l_pts) >= 2:
            l_path = QPainterPath(l_pts[0])
            for pt in l_pts[1:]:
                l_path.lineTo(pt)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(lock_col, 1.6, Qt.PenStyle.DashLine))
            p.drawPath(l_path)

        # Solid line for mean top-2 concentration C(t)
        c_pts = [QPointF(map_x(r["pick"]), map_y(r["c_mean"])) for r in self._curve if r.get("c_mean") is not None]
        if len(c_pts) >= 2:
            c_path = QPainterPath(c_pts[0])
            for pt in c_pts[1:]:
                c_path.lineTo(pt)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(acc, 2.2))
            p.drawPath(c_path)

        p.end()


class ColorCommitmentPanel(QWidget):
    """Reusable panel showing the PremierDraft color commitment curve, checkpoints, adjusted
    'commit early vs stay open' contrast, and mandatory observed-only disclaimer."""

    def __init__(self, data: dict | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self._data: dict | None = None
        self.chart: CommitmentCurveChart | None = None
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(8)
        if data is not None:
            self.set_data(data)

    def _clear(self) -> None:
        self.chart = None
        while self.lay.count():
            it = self.lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.setParent(None)
                w.hide()
                w.deleteLater()

    def set_data(self, data: dict | None) -> None:
        self._data = data
        self._clear()

        if not data or not data.get("available"):
            reason = (data or {}).get("reason") or "No PremierDraft pick file is registered for this set."
            msg = QLabel(f"{reason} Color commitment curves require 17Lands PremierDraft pick files.")
            msg.setWordWrap(True)
            self.lay.addWidget(msg)
            note = muted(QLabel((data or {}).get("observed_note") or OBSERVED_NOTE))
            note.setWordWrap(True)
            note.setFont(sized_font(self.font(), -1))
            self.lay.addWidget(note)
            return

        n_drafts = int(data.get("n_drafts") or 0)
        n_picks = int(data.get("n_picks") or 42)
        ppp = int(data.get("picks_per_pack") or 14)

        lead = QLabel(
            f"Based on {n_drafts:,} complete PremierDraft drafts ({n_picks} picks per draft).  "
            + ("17Lands' files for this set lack the first pick of every draft, so the curve starts at pick 2.  " if int(data.get("first_pick") or 1) > 1 else "") +
            "Top-2 concentration C(t) is the share of colored mana pips picked so far that sit in the draft's "
            "two main colors (40% = spread evenly across five colors; 100% = two colors or fewer)."
        )
        lead.setWordWrap(True)
        lead.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lay.addWidget(lead)

        # Compact legend
        leg = QHBoxLayout()
        leg.setContentsMargins(0, 0, 0, 0)
        leg.setSpacing(14)
        sem = semantic()
        c_lbl = QLabel("━  Top-2 concentration C(t) (mean & middle half)")
        c_pal = c_lbl.palette()
        c_pal.setColor(QPalette.ColorRole.WindowText, sem["accent"])
        c_lbl.setPalette(c_pal)
        c_lbl.setFont(sized_font(self.font(), -1, bold=True))
        leg.addWidget(c_lbl)

        l_lbl = QLabel("┄  Final-pair lock-in L(t) (mean)")
        l_pal = l_lbl.palette()
        l_pal.setColor(QPalette.ColorRole.WindowText, sem["good"])
        l_lbl.setPalette(l_pal)
        l_lbl.setFont(sized_font(self.font(), -1, bold=True))
        leg.addWidget(l_lbl)
        leg.addStretch(1)
        leg_wrap = QWidget()
        leg_wrap.setLayout(leg)
        self.lay.addWidget(leg_wrap)

        # Chart
        self.chart = CommitmentCurveChart(data.get("curve") or [], picks_per_pack=ppp)
        self.lay.addWidget(self.chart)

        # Pack-by-pack checkpoint summary strip
        checkpoints = data.get("checkpoints") or []
        if checkpoints:
            grid = QGridLayout()
            grid.setHorizontalSpacing(12)
            grid.setVerticalSpacing(2)
            hdrs = [("Pick", ""), ("Top-2 C(t) median", ""), ("Middle half", ""), ("Final-pair L(t) mean", "")]
            for col_i, (h_txt, _tip) in enumerate(hdrs):
                h_lab = muted(QLabel(h_txt))
                h_lab.setFont(sized_font(self.font(), -1))
                if col_i >= 1:
                    h_lab.setAlignment(Qt.AlignmentFlag.AlignRight)
                grid.addWidget(h_lab, 0, col_i)
            for row_i, cp in enumerate(checkpoints, start=1):
                pk_lbl = QLabel(f"<b>{cp['label']}</b>")
                pk_lbl.setTextFormat(Qt.TextFormat.RichText)
                grid.addWidget(pk_lbl, row_i, 0)
                c50 = cp.get("c_p50")
                c25, c75 = cp.get("c_p25"), cp.get("c_p75")
                lm = cp.get("l_mean")
                for col_i, txt in (
                    (1, f"{c50 * 100:.0f}%" if c50 is not None else "–"),
                    (2, f"{c25 * 100:.0f}%–{c75 * 100:.0f}%" if (c25 is not None and c75 is not None) else "–"),
                    (3, f"{lm * 100:.0f}%" if lm is not None else "–"),
                ):
                    lab = QLabel(txt)
                    lab.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    grid.addWidget(lab, row_i, col_i)
            cp_wrap = QWidget()
            cp_wrap.setLayout(grid)
            self.lay.addWidget(cp_wrap)

        # Adjusted contrast: "Commit early vs stay open"
        con = data.get("contrast")
        if isinstance(con, dict):
            self.lay.addWidget(self._contrast_box(con, data.get("contrasts") or {}))

        # Mandatory observed-only disclaimer (prominent)
        disc = QLabel(data.get("observed_note") or OBSERVED_NOTE)
        disc.setObjectName("colorCommitmentDisclaimer")
        disc.setWordWrap(True)
        disc.setFont(sized_font(self.font(), -1))
        muted(disc)
        self.lay.addWidget(disc)

    def _contrast_box(self, con: dict, all_contrasts: dict[str, Any]) -> QWidget:
        box = QFrame()
        box.setFrameShape(QFrame.Shape.StyledPanel)
        box.setProperty("card", True)
        vl = QVBoxLayout(box)
        vl.setContentsMargins(10, 8, 10, 8)
        vl.setSpacing(4)

        head = QHBoxLayout()
        head.setSpacing(8)
        title = QLabel(f"<b>Commit early vs stay open ({con.get('checkpoint', 'P1p8')})</b>")
        title.setTextFormat(Qt.TextFormat.RichText)
        head.addWidget(title, 1)

        if not con.get("available"):
            vl.addLayout(head)
            reason = muted(QLabel(con.get("reason") or "Not enough drafts with match results to compare."))
            reason.setWordWrap(True)
            vl.addWidget(reason)
            return box

        diff = float(con["commit_early_minus_stay_open_pp"])
        lo = float(con["ci95_lo"])
        hi = float(con["ci95_hi"])
        badge = str(con.get("badge") or "weak")
        verdict = str(con.get("verdict") or "no clear difference")
        verdict_txt = VERDICT_LABELS.get(verdict, verdict)

        val = QLabel(f"{_signed_pts(diff)} pts")
        val.setFont(sized_font(self.font(), 0, bold=True))
        if verdict != "no clear difference":
            vpal = val.palette()
            vpal.setColor(QPalette.ColorRole.WindowText, semantic()["good" if diff >= 0 else "bad"])
            val.setPalette(vpal)
        head.addWidget(val)
        head.addWidget(_CompactBadge(badge, f"95% interval: {_signed_pts(lo)} to {_signed_pts(hi)} points."))
        vl.addLayout(head)

        adj_parts = []
        if con.get("skill_adjusted"):
            adj_parts.append("pilot skill")
        if con.get("quality_adjusted"):
            adj_parts.append("early pick quality")
        if con.get("week_adjusted"):
            adj_parts.append("calendar week")
        adj_str = ", ".join(adj_parts) if adj_parts else "unadjusted"

        halves = con.get("halves_pp") or []
        halves_str = " / ".join(_signed_pts(h) if h is not None else "n/a" for h in halves)
        rep_str = "same direction in both halves" if con.get("replicated") else "did not replicate across both halves"

        summary = QLabel(
            f"<b>{verdict_txt}</b> (observed only — not a causal rule) · Top third (C ≥ {con['cut_high'] * 100:.0f}%) minus bottom third "
            f"(C ≤ {con['cut_low'] * 100:.0f}%): <b>{_signed_pts(diff)} points</b> "
            f"(95% interval {_signed_pts(lo)} to {_signed_pts(hi)} pts, adjusted for {adj_str})."
        )
        summary.setTextFormat(Qt.TextFormat.RichText)
        summary.setWordWrap(True)
        vl.addWidget(summary)

        q_note = str(con.get("quality_adjustment_note") or "").strip()
        if q_note:
            q_lbl = muted(QLabel(q_note))
            q_lbl.setWordWrap(True)
            q_lbl.setFont(sized_font(self.font(), -1))
            vl.addWidget(q_lbl)

        slope = con.get("slope_pp_per_10pct")
        slope_se = con.get("slope_se_pp")
        slope_txt = (
            f"Continuous slope: {_signed_pts(float(slope))} ± {float(slope_se):.1f} pts per +10% concentration · "
            if (slope is not None and slope_se is not None)
            else ""
        )
        detail = muted(
            QLabel(
                f"{slope_txt}Split halves: {halves_str} pts ({rep_str}) · "
                f"{int(con.get('n_drafts') or 0):,} drafts ({int(con.get('n_games') or 0):,} games)."
            )
        )
        detail.setWordWrap(True)
        detail.setFont(sized_font(self.font(), -1))
        vl.addWidget(detail)

        # Secondary checkpoint (end of Pack 1, e.g. P1p14) if available
        other = next((v for k, v in all_contrasts.items() if k != con.get("checkpoint") and isinstance(v, dict) and v.get("available")), None)
        if other is not None:
            o_diff = float(other["commit_early_minus_stay_open_pp"])
            o_lo, o_hi = float(other["ci95_lo"]), float(other["ci95_hi"])
            o_ver = VERDICT_LABELS.get(str(other.get("verdict") or ""), "No clear difference")
            sec_line = muted(
                QLabel(
                    f"End of Pack 1 ({other['checkpoint']}): {_signed_pts(o_diff)} pts "
                    f"(95% interval {_signed_pts(o_lo)} to {_signed_pts(o_hi)} pts; {o_ver.lower()})."
                )
            )
            sec_line.setWordWrap(True)
            sec_line.setFont(sized_font(self.font(), -1))
            vl.addWidget(sec_line)

        return box
