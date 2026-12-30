"""The "When to play it" view of Format Discovery (Card relations): which decks play a card and which leave it in the sideboard.

The strongest reasons as pictures on top, every card with a clear reason in the table; the search also finds the cards without one and says so.
"Show" narrows it to cards that go with specific other cards, or to what a person should look at (`play_limits.to_check`).
From all Draft and Sealed events of the set, whatever format is chosen (`sealed_lab.when_to_play`).  The Deck Builder's limits come from the
same data (`sealed_lab.play_limits`)."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QCursor, QFontMetricsF
from PySide6.QtWidgets import QComboBox, QLabel, QWidget

from .card_grid import CardGrid
from .format_explorer import ROW_ROLE, PairCardsPage, PairSpecialistsPage, signed
from .hover_card import HOVER_DELAY_MS, WhenHoverCard
from .widgets import Collapsible, muted, new_settings, sized_font

COLUMNS = ("Card", "Goes with", "With few", "With many", "Difference", "When drawn (±)", "Played", "Decks")
TIPS = (
    "",
    "What sets the decks that play the card apart from the decks that leave it in the sideboard.  Either its text counts on it, or (\"few other ...\") the "
    "card is one itself and is left out when the deck already has many.  \"With ...\" names other cards that make players play it, found from the decks "
    "alone.  The figures are for the first reason",
    "How often the card is played by the fifth of the decks with the fewest of that kind.  The first number is how many they have, "
    "without the card itself and scaled to a deck of 23 spells",
    "The same for the fifth of the decks with the most of that kind",
    "How often it is played with many minus with few, in percentage points",
    "How much more win rate drawing the card adds for every so many more (or fewer) of that kind, against what the same change does for the set's other "
    "cards.  In points, with the standard error.  One card alone is uncertain.  Under \"To check\": how the card does in decks with fewer than that many, "
    "against the three weakest other cards of the same decks.  Below zero, players are right to leave it out",
    "How often the card is played by all decks in its colors that have it",
    "Decks that had the card and its colors, played or not")
VIEWS = (("Every reason", "all"), ("Specific cards", "cards"), ("To check", "check"))
VIEW_TIP = ("Every reason: all cards with a clear reason.\nSpecific cards: cards that players play when they have certain other cards, found from the decks alone.\n"
            "To check: what the app is not sure it understands. It sees no reason in the text, or players and win rates disagree")
STRIP_TITLES = {"all": "The strongest reasons", "cards": "The strongest pairs", "check": "The widest differences"}
WHY = {"none": "no clear reason", "few": "too few decks to tell"}
STRIP_MAX, STRIP_W = 14, 112
STRIP_MIN_H = 520                        # height of the page below which the table gets all the room


def share(v: float | None) -> str:
    return "" if v is None else f"{100 * v:.0f}%"


def why_text(r: dict) -> str:
    """What the page says of a card without a clear reason."""
    if r["why"] == "one_sided":
        return "nearly always played" if r["played"] > 0.5 else "hardly ever played"
    return WHY[r["why"]]


def goes_text(q: dict) -> str:
    return f"with {q['label']}" if q["kind"] == "card" else q["label"]


def below_text(q: dict, least: int) -> str:
    """How the card does below the number from which most decks play it."""
    if q.get("below") is None:
        return "too few games"
    return f"{signed(q['below'][0])} ± {q['below'][1]:.1f}  with fewer than {least}"


def view_headline(view: str, sc: str, n: int) -> str:
    if view == "cards":
        return (f"{n} {sc} {'card is' if n == 1 else 'cards are'} played much more often next to specific other cards." if n
                else f"No {sc} card is clearly played more often next to one specific other card.")
    return (f"{n} {sc} {'relationship' if n == 1 else 'relationships'} worth a look: the app sees no plain reason in the text, or the win rates do not back the players." if n
            else f"Nothing to check in {sc}.")


def gain_text(q: dict) -> str:
    if q["gain"] is None:
        return "too few games"
    if q["kind"] == "card":
        return f"{signed(q['gain'])} ± {q['gain_se']:.1f}  with one of them" if len(q["cards"]) > 1 else f"{signed(q['gain'])} ± {q['gain_se']:.1f}  with it"
    return f"{signed(q['gain'])} ± {q['gain_se']:.1f}  for {q['per']} {'more' if q['more'] else 'fewer'}"


def two_lines(labels: list[str], fm: QFontMetricsF, width: int) -> list[list[str]]:
    """Every label on one line when all of them fit `width`, else every one on two (the pictures stay in line), broken where the first is full."""
    if all(fm.horizontalAdvance(s) <= width for s in labels):
        return [[s] for s in labels]
    out = []
    for s in labels:
        words = s.split(" ")
        k = next((k for k in range(len(words), 1, -1) if fm.horizontalAdvance(" ".join(words[:k])) <= width), 1)
        out.append([" ".join(words[:k]), " ".join(words[k:])])
    return out


class _TileHover(QObject):
    """Shows a tile's hover card when the mouse rests on its picture (`RowHover` does the same for table rows)."""

    def __init__(self, tile: QWidget, factory) -> None:
        super().__init__(tile)
        self.factory, self.popup = factory, None
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(HOVER_DELAY_MS)
        self.timer.timeout.connect(self._show)
        tile.installEventFilter(self)

    def _show(self) -> None:
        self.hide()
        self.popup = self.factory()
        self.popup.popup_at(QCursor.pos())

    def hide(self) -> None:
        self.timer.stop()
        if self.popup is not None:
            self.popup.hide()
            self.popup.deleteLater()
            self.popup = None

    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:
        if ev.type() == QEvent.Type.Enter:
            self.timer.start()
        elif ev.type() in (QEvent.Type.Leave, QEvent.Type.Wheel, QEvent.Type.MouseButtonPress, QEvent.Type.Hide):
            self.hide()
        return False


def _short(q: dict) -> str:
    """The reason under a picture: of several partner cards the first."""
    return f"with {q['cards'][0]}" if q["kind"] == "card" else q["label"]


class _Strip(CardGrid):
    """One row of pictures: as many as fit the width (the table below has them all)."""

    def __init__(self, store, parent: QWidget | None = None):
        super().__init__(store, "whentoplay/strip_w", STRIP_W, parent)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    @staticmethod
    def lines_of(r: dict, label: list[str]) -> list[tuple[str, str]]:
        q = r["reasons"][0]
        if q["kind"] == "card":
            q = dict(played_few=q["each"][0][0], played_many=q["each"][0][1])                 # (the picture names the first partner only)
        return [*((t, "bold") for t in label), (f"{share(q['played_few'])} → {share(q['played_many'])}", "muted")]

    def _relayout(self) -> None:
        if not self.tiles:
            return
        step = self.tiles[0].sizeHint().width() + 8
        shown = self.tiles[:max(1, (self.viewport().width() + 8) // step)]
        labels = two_lines([_short(t.card["reasons"][0]) for t in shown], QFontMetricsF(sized_font(self.font(), 0, bold=True)), self.card_w)
        for t, lab in zip(shown, labels):
            t.lines = self.lines_of(t.card, lab)
            t.set_width(self.card_w)                                 # (its height follows its lines)
        for i, t in enumerate(self.tiles):
            t.setVisible(i < len(shown))
        self.setFixedHeight(shown[0].height() + 4)
        super()._relayout()

    def wheelEvent(self, event) -> None:
        event.ignore()


class WhenToPlayPage(PairSpecialistsPage):
    COLUMNS, TIPS, STATE = COLUMNS, TIPS, "format_when_to_play"
    CLEAR_ONLY, CLEAR_TIP = False, "Show only the cards played by at most 25% of the decks at one end and by at least 75% at the other"
    SORT, BOLD, GOOD = 4, (0, 1, 4), -1
    WHAT = "reasons to play cards"
    WIDTHS = dict(flex=0, ceil={1: 250})                                  # (a longer reason wraps, so that a narrow window has room for the names)

    def __init__(self, api: Any, source: PairCardsPage, parent: QWidget | None = None):
        super().__init__(api, source, parent)
        self.clear_only.setText("Strongest only")
        hint = "Any card, or a kind of card"
        self.search.setPlaceholderText(hint)
        self.search.setMinimumWidth(self.search.fontMetrics().horizontalAdvance(hint) + 48)
        self.headline.setObjectName("whenToPlayHeadline")
        self.note.setObjectName("whenToPlayNote")
        self.table.setObjectName("whenToPlayTable")
        self.view = QComboBox()
        self.view.setObjectName("whenToPlayView")
        for label, key in VIEWS:
            self.view.addItem(label, key)
        self.view.setToolTip(VIEW_TIP)
        self.view.currentIndexChanged.connect(lambda _i: self._on_view())
        self.layout().itemAt(0).layout().addWidget(PairCardsPage._group(muted(QLabel("Show")), self.view))
        self.strip = _Strip(self.store)
        self.strip_box = Collapsible("The strongest reasons", self.strip, expanded=new_settings().value("whentoplay/strip", "1") != "0")
        self.strip_box.toggle.toggled.connect(lambda on: new_settings().setValue("whentoplay/strip", "1" if on else "0"))
        self.strip_box.setVisible(False)
        self.layout().insertWidget(self.layout().indexOf(self.stack), self.strip_box)
        self._strip_of: tuple | None = None

    # ---------------------------------------------------------------- one answer for every format
    def fmt(self) -> str:
        return "all"

    def fmt_label(self) -> str:
        return "Draft and Sealed"

    @staticmethod
    def _fetch(api: Any, key: tuple[str, str]) -> dict:
        d = api.when_to_play(key[0])
        rows = [dict(r, clear=r["lock"]) for r in d["rows"]]                                  # (the strongest are the bold ones)
        cards = []
        for r in rows:
            q = next((q for q in r["reasons"] if q["kind"] == "card"), None)
            if q is not None:                                                                  # (its partners first)
                cards.append(dict(r, reasons=[q] + [x for x in r["reasons"] if x is not q], lock=q["lock"], clear=q["lock"]))
        cards.sort(key=lambda r: (r["reasons"][0]["played_few"] - r["reasons"][0]["played_many"], r["name"]))
        return dict(d, fmt="all", rows=rows, cards=cards)

    # ---------------------------------------------------------------- which relationships
    def which(self) -> str:
        return self.view.currentData()

    def _rows(self) -> list[dict]:
        return self.data[{"all": "rows"}.get(self.which(), self.which())]

    def _on_view(self) -> None:
        self.clear_only.setEnabled(self.which() != "check")
        if self.data and self.data.get("available"):
            self._fill()

    # ---------------------------------------------------------------- showing an answer
    def _show_message(self, text: str) -> None:
        super()._show_message(text)
        if hasattr(self, "strip_box"):                               # (the base page shows its first message before the strip exists)
            self.strip_box.setVisible(False)

    def _fill(self) -> None:
        super()._fill()
        d = self.data
        if not d or not d.get("available"):
            return
        view, rows = self.which(), self._rows()
        self.headline.setText(d["headline"] if view == "all" else view_headline(view, d["set_code"], len(rows)))
        self._show_strip()
        if self._strip_of is None or self._strip_of[0] is not d or self._strip_of[1] != view:
            self._strip_of = (d, view)
            self.strip_box.set_title(STRIP_TITLES[view])
            self.strip.set_tiles(self.set_code(), [dict(card=r, lines=self.strip.lines_of(r, [_short(r["reasons"][0])])) for r in rows[:STRIP_MAX]])
            for t in self.strip.tiles:
                _TileHover(t, lambda r=t.card: self._card_for(r))

    def _show_strip(self) -> None:
        """The pictures make way for the table in a low window, and for a search (it is about one card)."""
        d = self.data
        self.strip_box.setVisible(bool(d and d.get("available") and self._rows()) and not self.search.text().strip() and self.height() >= STRIP_MIN_H)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._show_strip()

    def visible_rows(self) -> list[dict]:
        """The cards with a clear reason; with a search also the ones without, by name."""
        if not self.data or not self.data.get("available"):
            return []
        view = self.which()
        q, only = self.search.text().strip().casefold(), self.clear_only.isChecked() and view != "check"
        rows = [r for r in self._rows() if (not only or r["lock"]) and
                (not q or q in r["name"].casefold() or any(q in x["label"].casefold() for x in r["reasons"]))]
        return rows + ([r for r in self.data["others"] if q in r["name"].casefold()] if q and not only and view == "all" else [])

    def _cells(self, r: dict) -> list[tuple]:
        left, right = Qt.AlignmentFlag.AlignLeft, Qt.AlignmentFlag.AlignRight
        last = [(share(r["played"]), -1.0 if r["played"] is None else r["played"], right), (f"{r['events']:,}", r["events"], right)]
        if not r.get("reasons"):
            t = why_text(r)
            return [(r["name"], r["name"].casefold(), left), (t, "~" + t, left), *[("", -1.0, right)] * 3, ("", -99.0, right), *last]
        q = r["reasons"][0]
        d = 100 * (q["played_many"] - q["played_few"])
        goes = "; also ".join(goes_text(x) for x in r["reasons"]) + (f" ({r['note']})" if r.get("note") else "")
        check = "note" in r
        drawn = (below_text(q, r["min"]), -98.0 if q.get("below") is None else q["below"][0]) if check else (gain_text(q), -98.0 if q["gain"] is None else q["gain"])
        return [
            (r["name"], r["name"].casefold(), left),
            (goes, goes.casefold(), left),
            (f"{q['few']:.0f}:  {share(q['played_few'])}", q["played_few"], right),
            (f"{q['many']:.0f}:  {share(q['played_many'])}", q["played_many"], right),
            (signed(d, 0), abs(d), right),
            (*drawn, right),
            *last,
        ]

    def _card_for(self, r: dict) -> WhenHoverCard:
        return WhenHoverCard(dict(r, set_code=self.set_code()), self.store)

    def _hover_card(self, row: int) -> WhenHoverCard | None:
        it = self.table.item(row, 0)
        r = it.data(ROW_ROLE) if it is not None else None
        return self._card_for(r) if r and r["played"] is not None else None
