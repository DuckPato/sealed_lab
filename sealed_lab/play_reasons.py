"""When is a card worth playing?  Read from the decks that played it against the decks that had it and left it in the sideboard.

For every card the traits of the rest of the deck (kinds of cards, keywords, costs, lands) are compared between the two groups, with the
colors, the kind of event and the quality of the other cards held fixed.  What differs most is the card's REASON.  No win rate is read
here.  The card's own text then says what kind of reason it is (`explain`):

    text      the text counts on the trait ("Artifact creatures you control get +1/+0" and artifact creatures)
    theme     the card has the trait itself, and another card of the set counts on it (a Borg in a deck of Borg), or it is a
              mechanic they share
    enough    the card has the trait itself and is left out when the deck already has many (a sixth expensive card)
    none      none of these: probably a side effect, never shown

A text that asks for a few cards only ("a card named Dragonstorm Globe or Boulderborn Dragon", a Whale in a set with two of them) is
counted by those cards: a narrow group, a possible reason only for the cards whose text asks for it.

Rule and result: docs/when_to_play; narrow groups: docs/play_limits/RULE_NARROW.md.
"""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field

import numpy as np
import polars as pl
import scipy.sparse as sp

from sealed_lab import themes

OTHERS = 22.0                           # traits are counted per this many other nonland cards (a 23-card deck without the card)
MIN_EVENTS, MIN_SIDE = 400, 100         # decks with the card in the pool and in color; played and benched ones at least
MIN_CARDS = 5                           # cards of a set that must have a trait; with fewer it is a narrow group
NAMED = "named "                        # trait of the cards a text calls by name: "named Boulderborn Dragon / Dragonstorm Globe"
Z_FIND, Z_KEEP = 4.0, 2.5               # half A finds, half B confirms
MIN_GAP = 0.15                          # difference in played share between the decks with few and with many
MAX_REASONS = 3
LANDS = ("kinds of land", "number of lands")
PARTNER_IN = (0.03, 0.97)               # a partner card is in this share of the decks
PARTNER_FIND, PARTNER_KEEP, MAX_PARTNERS = 5.0, 3.0, 3

# What a card gives and what it asks for, in Magic's general wording (no card or set is named)
_CONCEPTS = {
    "fills the graveyard": (r"\bmills?\b|\bsurveils?\b|\bdiscards? (?:a|two|your|one) |into your graveyard",
                            r"\bthreshold\b|\bdelirium\b|\bdescend|cards? in your graveyard|from your graveyard|in your graveyard"),
    "makes tokens": (r"\bcreates?\b[^.]*\btokens?\b", r"\btokens? you control|sacrifice (?:a|an|another|two|one or more) (?:other )?(?:token|creature)"),
    "helps your own creatures": (r"target creature you control|\benchant creature\b(?! an opponent)|\bequipped creature\b",
                                 r"\btargets? (?:a|one or more|another|only a) (?:\w+ )?creatures? you control|becomes the target of a spell"),
    "finds lands": (r"search your library for [^.]*\bland|additional land", r"\blandfall\b|whenever a land you control enters"),
}
# asked for by text without the thing being a kind of card: counters, and what mana makers are for
_COUNTERS = re.compile(r"counters? would be put|with (?:an?|one or more|\w+) (?:\+1/\+1 )?counters? on|for each (?:\+1/\+1 )?counter|whenever (?:you put )?(?:an?|one or more) \+1/\+1 counters?|"
                       r"each kind of counter|\bproliferate\b|move (?:an?|any number of) [^.]*counter", re.I)
_MANA = re.compile(r"\badd (?:\{|one mana|two mana|that much|an amount)|search your library for [^.]*\bland[^.]*onto the battlefield", re.I)
_ANY_COLOR = re.compile(r"mana of any (?:one )?(?:color|type)|\{W\}\{U\}\{B\}\{R\}\{G\}|search your library for [^.]*\bbasic land", re.I)
FAMILY = 0.7                            # a trait whose cards nearly all have an asked-for trait counts as that one (Borg: artifact creatures)
_KINDS = re.compile(r"differently named lands|\bdomain\b|basic land types?|colors? of mana spent|\bconverge\b|lands? you control with different names", re.I)


@dataclass
class Traits:
    names: list[str]                    # column names; the last ones are LANDS
    member: np.ndarray                  # (cards, traits) bool, nonland cards
    text: np.ndarray                    # (cards, traits) bool: the card's text counts on the trait
    theme: np.ndarray                   # (traits,) bool: some card of the set counts on it, or it is a mechanic
    narrow: np.ndarray | None = None    # (traits,) bool: a few cards only, a reason just for the cards whose text asks for them
    inferred: np.ndarray | None = None  # (cards, traits) bool: `text` holds only by what the app concludes (mana of any color: different lands)


def named_cards(rows: list[dict]) -> dict[int, tuple[set[int], str]]:
    """{card: (the other cards of the set its text calls by name, the text without those names)}; tokens it creates are not cards."""
    names = [(int(r["card_id"]), p) for r in rows for p in str(r["name"] or "").split(" // ") if len(p) > 2]
    out = {}
    for r in rows:
        c, text = int(r["card_id"]), themes._REMINDER.sub(" ", str(r.get("oracle_text") or ""))
        ids: set[int] = set()

        def cut(m, c=c, ids=ids):
            part = m.group(0)
            for i, p in sorted(names, key=lambda x: -len(x[1])):
                new = re.sub(rf"\b{re.escape(p)}(?!\w)", "~", part) if i != c else part
                if new != part:
                    ids.add(i)
                    part = new
            return part

        text = re.sub(r"\bnamed [^.;\n]*", cut, re.sub(r"\bcreates?\b[^.]*?\btokens?\b[^.]*", " ", text, flags=re.I))
        if ids:
            out[c] = (ids, text)
    return out


def read_traits(cards: pl.DataFrame, n: int) -> Traits:
    """Traits of a set's cards from type line, keywords, numbers and text."""
    mem: dict[str, set[int]] = {}
    want: dict[str, set[int]] = {k: set() for k in LANDS}
    guess: set[tuple[int, str]] = set()
    rows = [r for r in cards.to_dicts() if not r["is_land"]]
    add = lambda k, i: mem.setdefault(k, set()).add(i)
    for r in rows:
        i, text = int(r["card_id"]), str(r.get("oracle_text") or "")
        for w in re.findall(r"[A-Za-z]+", str(r["types"] or "")):
            add(w.lower() if w in ("Artifact", "Enchantment", "Equipment", "Vehicle", "Spacecraft", "Legendary") else w, i)
        for k in re.split(r"[,;|]", str(r["keywords"] or "")):
            if k.strip():
                add("keyword " + k.strip().lower(), i)
        mv = r["mana_value"] or 0
        add("mana value 0-2" if mv <= 2 else "mana value 3-4" if mv <= 4 else "mana value 5+", i)
        if r["is_creature"]:
            p = r["power"] or 0
            add("power 4+" if p >= 4 else "power 0-1" if p <= 1 else "power 2-3", i)
        for k, (gives, asks) in _CONCEPTS.items():
            if re.search(gives, text, re.I):
                add(k, i)
            if re.search(asks, text, re.I):
                want.setdefault(k, set()).add(i)
        if _COUNTERS.search(text):
            want.setdefault("counters", set()).add(i)
        if _MANA.search(text):
            want.setdefault("mana value 5+", set()).add(i)
            guess.add((i, "mana value 5+"))
        if _KINDS.search(text) or _ANY_COLOR.search(text):
            want[LANDS[0]].add(i)
            if not _KINDS.search(text):
                guess.add((i, LANDS[0]))
    th, by_name = themes.find(cards), named_cards(rows)
    nonland = {int(r["card_id"]) for r in rows}
    for k, v in th["members"].items():
        mem[k] = mem.get(k, set()) | (set(v) & nonland)
    for c, k, _ in th["payoffs"]:
        if int(c) not in by_name:
            want.setdefault(k, set()).add(int(c))
    # the text names a creature type or a kind of card that is not only its enemy's ("target Klingon gets +1/+1")
    for r in rows:
        text = by_name[int(r["card_id"])][1] if int(r["card_id"]) in by_name else str(r.get("oracle_text") or "")
        own = [re.sub(r"\bcreates?\b[^.]*?\btokens?\b(?: named [^.\"]*)?", " ", s, flags=re.I) for s in themes._sentences(text, str(r["name"] or ""))]
        for k in mem:
            if k.startswith(("keyword ", "mana value", "power ")) or k in _CONCEPTS or k in ("counters", "life gain", "Creature", "Sorcery", "Instant"):
                continue
            rx = re.compile(rf"\b(?:{themes._WORD.get(k) or themes._plural(k)})\b", 0 if k[:1].isupper() else re.I)
            for s in own:
                m = rx.search(s)
                if m and not (themes._OPPONENT.search(s) or themes._IDLE.search(s) or themes._AGAINST.search(s[:m.end()]) or re.search(rf"\bnon-?{re.escape(m.group(0))}", s, re.I)):
                    want.setdefault(k, set()).add(int(r["card_id"]))
                    break
    # a keyword the card asks for by name ("whenever you surveil", "creatures you control with flash")
    for k in [k for k in mem if k.startswith("keyword ")]:
        rx = re.compile(rf"(?:whenever you|each time you|if you(?:'ve)?|(?:creatures?|cards?|spells?) you (?:control|cast|own) with) {re.escape(k[8:])}", re.I)
        want.setdefault(k, set()).update(int(r["card_id"]) for r in rows if rx.search(str(r.get("oracle_text") or "")))
    names, seen = [], set()
    # a trait the texts ask for comes first, so of two traits with the same cards the explained name stays
    for k in sorted(mem, key=lambda k: (not want.get(k), k)):
        key = frozenset(mem[k])
        if k != "Creature" and MIN_CARDS <= len(key) <= 0.8 * len(rows) and key not in seen:
            seen.add(key)
            names.append(k)
    few = _narrow(rows, mem, want, by_name)
    names += list(few) + list(LANDS)
    M, T = np.zeros((n, len(names)), bool), np.zeros((n, len(names)), bool)
    for j, k in enumerate(names):
        M[sorted(mem.get(k, ())) if k not in LANDS else [], j] = True
        T[sorted(want.get(k, ())), j] = True
    narrow = np.array([k in few for k in names])
    for j in np.flatnonzero(narrow):
        M[:, j] = T[:, j] = False
        M[sorted(few[names[j]][0]), j] = True
        T[sorted(few[names[j]][1]), j] = True
        # a larger kind that the text asks for and that holds all of these cards already counts them (Equipment among all that helps your creatures)
        wider = [k for k in np.flatnonzero(~narrow) if not (M[:, j] & ~M[:, k]).any()]
        T[:, j] &= ~T[:, wider].any(1)
    # traits that nearly all belong to an asked-for one count with it
    size = np.maximum(M.sum(0), 1)
    inside = (M.astype(float).T @ M) / size[:, None] >= FAMILY
    inside[narrow, :] = inside[:, narrow] = False
    np.fill_diagonal(inside, True)
    mech = np.array([k.startswith("keyword ") for k in names])
    return Traits(names, M, T | (T.astype(float) @ inside.T > 0), (T.any(0) | mech) & ~narrow, narrow,
                  np.array([[(i, k) in guess for k in names] for i in range(n)]))


def _narrow(rows: list[dict], mem: dict, want: dict, by_name: dict) -> dict[str, tuple[set[int], set[int]]]:
    """{trait: (its cards, the cards whose text asks for them)} of the groups with fewer than MIN_CARDS cards."""
    walkers = {w for r in rows if "Planeswalker" in str(r["types"] or "") for w in re.split(r" [-\u2014] ", str(r["types"]))[-1].split()}
    made = {int(r["card_id"]): " ".join(themes._made_tokens(themes._sentences(str(r.get("oracle_text") or ""), str(r["name"] or "")))) for r in rows}
    kinds = {w.lower() if w in ("Equipment", "Vehicle", "Spacecraft") else w for r in rows for w in
             (re.split(r" [-\u2014] ", face)[-1].split() if re.search(r" [-\u2014] ", face) else [] for face in str(r["types"] or "").split(" // ")) for w in w}
    out: dict[str, tuple[set[int], set[int]]] = {}
    for k in sorted(kinds - walkers):
        has = set(mem.get(k, ())) | {c for c, t in made.items() if t and re.search(rf"\b{themes._plural(k)}\b", t, re.I)}
        asks = {c for c in want.get(k, ()) if has - {c}}
        if asks and len(has) < MIN_CARDS:
            out[k] = (has, asks)
    for c, (ids, _) in sorted(by_name.items()):
        key = NAMED + " / ".join(sorted(str(r["name"]) for r in rows if int(r["card_id"]) in ids))
        out.setdefault(key, (ids, set()))[1].add(c)
    return out


@dataclass
class Decks:
    """Decks x cards, and what the traits need of them."""
    n_cards: np.ndarray                 # nonland cards
    count: np.ndarray                   # (decks, traits without lands)
    lands: np.ndarray                   # (decks, 2)
    value: np.ndarray                   # summed card values
    copies: sp.csc_matrix = field(repr=False)


def decks(D: sp.csr_matrix, tr: Traits, is_land: np.ndarray, value: np.ndarray) -> Decks:
    Dn, L = D @ sp.diags((~is_land).astype(float)), D @ sp.diags(is_land.astype(float))
    k = len(tr.names) - len(LANDS)
    return Decks(np.asarray(Dn.sum(1)).ravel(), np.asarray(Dn @ tr.member[:, :k].astype(float)),
                 np.column_stack([np.asarray((L > 0).sum(1)).ravel(), np.asarray(L.sum(1)).ravel()]).astype(float), np.asarray(Dn @ value).ravel(), D.tocsc())


def rest_of_deck(d: Decks, tr: Traits, c: int, rows: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(traits per 22 other cards, mean value of the other cards, copies of c) of the decks `rows`, without card c itself."""
    nc = np.asarray(d.copies[:, [c]][rows].todense()).ravel()
    oth = np.maximum(d.n_cards[rows] - nc, 1.0)
    k = len(tr.names) - len(LANDS)
    X = (d.count[rows] - nc[:, None] * tr.member[c, :k]) / oth[:, None] * OTHERS
    return np.column_stack([X, d.lands[rows]]), (d.value[rows] - nc * value[c]) / oth, nc


def half_of(ids: list[str], salt: str = "wtp") -> np.ndarray:
    return np.array([zlib.crc32((salt + x).encode()) % 2 for x in ids])


def _demean(X: np.ndarray, g: np.ndarray) -> np.ndarray:
    n = int(g.max()) + 1
    S = sp.csr_matrix((np.ones(len(g)), (g, np.arange(len(g)))), shape=(n, len(g)))
    c = np.maximum(np.bincount(g, minlength=n), 1).astype(float)
    return X - ((S @ X) / c.reshape((-1,) + (1,) * (X.ndim - 1)))[g]


def _slopes(X, y, v, g, keep):
    """z and slope of played on every (standardized) trait: group means, the other cards' value and the kept traits taken out."""
    g = np.unique(g, return_inverse=True)[1]
    Z, q = _demean(X, g), _demean(y, g)
    Q, _ = np.linalg.qr(_demean(np.column_stack([v] + [X[:, j] for j in keep]), g))
    Z, q = Z - Q @ (Q.T @ Z), q - Q @ (Q.T @ q)
    ss = (Z ** 2).sum(0)
    ok = ss > 0.05 * len(y)
    b = np.where(ok, (Z.T @ q) / np.maximum(ss, 1e-9), 0.0)
    e = np.sqrt(np.maximum((q @ q) - b * b * ss, 1e-12) / len(y) / np.maximum(ss, 1e-9))
    return np.where(ok, b / e, 0.0), b


def groups(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decks with few and with many of a trait: the lowest and the highest fifth (without any / with some for a rare trait)."""
    a, b = np.quantile(x, [0.2, 0.8])
    return x <= a, (x >= b) & (x > a)


def gap(x, y, g) -> float:
    """Played share with many minus with few, within colors and kind of event."""
    lo, hi = groups(x)
    m = int(g.max()) + 1
    nl, nh = np.bincount(g[lo], minlength=m), np.bincount(g[hi], minlength=m)
    w = nl * nh / np.maximum(nl + nh, 1)
    if w.sum() < 10:
        return 0.0
    pl_, ph = np.bincount(g[lo], y[lo], m) / np.maximum(nl, 1), np.bincount(g[hi], y[hi], m) / np.maximum(nh, 1)
    return float((w * (ph - pl_)).sum() / w.sum())


def partners(Y: np.ndarray, K: np.ndarray, y: np.ndarray, v: np.ndarray, g: np.ndarray, half: np.ndarray) -> list[int]:
    """Columns of Y (decks x other cards, 0/1) that make the card played more, strongest first, on top of the columns K of the reasons already kept."""
    A = np.column_stack([K, Y])
    A = (A - A.mean(0)) / (A.std(0) + 1e-9)
    n, keep, out = K.shape[1], list(range(K.shape[1])), []
    a, b = half == 0, half == 1

    def more(j: int, s: np.ndarray) -> float:
        lo, hi = s & (Y[:, j] == 0), s & (Y[:, j] > 0)
        m = int(g.max()) + 1
        nl, nh = np.bincount(g[lo], minlength=m), np.bincount(g[hi], minlength=m)
        w = nl * nh / np.maximum(nl + nh, 1)
        d = np.bincount(g[hi], y[hi], m) / np.maximum(nh, 1) - np.bincount(g[lo], y[lo], m) / np.maximum(nl, 1)
        return float((w * d).sum() / w.sum()) if w.sum() >= 10 else 0.0

    while len(keep) < n + MAX_PARTNERS:
        z, _ = _slopes(A[a], y[a], v[a], g[a], keep)
        z[keep] = 0.0
        j = next((int(j) for j in np.argsort(-z)[:15] if z[j] >= PARTNER_FIND and more(j - n, a) >= MIN_GAP), None)
        if j is None:
            break
        zb, _ = _slopes(A[b], y[b], v[b], g[b], keep)
        if zb[j] >= PARTNER_KEEP and more(j - n, b) >= MIN_GAP:
            out.append(j - n)
        keep.append(j)
    return out


def explain(tr: Traits, c: int, j: int, sign: float) -> str:
    if tr.narrow is not None and tr.narrow[j]:
        return "text" if sign > 0 and tr.text[c, j] else "none"
    if sign > 0:
        return "text" if tr.text[c, j] else "theme" if tr.member[c, j] and tr.theme[j] else "none"
    return "enough" if tr.member[c, j] else "none"


def reasons(X, y, v, g, half, tr: Traits, c: int) -> list[dict]:
    """The reasons of card c, strongest first: traits its text counts on are tried first, then all others on top of the ones found."""
    a, b = half == 0, half == 1
    sd = X.std(0) + 1e-9
    Z = (X - X.mean(0)) / sd
    keep, out = [], []
    for only_text in (True, False):
        while len(keep) < MAX_REASONS:
            za, ba = _slopes(Z[a], y[a], v[a], g[a], keep)
            za[keep] = 0.0
            if tr.narrow is not None:
                za[tr.narrow & ~tr.text[c]] = 0.0
            if only_text:
                za = np.where(tr.text[c] & (za > 0), za, 0.0)
            order = [j for j in np.argsort(-np.abs(za)) if abs(za[j]) >= Z_FIND]
            j = next((j for j in order if gap(X[a, j], y[a], g[a]) * np.sign(za[j]) >= MIN_GAP), None)
            if j is None:
                break
            zb, _ = _slopes(Z[b], y[b], v[b], g[b], keep)
            gb = gap(X[b, j], y[b], g[b])
            s = float(np.sign(za[j]))
            lo, hi = groups(X[:, j])
            out.append(dict(j=int(j), trait=tr.names[j], sign=s, z_a=float(za[j]), z_b=float(zb[j]), gap_a=gap(X[a, j], y[a], g[a]), gap_b=gb,
                            kept=bool(zb[j] * s >= Z_KEEP and gb * s >= MIN_GAP), kind=explain(tr, c, j, s), few=float(X[lo, j].mean()),
                            many=float(X[hi, j].mean()), played_few=float(y[lo].mean()), played_many=float(y[hi].mean())))
            keep.append(int(j))
            if only_text:
                break
    return out
