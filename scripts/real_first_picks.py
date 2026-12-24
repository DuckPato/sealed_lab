"""Live pick's first pick against the results of real drafts, pack 1 pick 1 only. docs/real_first_picks/RULE.md

    python scripts/real_first_picks.py extract SET DRAFT_FILE OUT             (OUT/data/SET/*.parquet; the 17Lands file is only read)
    python scripts/real_first_picks.py fit     SET PART SRC OUT [--jobs N]    (PART = even, odd or early; OUT/numbers/SET_PART.parquet)
    python scripts/real_first_picks.py run     OUT [--boot 2000] [--jobs 10]  (OUT/parts.json)
    python scripts/real_first_picks.py report  OUT                            (OUT/NUMBERS.md, OUT/result.json)

SRC = a byte copy of the app's data folder (never the real one, never links). Each fit gets its own home under OUT/homes that holds
only the games of its part, so nothing computed there can see the other part's results.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

SETS = ("TRK", "FRA", "HOB", "MSH", "SOS")
FMT = {"SOS": "bo3"}                              # SOS has no Best of 1 Sealed model (its Bo1 games are a themed event, left out)
MODEL_OPTS = dict(sigma_cv="time", stack="auto", confirm=True, recency_scope="format", recency="off", n_boot=4)    # split_half_search.py fit
RANKINGS = ("score", "value", "drawn", "position", "deq")
OTHER = {"even": "odd", "odd": "even"}
MIN_TAKEN, MIN_GAMES, MIN_PICKS = 20, 200, 50
KIND_EDGES = (0.05, 0.25)                         # share of the packs with the card in which it was taken
SKILL_EDGES = (0.52, 0.58)
MIN_CHANCE = 0.05                                 # weights of the same-pack check are capped at 1 / this
LEVEL = 0.975
UNKNOWN = -1e9
LEAD = ["expansion", "event_type", "draft_id", "draft_time", "rank", "event_match_wins", "event_match_losses", "pack_number",
        "pick_number", "pick"]


# ---------------------------------------------------------------- pure parts (unit-tested)
def part_mask(day: np.ndarray, part: str, median_day: int) -> np.ndarray:
    """Which drafts (by start day, days since 1970) belong to a part."""
    day = np.asarray(day)
    return {"even": day % 2 == 0, "odd": day % 2 == 1, "early": day <= median_day, "late": day > median_day}[part]


def top_card(packs: np.ndarray, score: np.ndarray) -> np.ndarray:
    """The card with the highest score in every pack (`packs`: drafts x cards seen)."""
    return packs[np.arange(len(packs)), np.argmax(score[packs], axis=1)]


def deq_base(pct_gp, gp_wr, mean, ata):
    return pct_gp * (gp_wr - mean + 0.03 * (1 - (ata - 1) / 14) ** 2)


def codes(*cols) -> np.ndarray:
    """One group number per distinct combination of the columns."""
    return np.unique(np.array(["|".join(map(str, t)) for t in zip(*cols)]), return_inverse=True)[1]


def skill_group(skill: np.ndarray) -> np.ndarray:
    """Win-rate group: below 42%, steps of 4 points, 66% and above; unknown = 9."""
    s = np.asarray(skill, float)
    g = np.clip(np.floor((np.nan_to_num(s, nan=0.5) - 0.42) / 0.04 + 1e-9), -1, 6).astype(int)
    return np.where(np.isnan(s), 9, g)


def effect_of(packs: np.ndarray, taken: np.ndarray, n_cards: int) -> tuple[np.ndarray, np.ndarray]:
    """(index of the effect each card uses, is it a shared one). A card first-picked under MIN_TAKEN times shares the effect of its kind."""
    take = np.bincount(taken, minlength=n_cards)
    seen = np.bincount(packs.ravel(), minlength=n_cards)
    kind = np.digitize(take / np.maximum(seen, 1), KIND_EDGES)
    few = take < MIN_TAKEN
    return np.where(few, n_cards + kind, np.arange(n_cards)), few


def design(groups: list[np.ndarray], effect: np.ndarray, n_effects: int, numbers: np.ndarray | None = None):
    """(sparse one-hot design, first column of the card effects, slice of the number columns)."""
    from scipy import sparse

    cols, off = [], 0
    for g in groups:
        cols.append(np.asarray(g) + off)
        off += int(np.max(g)) + 1
    n = len(cols[0]) if cols else len(effect)
    if numbers is None:
        cols.append(np.asarray(effect) + off)
        width = off + n_effects
    else:
        width = off
    C = np.column_stack(cols)
    Z = sparse.csr_matrix((np.ones(C.size), C.ravel(), np.arange(n + 1) * C.shape[1]), shape=(n, width))
    if numbers is not None:
        Z = sparse.hstack([Z, sparse.csr_matrix(numbers)]).tocsr()
    return Z, off


def wls(Z, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least squares; a tiny ridge settles the levels of the groups, which no gap depends on."""
    ZW = Z.multiply(w[:, None]).tocsr()
    A = (ZW.T @ Z).toarray()
    A[np.diag_indices_from(A)] += 1e-6
    return np.linalg.solve(A, ZW.T @ y)


def pick_chances(packs: np.ndarray, taken: np.ndarray, n_cards: int) -> np.ndarray:
    """Chance that each card of each pack is taken, from a choice model with one strength per card (multinomial logit)."""
    from scipy.optimize import minimize

    cnt = np.bincount(taken, minlength=n_cards).astype(float)
    n = len(taken)

    def loss(u):
        x = u[packs]
        m = x.max(1, keepdims=True)
        e = np.exp(x - m)
        s = e.sum(1, keepdims=True)
        ll = float((u[taken] - m[:, 0] - np.log(s[:, 0])).sum())
        grad = cnt - np.bincount(packs.ravel(), (e / s).ravel(), minlength=n_cards)
        return -(ll - 0.025 * float(u @ u)) / n, -(grad - 0.05 * u) / n

    u = minimize(loss, np.zeros(n_cards), jac=True, method="L-BFGS-B", options=dict(maxiter=300)).x
    x = np.exp(u[packs] - u[packs].max(1, keepdims=True))
    return x / x.sum(1, keepdims=True)


def same_pack_weight(taken: np.ndarray, want: np.ndarray, chance: np.ndarray) -> np.ndarray:
    return (taken == want) / np.maximum(chance, MIN_CHANCE)


def interval(x: np.ndarray, level: float = LEVEL) -> list[float]:
    a = (1 - level) / 2
    return [float(np.quantile(x, a)), float(np.quantile(x, 1 - a))]


def pool(per_part: dict[str, np.ndarray | float], sets=SETS):
    """Mean of the sets, each the mean of its two parts. Keys 'SET_even' / 'SET_odd' (the part the RESULTS come from)."""
    return sum((per_part[f"{s}_even"] + per_part[f"{s}_odd"]) / 2 for s in sets) / len(sets)


def allowance(gap_blind: float, gap: float) -> float:
    return max(0.0, (gap_blind - gap) / 2)


def decide(pooled, per_set: dict, directions: dict, allow: float, same_pack: float) -> tuple[str, dict[str, bool]]:
    """`pooled` = (gap, low, high)."""
    lines = dict(gain=pooled[1] > 0, consistent=sum(v > 0 for v in per_set.values()) >= 4, confirmed=all(v > 0 for v in directions.values()),
                 beyond_skill=pooled[1] > allow, same_packs=same_pack > 0)
    return ("PASS" if all(lines.values()) else "WORSE" if pooled[2] < 0 else "INCONCLUSIVE"), lines


# ---------------------------------------------------------------- reading the draft file
def cmd_extract(a) -> None:
    import polars as pl

    out = Path(a.out) / "data" / a.set.upper()
    out.mkdir(parents=True, exist_ok=True)
    pos = defaultdict(lambda: [0, 0])
    first, res = [], []
    with gzip.open(a.file, "rb") as fh:
        h = next(csv.reader([fh.readline().decode("utf-8")]))
        assert h[:10] == LEAD, h[:10]
        i_n, i_wr = h.index("user_n_games_bucket"), h.index("user_game_win_rate_bucket")
        pack_cols = [(i, c[10:]) for i, c in enumerate(h) if c.startswith("pack_card_")]
        for line in fh:
            p = line.split(b",", 9)
            if p[1] != b"PremierDraft":                          # TRK's combined file also holds Contender drafts
                continue
            rest = p[9]
            pick = next(csv.reader([rest[:300].decode("utf-8", "ignore")]))[0] if rest[:1] == b'"' else rest[:rest.index(b",")].decode("utf-8")
            t = pos[(p[3][:10].decode(), pick)]
            t[0] += int(p[8]) + 1
            t[1] += 1
            if p[7] == b"0" and p[8] == b"0":
                r = next(csv.reader([line.decode("utf-8")]))
                pack = [nm for i, nm in pack_cols if r[i] not in ("", "0") for _ in range(int(float(r[i])))]
                first.append((r[2], r[3], r[4], r[i_n], r[i_wr], pick, "|".join(pack)))
                res.append((r[2], int(r[5]), int(r[6])))
    pl.DataFrame(first, schema=["draft_id", "draft_time", "rank", "games_group", "skill", "pick", "pack"], orient="row").write_parquet(out / "first.parquet")
    pl.DataFrame(res, schema=["draft_id", "wins", "losses"], orient="row").write_parquet(out / "results.parquet")
    pl.DataFrame([(d, c, s, n) for (d, c), (s, n) in pos.items()], schema=["day", "name", "pos_sum", "n"], orient="row").write_parquet(out / "positions.parquet")
    print(f"{a.set}: {len(first)} first picks")


def _day(col):
    import polars as pl

    return pl.col(col).cast(pl.Utf8).str.slice(0, 10).str.to_date().dt.epoch("d")


def _median_day(out: Path, sc: str) -> int:
    import polars as pl

    return int(np.median(pl.read_parquet(out / "data" / sc / "first.parquet").select(_day("draft_time")).to_series().to_numpy()))


# ---------------------------------------------------------------- one part's model, help and 17Lands numbers
def cut_corpus(src: Path, dst: Path, part: str, median_day: int) -> set[str]:
    """Copy the corpus tables with only the events begun in the part. Returns their ids."""
    import polars as pl

    dst.mkdir(parents=True)
    g = pl.read_parquet(src / "games.parquet")
    start = g.group_by("draft_id").agg(pl.col("draft_time").min()).with_columns(_day("draft_time").alias("day"))
    keep = start.filter(pl.Series(part_mask(start["day"].to_numpy(), part, median_day)))["draft_id"]
    g = g.filter(pl.col("draft_id").is_in(keep.implode()))
    decks, games = g["deck_key"].unique(), g["game_key"]
    by = dict(games=None, builds=("draft_id", keep), pools=("draft_id", keep), pool_audit=("draft_id", keep), decks=("deck_key", decks),
              deck_cards=("deck_key", decks), hands=("game_key", games), cards=None)
    for t, key in by.items():
        df = g if t == "games" else pl.read_parquet(src / f"{t}.parquet")
        if key is not None:
            df = df.filter(pl.col(key[0]).is_in(key[1].implode()))
        df.write_parquet(dst / f"{t}.parquet")
    shutil.copyfile(src / "manifest.json", dst / "manifest.json")
    return set(keep.to_list())


def lands_numbers(corpus: Path, positions, mask_days):
    """Per card name key (card_id) the 17Lands numbers of Premier Draft in this corpus: drawn win rate, GP win rate, share played."""
    import polars as pl

    g = pl.read_parquet(corpus / "games.parquet", columns=["game_key", "event", "draft_id", "deck_key", "won"]).filter(pl.col("event") == "PremierDraft")
    mean = float(g["won"].mean())
    w = pl.col("won").cast(pl.Float64)
    h = (pl.read_parquet(corpus / "hands.parquet").join(g.select("game_key", "won"), on="game_key")
         .with_columns((pl.col("opening").cast(pl.Int64) + pl.col("drawn").cast(pl.Int64)).alias("k"))
         .group_by("card_id").agg(pl.col("k").sum().alias("n_drawn"), (pl.col("k") * w).sum().alias("w_drawn")))
    d = (pl.read_parquet(corpus / "deck_cards.parquet").join(g.select("deck_key", "won"), on="deck_key")
         .with_columns(pl.col("n").cast(pl.Int64))
         .group_by("card_id").agg(pl.col("n").sum().alias("n_gp"), (pl.col("n") * w).sum().alias("w_gp")))
    p = (pl.read_parquet(corpus / "pools.parquet").join(g.select("draft_id"), on="draft_id").with_columns(pl.col("n").cast(pl.Int64))
         .group_by("card_id").agg(pl.col("n").sum().alias("n_pool")))
    tab = d.join(h, on="card_id", how="left").join(p, on="card_id", how="left")
    a = positions.filter(pl.Series(mask_days)).group_by("name").agg(pl.col("pos_sum").sum(), pl.col("n").sum())
    return mean, {r["card_id"]: r for r in tab.iter_rows(named=True)}, {r["name"]: r for r in a.iter_rows(named=True)}


def cmd_fit(a) -> None:
    import polars as pl

    sc, part, out = a.set.upper(), a.part, Path(a.out).resolve()
    home = out / "homes" / f"{sc}_{part}"
    if home.exists():
        shutil.rmtree(home)
    src, dst = Path(a.src).resolve() / "sets" / sc, home / "sets" / sc
    med = _median_day(out, sc)
    ids = cut_corpus(src / "corpus", dst / "corpus", part, med)
    shutil.copytree(src / "cache", dst / "cache")
    os.environ["SEALED_LAB_HOME"] = str(home)
    os.environ["SEALED_LAB_SETTINGS"] = str(home / "settings.ini")

    from sealed_lab import deck_help, live_pick as lp
    from sealed_lab.model import pipeline
    from sealed_lab.model.artifact import SetModel

    t0 = time.time()
    meta = pipeline.calculate(sc, progress=lambda f, m: None, n_jobs=a.jobs, **MODEL_OPTS)
    applied = sorted(k for k, v in meta.items() if isinstance(v, dict) and v.get("applied"))
    fmt = FMT.get(sc, "bo1")
    model = SetModel.load(sc)
    help_pp = {i: v["help"] for i, v in deck_help.compute_formats(model, dst / "corpus", [fmt], n_jobs=a.jobs)[fmt].items()}
    _, rows, prov, _ = lp._load_model_rows(sc, fmt)
    assert not prov
    floor = lp.land_rank_shift_pp(sc, fmt)
    shift = lp.LAND_SHIFT_SCALE * floor
    place = {s: app_order(sc, rows, fmt, s, shift, floor, help_pp) for s in ("color_penalty", "value")}

    pos = pl.read_parquet(out / "data" / sc / "positions.parquet")
    mean, nums, ata = lands_numbers(dst / "corpus", pos, part_mask(pos.select(_day("day")).to_series().to_numpy(), part, med))
    front = {r["name"]: r["front_name"] for r in model.cards.iter_rows(named=True)}
    tab = []
    for r in rows:
        if lp.is_basic_land(r, r["name"]):
            continue
        i, n = r["card_id"], nums.get(r["card_id"])
        pos_of = next((ata[x] for x in (r["name"], front.get(r["name"])) if x in ata), None)
        at = pos_of["pos_sum"] / pos_of["n"] if pos_of and pos_of["n"] >= MIN_PICKS else None
        drawn = n["w_drawn"] / n["n_drawn"] if n and (n["n_drawn"] or 0) >= MIN_GAMES else None
        deq = deq_base(n["n_gp"] / max(n["n_pool"] or 0, n["n_gp"]), n["w_gp"] / n["n_gp"], mean, at) if n and n["n_gp"] >= MIN_GAMES and at else None
        v = float(r["beta"]) * lp.PP_SCALE if r["beta"] is not None else None
        tab.append(dict(name=r["name"], front=front.get(r["name"]) or r["name"], is_land=r["is_land"], value_pp=v,
                        help_pp=help_pp.get(i, 0.0), land_pp=shift if r["is_land"] else 0.0,
                        score=-float(place["color_penalty"][r["name"]]), value=-float(place["value"][r["name"]]),
                        drawn=drawn, position=None if at is None else -at, deq=deq))
    (out / "numbers").mkdir(exist_ok=True)
    pl.DataFrame(tab, infer_schema_length=None).write_parquet(out / "numbers" / f"{sc}_{part}.parquet")
    (out / "numbers" / f"{sc}_{part}.json").write_text(json.dumps(dict(
        set=sc, part=part, fmt=fmt, median_day=med, events=len(ids), seconds=round(time.time() - t0), applied=applied, land_shift=shift, cards=len(tab))), encoding="utf-8")
    (out / "numbers" / f"{sc}_{part}_ids.txt").write_text("\n".join(sorted(ids)), encoding="utf-8")
    print(f"{sc} {part}: {len(ids)} events, {time.time() - t0:.0f}s, applied {applied}", flush=True)


def app_order(sc: str, rows: list[dict], fmt: str, sort: str, shift: float, floor: float, help_pp: dict) -> dict[str, int]:
    """{card name: place} in the app's own first-pick order. With no picks made no card's score depends on the rest of the pack,
    so one ranking of all cards orders every pack."""
    from sealed_lab import live_pick as lp

    r = lp.rank_pack_from_rows(sc, rows, [x["name"] for x in rows], [], fmt=fmt, sort=sort, safest_first=False, land_shift_pp=shift, floor_pp=floor, help_pp=help_pp)
    assert not r["unmatched"], r["unmatched"][:5]
    return {c["name"]: c["rank"] for c in r["cards"]}


# ---------------------------------------------------------------- results
def load_part(out: Path, sc: str, results: str, values: str) -> dict:
    """The drafts of one part with the numbers of another, as arrays."""
    import polars as pl

    d = out / "data" / sc
    med = _median_day(out, sc)
    f = pl.read_parquet(d / "first.parquet").join(pl.read_parquet(d / "results.parquet"), on="draft_id").with_columns(_day("draft_time").alias("day"))
    day0 = int(f["day"].min())
    f = f.filter(pl.Series(part_mask(f["day"].to_numpy(), results, med)) & (pl.col("wins") + pl.col("losses") > 0))
    seen = set((out / "numbers" / f"{sc}_{values}_ids.txt").read_text(encoding="utf-8").split("\n"))
    assert not seen & set(f["draft_id"].to_list()), "a draft is in both parts"
    packs = [p.split("|") for p in f["pack"].to_list()]
    names = sorted({n for p in packs for n in p})
    ix = {n: i for i, n in enumerate(names)}
    num = {}
    for r in pl.read_parquet(out / "numbers" / f"{sc}_{values}.parquet").iter_rows(named=True):
        num[r["name"]] = r
        num.setdefault(r["front"], r)
    get = lambda k, miss: np.array([miss if n not in num or num[n][k] is None else float(num[n][k]) for n in names])  # noqa: E731
    skill = f["skill"].cast(pl.Float64, strict=False).to_numpy().astype(float)
    return dict(set=sc, names=names, packs=np.array([[ix[n] for n in p] for p in packs], np.int32), taken=np.array([ix[n] for n in f["pick"].to_list()], np.int32),
                wins=f["wins"].to_numpy().astype(float), games=(f["wins"] + f["losses"]).to_numpy().astype(float), skill=skill,
                player=codes(skill_group(skill), f["games_group"].fill_null("").to_list()), rank=codes(f["rank"].fill_null("").to_list()),
                week=codes((f["day"].to_numpy() - day0) // 7), scores={k: get(k, UNKNOWN) for k in RANKINGS},
                value_pp=get("value_pp", np.nan) + get("land_pp", 0.0), help_pp=get("help_pp", 0.0), unknown=[n for n in names if n not in num])


def analyse(q: dict, boot: int, seed, check: bool = True) -> dict:
    """Gaps of one part: point values and bootstrap draws (points of win rate)."""
    K, P, a = len(q["names"]), q["packs"], q["taken"]
    n, y = q["games"], q["wins"] / q["games"]
    eff, few = effect_of(P, a, K)
    tops = {k: top_card(P, s) for k, s in q["scores"].items()}
    nxt = {k: top_card(P, np.where(few, 2 * UNKNOWN, s)) for k, s in q["scores"].items()}
    tops["drafters"] = nxt["drafters"] = a
    Z, off = design([q["player"], q["rank"], q["week"]], eff[a], K + 3)
    Zb, offb = design([q["week"]], eff[a], K + 3)
    known = ~np.isnan(q["value_pp"][a])
    Zn, offn = design([q["player"], q["rank"], q["week"]], eff[a], 0, np.column_stack([np.nan_to_num(q["value_pp"][a]), q["help_pp"][a]]))
    third = np.digitize(np.nan_to_num(q["skill"], nan=0.5), SKILL_EDGES)
    weight = {}
    if check:
        chance = np.zeros(P.shape)
        for t in range(3):
            m = third == t
            chance[m] = pick_chances(P[m], a[m], K)
        for k in ("score", "value"):
            weight[k] = same_pack_weight(a, tops[k], (chance * (P == tops[k][:, None])).sum(1))      # (two copies in a pack: both count)

    def once(w):
        W = w.sum()
        mean = lambda x: float((w * x).sum() / W)  # noqa: E731
        b = wls(Z, y, w * n)
        c = b[off:] * 100
        o = {f"gap|{k}": mean(c[eff[t]]) for k, t in tops.items()}
        o |= {f"next|{k}": mean(c[eff[t]]) for k, t in nxt.items()}
        cb = wls(Zb, y, w * n)[offb:] * 100
        o |= {f"blind|{k}": mean(cb[eff[tops[k]]]) for k in ("score", "value", "drafters")}
        if check:
            left = n / mean(n) * (y - Z @ b) * 100
            o |= {f"same|{k}": o[f"gap|{k}"] + mean(weight[k] * left) for k in weight}
            o["same|drafters"] = o["gap|drafters"] + mean(left)
        s = wls(Zn, y, w * n * known)[offn:] * 100
        o["slope|value"], o["slope|help"] = float(s[0]), float(s[1])
        for t in range(3):
            m = w * (third == t)
            ct = wls(Z, y, m * n)[off:] * 100
            o |= {f"skill{t}|{k}": float((m * ct[eff[tops[k]]]).sum() / m.sum()) for k in ("score", "value", "drafters")}
        return o, c

    ones = np.ones(len(a))
    point, c = once(ones)
    rng = np.random.default_rng(seed)
    draws = [once(rng.poisson(1.0, len(a)).astype(float))[0] for _ in range(boot)]
    share = {k: np.bincount(t, minlength=K) / len(a) for k, t in tops.items()}
    cards = {k: sorted(((q["names"][i], round(float((share["score"][i] - share[k][i]) * (c[eff[i]] - point["gap|drafters"])), 4), round(float(share["score"][i]), 4),
                         round(float(share[k][i]), 4), round(float(c[eff[i]] - point["gap|drafters"]), 2)) for i in range(K)), key=lambda x: -abs(x[1]))[:8]
             for k in ("drafters", "value")}
    return dict(point=point, draws={k: [round(d[k], 5) for d in draws] for k in point}, n=len(a), games=float(n.sum()), win_rate=float(q["wins"].sum() / n.sum()),
                shared={k: float(few[t].mean()) for k, t in tops.items()}, capped={k: float((w > 0.999 / MIN_CHANCE).mean()) for k, w in weight.items()},
                same={f"{x}|{z}": float((tops[x] == tops[z]).mean()) for x in tops for z in tops if x < z}, cards=cards, unknown=q["unknown"])


def _job(j):
    out, sc, results, values, boot, seed = j
    t0 = time.time()
    r = analyse(load_part(Path(out), sc, results, values), boot, seed)
    print(f"{sc} results {results}, values {values}: {r['n']} drafts, {time.time() - t0:.0f}s", flush=True)
    return f"{sc}_{results}", r


def cmd_run(a) -> None:
    jobs = [(a.out, sc, res, val, a.boot, [1215, i, j]) for i, sc in enumerate(SETS) for j, (res, val) in enumerate((("even", "odd"), ("odd", "even"), ("late", "early")))]
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        res = dict(ex.map(_job, jobs))
    (Path(a.out) / "parts.json").write_text(json.dumps(res), encoding="utf-8")


# ---------------------------------------------------------------- report
def summarise(parts: dict) -> dict:
    """Every number of the report from the per-part results."""
    def both(key, ref=None, kind="gap", use=None):
        """(point, low, high) of `kind|key` minus `kind|ref`, pooled by `use`."""
        use = use or pool
        pt = {p: r["point"][f"{kind}|{key}"] - (r["point"][f"{kind}|{ref}"] if ref else 0.0) for p, r in parts.items()}
        dr = {p: np.array(r["draws"][f"{kind}|{key}"]) - (np.array(r["draws"][f"{kind}|{ref}"]) if ref else 0.0) for p, r in parts.items()}
        return [float(use(pt)), *interval(np.asarray(use(dr)))]

    one = lambda s: (lambda d: pool(d, (s,)))  # noqa: E731
    way = lambda w: (lambda d: sum(d[f"{s}_{w}"] for s in SETS) / len(SETS))  # noqa: E731
    out = dict(comparisons={}, against_drafters={}, score_against={}, slopes={}, slopes_per_set={}, late={})
    for name, ref in (("C1", "drafters"), ("C2", "value")):
        g = both("score", ref)
        blind = both("score", ref, "blind")
        allow = allowance(blind[0], g[0])
        per_set = {s: both("score", ref, use=one(s)) for s in SETS}
        dirs = {w: both("score", ref, use=way(w)) for w in ("even", "odd")}
        same = both("score", ref, "same")
        verdict, lines = decide(g, {k: v[0] for k, v in per_set.items()}, {k: v[0] for k, v in dirs.items()}, allow, same[0])
        out["comparisons"][name] = dict(against=ref, verdict=verdict, lines=lines, gap=g, per_set=per_set, directions=dirs, blind=blind, allowance=allow, same_pack=same,
                                        next_card=both("score", ref, "next"), skill=[both("score", ref, f"skill{t}") for t in range(3)])
    for k in RANKINGS:
        out["against_drafters"][k] = dict(pooled=both(k, "drafters"), per_set={s: both(k, "drafters", use=one(s)) for s in SETS},
                                          shared=float(pool({p: r["shared"][k] for p, r in parts.items()})))
        out["late"][k] = both(k, "drafters", use=way("late"))
        if k != "score":
            out["score_against"][k] = dict(pooled=both("score", k), per_set={s: both("score", k, use=one(s)) for s in SETS}, late=both("score", k, use=way("late")))
    for k in ("value", "help"):
        out["slopes"][k] = both(k, kind="slope")
        out["slopes_per_set"][k] = {s: both(k, kind="slope", use=one(s)) for s in SETS}
    out["shared_drafters"] = float(pool({p: r["shared"]["drafters"] for p, r in parts.items()}))
    out["same"] = {k: float(pool({p: r["same"][k] for p, r in parts.items()})) for k in parts[f"{SETS[0]}_even"]["same"]}
    out["capped"] = {k: float(pool({p: r["capped"][k] for p, r in parts.items()})) for k in ("score", "value")}
    out["drafts"] = {p: r["n"] for p, r in parts.items()}
    out["win_rate"] = {p: r["win_rate"] for p, r in parts.items()}
    out["cards"] = {p: r["cards"] for p, r in parts.items()}
    out["unknown"] = {p: r["unknown"] for p, r in parts.items()}
    return out


NAMES = dict(score="Score", value="Value", drawn="Win rate when drawn", position="Average pick position", deq="DEq base", drafters="the drafters")


def markdown(s: dict) -> str:
    f = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"  # noqa: E731
    ok = lambda b: "yes" if b else "no"  # noqa: E731
    n = sum(v for k, v in s["drafts"].items() if not k.endswith("late"))
    md = ["# Numbers: Live pick's first pick against real drafts", "",
          f"{n:,} real Premier Drafts. Gaps in points of match win rate; 97.5% intervals, bootstrap over drafts. Made by `scripts/real_first_picks.py report`.", ""]
    for name, c in s["comparisons"].items():
        md += [f"## {name}: Score against {NAMES[c['against']]}: {c['verdict']}", "", "| line | needs | result | met |", "|---|---|---|---|",
               f"| 1 gain | low > 0 | {f(c['gap'])} | {ok(c['lines']['gain'])} |",
               f"| 2 consistent | > 0 in >= 4 of 5 sets | {sum(v[0] > 0 for v in c['per_set'].values())} of 5 | {ok(c['lines']['consistent'])} |",
               f"| 3 confirmed | > 0 both ways | results of even days {f(c['directions']['even'])}, odd days {f(c['directions']['odd'])} | {ok(c['lines']['confirmed'])} |",
               f"| 4 beyond hidden skill | low > allowance | allowance {c['allowance']:.2f} (gap without skill groups {f(c['blind'])}) | {ok(c['lines']['beyond_skill'])} |",
               f"| 5 same packs agree | > 0 | {f(c['same_pack'])} | {ok(c['lines']['same_packs'])} |", "",
               "| set | gap |", "|---|---:|", *[f"| {k} | {f(v)} |" for k, v in c["per_set"].items()], "",
               "By player's win rate: " + ", ".join(f"{t} {f(v)}" for t, v in zip(("below 52%", "52 to 58%", "above"), c["skill"])) + ".", "",
               f"With the next card in place of cards hardly anyone first-picks: {f(c['next_card'])}.", ""]
    md += ["## Every ranking against the drafters", "", "| ranking | pooled | " + " | ".join(SETS) + " | same card as the drafter | choice hardly anyone makes | values of the first half, later results |",
           "|---|---:|" + "---:|" * (len(SETS) + 3)]
    agree = lambda x, z: s["same"]["|".join(sorted((x, z)))]  # noqa: E731
    for k, v in s["against_drafters"].items():
        md.append(f"| {NAMES[k]} | {f(v['pooled'])} | " + " | ".join(f"{x[0]:+.2f}" for x in v["per_set"].values()) + f" | {agree(k, 'drafters'):.0%} | {v['shared']:.1%} | {f(s['late'][k])} |")
    md += ["", f"Drafters took a card hardly anyone first-picks in {s['shared_drafters']:.1%} of drafts. Weights at the cap in the same-pack check: "
           f"Score {s['capped']['score']:.1%}, Value {s['capped']['value']:.1%} of drafts.", "",
           "| Score against | pooled | " + " | ".join(SETS) + " | same first card | values of the first half, later results |", "|---|---:|" + "---:|" * (len(SETS) + 2),
           *[f"| {NAMES[k]} | {f(v['pooled'])} | " + " | ".join(f"{x[0]:+.2f}" for x in v["per_set"].values()) + f" | {agree('score', k):.0%} | {f(v['late'])} |"
             for k, v in s["score_against"].items()], "",
           "## Do the numbers carry over?", "", "Points of win rate per point of the first-picked card's number, both at once, numbers from the other part.", "",
           "| | pooled | " + " | ".join(SETS) + " |", "|---|---:|" + "---:|" * len(SETS),
           *[f"| one point of {k} | {f(s['slopes'][k])} | " + " | ".join(f"{v[0]:+.2f}" for v in s["slopes_per_set"][k].values()) + " |" for k in ("value", "help")], ""]
    md += ["## Cards behind the gaps", "", "Part of the gap = (share Score takes it - share the other takes it) x (its effect - average first pick).", ""]
    for ref in ("drafters", "value"):
        md += [f"Score against {NAMES[ref]}:", "", "| set, results of | card | part of the gap | Score takes | other takes | effect |", "|---|---|---:|---:|---:|---:|"]
        for p, c in s["cards"].items():
            if not p.endswith("late"):
                md += [f"| {p.replace('_', ', ')} days | {x[0]} | {x[1]:+.2f} | {x[2]:.1%} | {x[3]:.1%} | {x[4]:+.1f} |" for x in c[ref][:3]]
        md.append("")
    return "\n".join(md)


def cmd_report(a) -> None:
    s = summarise(json.loads((Path(a.out) / "parts.json").read_text(encoding="utf-8")))
    (Path(a.out) / "result.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    (Path(a.out) / "NUMBERS.md").write_text(markdown(s), encoding="utf-8")
    print(markdown(s))


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("extract")
    for x in ("set", "file", "out"):
        s.add_argument(x)
    s = sub.add_parser("fit")
    s.add_argument("set")
    s.add_argument("part", choices=("even", "odd", "early"))
    s.add_argument("src")
    s.add_argument("out")
    s.add_argument("--jobs", type=int, default=None)
    s = sub.add_parser("run")
    s.add_argument("out")
    s.add_argument("--boot", type=int, default=2000)
    s.add_argument("--jobs", type=int, default=10)
    s = sub.add_parser("report")
    s.add_argument("out")
    a = ap.parse_args()
    {"extract": cmd_extract, "fit": cmd_fit, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
