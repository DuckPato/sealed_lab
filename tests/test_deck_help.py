"""Tests for Task Y: per-card mana and curve help (`sealed_lab/deck_help.py`), Live pick & My Events integration."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sealed_lab import api, bundled, config, deck_help, live_pick, written_report  # noqa: E402
from sealed_lab.ingest import registry  # noqa: E402
from sealed_lab.model import artifact, manasim, structure  # noqa: E402
from sealed_lab.types import Cancelled, SetBusy  # noqa: E402


# ---------------------------------------------------------------------------------------------
# Tiny genuine SetModel + synthetic 40-card corpus builder (fast, self-contained, zero network)
# ---------------------------------------------------------------------------------------------

def _make_tiny_set(
    home: Path,
    sc: str = "HLP",
    *,
    formats: tuple[str, ...] = ("bo1", "bo3"),
    built_at: str = "2026-12-15T10:00:00+00:00",
    cast_applied: bool = True,
    n_wu_decks: int = 12,
    n_rg_splash_decks: int = 4,
    n_bad_size_decks: int = 3,
    provisional: bool = False,
) -> Path:
    """Create a minimal complete SetModel + corpus under `home` for deterministic deck_help unit tests."""
    old = os.environ.get("SEALED_LAB_HOME")
    os.environ["SEALED_LAB_HOME"] = str(home)
    try:
        rows = [
            # 0..4: basic lands
            dict(card_id=0, name="Plains", colors="", types="Basic Land — Plains", is_land=True, is_basic=True, is_creature=False, mana_value=0.0,
                 pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False, produces="W", rarity="common", oracle_text="", beta=0.0),
            dict(card_id=1, name="Island", colors="", types="Basic Land — Island", is_land=True, is_basic=True, is_creature=False, mana_value=0.0,
                 pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False, produces="U", rarity="common", oracle_text="", beta=0.0),
            dict(card_id=2, name="Swamp", colors="", types="Basic Land — Swamp", is_land=True, is_basic=True, is_creature=False, mana_value=0.0,
                 pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False, produces="B", rarity="common", oracle_text="", beta=0.0),
            dict(card_id=3, name="Mountain", colors="", types="Basic Land — Mountain", is_land=True, is_basic=True, is_creature=False, mana_value=0.0,
                 pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False, produces="R", rarity="common", oracle_text="", beta=0.0),
            dict(card_id=4, name="Forest", colors="", types="Basic Land — Forest", is_land=True, is_basic=True, is_creature=False, mana_value=0.0,
                 pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False, produces="G", rarity="common", oracle_text="", beta=0.0),
            # 5: cheap white creature (curve & creature helper)
            dict(card_id=5, name="Dawn Squire", colors="W", types="Creature — Human", is_land=False, is_basic=False, is_creature=True, mana_value=2.0,
                 pip_W=1, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False, produces="", rarity="common", oracle_text="", beta=0.04),
            # 6: expensive double-blue noncreature
            dict(card_id=6, name="Deep Riddle", colors="U", types="Sorcery", is_land=False, is_basic=False, is_creature=False, mana_value=5.0,
                 pip_W=0, pip_U=2, pip_B=0, pip_R=0, pip_G=0, hybrid=False, produces="", rarity="uncommon", oracle_text="", beta=0.02),
            # 7: white-blue mid creature
            dict(card_id=7, name="Sky Guard", colors="WU", types="Creature — Bird", is_land=False, is_basic=False, is_creature=True, mana_value=3.0,
                 pip_W=1, pip_U=1, pip_B=0, pip_R=0, pip_G=0, hybrid=False, produces="", rarity="uncommon", oracle_text="", beta=0.08),
            # 8: green mana dork (mana source!)
            dict(card_id=8, name="Leaf Tender", colors="G", types="Creature — Elf Druid", is_land=False, is_basic=False, is_creature=True, mana_value=2.0,
                 pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=1, hybrid=False, produces="WUBRG", rarity="common",
                 oracle_text="{T}: Add one mana of any color.", beta=-0.02),
            # 9: red filler spell
            dict(card_id=9, name="Spark Bolt", colors="R", types="Instant", is_land=False, is_basic=False, is_creature=False, mana_value=2.0,
                 pip_W=0, pip_U=0, pip_B=0, pip_R=1, pip_G=0, hybrid=False, produces="", rarity="common", oracle_text="", beta=0.05),
            # 10: WU dual nonbasic land
            dict(card_id=10, name="Cloud Haven", colors="", types="Land", is_land=True, is_basic=False, is_creature=False, mana_value=0.0,
                 pip_W=0, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False, produces="WU", rarity="common", oracle_text="", beta=0.03),
            # 11: unplayed card (0 eligible decks)
            dict(card_id=11, name="Ghost Relic", colors="B", types="Artifact", is_land=False, is_basic=False, is_creature=False, mana_value=4.0,
                 pip_W=0, pip_U=0, pip_B=1, pip_R=0, pip_G=0, hybrid=False, produces="", rarity="rare", oracle_text="", beta=0.01),
            # 12: splashed-only white card (only ever appears in RG decks -> must have n=0, help=0!)
            dict(card_id=12, name="Splash Angel", colors="W", types="Creature — Angel", is_land=False, is_basic=False, is_creature=True, mana_value=4.0,
                 pip_W=1, pip_U=0, pip_B=0, pip_R=0, pip_G=0, hybrid=False, produces="", rarity="rare", oracle_text="", beta=0.06),
        ]
        n = len(rows)
        base_beta = np.array([r.pop("beta") for r in rows], dtype=float)
        df = pl.DataFrame(rows)
        for j, fmt in enumerate(formats):
            scale = 1.0 + 0.1 * j
            df = df.with_columns([
                pl.Series(f"beta_{fmt}", base_beta * scale),
                pl.Series(f"se_{fmt}", np.full(n, 0.01)),
                pl.Series(f"exposure_{fmt}", np.full(n, 4000.0)),
                pl.Series(f"low_data_{fmt}", np.zeros(n, dtype=bool)),
            ])

        fnames = list(structure.STRUCT_NAMES) + list(manasim.STAT_NAMES)
        if cast_applied:
            fnames.append("cast_dead")
        k = len(fnames)
        mu = np.zeros(k, dtype=float)
        sd = np.ones(k, dtype=float)
        # Non-trivial structure + mana + castability weights so swaps have real non-zero help.
        theta_base = np.zeros(k, dtype=float)
        theta_base[0] = 0.04   # creature / structure term
        theta_base[1] = -0.02
        theta_base[structure.N_STRUCT + 0] = -0.50   # p_screw
        theta_base[structure.N_STRUCT + 2] = -0.80   # p_color_screw
        theta_base[structure.N_STRUCT + 3] = 0.25    # mana_spent
        if cast_applied:
            theta_base[-1] = -0.60                   # cast_dead

        draws: dict[str, dict[str, np.ndarray]] = {}
        ref: dict[str, np.ndarray] = {}
        for j, fmt in enumerate(formats):
            b = np.tile((base_beta * (1.0 + 0.1 * j))[None, :], (3, 1))
            t = np.tile((theta_base * (1.0 + 0.05 * j))[None, :], (3, 1))
            draws[fmt] = dict(beta=b, theta=t, ref=np.array([0.55, 0.55, 0.55]))
            ref[fmt] = np.linspace(-0.5, 0.5, 50)

        meta = dict(
            set_code=sc,
            built_at=built_at,
            formats=list(formats),
            feature_names=fnames,
            phi_mean=mu.tolist(),
            phi_sd=sd.tolist(),
            manasim=dict(version=1),
            castability=dict(applied=cast_applied, n_trials=200),
            built_corpus_at="2026-12-15T09:00:00+00:00",
        )
        if provisional:
            meta["provisional"] = dict(source="PremierDraft", n_picks=5000)

        artifact.save_artifact(sc, meta, df, draws, ref, "<html></html>", {})

        if not provisional:
            cdir = config.corpus_dir(sc)
            cdir.mkdir(parents=True, exist_ok=True)
            df.write_parquet(cdir / "cards.parquet")
            games_rows: list[dict] = []
            dc_rows: list[dict] = []
            dk = 1
            # 40-card WU decks containing Dawn Squire (5), Deep Riddle (6), Sky Guard (7), Cloud Haven (10), basics (0, 1)
            for idx in range(n_wu_decks):
                tstr = f"2026-12-{(idx % 10) + 1:02d} 12:00:00"
                games_rows.append(dict(deck_key=dk, draft_time=tstr, main_colors="WU", fmt="bo1"))
                deck = {0: 8, 1: 8, 10: 1, 5: 10, 6: 6, 7: 7}  # sum = 40
                for cid, cnt in deck.items():
                    dc_rows.append(dict(deck_key=dk, card_id=cid, n=cnt))
                dk += 1
            # 40-card RG decks containing Leaf Tender (8), Spark Bolt (9), basics (3, 4), PLUS splashed Splash Angel (12) and Sky Guard (7)
            for idx in range(n_rg_splash_decks):
                tstr = f"2026-12-{(idx % 5) + 1:02d} 12:00:00"
                games_rows.append(dict(deck_key=dk, draft_time=tstr, main_colors="RG", fmt="bo1"))
                deck = {3: 8, 4: 9, 8: 8, 9: 13, 12: 1, 7: 1}  # sum = 40; card 12 (W) and card 7 (WU) are splashes!
                for cid, cnt in deck.items():
                    dc_rows.append(dict(deck_key=dk, card_id=cid, n=cnt))
                dk += 1
            # Non-40-card decks (41 cards) containing Ghost Relic (11) -> must be excluded by 40-card filter!
            for idx in range(n_bad_size_decks):
                games_rows.append(dict(deck_key=dk, draft_time="2026-12-01 12:00:00", main_colors="WB", fmt="bo1"))
                deck = {0: 9, 2: 9, 5: 12, 11: 11}  # sum = 41 != 40
                for cid, cnt in deck.items():
                    dc_rows.append(dict(deck_key=dk, card_id=cid, n=cnt))
                dk += 1

            pl.DataFrame(games_rows).write_parquet(cdir / "games.parquet")
            pl.DataFrame(dc_rows).write_parquet(cdir / "deck_cards.parquet")
            (cdir / "manifest.json").write_text(
                json.dumps(dict(set=sc, built_at="2026-12-15T09:00:00+00:00", files=[])),
                encoding="utf-8",
            )
        return config.set_dir(sc)
    finally:
        if old is None:
            os.environ.pop("SEALED_LAB_HOME", None)
        else:
            os.environ["SEALED_LAB_HOME"] = old


def _reference_cmd_help(model: artifact.SetModel, corpus_dir: Path, fmt: str, before: str | None = None) -> dict[int, dict]:
    """Direct single-process reference matching `scripts/deck_help_sim.py::cmd_help` verbatim (for unit parity)."""
    g = pl.read_parquet(corpus_dir / "games.parquet", columns=["deck_key", "draft_time", "main_colors"])
    if before is not None:
        g = g.filter(pl.col("draft_time").cast(pl.Utf8).str.slice(0, 19) < before)
    g = g.group_by("deck_key").agg(pl.col("main_colors").first())
    mains = dict(g.iter_rows())
    dc = pl.read_parquet(corpus_dir / "deck_cards.parquet").filter(pl.col("n") > 0).join(g.select("deck_key"), on="deck_key", how="semi")
    size = dc.group_by("deck_key").agg(pl.col("n").sum().alias("t")).filter(pl.col("t") == 40)
    dc = dc.join(size.select("deck_key"), on="deck_key", how="semi")
    cards = model.cards.select("card_id", "colors", "is_land", "is_basic").sort("card_id").to_dicts()
    land = {int(c["card_id"]): bool(c["is_land"]) for c in cards}
    basic = {int(c["card_id"]): bool(c["is_basic"]) for c in cards}
    by_card = {
        int(k[0]): sorted(v["deck_key"].to_list())
        for k, v in dc.select("card_id", "deck_key").partition_by("card_id", as_dict=True).items()
    }
    rng = np.random.default_rng(deck_help.SEED)
    pick: dict[int, list] = {}
    for c in cards:
        i = int(c["card_id"])
        if basic[i]:
            continue
        need = {x for x in str(c["colors"] or "") if x in "WUBRG"}
        ks = [k for k in by_card.get(i, []) if need <= set(mains[k] or "")]
        pick[i] = [ks[j] for j in rng.permutation(len(ks))[: deck_help.N_DECKS]]
    used = {k for v in pick.values() for k in v}
    decks: dict = {}
    for k, i, n in (
        dc.filter(pl.col("deck_key").is_in(list(used)))
        .sort("deck_key", "card_id")
        .select("deck_key", "card_id", "n")
        .iter_rows()
    ):
        decks.setdefault(k, {})[int(i)] = int(n)
    beta = model.card_beta(fmt).astype(float)
    full: dict = {}
    out: dict[int, dict] = {}
    for c in cards:
        i = int(c["card_id"])
        if i not in pick:
            continue
        vals: list[float] = []
        for k in pick[i]:
            d = decks[k]
            if k not in full:
                full[k] = model.logit(d, fmt)
            lg = lambda x, k=k, d=d: full[k] if x is d else model.logit(x, fmt)  # noqa: E731
            pool = [x for x in d if basic[x]] if land[i] else [x for x in d if not land[x] and x != i]
            if not pool:
                continue
            p = np.array([d[x] for x in pool], float)
            o = rng.choice(pool, deck_help.N_SWAPS, p=p / p.sum())
            vals.append(sum(deck_help.swap_help(lg, beta, d, i, int(x)) for x in o) / deck_help.N_SWAPS)
        out[i] = {"help": deck_help.shrink(vals), "n": len(vals)}
    return out


# ---------------------------------------------------------------------------------------------
# Y1 / Y5 Unit tests: arithmetic, exclusions, shrinkage, parity, stamps, cancel, provisional, bundle
# ---------------------------------------------------------------------------------------------

def test_swap_help_and_shrink_arithmetic():
    beta = np.array([0.0, 0.10, 0.04, 0.02])

    # Deck score = sum(beta_i * n_i) + bonus(+0.05 whenever card 1 is in deck)
    def logit(d: dict[int, int]) -> float:
        return sum(beta[c] * n for c, n in d.items()) + (0.05 if d.get(1, 0) > 0 else 0.0)

    deck = {0: 17, 1: 1, 2: 22}
    # Replacing card 1 with card 2 drops whole logit by (0.10 - 0.04) + 0.05, minus beta diff (0.10 - 0.04) = +0.05 logit
    h = deck_help.swap_help(logit, beta, deck, 1, 2)
    assert h == pytest.approx(deck_help.PP * 0.05)

    # Shrinkage: mean * n / (n + 20); empty = 0.0
    assert deck_help.shrink([]) == 0.0
    assert deck_help.shrink([2.0] * 20) == pytest.approx(1.0)
    assert deck_help.shrink([3.0] * 60) == pytest.approx(3.0 * 60.0 / 80.0)


@pytest.mark.parametrize("cast_applied", [False, True])
def test_compute_matches_reference_exclusions_and_before_filter(tmp_path, monkeypatch, cast_applied):
    home = tmp_path / "home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    _make_tiny_set(home, "HLP", cast_applied=cast_applied)
    model = artifact.SetModel.load("HLP")
    cdir = config.corpus_dir("HLP")

    got_1 = deck_help.compute(model, cdir, "bo1", n_jobs=1)
    ref_1 = _reference_cmd_help(model, cdir, "bo1")
    assert set(got_1) == set(ref_1)
    for cid in ref_1:
        assert got_1[cid]["n"] == ref_1[cid]["n"]
        assert got_1[cid]["help"] == pytest.approx(ref_1[cid]["help"], abs=1e-12)

    # Splashed-only card (12: Splash Angel, W played only in RG decks) -> excluded completely!
    assert got_1[12] == {"help": 0.0, "n": 0}
    # Card 11 (Ghost Relic) only appeared in 41-card decks -> excluded by 40-card filter -> n=0, help=0
    assert got_1[11] == {"help": 0.0, "n": 0}
    # Card 7 (Sky Guard, WU) played in 12 WU decks + 4 RG splash decks -> only the 12 WU decks count!
    assert got_1[7]["n"] == 12
    # Nonbasic land (10: Cloud Haven, colorless) played in all 12 WU decks -> swapped vs basics
    assert got_1[10]["n"] == 12
    # Mana dork (8: Leaf Tender, G) played in 4 RG decks -> exact shrinkage n=4
    assert got_1[8]["n"] == 4

    # `before` cut excludes decks on/after the cut date
    cut = "2026-12-05 00:00:00"
    got_cut = deck_help.compute(model, cdir, "bo1", before=cut, n_jobs=1)
    ref_cut = _reference_cmd_help(model, cdir, "bo1", before=cut)
    assert got_cut[5]["n"] < got_1[5]["n"]
    for cid in ref_cut:
        assert got_cut[cid]["n"] == ref_cut[cid]["n"]
        assert got_cut[cid]["help"] == pytest.approx(ref_cut[cid]["help"], abs=1e-12)

    # Multiprocess path gives identical numbers
    got_mp = deck_help.compute(model, cdir, "bo1", n_jobs=2)
    for cid in ref_1:
        assert got_mp[cid]["n"] == ref_1[cid]["n"]
        assert got_mp[cid]["help"] == pytest.approx(ref_1[cid]["help"], abs=1e-12)


def test_stamp_invalidation_and_cancel_and_calc_lock(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    deck_help.forget()
    _make_tiny_set(home, "STP", formats=("bo1", "bo3"))

    assert deck_help.needs_compute("STP") is True
    assert deck_help.read_cached("STP", "bo1") is None

    # Cancelled before starting raises Cancelled and leaves no file behind
    ev = threading.Event()
    ev.set()
    with pytest.raises(Cancelled):
        deck_help.ensure_deck_help("STP", n_jobs=1, cancel=ev)
    assert not (config.model_dir("STP") / deck_help.HELP_FILE).exists()

    # While calc_lock is held, api.ensure_deck_help refuses with SetBusy
    with registry.calc_lock("STP"):
        with pytest.raises(SetBusy):
            api.ensure_deck_help("STP", n_jobs=1)

    # Compute normally and persist parquet + portable stamp (zero local paths in stamp!)
    seen_prog: list[tuple[float, str]] = []
    df = deck_help.ensure_deck_help("STP", n_jobs=1, progress=lambda f, m: seen_prog.append((f, m)))
    assert df is not None and seen_prog
    assert (config.model_dir("STP") / deck_help.HELP_FILE).exists()
    stamp_text = (config.model_dir("STP") / deck_help.STAMP_FILE).read_text(encoding="utf-8")
    assert str(home) not in stamp_text
    assert deck_help.needs_compute("STP") is False
    cached = deck_help.read_cached("STP", "bo1")
    assert cached is not None and 5 in cached

    # Stamp goes stale when model built_at changes
    meta_p = config.model_dir("STP") / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["built_at"] = "2026-12-16T00:00:00+00:00"
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    deck_help.forget("STP")
    assert deck_help.read_cached("STP", "bo1") is None
    assert deck_help.needs_compute("STP") is True

    # Restore built_at -> valid again; change constant in stamp -> stale
    meta["built_at"] = "2026-12-15T10:00:00+00:00"
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    deck_help.forget("STP")
    assert deck_help.read_cached("STP", "bo1") is not None

    st_p = config.model_dir("STP") / deck_help.STAMP_FILE
    st = json.loads(st_p.read_text(encoding="utf-8"))
    st["constants"][-2] = 9999
    st_p.write_text(json.dumps(st), encoding="utf-8")
    deck_help.forget("STP")
    assert deck_help.read_cached("STP", "bo1") is None
    assert deck_help.needs_compute("STP") is True


def test_provisional_and_ready_made_sets_without_corpus(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    deck_help.forget()

    # Provisional set: no file written, needs_compute False, deck_help_pending False, help 0
    _make_tiny_set(home, "PRV", formats=("bo1",), provisional=True)
    assert deck_help.needs_compute("PRV") is False
    assert deck_help.ensure_deck_help("PRV", n_jobs=1) is None
    assert not (config.model_dir("PRV") / deck_help.HELP_FILE).exists()
    res_p = live_pick.rank_pack("PRV", ["Dawn Squire", "Deep Riddle"], fmt="bo1", sort="color_penalty")
    assert res_p["deck_help_pending"] is False
    assert all(c["help_pp"] == 0.0 for c in res_p["cards"])

    # Ready-made set without corpus and without deck_help file: needs_compute False, help 0, no pending message
    _make_tiny_set(home, "RDY", formats=("bo1",))
    for p in (config.corpus_dir("RDY") / "games.parquet", config.corpus_dir("RDY") / "deck_cards.parquet"):
        p.unlink()
    assert deck_help.needs_compute("RDY") is False
    assert deck_help.ensure_deck_help("RDY", n_jobs=1) is None
    res_r = live_pick.rank_pack("RDY", ["Dawn Squire", "Deep Riddle"], fmt="bo1", sort="color_penalty")
    assert res_r["deck_help_pending"] is False
    assert all(c["help_pp"] == 0.0 for c in res_r["cards"])


def test_bundle_carries_and_replaces_deck_help_without_touching_owner_home(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "tools"))
    import bundle_sets  # noqa: E402

    owner = tmp_path / "owner"
    _make_tiny_set(owner, "BND", formats=("bo1",))
    # Add required minimal registry + remaining corpus tables + manifest/meta alignment + written report + report cache
    sd = owner / "sets" / "BND"
    for tbl in ("decks", "builds", "hands", "pools", "pool_audit"):
        pl.DataFrame({"table": [tbl], "set": ["BND"]}).write_parquet(sd / "corpus" / f"{tbl}.parquet")
    (sd / "registry.json").write_text(
        json.dumps(dict(version=1, files=[dict(path="g.csv.gz", kind="game", set_code="BND", event="Sealed", fmt="bo1", size=1, fingerprint="fp_bnd", mtime=1.0)])),
        encoding="utf-8",
    )
    meta_bnd = json.loads((sd / "model" / "meta.json").read_text(encoding="utf-8"))
    meta_bnd["source_files"] = ["game:fp_bnd"]
    (sd / "model" / "meta.json").write_text(json.dumps(meta_bnd), encoding="utf-8")
    (sd / "corpus" / "manifest.json").write_text(
        json.dumps(dict(
            set="BND",
            built_at="2026-12-15T09:00:00+00:00",
            files=[dict(path="g.csv.gz", fingerprint="fp_bnd", kind="game", event="Sealed", fmt="bo1", rows=12)],
            audit=dict(n_games_by_fmt=dict(bo1=12)),
        )),
        encoding="utf-8",
    )
    (sd / "cache").mkdir(parents=True, exist_ok=True)
    stamp = "2026-12-15T10:00:00+00:00|v8"
    (sd / "cache" / "report_bo1.json").write_text(json.dumps(dict(stamp=stamp, set_code="BND", fmt="bo1")), encoding="utf-8")
    (owner / "scryfall_sets.json").write_text(json.dumps(dict(fetched_at=time.time(), sets={"BND": "2026-12-01"})), encoding="utf-8")
    rep_md = tmp_path / "BND.md"
    rep_facts = tmp_path / "BND.facts.json"
    rep_md.write_text("Plain test report.\n", encoding="utf-8")
    rep_facts.write_text(json.dumps(dict(set="BND", stamps=dict(bo1=stamp))), encoding="utf-8")
    monkeypatch.setenv("SEALED_LAB_HOME", str(owner))
    written_report.install("BND", rep_md, rep_facts)

    # Stub unrelated bundle precomputations that require full deck_search / pools schemas; deck_help runs for real!
    from sealed_lab import archetype_wins, best_decks, deck_search, deck_speed, mulligan_summary, play_rates, splash_economics
    monkeypatch.setattr(best_decks, "ensure", lambda *a, **k: False)
    monkeypatch.setattr(deck_speed, "ensure", lambda *a, **k: False)
    monkeypatch.setattr(deck_search, "model_scores", lambda *a, **k: None)
    monkeypatch.setattr(play_rates, "play_rates_df", lambda *a, **k: None)
    monkeypatch.setattr(mulligan_summary, "mulligan_summary", lambda *a, **k: {"available": False})
    monkeypatch.setattr(splash_economics, "splash_economics", lambda *a, **k: {"available": False})
    monkeypatch.setattr(archetype_wins, "archetype_wins", lambda *a, **k: {"available": False})

    # Owner home has NO deck_help.parquet before bundling
    assert not (sd / "model" / deck_help.HELP_FILE).exists()
    out_bundle = tmp_path / "bundle_out"
    bundle_sets.build(out_bundle, ["BND"], 5, False)

    # Bundle carries deck_help.parquet + stamp, and owner home was NOT modified!
    assert (out_bundle / "BND" / "model" / deck_help.HELP_FILE).exists()
    assert (out_bundle / "BND" / "model" / deck_help.STAMP_FILE).exists()
    assert not (sd / "model" / deck_help.HELP_FILE).exists()

    # Install into a fresh user home that has NO corpus -> ready-made set reads bundled deck_help!
    user_home = tmp_path / "user_home"
    app_dir = tmp_path / "app"
    (app_dir / "bundled_sets").parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copytree(out_bundle, app_dir / "bundled_sets")
    monkeypatch.setenv("SEALED_LAB_HOME", str(user_home))
    deck_help.forget()
    res_inst = bundled.install_bundled(app_dir)
    assert "BND" in res_inst["installed"]
    # Remove corpus tables from user home to simulate ready-made set without corpus
    for f in ("games.parquet", "deck_cards.parquet"):
        (user_home / "sets" / "BND" / "corpus" / f).unlink(missing_ok=True)
    assert deck_help.needs_compute("BND") is False
    got_help = deck_help.read_cached("BND", "bo1")
    assert got_help is not None and 5 in got_help

    # Downloading a newer ready-made bundle replaces an old deck_help.parquet even with the same built_at!
    old_df = pl.read_parquet(user_home / "sets" / "BND" / "model" / deck_help.HELP_FILE)
    fake_old = old_df.with_columns(pl.lit(9.99).alias("help_bo1"))
    fake_old.write_parquet(user_home / "sets" / "BND" / "model" / deck_help.HELP_FILE)
    deck_help.forget("BND")
    assert deck_help.read_cached("BND", "bo1")[5] == pytest.approx(9.99)

    app_dir2 = tmp_path / "app2"
    shutil.copytree(out_bundle, app_dir2 / "bundled_sets")
    res_inst2 = bundled.install_bundled(app_dir2)
    assert "BND" in res_inst2["installed"]
    assert deck_help.read_cached("BND", "bo1")[5] != pytest.approx(9.99)


def test_precompute_analysis_failure_does_not_fail_calculation(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    _make_tiny_set(home, "ERR", formats=("bo1",))

    def boom(*_a, **_kw):
        raise RuntimeError("simulated deck_help failure")

    monkeypatch.setattr(deck_help, "ensure_deck_help", boom)
    # Must complete without raising even though deck_help raised!
    api._precompute_analysis("ERR", n_jobs=1)


# ---------------------------------------------------------------------------------------------
# Y3 / Y5 Order tests: score, top colors, lands, unvalued cards, rank_note, missing file, pick_review
# ---------------------------------------------------------------------------------------------

def _card_row(cid: int, name: str, colors: str, value_pp: float | None, *, land: bool = False, produces: str = ""):
    return dict(
        card_id=cid,
        name=name,
        colors=colors,
        mana_value=2.0,
        rarity="common",
        is_land=land,
        is_basic=False,
        produces=produces,
        produces_colors=produces,
        beta=None if value_pp is None else value_pp / live_pick.PP_SCALE,
        se=0.01,
        exposure=5000.0,
    )


def test_help_moves_card_up_only_in_color_penalty_and_keeps_top_colors_plain():
    rows = [
        _card_row(1, "Mana Elf", "G", -0.63),
        _card_row(2, "Plain Bear", "G", -0.20),
        _card_row(3, "Blue Flyer", "U", 0.50),
        _card_row(4, "Red Burn", "R", 0.40),
        _card_row(5, "Dual GU", "", 0.80, land=True, produces="GU"),
        _card_row(6, "No Value", "G", None),
        _card_row(7, "Tiny Help", "G", 0.10),
        _card_row(8, "Hurts Curve", "G", 0.30),
    ]
    help_map = {
        1: 0.61,    # -0.63 + 0.61 = -0.02 (beats Plain Bear -0.20!)
        2: 0.0,
        3: 0.0,
        4: 5.0,     # huge help on Red Burn must NOT make Red one of top colors!
        5: 0.35,    # nonbasic land: gets BOTH help (+0.35) and land_shift (-0.50) -> 0.80 + 0.35 - 0.50 = 0.65
        6: 9.0,     # unvalued card stays unranked regardless of help!
        7: 0.004,   # rounds to 0.00 -> omitted from rank_note
        8: -0.23,   # negative help -> "hurts mana and curve -0.23"
    }

    # 1) Help moves Mana Elf above Plain Bear in color_penalty, while plain value_pp stays -0.63
    r_cp = live_pick.rank_pack_from_rows("TST", rows, ["Mana Elf", "Plain Bear"], [], sort="color_penalty", help_pp=help_map)
    assert [c["name"] for c in r_cp["cards"]] == ["Mana Elf", "Plain Bear"]
    elf = r_cp["cards"][0]
    assert elf["value_pp"] == pytest.approx(-0.63)
    assert elf["help_pp"] == pytest.approx(0.61)
    assert elf["rank_value_pp"] == pytest.approx(-0.02)
    assert elf["rank_note"] == "Value -0.63, helps mana and curve +0.61 = score -0.02."

    # 2) "value" and "color_fit" orders ignore help completely
    for other_sort in ("value", "color_fit"):
        r_other = live_pick.rank_pack_from_rows("TST", rows, ["Mana Elf", "Plain Bear"], [], sort=other_sort, help_pp=help_map)
        assert [c["name"] for c in r_other["cards"]] == ["Plain Bear", "Mana Elf"]
        assert r_other["cards"][1]["value_pp"] == pytest.approx(-0.63)

    # 3) Two colors are read from plain values only (Red Burn's +5.0 help must NOT pull top_colors to R!)
    taken = ["Blue Flyer", "Plain Bear", "Plain Bear", "Red Burn"]
    r_no_h = live_pick.rank_pack_from_rows("TST", rows, ["Mana Elf"], taken, sort="color_penalty", help_pp=None, floor_pp=-2.0)
    r_with_h = live_pick.rank_pack_from_rows("TST", rows, ["Mana Elf"], taken, sort="color_penalty", help_pp=help_map, floor_pp=-2.0)
    assert r_with_h["pool_summary"]["top_colors"] == r_no_h["pool_summary"]["top_colors"]

    # 4) Land gets both help and land shift; unvalued stays last; 0.004 omitted; negative says "hurts mana and curve"
    r_all = live_pick.rank_pack_from_rows(
        "TST",
        rows,
        ["Dual GU", "No Value", "Tiny Help", "Hurts Curve"],
        [],
        sort="color_penalty",
        land_shift_pp=-0.50,
        help_pp=help_map,
    )
    by = {c["name"]: c for c in r_all["cards"]}
    assert r_all["cards"][-1]["name"] == "No Value"
    assert by["No Value"]["value_pp"] is None
    assert by["No Value"].get("rank_value_pp") is None
    assert by["Dual GU"]["rank_value_pp"] == pytest.approx(0.65)
    assert "helps mana and curve +0.35" in by["Dual GU"]["rank_note"]
    assert "land -0.50" in by["Dual GU"]["rank_note"]
    assert "mana and curve" not in by["Tiny Help"]["rank_note"]
    assert by["Tiny Help"]["rank_note"] == "Value +0.10 = score +0.10."
    assert by["Hurts Curve"]["rank_note"] == "Value +0.30, hurts mana and curve -0.23 = score +0.07."


def test_missing_file_gives_exact_todays_order_and_pick_review_uses_help(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))
    deck_help.forget()
    _make_tiny_set(home, "ORD", formats=("bo1",))

    pack = ["Dawn Squire", "Deep Riddle", "Sky Guard", "Cloud Haven"]
    # Before deck_help.parquet exists: exact today's order (help=0) and deck_help_pending=True
    r_missing = live_pick.rank_pack("ORD", pack, [], fmt="bo1", sort="color_penalty")
    assert r_missing["deck_help_pending"] is True
    assert all(c["help_pp"] == 0.0 for c in r_missing["cards"])

    # Compute deck_help and verify pick_review follows default order with help
    df = deck_help.ensure_deck_help("ORD", n_jobs=1)
    assert df is not None
    # Override saved help with strong known values so pick_review's top card visibly flips
    custom = df.with_columns(
        pl.when(pl.col("card_id") == 5).then(3.5).otherwise(0.0).alias("help_bo1")
    )
    custom.write_parquet(config.model_dir("ORD") / deck_help.HELP_FILE)
    deck_help.forget("ORD")

    r_after = live_pick.rank_pack("ORD", ["Dawn Squire", "Sky Guard"], [], fmt="bo1", sort="color_penalty")
    assert r_after["deck_help_pending"] is False
    assert r_after["cards"][0]["name"] == "Dawn Squire"  # boosted by +3.5 help above Sky Guard!

    picks = [{"pack": 1, "pick": 1, "pack_cards": ["Dawn Squire", "Sky Guard"], "picked": "Sky Guard", "time": ""}]
    rev = live_pick.pick_review("ORD", "bo1", picks)
    assert rev[0]["best_card"] == "Dawn Squire"
    assert rev[0]["rank_in_pack"] == 2


# ---------------------------------------------------------------------------------------------
# Y3 / Y5 GUI tests: tooltip, "Score (recommended)", working note appears/clears, UI responsive
# ---------------------------------------------------------------------------------------------

def _wait_until(qapp, pred, timeout: float = 10.0, what: str = "condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        qapp.processEvents()
        if pred():
            qapp.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timeout waiting for {what}")


def test_gui_live_pick_score_label_tooltip_working_note_and_responsiveness(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "lp_settings.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_API", "1")
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.001")

    from PySide6.QtWidgets import QApplication
    from sealed_lab.gui import fake_api, workers
    from sealed_lab.gui.live_pick_panel import LivePickPanel

    monkeypatch.setattr(workers, "_closing", False)
    qapp = QApplication.instance() or QApplication([])

    # Gate fake_api.ensure_deck_help with two threading.Events so we can inspect the UI mid-job!
    started = threading.Event()
    release = threading.Event()
    orig_ensure = fake_api.ensure_deck_help

    def gated_ensure(sc: str, progress=None, cancel=None, n_jobs=None) -> bool:
        started.set()
        release.wait(timeout=5.0)
        return orig_ensure(sc, progress=progress, cancel=cancel, n_jobs=n_jobs)

    monkeypatch.setattr(fake_api, "ensure_deck_help", gated_ensure)
    fake_api._deck_help_pending.add("TST")
    try:
        panel = LivePickPanel(fake_api)
        panel.refresh_sets(fake_api.list_sets())
        panel.show()

        # Check sort label & tooltip
        idx = panel.sort_combo.findData("color_penalty")
        assert idx >= 0
        assert panel.sort_combo.itemText(idx) == "Score (recommended)"
        tip = panel.sort_combo.toolTip().lower()
        assert "mana and curve help" in tip and "land adjustment" in tip and "color" in tip

        # Rank a manual pack while TST deck_help is pending
        panel.manual_pack_edit.setPlainText("Dawn Knight\nTide Ghoul\nScoured Crossroads")
        panel.rank_manual_pack()
        _wait_until(qapp, lambda: started.is_set() and not panel.rank_task.running, what="help job started")

        # "Still working..." line is visible while the background job is running
        assert panel.help_label.isVisibleTo(panel)
        assert panel.help_label.text() == deck_help.WORKING_NOTE

        # Window stays responsive while help job runs: hovering cards & clicking controls work immediately!
        assert len(panel.grid.tiles) == 3
        panel._on_card_hovered(panel.grid.tiles[0].card)
        qapp.processEvents()
        assert panel.help_task.running  # still running in background while GUI processed events cleanly

        # Release the background job -> finishes, line disappears, pack refreshes with help in tooltip!
        release.set()
        _wait_until(
            qapp,
            lambda: not panel.help_task.running and not panel.rank_task.running and not panel.help_label.isVisibleTo(panel),
            what="help job finished and pack refreshed",
        )
        assert not panel.help_label.isVisibleTo(panel)
        tips = [t.toolTip() for t in panel.grid.tiles]
        assert any("helps mana and curve" in t or "hurts mana and curve" in t for t in tips)

        panel.wait(3000)
        panel.close()
        qapp.processEvents()
    finally:
        release.set()
        fake_api._deck_help_pending.discard("TST")


def test_gui_my_events_lazy_deck_help_and_set_busy(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "me_settings.ini"))
    monkeypatch.setenv("SEALED_LAB_FAKE_API", "1")
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.001")

    from PySide6.QtWidgets import QApplication
    from sealed_lab.gui import fake_api, workers
    from sealed_lab.gui.my_events_tab import MyEventsTab

    monkeypatch.setattr(workers, "_closing", False)
    monkeypatch.setattr(fake_api, "my_events_mode", "ok")
    qapp = QApplication.instance() or QApplication([])

    started = threading.Event()
    release = threading.Event()
    orig_ensure = fake_api.ensure_deck_help

    def gated_ensure(sc: str, progress=None, cancel=None, n_jobs=None) -> bool:
        started.set()
        release.wait(timeout=5.0)
        return orig_ensure(sc, progress=progress, cancel=cancel, n_jobs=n_jobs)

    monkeypatch.setattr(fake_api, "ensure_deck_help", gated_ensure)
    fake_api._deck_help_pending.add("TST")
    errors: list[str] = []
    try:
        tab = MyEventsTab(fake_api)
        tab.errorOccurred.connect(lambda msg, _tb: errors.append(msg))
        tab.resize(1000, 700)
        tab.show()
        _wait_until(qapp, lambda: tab.events and not tab.task.running, what="my events load")

        tab.table.selectRow(0)
        tab.view_picks_btn.click()
        _wait_until(qapp, lambda: started.is_set() and tab.picks_table.rowCount() == 42, what="my events help started")
        assert tab.picks_help_label.isVisibleTo(tab)
        assert tab.picks_help_label.text() == deck_help.WORKING_NOTE

        release.set()
        _wait_until(
            qapp,
            lambda: not tab.help_task.running and not tab.review_task.running and not tab.picks_help_label.isVisibleTo(tab),
            what="my events help finished",
        )
        assert not tab.picks_help_label.isVisibleTo(tab)
        assert not errors

        # SetBusy must not emit errorOccurred or spin
        calls = [0]

        def busy_ensure(_sc: str, **_kw) -> bool:
            calls[0] += 1
            raise SetBusy("calculating")

        monkeypatch.setattr(fake_api, "ensure_deck_help", busy_ensure)
        fake_api._deck_help_pending.add("TST")
        tab._reviews.clear()
        tab._show_review()
        _wait_until(qapp, lambda: calls[0] == 1 and not tab.help_task.running, what="set busy handled")
        assert calls[0] == 1
        assert not errors
        assert not tab.picks_help_label.isVisibleTo(tab)

        tab.wait(3000)
        tab.close()
        qapp.processEvents()
    finally:
        release.set()
        fake_api._deck_help_pending.discard("TST")
