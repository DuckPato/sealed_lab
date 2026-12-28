"""The model format of the Arena Direct / Qualifier Play-In games, "bo1c" (model/competitive.py, docs/competitive_sealed/RESULT_2.md): added to the
finished model of a set with enough of those games, it changes nothing else, and the Deck Builder and the pages about the Sealed queues know what it is."""
from __future__ import annotations

import json
import shutil

import numpy as np
import polars as pl
import pytest

from sealed_lab import api, best_decks, config
from sealed_lab.deck import builder
from sealed_lab.ingest import corpus
from sealed_lab.model import competitive, crossset, pipeline
from sealed_lab.model.artifact import SetModel

F = config.COMPETITIVE_FMT


def _add_competitive(home) -> int:
    """Copies of the set's Bo1 Sealed runs as Arena Direct (and a few Qualifier Bo3) runs, stored like the ingest stores them."""
    cd = home / "sets" / "TST" / "corpus"
    g, b, p = (pl.read_parquet(cd / f"{t}.parquet") for t in ("games", "builds", "pools"))
    top = int(g["game_key"].max()) + 1
    n = 0
    for tag, ev, keep in (("ad", "ArenaDirect_Sealed", 1.0), ("q3", "Qualifier_D1_Sealed", 0.1)):
        ids = g.filter(pl.col("fmt") == "bo1")["draft_id"].unique().sort()
        ids = ids[: max(1, int(len(ids) * keep))]
        as_ev = [(pl.lit(tag) + pl.col("draft_id")).alias("draft_id"), pl.lit(ev).cast(g.schema["event"]).alias("event"), pl.lit(config.EXTRA_SEALED_FMT).cast(g.schema["fmt"]).alias("fmt")]
        x = g.filter((pl.col("fmt") == "bo1") & pl.col("draft_id").is_in(ids.implode())).with_columns(*as_ev, (pl.col("game_key") + top).cast(g.schema["game_key"]).alias("game_key"))
        top += int(g["game_key"].max()) + 1
        y = b.filter((pl.col("fmt") == "bo1") & pl.col("draft_id").is_in(ids.implode()))
        g_new, b_new = x.select(g.columns), y.with_columns(*[e for e in as_ev if e.meta.output_name() in b.columns]).select(b.columns)
        g2 = g_new if n == 0 else pl.concat([g2, g_new])
        b2 = b_new if n == 0 else pl.concat([b2, b_new])
        p_new = p.filter(pl.col("draft_id").is_in(ids.implode())).with_columns((pl.lit(tag) + pl.col("draft_id")).cast(p.schema["draft_id"]).alias("draft_id")).select(p.columns)
        p2 = p_new if n == 0 else pl.concat([p2, p_new])
        n += x.height if tag == "ad" else 0
    for t, a, z in (("games", g, g2), ("builds", b, b2), ("pools", p, p2)):
        pl.concat([a, z.cast(dict(a.schema))]).write_parquet(cd / f"{t}.parquet")
    man = json.loads((cd / "manifest.json").read_text(encoding="utf-8"))
    man.setdefault("audit", {})["extra_games"] = {"ArenaDirect_Sealed": n}
    (cd / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return n


@pytest.fixture(scope="module")
def comp(calc, tmp_path_factory):
    """`calc`'s home copied, with Arena Direct games, and the same model with the format added."""
    home = tmp_path_factory.mktemp("comp_home") / "h"
    shutil.copytree(calc["home"], home)
    n = _add_competitive(home)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SEALED_LAB_HOME", str(home))
        assert not competitive.add_to_model("TST", n_jobs=1), "too few games: no model of their own"
        mp.setattr(competitive, "MIN_GAMES", 100)
        caches = {p.name: p.read_bytes() for p in config.cache_dir("TST").glob("*_cache*.npz")}
        assert competitive.add_to_model("TST", n_jobs=2)
        assert caches == {p.name: p.read_bytes() for p in config.cache_dir("TST").glob("*_cache*.npz")}, "the Sealed decks stay in the set's caches"
        assert not list(config.cache_dir("TST").glob("sealed_lab_*")), "no working folder is left"
    return dict(home=home, n=n)


@pytest.fixture()
def cmodel(comp, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(comp["home"]))
    return SetModel.load("TST")


def test_events_and_dealing():
    assert set(config.COMPETITIVE_BO1_EVENTS) == {"ArenaDirect_Sealed", "QualifierPlayInSealed"}
    assert [config.event_regime(e) for e in ("Sealed", "ArenaDirect_Sealed", "QualifierPlayInSealed", "Qualifier_D1_Sealed", "QualifierPlayInTradSealed", "PremierDraft")] == \
        ["sealed", "hand", "hand", "random", "random", "hand"]
    assert config.format_regime(F) == "hand" and config.format_regime("bo1") == "sealed" and config.RUN_RULES[F] == (7, 2)
    assert [f for f in ("bo1", "bo3", "dbo1", "dbo3", F) if config.is_sealed_queue(f)] == ["bo1", "bo3"] and not config.is_draft_format(F)
    yes = ("ArenaDirect_Sealed", "ArenaDirect_TRK_Play_Sealed_20261210", "QualifierPlayInSealed", "QualifierPlayIn_FRA_Sealed_1")
    no = ("Sealed_TRK_20261110", "QualifierPlayInTradSealed", "Qualifier_D1_Sealed", "ArenaDirect_TRK_Draft_1", "TradSealed_TRK", "", None)
    assert all(config.is_competitive_bo1(e) for e in yes) and not any(config.is_competitive_bo1(e) for e in no)


def test_format_is_added_and_nothing_else_changes(calc, comp, cmodel):
    a, b = (h / "sets" / "TST" / "model" for h in (calc["home"], comp["home"]))
    for f in ("draws.npz", "reference.npz"):
        with np.load(a / f) as x, np.load(b / f) as y:
            assert all(np.array_equal(x[k], y[k], equal_nan=True) for k in x.files), f
            assert {k.split("__")[0] for k in set(y.files) - set(x.files)} == {F}
    x, y = pl.read_parquet(a / "cards.parquet").sort("card_id"), pl.read_parquet(b / "cards.parquet").sort("card_id")
    assert x.equals(y.select(x.columns), null_equal=True) and {f"beta_{F}", f"se_{F}", f"exposure_{F}", f"low_data_{F}"} <= set(y.columns)
    p, q = (json.loads((d / "meta.json").read_text(encoding="utf-8")) for d in (a, b))
    assert q["formats"] == [*p["formats"], F] and q["n_games"][F] == comp["n"] and q["competitive"]["events"] == {"ArenaDirect_Sealed": comp["n"]}
    for k in ("stages", "validation", "ref", "land_support"):
        assert {f: v for f, v in q[k].items() if f != F} == p[k], k
    assert q["phi_mean"] == p["phi_mean"] and q["phi_sd"] == p["phi_sd"] and q["built_at"] == p["built_at"]
    assert q["manasim"]["regimes"][F] == "hand" and q["stages"][F]["lam_from"] in ("draft", None)


def test_values_come_from_those_games(cmodel):
    """The invented Arena Direct runs are the Bo1 runs again, so the new values must agree with the Bo1 ones."""
    a, b = cmodel.card_beta("bo1"), cmodel.card_beta(F)
    use = cmodel._col[("bo1", "exposure")] > 500
    assert use.sum() > 20 and np.corrcoef(a[use], b[use])[0, 1] > 0.9


def test_builder_builds_and_scores(calc, comp, cmodel):
    held = json.loads((calc["synth"] / "heldout_pools.json").read_text(encoding="utf-8"))
    n2i = {n: i for i, n in enumerate(cmodel.cards.sort("card_id")["name"].to_list())}
    pool = {n2i[n]: c for n, c in held[0]["pool"].items() if n not in config.BASICS}
    deck = builder.build(cmodel, pool, F, n_decks=1, families=False).decks[0]
    assert sum(c.count for c in deck.cards) == 40 and deck.match_wr is None and 0 <= deck.score <= 100
    assert deck.exp_wins < cmodel.evaluate({c.card_id: c.count for c in deck.cards if c.card_id is not None}, "bo1").exp_wins, "two losses end the run, not three"
    assert builder.supported_lands(cmodel, F) and builder.creature_support(cmodel, F) is not None
    assert cmodel.caution(F) is not None and not cmodel.has_opp(F)                      # little-known cards count low, as in every Sealed deck
    from sealed_lab.deck import explain

    ids = {c.card_id: c.count for c in deck.cards if c.card_id is not None}
    assert explain.ref_stats(cmodel, F).n_builds > 0
    assert explain.explain_deck(cmodel, ids, F).end_wr == pytest.approx(float(cmodel.q(ids, F)), abs=1e-12)
    g = pl.read_parquet(config.corpus_dir("TST") / "games.parquet")
    assert g.filter(best_decks._events(F))["event"].unique().to_list() == ["ArenaDirect_Sealed"], "the score compares with decks of the same events"
    assert g.filter(best_decks._events("bo1"))["event"].unique().to_list() == ["Sealed"]


def test_pages_about_the_sealed_queues_do_not_offer_it(comp, cmodel):
    with pytest.raises(ValueError, match="Arena Direct"):
        api.set_report("TST", F)
    assert not api.deck_archetype("TST", F, {})["available"]
    assert corpus.load_corpus("TST")["games"].filter(pl.col("fmt") == config.EXTRA_SEALED_FMT).collect().height == 0
    ov = api.set_overview("TST")
    v = ov["model"]["validation"][F]
    assert ov["games"][F] == comp["n"] and v["gain_vs_B1"] is None and (v["status"] != "ok" or v["lo_vs_B0"] is not None)
    assert len(ov["date_range"][F]) == 2
    have = crossset.other_set_effects("ZZZ", cmodel.feature_names)
    z = {f: cmodel._draws[f]["theta"][0] / cmodel.sd for f in ("bo1", "bo3")}
    got = [np.asarray(v, dtype=float).ravel() for v in (have.values() if isinstance(have, dict) else have) if np.size(v) == len(cmodel.sd)]
    assert not got or np.allclose(got[0], np.mean(list(z.values()), axis=0), equal_nan=True), "the cross-set evidence is the Sealed queues' only"


def test_a_failure_never_costs_the_model(calc, comp, tmp_path, monkeypatch):
    home = tmp_path / "h"
    shutil.copytree(comp["home"], home)
    monkeypatch.setenv("SEALED_LAB_HOME", str(home))

    def boom(*a, **k):
        raise RuntimeError("no")

    monkeypatch.setattr(competitive, "extend", boom)
    meta = pipeline.calculate("TST", n_jobs=2, n_boot=1, **pipeline.QUICK_OPTIONS, quick=True)
    assert F not in meta["formats"] and any("Arena Direct" in w for w in meta["degraded"]) and SetModel.load("TST").formats == meta["formats"]
