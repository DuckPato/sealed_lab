"""Task T, Part 3: every feature on every set (TRK, FRA, HOB, MSH, SOS), called through `api` as the GUI does.

Records a set x feature status table (OK, empty, unavailable, fell_back, error) with exact messages, greps the scratch home's
`sealed_lab.log` for unavailable / fallback / skipped / warnings per set, and flags every TRK vs full-set asymmetry.

    python scripts/audit_1129_part3.py OUT_JSON
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import audit_1129_common as cmn  # noqa: E402
from sealed_lab import api, config, live_pick  # noqa: E402
from sealed_lab.deck import builder  # noqa: E402

LOG_GREP_RE = re.compile(r"unavailable|fallback|fell back|skipped|warning|failed|error|cannot|could not|missing", re.IGNORECASE)


class _SetLogCollector(logging.Handler):
    """Captures all log records from `sealed_lab.*` tagged with the active set code, plus writes scratch `sealed_lab.log`."""

    def __init__(self, log_path: Path):
        super().__init__(logging.INFO)
        self.current_set = "GLOBAL"
        self.records: list[dict[str, str]] = []
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(log_path, "w", encoding="utf-8")

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
        except Exception:  # noqa: BLE001
            msg = str(record.msg)
        line = f"{record.levelname} [{self.current_set}] {record.name}: {msg}"
        self._fh.write(line + "\n")
        self._fh.flush()
        if record.levelno >= logging.WARNING or LOG_GREP_RE.search(msg):
            self.records.append(dict(set=self.current_set, level=record.levelname, logger=record.name, message=msg))

    def close(self) -> None:
        try:
            self._fh.close()
        finally:
            super().close()


def _sample_pool(sc: str) -> tuple[str, dict[int, int]]:
    """Return `(arena_text, {card_id: n})` for one real pool of `sc`."""
    info = api.card_info(sc)
    p_corpus = config.corpus_dir(sc) / "pools.parquet"
    p_pick = config.model_dir(sc) / "pick_pools.parquet"
    pfile = p_corpus if p_corpus.exists() else p_pick
    df = pl.read_parquet(pfile)
    did = df["draft_id"].unique().sort().to_list()[0]
    sub = df.filter(pl.col("draft_id") == did)
    counts: dict[int, int] = {}
    lines = []
    for cid, n in zip(sub["card_id"].to_list(), sub["n"].to_list()):
        cid_i, n_i = int(cid), int(n)
        if cid_i in info and n_i > 0:
            counts[cid_i] = counts.get(cid_i, 0) + n_i
            lines.append(f"{n_i} {info[cid_i]['name']}")
    return "\n".join(lines), counts


def _fake_draft_picks(sc: str) -> list[dict[str, Any]]:
    """Construct a synthetic 15-pick draft history from `sc`'s real nonbasic cards for My Events pick review."""
    info = api.card_info(sc)
    nonbasics = [v["name"] for v in info.values() if not v.get("is_basic")]
    nonbasics.sort()
    picks = []
    for k in range(1, 15):
        pack = nonbasics[k : k + (15 - k)]
        if not pack:
            break
        picks.append(dict(pack=1, pick=k, pack_cards=pack, picked=pack[0], time="2026-11-01T12:00:00Z"))
    return picks


def _rec(status: str, message: str = "", **extra) -> dict[str, Any]:
    out = dict(status=status, message=message)
    out.update(extra)
    return out


def _call_safe(fn, classify) -> dict[str, Any]:
    try:
        val = fn()
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        low = msg.lower()
        st = "unavailable" if any(w in low for w in ("provisional", "pick data", "no game", "not available", "unavailable", "no corpus", "not enough")) else "error"
        return _rec(st, msg)
    return classify(val)


def _check_available_dict(val: dict, detail_fn=None) -> dict[str, Any]:
    if not isinstance(val, dict):
        return _rec("error", f"unexpected return type {type(val).__name__}")
    if val.get("available") is False:
        return _rec("unavailable", str(val.get("reason") or val.get("note") or "available=False"))
    if val.get("too_few"):
        return _rec("unavailable", str(val.get("reason") or "too_few=True"))
    msg = detail_fn(val) if detail_fn else ""
    return _rec("OK", msg)


def audit_set(sc: str, collector: _SetLogCollector) -> dict[str, Any]:
    collector.current_set = sc
    t0 = time.time()
    st = api.set_status(sc)
    fmts = list(st.formats or ["bo1", "bo3"])
    pool_text, pool_ids = _sample_pool(sc)
    fake_picks = _fake_draft_picks(sc)
    info = api.card_info(sc)

    feats: dict[str, dict[str, Any]] = {}

    # ---- Sets tab
    feats["set_status"] = _rec("OK", f"formats={fmts}, provisional={st.provisional}, stale={st.stale}, warnings={len(st.warnings)}")
    feats["set_overview"] = _call_safe(
        lambda: api.set_overview(sc),
        lambda v: _rec("OK", f"n_cards={v.get('n_cards')}, components={len((v.get('model') or {}).get('components') or [])}, has_report={(v.get('model') or {}).get('has_report')}"),
    )
    feats["model_components"] = _call_safe(
        lambda: api.model_components(sc),
        lambda v: _rec("OK" if v else "empty", f"applied={[k for k, x in v.items() if isinstance(x, dict) and x.get('applied')]}"),
    )
    feats["written_report"] = _call_safe(
        lambda: api.written_report(sc),
        lambda v: _rec("OK" if v.get("text") else "empty", f"outdated={v.get('outdated')}, len={len(v.get('text') or '')}"),
    )
    feats["card_play_rates"] = _call_safe(
        lambda: api.card_play_rates(sc),
        lambda v: _rec("OK" if v else "empty", f"{len(v)} rarely-played notes"),
    )

    # ---- Draft-wide (format-independent) Report / Draft Assistant features
    feats["draft_sleepers"] = _call_safe(
        lambda: api.draft_sleepers(sc),
        lambda v: _check_available_dict(
            v,
            lambda d: (f"source={d.get('value_source')}, n_eligible={d.get('n_eligible')}, "
                       f"sleepers_robust={len(d.get('sleepers_robust') or [])}, overdrafted_robust={len(d.get('overdrafted_robust') or [])}"),
        ),
    )
    feats["color_commitment"] = _call_safe(
        lambda: api.color_commitment(sc),
        lambda v: _check_available_dict(v, lambda d: f"n_drafts={d.get('n_drafts')}, curve_pts={len(d.get('curve') or [])}"),
    )
    feats["draft_rank_picks"] = _call_safe(
        lambda: api.draft_rank_picks(sc),
        lambda v: _check_available_dict(v, lambda d: f"rows={len(d.get('cards') or d.get('rows') or [])}"),
    )
    feats["draft_provisional_insights"] = _call_safe(
        lambda: api.draft_provisional_insights(sc),
        lambda v: _check_available_dict(v, lambda d: f"n_drafts={d.get('n_drafts')}, cards={len(d.get('cards') or [])}"),
    )
    feats["replay_summary"] = _call_safe(
        lambda: api.replay_summary(sc),
        lambda v: _check_available_dict(v, lambda d: f"events={len(d.get('events') or [])}"),
    )
    feats["evidence_pack"] = _call_safe(
        lambda: api.evidence_pack(sc),
        lambda v: _rec("OK", f"facts={len(v.get('facts') or {})}"),
    )
    feats["export_set_html"] = _call_safe(
        lambda: api.export_set_html(sc),
        lambda v: _rec("OK" if v and "No report" not in v else "empty", f"bytes={len(v or '')}"),
    )

    # ---- Deck Search
    feats["deck_search_cards"] = _call_safe(
        lambda: api.deck_search_cards(sc),
        lambda v: _rec("OK" if v else "empty", f"{len(v)} cards"),
    )
    feats["deck_search_events"] = _call_safe(
        lambda: api.deck_search_events(sc),
        lambda v: _rec("OK" if v else "empty", f"events={[e.get('event') for e in v]}"),
    )
    feats["search_decks"] = _call_safe(
        lambda: api.search_decks(sc, limit=20),
        lambda v: _rec("OK" if (v.get("results") or v.get("total")) else "empty",
                       f"total={v.get('total')}, total_all={v.get('total_all')}, returned={len(v.get('results') or [])}"),
    )
    feats["has_deck_model_scores"] = _call_safe(
        lambda: api.has_deck_model_scores(sc),
        lambda v: _rec("OK" if v else "empty", f"cached={bool(v)}"),
    )
    feats["search_similar_pools"] = _call_safe(
        lambda: api.search_similar_pools(sc, pool_ids, limit=10),
        lambda v: _rec("OK" if (v.get("results") or v.get("total")) else "empty",
                       f"total={v.get('total')}, returned={len(v.get('results') or [])}"),
    )
    feats["search_rebuilds"] = _call_safe(
        lambda: api.search_rebuilds(sc, limit=10),
        lambda v: _rec("OK" if (v.get("results") or v.get("total")) else "empty",
                       f"total={v.get('total')}, returned={len(v.get('results') or [])}"),
    )
    feats["search_sideboarding"] = _call_safe(
        lambda: api.search_sideboarding(sc, limit=10),
        lambda v: _rec("OK" if (v.get("matches") or v.get("boarded_matches")) else "empty",
                       f"total_postboard={v.get('total_postboard')}, boarded_matches={v.get('boarded_matches')}, top_in={len(v.get('top_in') or [])}"),
    )

    # ---- My Events pick review (dbo1 and dbo3 — checks draft-model fallback!)
    for dfmt in ("dbo1", "dbo3"):
        feats[f"my_events_pick_review_{dfmt}"] = _call_safe(
            lambda dfmt=dfmt: live_pick.pick_review(sc, dfmt, fake_picks),
            lambda rows: _rec(
                "fell_back" if (rows and "no draft model" in str(rows[0].get("values_from", ""))) else ("OK" if rows else "empty"),
                f"rows={len(rows)}, values_from={rows[0].get('values_from') if rows else ''}",
            ),
        )

    # ---- Per-format checks
    per_fmt: dict[str, dict[str, dict[str, Any]]] = {}
    for fmt in cmn.FORMATS:
        fdict: dict[str, dict[str, Any]] = {}
        if fmt not in fmts:
            per_fmt[fmt] = {"format_present": _rec("unavailable", f"{fmt} not in model formats {fmts}")}
            continue

        fdict["calibration_note"] = _call_safe(
            lambda fmt=fmt: api.calibration_note(sc, fmt),
            lambda v: _rec("OK" if v is not None else "unavailable",
                           f"level_pp={v['level_pp']:+.2f}, sig={v['significant']}" if v else "None (no hold-out)"),
        )
        fdict["card_values"] = _call_safe(
            lambda fmt=fmt: api.card_values(sc, fmt),
            lambda v: _rec("OK" if v else "empty", f"{len(v)} nonbasic cards, low_data={sum(1 for x in v.values() if x.get('low_data'))}"),
        )

        # Build 1 real pool + check creature_support / castability / Deck Builder sub-views
        built_res = None
        def _do_build(fmt=fmt):
            nonlocal built_res
            built_res = api.build_pool(sc, pool_text, fmt)
            return built_res

        fdict["build_pool"] = _call_safe(
            _do_build,
            lambda r: _rec("OK" if r.decks else "empty",
                           f"decks={len(r.decks)}, #1={r.decks[0].colors if r.decks else ''}, warnings={r.warnings}"),
        )

        # Check creature_support and castability support directly as builder uses them
        def _check_support(fmt=fmt):
            m = builder.load_model(sc)
            cs = builder.creature_support(m, fmt)
            cast_applied = bool((m.meta.get("castability") or {}).get("applied"))
            cast_sup = bool(((m.meta.get("castability") or {}).get("support") or {}).get(fmt))
            land_sup = bool((m.meta.get("land_support") or {}).get(fmt))
            return dict(creature_support=cs, castability_applied=cast_applied, castability_support=cast_sup, land_support=land_sup)

        fdict["builder_support"] = _call_safe(
            _check_support,
            lambda d: _rec(
                "OK" if (d["creature_support"] is not None and d["land_support"]) else "unavailable",
                f"creature_support={d['creature_support']}, castability_applied={d['castability_applied']}, "
                f"castability_support={d['castability_support']}, land_support={d['land_support']}",
            ),
        )

        # Report sections (per format) — call set_report before deck_archetype (also check whether cached report existed cold)
        fdict["set_report"] = _call_safe(
            lambda fmt=fmt: api.set_report(sc, fmt),
            lambda r: _check_available_dict(
                r, lambda d: f"pairs={len(d.get('pairs') or [])}, splash={bool(d.get('splash'))}, archetypes={len(d.get('archetypes') or [])}, misjudged={len(d.get('misjudged') or [])}"
            ),
        )
        fdict["splash_economics"] = _call_safe(
            lambda fmt=fmt: api.splash_economics(sc, fmt),
            lambda v: _check_available_dict(v, lambda d: f"bins={len(d.get('bins') or [])}, fixers={len(d.get('fixers') or [])}"),
        )
        fdict["archetype_wins"] = _call_safe(
            lambda fmt=fmt: api.archetype_wins(sc, fmt),
            lambda v: _check_available_dict(v, lambda d: f"pairs={len(d.get('pairs') or d.get('archetypes') or [])}"),
        )
        fdict["mulligan_summary"] = _call_safe(
            lambda fmt=fmt: api.mulligan_summary(sc, fmt),
            lambda v: _check_available_dict(v, lambda d: f"cards={len(d.get('cards') or [])}"),
        )
        fdict["cheat_sheet"] = _call_safe(
            lambda fmt=fmt: api.cheat_sheet(sc, fmt),
            lambda html: _rec("OK" if html else "empty", f"bytes={len(html or '')}"),
        )
        fdict["archetype_dossier"] = _call_safe(
            lambda fmt=fmt: api.export_archetype_dossier(sc, fmt),
            lambda html: _rec("OK" if html else "empty", f"bytes={len(html or '')}"),
        )

        if built_res is not None and built_res.decks:
            top = built_res.decks[0]
            top_deck = {int(c.card_id): int(c.count) for c in top.cards if c.card_id is not None}
            deck_text = api.export_arena(top, set_code=sc)
            fdict["evaluate_deck"] = _call_safe(
                lambda fmt=fmt, td=top_deck: api.evaluate_deck(sc, td, fmt),
                lambda d: _rec("OK", f"game_wr={d.game_wr:.3f}, score={d.score:.1f}"),
            )
            fdict["score_deck"] = _call_safe(
                lambda fmt=fmt, dt=deck_text: api.score_deck(sc, dt, fmt, search=False),
                lambda s: _rec("OK", f"score={s.deck.score:.1f}"),
            )
            fdict["explain_deck"] = _call_safe(
                lambda fmt=fmt, td=top_deck: api.explain_deck(sc, td, fmt),
                lambda e: _rec("OK", f"steps={len(getattr(e, 'steps', []) or [])}"),
            )
            fdict["swap_analysis"] = _call_safe(
                lambda fmt=fmt, td=top_deck: api.swap_analysis(sc, td, pool_ids, fmt),
                lambda s: _rec("OK", f"swaps={len(getattr(s, 'swaps', []) or [])}"),
            )
            fdict["deck_archetype"] = _call_safe(
                lambda fmt=fmt, td=top_deck: api.deck_archetype(sc, fmt, td),
                lambda d: _check_available_dict(d, lambda x: f"label={x.get('label')}, badge={x.get('badge')}"),
            )
            fdict["synergies"] = _call_safe(
                lambda fmt=fmt, td=top_deck: api.synergies(sc, td, pool_ids, fmt),
                lambda s: _rec("OK" if getattr(s, "status", "") == "ok" else "unavailable",
                               f"status={getattr(s, 'status', '')}, reliable={getattr(s, 'n_reliable', 0)}, "
                               f"present={len(getattr(s, 'present', []) or [])}, cand={len(getattr(s, 'candidates', []) or [])}, "
                               f"msg={getattr(s, 'message', '')}"),
            )
            fdict["archetype_of"] = _call_safe(
                lambda fmt=fmt, td=top_deck: api.archetype_of(sc, td, fmt),
                lambda a: _rec(
                    ("fell_back" if getattr(a, "rate_fmt", "") == "draft" else "OK") if getattr(a, "status", "") == "ok" else "unavailable",
                    f"status={getattr(a, 'status', '')}, label={getattr(a, 'label', '')}, rate_fmt={getattr(a, 'rate_fmt', '')}, "
                    f"note={getattr(a, 'rate_note', '') or getattr(a, 'message', '')}",
                ),
            )
            fdict["sideboard_plan"] = _call_safe(
                lambda fmt=fmt, td=top_deck: api.sideboard_plan(sc, td, pool_ids, fmt),
                lambda s: _rec("OK" if getattr(s, "status", "") == "ok" else "unavailable",
                               f"status={getattr(s, 'status', '')}, message={getattr(s, 'message', '')}"),
            )
            if fmt == "bo3":
                fdict["playdraw_plan"] = _call_safe(
                    lambda fmt=fmt, td=top_deck: api.playdraw_plan(sc, td, pool_ids, fmt),
                    lambda s: _rec("OK" if getattr(s, "status", "") == "ok" else "unavailable",
                                   f"status={getattr(s, 'status', '')}, message={getattr(s, 'message', '')}"),
                )

        # Draft Assistant
        fdict["draft_stats"] = _call_safe(
            lambda fmt=fmt: api.draft_stats(sc, fmt),
            lambda v: _check_available_dict(v, lambda d: f"cards={len(d.get('cards') or [])}, n_drafts={d.get('n_drafts')}"),
        )
        fdict["rank_draft_pack"] = _call_safe(
            lambda fmt=fmt: api.rank_draft_pack(sc, fake_picks[0]["pack_cards"], fake_picks[0]["pack_cards"][:5], fmt=fmt),
            lambda v: _rec("OK" if v.get("cards") else "empty",
                           f"ranked={len(v.get('cards') or [])}, unmatched={len(v.get('unmatched') or [])}, provisional={v.get('provisional')}"),
        )

        # Pool trainer
        fdict["sample_trainer_pool"] = _call_safe(
            lambda fmt=fmt: api.sample_trainer_pool(sc, fmt, seed=42),
            lambda v: _rec("OK" if v.get("pool") else "empty", f"draft_id={str(v.get('draft_id', ''))[:8]}"),
        )
        per_fmt[fmt] = fdict

    print(f"[Part 3 {sc}] done in {time.time() - t0:.1f}s | top={ {k: v['status'] for k, v in feats.items()} }", flush=True)
    return dict(set=sc, provisional=bool(st.provisional), formats=fmts, seconds=round(time.time() - t0, 1),
                set_level=feats, per_format=per_fmt)


def run_part3(sets: list[str] = cmn.SETS) -> dict:
    t0 = time.time()
    os.environ["SEALED_LAB_FAMILY_JOBS"] = "1"
    log_path = config.app_home() / "sealed_lab.log"
    collector = _SetLogCollector(log_path)
    root_log = logging.getLogger("sealed_lab")
    prev_level = root_log.level
    root_log.setLevel(logging.INFO)
    root_log.addHandler(collector)

    per_set: dict[str, dict] = {}
    try:
        for sc in sets:
            per_set[sc] = audit_set(sc, collector)
        collector.current_set = "CROSS_SET"
        cross = _call_safe(
            lambda: api.cross_set(sets),
            lambda v: _rec("OK", f"lessons={len(v.get('lessons') or [])}, skipped={v.get('skipped')}"),
        )
    finally:
        root_log.removeHandler(collector)
        root_log.setLevel(prev_level)
        collector.close()

    # Group distinct log messages (normalizing set codes so identical warnings cluster cleanly)
    msg_sets: dict[tuple[str, str], set[str]] = {}
    for r in collector.records:
        # Strip any absolute paths if present
        msg = re.sub(r"[A-Za-z]:\\[^\s'\"]+", "<PATH>", r["message"])
        norm = re.sub(r"\b(TRK|FRA|HOB|MSH|SOS)\b", "<SET>", msg)
        key = (r["level"], norm)
        msg_sets.setdefault(key, set()).add(r["set"])
    distinct_logs = [
        dict(level=lvl, message=msg, sets=sorted(ss, key=lambda s: sets.index(s) if s in sets else 99))
        for (lvl, msg), ss in sorted(msg_sets.items(), key=lambda kv: (-len(kv[1]), kv[0][0], kv[0][1]))
    ]

    # Flag TRK vs full-set asymmetries
    asymmetries: list[dict[str, Any]] = []
    if "TRK" in per_set:
        fulls = [s for s in sets if s != "TRK" and s in per_set]
        for fk in per_set["TRK"]["set_level"]:
            trk_st = per_set["TRK"]["set_level"][fk]["status"]
            full_sts = {s: per_set[s]["set_level"][fk]["status"] for s in fulls}
            if trk_st not in set(full_sts.values()) or (trk_st == "OK" and any(v != "OK" for v in full_sts.values())):
                asymmetries.append(dict(scope="set", feature=fk, TRK=trk_st, TRK_msg=per_set["TRK"]["set_level"][fk]["message"],
                                        full_sets=full_sts))
        for fmt in cmn.FORMATS:
            trk_f = per_set["TRK"]["per_format"].get(fmt) or {}
            for fk in trk_f:
                trk_st = trk_f[fk]["status"]
                full_sts = {s: (per_set[s]["per_format"].get(fmt) or {}).get(fk, {}).get("status", "missing") for s in fulls}
                if trk_st not in set(full_sts.values()):
                    asymmetries.append(dict(scope=fmt, feature=fk, TRK=trk_st, TRK_msg=trk_f[fk]["message"],
                                            full_sets=full_sts))

    return dict(
        part="part3_features",
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        seconds=round(time.time() - t0, 1),
        sets=sets,
        cross_set=cross,
        per_set=per_set,
        distinct_log_messages=distinct_logs,
        trk_vs_full_asymmetries=asymmetries,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--sets", nargs="+", default=cmn.SETS)
    a = ap.parse_args(argv)
    cmn.check_home_not_real()
    cmn.check_out_not_home(a.out)
    res = run_part3([s.upper() for s in a.sets])
    cmn.write_json(a.out, res)
    print(f"Wrote {a.out} in {res['seconds']:.1f}s | distinct logs={len(res['distinct_log_messages'])} | "
          f"TRK asymmetries={len(res['trk_vs_full_asymmetries'])}")
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
