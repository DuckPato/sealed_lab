"""Build the folder of ready-made sets that goes into a release zip (maintainer's computer, before `release_sign.py sign --bundle`).

    python tools/bundle_sets.py --out DIR [--sets FRA HOB ...] [--n 5] [--home APP_HOME] [--skip-written] [--overwrite]

Takes the `--n` newest sets (by release date, from the cached Scryfall set list) the app home has, or exactly `--sets`, and writes

    DIR/bundle.json                         {"bundle_version", "created_at", "sets": {CODE: {"built_at", "release_date"}}}
    DIR/<CODE>/model/*                      the model
    DIR/<CODE>/corpus/*.parquet, manifest.json   the data tables (the manifest with every path reduced to a file name; no _shards)
    DIR/<CODE>/cache/report_*.json scryfall.json creature_support*.json archetype_proj_*.json   what the tabs need without a calculation
    DIR/<CODE>/written/<CODE>.md|json       the written report

A provisional set (model from pick files only) ships the model and cache only: no corpus, no written report (a note, not a refusal).
Its model folder carries the draft-deck tables Deck search reads (pick_decks.parquet, pick_deck_cards.parquet, pick_pools.parquet,
pick_decks.json) and the cached model scores of those decks (deck_scores.parquet / .json); it REFUSES when the tables are not built yet.

It REFUSES (exit 1) when a chosen set is stale, has no model, or lacks a written report that is current and passes the checker
(`--skip-written` ships such a set without a written report and says so), and when any file holds a personal string
(`export_public.py`'s scan).  It only reads the app home.  `--home` defaults to the app's own home (SEALED_LAB_HOME or the usual folder).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TEXT_EXT = {".json", ".md", ".html", ".txt", ".csv"}


def _die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


def _export_public():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_dev_export_public", ROOT / "tools" / "export_public.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pick_sets(codes: list[str] | None, n: int, known: list[str], dates: dict[str, str]) -> list[str]:
    """`codes` as given (must exist), else the `n` newest of `known` by release date (an undated set is never picked unasked)."""
    if codes:
        codes = [c.upper() for c in codes]
        missing = [c for c in codes if c not in known]
        if missing:
            _die(f"not tracked in this app home: {', '.join(missing)}")
        return codes
    dated = sorted((c for c in known if c in dates), key=lambda c: (dates[c], c), reverse=True)
    if len(dated) < min(n, len(known)):
        _die("release dates are unknown for " + ", ".join(sorted(set(known) - set(dated))) + " (start the app once online, or name the sets with --sets)")
    return dated[:n]


def problems_of(code: str, skip_written: bool) -> tuple[list[str], list[str]]:
    """(refusals, notes) for one set: stale / no model / calculating, and the written report."""
    from sealed_lab import api, report_check, written_report

    bad: list[str] = []
    notes: list[str] = []
    st = api.set_status(code)
    if not st.has_model:
        bad.append(f"{code}: no model")
    if st.stale:
        bad.append(f"{code}: stale ({'; '.join(st.pending) or 'recalculate it'})")
    if api._calculating_elsewhere(code) is not None:
        bad.append(f"{code}: is being calculated right now")
    if st.provisional:
        # a model from pick files only: no data tables and no written report exist, by design
        notes.append(f"{code}: provisional model: no written report, no game data")
        from sealed_lab import provisional

        if provisional.pick_decks_stamp(code) is None:       # (this tool only reads the app home: it does not make them)
            bad.append(f"{code}: the draft decks of the provisional model (pick_decks tables) are not built yet: open this set in Deck "
                       "search once, or Calculate it again, then bundle")
        return bad, notes
    if not st.has_corpus:
        bad.append(f"{code}: no data tables")
    w = written_report.load(code)
    why = ""
    if w is None:
        why = "no written report"
    else:
        meta = w["meta"]
        if written_report.outdated(meta, written_report.current_stamps(code)):
            why = "the written report is outdated (the model or its statistics changed since it was written)"
        else:
            probs = report_check.check(w["text"], meta.get("facts") or {})
            if probs:
                why = f"the written report fails the checker ({len(probs)} problem(s), first: {probs[0]})"
    if why:
        (notes if skip_written else bad).append(f"{code}: {why}" + ("; shipped without a written report" if skip_written else ""))
    return bad, notes


def is_provisional(code: str) -> bool:
    """True for a set whose model came from 17Lands pick files only (meta.json carries "provisional")."""
    from sealed_lab import config

    try:
        meta = json.loads((config.model_dir(code) / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(meta, dict) and bool(meta.get("provisional"))


def _copy_cache_file(src: Path, dst: Path) -> None:
    """Copy a cache file; the Scryfall cache records the local file each card came from, so its paths are reduced to file names."""
    from sealed_lab import bundled

    if src.name == "scryfall.json":
        try:
            dst.write_text(json.dumps(bundled.sanitize_manifest(json.loads(src.read_text(encoding="utf-8"))), ensure_ascii=False), encoding="utf-8")
            return
        except (OSError, ValueError):
            pass
    shutil.copy2(src, dst)


def fill_sizes(man: dict, files) -> dict:
    """The manifest with the size of every 17Lands file it names (tables built before 1.1.0 did not record it), from the registered files:
    the app compares it with 17Lands' own file to tell whether a ready-made set lacks anything."""
    size = {f.fingerprint: f.size for f in files if f.size}
    for d in man.get("files") or []:
        if d.get("size") is None and d.get("fingerprint") in size:
            d["size"] = size[d["fingerprint"]]
    return man


def _copy_set(code: str, out: Path, with_written: bool) -> dict:
    from sealed_lab import archetype_wins, best_decks, bundled, deck_fit, deck_speed, discovery, color_commitment, config, deck_help, deck_search, draft_insights, draft_provisional, draft_rank_picks, draft_stats, mulligan_summary, play_rates, pool_luck, provisional, splash_economics, written_report
    from sealed_lab.ingest import registry

    dest = out / code
    model = config.model_dir(code)
    cd = config.corpus_dir(code)
    shutil.copytree(model, dest / "model")
    have_fmts = set((json.loads((model / "meta.json").read_text(encoding="utf-8")).get("formats")) or [])
    # a set with no Bo1 model (its Sealed Bo1 games were all a themed event, config.THEMED_SEALED): no Bo1 analysis files, no Bo1 passes below
    no_fmt = {f for f in ("bo1", "bo3") if f not in have_fmts} if have_fmts else set()

    def _stale_fmt(name: str) -> bool:
        return any(name.startswith(pre) and name.endswith(f"_{f}.json") for f in no_fmt
                   for pre in ("report_", "mulligan_summary_", "pool_luck_", "splash_economics_", "archetype_wins_", "archetype_proj_", "pair_cards_"))
    # Remove any legacy derived caches from dest/model (they live under dest/cache now)
    for legacy_name in (color_commitment.CACHE_FILENAME, draft_rank_picks.CACHE_FILENAME):
        (dest / "model" / legacy_name).unlink(missing_ok=True)
    has_local_picks = any(Path(f.path).exists() for f in provisional.pick_files(code))

    # Pick-derived caches are recomputed fresh into dest/cache whenever local pick files exist;
    # when no local pick files exist, skip them rather than blindly shipping unverified app-home copies.
    skip_raw_caches = {color_commitment.CACHE_FILENAME, draft_rank_picks.CACHE_FILENAME}

    if is_provisional(code):                       # pick-file model: no corpus, no written report, nothing that needs game data
        for dh_name in (deck_help.HELP_FILE, deck_help.STAMP_FILE):
            (dest / "model" / dh_name).unlink(missing_ok=True)
        # 1. Write draft_sleepers BEFORE draft_stats so draft_stats picks up the fresh sleepers file.
        if has_local_picks:
            ds = draft_insights.draft_sleepers(code, refresh=True, write_dir=dest / "model")
            if not ds.get("available"):
                (dest / "model" / "draft_sleepers.json").unlink(missing_ok=True)
            ds_res = draft_stats.draft_stats(code, refresh=True, write_dir=dest / "model")
            if not ds_res.get("available"):
                (dest / "model" / draft_stats.CACHE_FILENAME).unlink(missing_ok=True)
        (dest / "cache").mkdir()
        for pat in bundled.CACHE_PATTERNS:
            for p in sorted(config.cache_dir(code).glob(pat)):
                if p.is_file() and p.name not in skip_raw_caches:
                    _copy_cache_file(p, dest / "cache" / p.name)
        deck_search.model_scores(code, write_dir=dest / "model")       # Deck search of the ready-made set: the draft decks (model/pick_*.parquet) + their model scores
        # Recompute pick-derived caches directly into dest/cache whenever local pick files exist (never ship stale copies).
        if has_local_picks:
            cc = color_commitment.color_commitment(code, refresh=True, write_dir=dest / "cache")
            if not cc.get("available"):
                (dest / "cache" / color_commitment.CACHE_FILENAME).unlink(missing_ok=True)
            drp = draft_rank_picks.draft_rank_picks(code, refresh=True, write_dir=dest / "cache")
            if not drp.get("available"):
                (dest / "cache" / draft_rank_picks.CACHE_FILENAME).unlink(missing_ok=True)
            res = draft_provisional.draft_provisional_insights(code, refresh=True, write_dir=dest / "cache")
            if not res.get("available"):
                (dest / "cache" / draft_provisional.CACHE_NAME).unlink(missing_ok=True)
        meta = json.loads((model / "meta.json").read_text(encoding="utf-8"))
        return dict(built_at=meta.get("built_at"))

    # Precompute portable deck model scores, Sealed play rates, deck help, draft sleepers, and draft stats directly into dest/model
    # without writing anything into the maintainer's app home. Write draft_sleepers BEFORE draft_stats.
    if (model / "cards.parquet").exists() and (model / "draws.npz").exists():
        deck_search.model_scores(code, write_dir=dest / "model")
        if all((cd / fn).exists() for fn in ("cards.parquet", "games.parquet", "pools.parquet", "deck_cards.parquet")):
            play_rates.play_rates_df(code, refresh=True, write_dir=dest / "model")
        if (model / "reference.npz").exists() and (cd / "games.parquet").exists() and (cd / "deck_cards.parquet").exists():
            deck_help.ensure_deck_help(code, write_dir=dest / "model")
            deck_fit.ensure(code)                                    # the best decks are built with it
            if deck_fit.ready(code):
                shutil.copy2(deck_fit.path(code), dest / "model" / deck_fit.FILE)
            best_decks.ensure(code, write_dir=dest / "model")
            deck_speed.ensure(code, write_dir=dest / "model")
        if has_local_picks:
            ds = draft_insights.draft_sleepers(code, refresh=True, write_dir=dest / "model")
            if not ds.get("available"):
                (dest / "model" / "draft_sleepers.json").unlink(missing_ok=True)
    if has_local_picks:
        ds_res = draft_stats.draft_stats(code, refresh=True, write_dir=dest / "model")
        if not ds_res.get("available"):
            (dest / "model" / draft_stats.CACHE_FILENAME).unlink(missing_ok=True)
    (dest / "corpus").mkdir(parents=True)
    for p in sorted(cd.glob("*.parquet")):
        shutil.copy2(p, dest / "corpus" / p.name)
    man = fill_sizes(json.loads((cd / "manifest.json").read_text(encoding="utf-8")), registry.files(code, include_shared=False))
    (dest / "corpus" / "manifest.json").write_text(json.dumps(bundled.sanitize_manifest(man), indent=1, ensure_ascii=False), encoding="utf-8")
    (dest / "cache").mkdir()
    for pat in bundled.CACHE_PATTERNS:
        for p in sorted(config.cache_dir(code).glob(pat)):
            if p.is_file() and p.name not in skip_raw_caches and not _stale_fmt(p.name):
                _copy_cache_file(p, dest / "cache" / p.name)
    # Recompute derived caches directly into dest/cache (never ship stale app-home copies, never write to APP_HOME).
    if has_local_picks:
        cc = color_commitment.color_commitment(code, refresh=True, write_dir=dest / "cache")
        if not cc.get("available"):
            (dest / "cache" / color_commitment.CACHE_FILENAME).unlink(missing_ok=True)
        drp = draft_rank_picks.draft_rank_picks(code, refresh=True, write_dir=dest / "cache")
        if not drp.get("available"):
            (dest / "cache" / draft_rank_picks.CACHE_FILENAME).unlink(missing_ok=True)
        dp_res = draft_provisional.draft_provisional_insights(code, refresh=True, write_dir=dest / "cache")
        if not dp_res.get("available"):
            (dest / "cache" / draft_provisional.CACHE_NAME).unlink(missing_ok=True)
    for fmt in (f for f in mulligan_summary.FORMATS if f not in no_fmt):
        res = mulligan_summary.mulligan_summary(code, fmt, refresh=True, write_dir=dest / "cache")
        if not res.get("available"):
            (dest / "cache" / f"mulligan_summary_{fmt}.json").unlink(missing_ok=True)
    for fmt in (f for f in pool_luck.FORMATS if f not in no_fmt):
        res = pool_luck.pool_luck(code, fmt, refresh=True, write_dir=dest / "cache")
        if not res.get("available"):
            (dest / "cache" / f"pool_luck_{fmt}.json").unlink(missing_ok=True)
    for fmt in (f for f in splash_economics.FORMATS if f not in no_fmt):
        res = splash_economics.splash_economics(code, fmt, refresh=True, write_dir=dest / "cache")
        if not res.get("available"):
            (dest / "cache" / f"splash_economics_{fmt}.json").unlink(missing_ok=True)
    for fmt in (f for f in archetype_wins.FORMATS if f not in no_fmt):
        res = archetype_wins.archetype_wins(code, fmt, refresh=True, write_dir=dest / "cache")
        if not res.get("available"):
            (dest / "cache" / f"archetype_wins_{fmt}.json").unlink(missing_ok=True)
    for fmt in discovery.FORMATS:                    # optional: the pages compute it on first view when it is missing
        try:
            res = discovery.discovery(code, fmt, refresh=True, write_dir=dest / "cache")
        except Exception as e:  # noqa: BLE001
            print(f"  {code} {fmt}: Format Discovery data skipped ({type(e).__name__}: {e})"[:200])
            res = {}
        if not res.get("available"):
            (dest / "cache" / f"discovery_{fmt}.json").unlink(missing_ok=True)
    if with_written:
        (dest / "written").mkdir()
        for ext in ("md", "json"):
            shutil.copy2(written_report.folder() / f"{code}.{ext}", dest / "written" / f"{code}.{ext}")
    meta = json.loads((model / "meta.json").read_text(encoding="utf-8"))
    return dict(built_at=meta.get("built_at"))


def scan_folder(out: Path) -> list[str]:
    """Personal strings in any file of the bundle: text files through export_public.scan, every other file as bytes (in overlapping
    chunks, so a path split between two chunks is still found)."""
    ep = _export_public()
    pats = ep.deny_patterns()
    files = sorted(p for p in out.rglob("*") if p.is_file())
    text = [p.relative_to(out).as_posix() for p in files if p.suffix.lower() in TEXT_EXT]
    hits = ep.scan(text, root=out, patterns=pats)
    for p in files:
        if p.suffix.lower() in TEXT_EXT:
            continue
        rel = p.relative_to(out).as_posix()
        with open(p, "rb") as fh:
            tail = b""
            while True:
                chunk = fh.read(8 << 20)
                if not chunk:
                    break
                hits += ep._blob_hits(rel, "bytes", tail + chunk, pats)
                tail = chunk[-4096:]
        hits += _decoded_hits(p, rel, ep, pats)
    return hits


def _decoded_hits(p: Path, rel: str, ep, pats) -> list[str]:
    """Compression hides text from the byte scan: the string columns of a .parquet and the string / object arrays of a .npz are
    decoded and scanned too."""
    texts: list[str] = []
    try:
        if p.suffix.lower() == ".parquet":
            import polars as pl

            df = pl.read_parquet(p)
            for c in df.columns:
                if df[c].dtype == pl.String:
                    texts += [v for v in df[c].unique().to_list() if v]
            texts += list(df.columns)
        elif p.suffix.lower() == ".npz":
            import numpy as np

            with np.load(p, allow_pickle=False) as z:
                for k in z.files:
                    texts.append(k)
                    a = z[k]
                    if a.dtype.kind in "US":
                        texts += [str(v) for v in a.ravel().tolist()]
    except Exception as e:  # noqa: BLE001 - an unreadable file is itself a reason to stop
        return [f"{rel}: could not be decoded for the personal-string scan ({e})"]
    if not texts:
        return []
    return ep._blob_hits(rel, "decoded", "\n".join(texts).encode("utf-8"), pats)


def build(out: Path, codes: list[str] | None, n: int, skip_written: bool, overwrite: bool = False) -> dict:
    from sealed_lab import __version__
    from sealed_lab.ingest import registry, setinfo

    known = registry.known_sets()

    dates = setinfo.release_dates(known, fetch=False)          # the cached list only: this tool never writes to the app home
    chosen = pick_sets(codes, n, known, dates)
    bad: list[str] = []
    notes: dict[str, str] = {}
    for c in chosen:
        b, nt = problems_of(c, skip_written)
        bad += b
        if nt:
            notes[c] = "; ".join(nt)
    if bad:
        _die("not building the bundle:\n  " + "\n  ".join(bad))
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            _die(f"{out} is not empty (use another folder, or --overwrite to replace it)")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    sets: dict[str, dict] = {}
    try:
        for c in chosen:
            info = _copy_set(c, out, with_written=c not in notes)
            if is_provisional(c):
                info["provisional"] = True
            info["release_date"] = dates.get(c, "")
            sets[c] = info
        (out / "bundle.json").write_text(json.dumps(dict(bundle_version=__version__, created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                                         sets=sets), indent=1), encoding="utf-8")
        hits = scan_folder(out)
        if hits:
            _die("personal strings found in the bundle, nothing kept:\n  " + "\n  ".join(hits[:30]))
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return dict(sets=sets, notes=notes)


def _size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", nargs="+")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--home", type=Path, help="app home to read from (default: the app's own)")
    ap.add_argument("--skip-written", action="store_true", help="ship a set without a written report instead of refusing")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.home:
        os.environ["SEALED_LAB_HOME"] = str(a.home)
    res = build(a.out, a.sets, a.n, a.skip_written, a.overwrite)
    total = 0
    for c, info in res["sets"].items():
        s = _size(a.out / c)
        total += s
        print(f"{c}: built {info['built_at']}, released {info['release_date'] or '?'}, {s / 1e6:.1f} MB"
              + ("  (provisional, pick data)" if info.get("provisional") else "")
              + (f"  (no written report: {res['notes'][c]})" if c in res["notes"] else ""))
    print(f"bundle: {len(res['sets'])} sets, {total / 1e6:.1f} MB in {a.out}; scan clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
