"""Facade used by the GUI and CLI. Heavy imports are lazy so importing this module is cheap."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from sealed_lab import config, deck_fit, play_limits
from sealed_lab.ingest import registry
from sealed_lab.ingest.detect import detect_file, expand_paths
from sealed_lab.types import BuildResult, Cancelled, DeckEval, FileInfo, ScoreResult, SetBusy, SetStatus

log = logging.getLogger(__name__)

Progress = Callable[[float, str], None]

MODEL_SHARE = 0.65         # part of a calculation's progress bar for data and model; the rest is the analysis and the cards' mana and curve help

# Sets whose model is being rewritten right now (calculate_set).  Every function that LOADS a set's model refuses with SetBusy
# meanwhile: the artifact is written file by file, so a reader could otherwise see half old, half new files.  Other sets are unaffected.
_CALC_LOCK = threading.Lock()
_CALCULATING: dict[str, int] = {}
_CACHE_LOCK = threading.RLock()        # guards the module-level caches below (card tables, name indexes) shared by GUI threads


@contextlib.contextmanager
def _calculating(set_code: str):
    sc = set_code.upper()
    with _CALC_LOCK:
        _CALCULATING[sc] = _CALCULATING.get(sc, 0) + 1
    try:
        yield
    finally:
        with _CALC_LOCK:
            _CALCULATING[sc] -= 1
            if _CALCULATING[sc] <= 0:
                del _CALCULATING[sc]


def calculating_sets() -> list[str]:
    """Sets being recalculated right now."""
    with _CALC_LOCK:
        return sorted(_CALCULATING)


def _calculating_elsewhere(set_code: str) -> int | None:
    """PID of ANOTHER live process calculating the set (sets/<SET>/calc.lock, e.g. the calculation child of this very app, a CLI run
    or a second app window), else None."""
    pid = registry.calc_lock_holder(set_code.upper())
    return pid if pid is not None and pid != os.getpid() else None


def _forget_card_caches(set_code: str) -> None:
    """Drop the cached card tables of the set (keyed by the table's path: the model's and the corpus's)."""
    from sealed_lab import deck_help as _dh
    from sealed_lab import draft_stats as _ds
    from sealed_lab import play_rates

    sc = set_code.upper()
    with _CACHE_LOCK:
        for p in (config.model_dir(sc) / "cards.parquet", config.corpus_dir(sc) / "cards.parquet"):
            _CARD_INFO_CACHE.pop(str(p), None)
        _NAME_INDEX_CACHE.pop(sc, None)
    play_rates.forget(sc)
    _ds.forget(sc)
    _dh.forget(sc)


def _guard(set_code: str) -> None:
    with _CALC_LOCK:
        busy = set_code.upper() in _CALCULATING
    if not busy:
        busy = _calculating_elsewhere(set_code) is not None
    if busy:
        raise SetBusy(f"{set_code.upper()} is being recalculated: its model is available again when the calculation finishes")


def _needs_game_data(set_code: str) -> None:
    """A provisional model (17Lands pick files only) has no game data behind it: what reads the games raises this plain message."""
    from sealed_lab import provisional

    if provisional.is_provisional(set_code):
        raise ValueError(provisional.UNAVAILABLE)


# ---------------------------------------------------------------------------------------------
# sets and files
# ---------------------------------------------------------------------------------------------

def add_files(paths: list[str]) -> list[FileInfo]:
    """Detect and register files (folders are scanned recursively). Returns one FileInfo per candidate file.

    The `note` of each returned FileInfo says what happened (e.g. "replaces older file", "ignored: ...").
    Set-less cards.csv / Scryfall files are shared by all sets.
    """
    out: list[FileInfo] = []
    for p in expand_paths(list(paths)):
        info = detect_file(p)
        res = registry.register(info)
        if res.note and res.note not in (info.note or ""):
            info.note = (info.note + "; " if info.note else "") + res.note
        if not res.registered and not res.note.startswith("already"):
            if "ignored" not in info.note:
                info.note = (info.note + "; " if info.note else "") + "not registered"
        out.append(info)
    return out


def remove_file(set_code: str, fingerprint: str) -> None:
    registry.remove(set_code.upper(), fingerprint)


def _read_json(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


MODEL_INPUT_KINDS = ("game", "replay", "cards", "scryfall")


def model_input_signature(files) -> list[str]:
    """['kind:fingerprint', ...] of the registered files a model is computed from (stored in the model's meta)."""
    return [f"{f.kind}:{f.fingerprint}" for f in files if f.kind in MODEL_INPUT_KINDS]


def _short_names(files, n: int = 2) -> str:
    names = [Path(f.path).name for f in files]
    return ", ".join(names[:n]) + (" …" if len(names) > n else "")


# ---------------------------------------------------------------------------------------------
# per-set options (sets/<SET>/settings.json; the Sets tab's panel)
# ---------------------------------------------------------------------------------------------

SET_OPTION_DEFAULTS: dict = {"draft_formats": False}          # "Also build draft models" (docs/draft_mode/RULE.md); off = as before


def _options_path(set_code: str) -> Path:
    return config.set_dir(set_code.upper()) / "settings.json"


def get_option(set_code: str, key: str, default=None):
    """One per-set option (`sets/<SET>/settings.json`); `default` (else the built-in default of the key) when unset or unreadable.
    "draft_formats" never chosen: on when the set's model has draft models (a ready-made set can come with them, and an update must keep them)."""
    d = _read_json(_options_path(set_code))
    if isinstance(d, dict) and key in d:
        return d[key]
    if key == "draft_formats" and default is None:
        meta = _read_json(config.model_dir(set_code) / "meta.json")
        if isinstance(meta, dict) and any(config.is_draft_format(str(f)) for f in (meta.get("formats") or [])):
            return True
    return SET_OPTION_DEFAULTS.get(key) if default is None else default


def set_option(set_code: str, key: str, value) -> None:
    """Store one per-set option next to the set's other files (the file is created on first use; the other keys are kept)."""
    p = _options_path(set_code)
    d = _read_json(p)
    d = dict(d) if isinstance(d, dict) else {}
    d[key] = value
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(p)


def _mark_draft_calculated(set_code: str) -> None:
    """A calculation with the draft models requested finished: remember the model it made, so a set whose data has no draft games is not
    shown as pending forever (it asked, and there was nothing to fit)."""
    meta = _read_json(config.model_dir(set_code.upper()) / "meta.json") or {}
    if meta.get("built_at"):
        set_option(set_code, "draft_calc_built_at", meta["built_at"])


def set_status(set_code: str) -> SetStatus:
    """State of a set: registered files, corpus / model presence, `stale` (a recalculation is pending) and WHY (`pending`: plain-language
    reasons, e.g. "2 new files: game_data_public.HOB.TradSealed.csv.gz …"), files that vanished from disk (`missing`)."""
    from sealed_lab import bundled
    from sealed_lab.ingest import corpus as corpus_mod
    from sealed_lab.ingest import folders

    set_code = set_code.upper()
    files = registry.files(set_code)
    note = bundled.set_note(set_code)
    ready_made = bool(note) and bundled.is_ready_made(set_code, files)       # a bundled set as it came (no other game files registered)
    sd = config.set_dir(set_code)
    man = _read_json(config.corpus_dir(set_code) / "manifest.json")
    tables_ok = man is not None and all((config.corpus_dir(set_code) / f"{t}.parquet").exists()
                                        for t in ("cards", "games", "decks", "deck_cards", "builds", "hands"))
    meta = _read_json(config.model_dir(set_code) / "meta.json")
    has_model = meta is not None
    prov = bool(meta) and bool(meta.get("provisional"))       # a provisional model (17Lands pick files only): see sealed_lab/provisional.py
    warnings: list[str] = []
    pending: list[str] = []
    cur = sorted(f.fingerprint for f in files if f.kind == "game")
    if tables_ok:
        used = sorted(f["fingerprint"] for f in man.get("files", []) if f.get("kind") == "game")
        stale = cur != used and not ready_made
        warnings += list(man.get("warnings", []))
    else:
        used = []
        stale = bool(cur)
    if has_model and tables_ok and not stale:
        built = meta.get("built_corpus_at") or meta.get("corpus_built_at")
        if built and built != man.get("built_at"):
            stale = True
            pending.append("the data tables were rebuilt after the model (an interrupted or later calculation): calculate again")
    if not has_model and cur:
        stale = True
        pending.append("data never used yet: no model has been calculated for this set")
    elif stale and not pending and tables_ok:
        new = [f for f in files if f.kind == "game" and f.fingerprint not in used]
        if new:
            pending.append(f"{len(new)} new or changed file{'s' if len(new) != 1 else ''}: {_short_names(new)}")
        if len(used) > len([f for f in files if f.kind == "game" and f.fingerprint in used]):
            pending.append("a game file the data tables were built from was replaced or removed")
    if prov and cur:
        stale = True
        pending.append("game data arrived: Calculate builds the normal model from it and replaces the provisional one")
    if has_model and meta.get("source_files") is not None and not ready_made:
        # everything the model is computed from: game data, replay data (keep rule, simulator calibration) and the card
        # metadata files; a change in any of them makes the model stale even if the corpus tables do not change
        # (a provisional model: its PremierDraft pick files and the card files)
        from sealed_lab import provisional as prov_mod

        now = sorted(prov_mod.input_signature(files) if prov else model_input_signature(files))
        if now != sorted(meta["source_files"]):
            stale = True
            warnings.append("the files the model was computed from changed (game / replay data or card lists): Calculate again")
            old_sig = set(meta["source_files"])
            rel = prov_mod.input_files(files) if prov else [f for f in files if f.kind in MODEL_INPUT_KINDS]
            new = [f for f in rel if f"{f.kind}:{f.fingerprint}" not in old_sig]
            gone = old_sig - set(now)
            if new and not pending:
                pending.append(f"{len(new)} new or changed file{'s' if len(new) != 1 else ''}: {_short_names(new)}")
            if gone and not new and not pending:
                pending.append(f"{len(gone)} file{'s' if len(gone) != 1 else ''} the model was computed from "
                               f"{'were' if len(gone) != 1 else 'was'} replaced or removed")
    if (has_model and not stale and not prov and get_option(set_code, "draft_formats")   # (never for a provisional model: no draft models without game data)
            and not any(config.is_draft_format(f) for f in (meta.get("formats") or []))
            and get_option(set_code, "draft_calc_built_at", "") != meta.get("built_at")):
        stale = True                                       # "Also build draft models" was switched on after the last calculation
        pending.append("the draft models are requested for this set (\"Also build draft models\") but not built yet: calculate again")
    if has_model and tables_ok and not stale and not ready_made and corpus_mod.themed_pending(set_code, files, man):
        stale = True                                       # a themed Sealed event is now left out (config.THEMED_SEALED): the tables still hold its games
        pending.append("games of a themed Sealed event are now left out of the data: calculate again")
    if stale and not pending:
        pending.append("the data changed since the model was built")
    missing = folders.missing_files(set_code)
    for f in files:
        if f.kind in ("game", "cards", "scryfall") and not Path(f.path).exists():
            warnings.append(f"source file not found: {f.path}")
    for w in (meta or {}).get("degraded", []):
        warnings.append(f"Model: {w}")
    formats: list[str] = list(meta.get("formats", [])) if meta else []
    built_at = None
    if meta:
        built_at = meta.get("built_at")
        if not built_at:
            try:
                built_at = datetime.fromtimestamp((sd / "model" / "meta.json").stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
            except OSError:
                built_at = None
    n_games = dict(man["audit"]["n_games_by_fmt"]) if tables_ok and man.get("audit") else {}
    from sealed_lab.ingest import held as held_mod

    held_note = held_mod.message(set_code) or ""
    return SetStatus(set_code=set_code, files=files, has_corpus=tables_ok, has_model=has_model, stale=stale,
                     formats=formats, n_games=n_games, built_at=built_at, warnings=warnings, pending=pending if stale else [],
                     missing=missing, folder=folders.set_folders().get(set_code, ""), note=note, provisional=prov,
                     held_back=held_note,
                     no_sealed={f: r for f in ("bo1", "bo3") if tables_ok and (r := corpus_mod.no_sealed_reason(set_code, f, man))},
                     left_out=config.themed_notes((man.get("audit") or {}).get("left_out", [])) if tables_ok else [],
                     n_extra_games=sum((man.get("audit") or {}).get("extra_games", {}).values()) if tables_ok else 0)


def list_sets() -> list[SetStatus]:
    return [set_status(s) for s in registry.known_sets()]


def set_release_dates(codes) -> dict[str, str]:
    """{set code: 'YYYY-MM-DD'} from Scryfall's set list (cached; may fetch it once per day; offline-safe)."""
    from sealed_lab.ingest import setinfo

    return setinfo.release_dates(codes)


def set_metadata(codes=None, fetch: bool = True) -> dict[str, dict]:
    """{set code: {name, released_at, icon_svg_uri}} from Scryfall's all-sets list (cached; offline-safe)."""
    from sealed_lab.ingest import setinfo

    return setinfo.set_metadata(codes, fetch=fetch)


def set_icon_svg(set_code: str, url: str = "", fetch: bool = True) -> bytes | None:
    """Cached SVG bytes for `set_code`'s set symbol from Scryfall (stored in APP_HOME/set_icons; offline-safe)."""
    from sealed_lab.ingest import setinfo

    return setinfo.set_icon_svg(set_code, url=url, fetch=fetch)


# ---------------------------------------------------------------------------------------------
# calculation
# ---------------------------------------------------------------------------------------------

def _new_input_files(set_code: str) -> list:
    """Registered files the calculation would read that the current model was not computed from (the files that arrived
    since the last successful calculation; all of them when there is no model).  Card-metadata files are not counted."""
    from sealed_lab import provisional

    files = registry.files(set_code)
    meta = _read_json(config.model_dir(set_code) / "meta.json") or {}
    old = set(meta.get("source_files") or [])
    if provisional.applies(set_code):
        rel = [f for f in provisional.input_files(files) if f.kind == "draft"]
    else:
        rel = [f for f in files if f.kind in ("game", "replay")]
    return [f for f in rel if f"{f.kind}:{f.fingerprint}" not in old]


def calculate_set(set_code: str, progress: Progress | None = None, cancel: threading.Event | None = None, **options) -> SetStatus:
    """`_calculate_set` (see there), with a safety net for new data: when the calculation fails and files arrived since the last
    successful one, those files are held back (`ingest/held.py`: the Sets tab says so, an app update tries them again) and the
    set is calculated again without them.  If that also fails, the hold is lifted and the first error is raised: the problem
    was not the new data."""
    import traceback

    from sealed_lab.ingest import held
    from sealed_lab.procguard import Stalled

    set_code = set_code.upper()
    before = set(held.held(set_code))
    try:
        return _calculate_set(set_code, progress, cancel, **options)
    except (Cancelled, SetBusy, Stalled, MemoryError):         # (out of memory says nothing about the new files: they stay in use)
        raise
    except Exception as first:  # noqa: BLE001 - decided below
        if cancel is not None and cancel.is_set():
            raise
        held_in_run = set(held.held(set_code)) - before          # files the ingest already held back during this attempt
        cand = _new_input_files(set_code)
        if not cand and not held_in_run:
            raise
        last = (traceback.format_exception_only(type(first), first) or [str(first)])[-1].strip()
        if cand:
            held.hold(set_code, cand, last)
        log.warning("%s: calculation failed with new data (%s); calculating again without %d new file(s)", set_code, last,
                    len(cand) + len(held_in_run))
        if progress:
            progress(0.0, "New data could not be used: calculating without it")
        try:
            return _calculate_set(set_code, progress, cancel, **options)
        except (Cancelled, SetBusy):
            raise
        except Exception:  # noqa: BLE001 - not the new data's fault: lift the hold, report the first error
            log.exception("%s: the calculation also failed without the new data", set_code)
            held.release(set_code, [f.fingerprint for f in cand] + list(held_in_run))
            raise first from None


def _calculate_set(set_code: str, progress: Progress | None = None, cancel: threading.Event | None = None,
                  n_jobs: int | None = None, n_boot: int = 16, fetch_scryfall: bool = True,
                  recency: str = "auto", attributes: str = "auto", crossset: str = "auto", synergy: str = "auto",
                  archcond: str = "auto", matchups: str = "pooled", manasim: str = "auto", castability: str = "auto",
                  sigma_cv: str = "time", stack: str = "auto", confirm: bool = True, recency_scope: str = "format",
                  leak_free: bool = False, extra_draft: str = "auto", theta_sigma: str = "rule",
                  playdraw: str = "auto", oppflags: str = "off", pickprior: str = "auto", quick: bool = False,
                  draft_formats: bool = False, draft_boot: int = 16, themes: str = "auto") -> SetStatus:
    """Ingest (incremental) + model + validation report.

    `quick`: the quick calculation. Forces manasim="v1", recency="off", attributes="off", extra_draft="off" (whatever was passed):
    the four hold-out tests that never changed a deployed model in the maintainer's 11 sets, which cost about 40% of the time.
    Everything else keeps its value. Stored as meta["quick"]. Default False: every other caller keeps its behaviour.
    `draft_formats`: also fit the draft target formats "dbo1" (Premier draft) and "dbo3" (Traditional draft) with `draft_boot` bootstrap
    draws each (docs/draft_mode/RULE.md); off by default, the Sealed models are the same either way.

    `extra_draft`: the draft games of the events other than PremierDraft / TradDraft (PickTwo, QuickDraft). "auto" keeps them only
    if the plain chain with them beats the one without them on the same time hold-out (the usual rule, decided before any other
    component); "on" keeps them untested, "off" drops them. Sets without such games are unaffected.

    `castability`: card copies weighted by the probability the deck's mana can cast them on time, plus an expected-dead-cards
    feature (Karsten-style, simulated). Unlike the other components "auto" ships it UNLESS a format is materially worse on the
    hold-out (a safety constraint against extrapolation); "on" forces it, "off" skips it.

    `manasim`: the calibrated mana simulator (v2: queue-specific hands and draws, real keep rule, card flow). "auto" deploys it
    only if the whole chain refitted on its features beats the v1 chain on the hold-out (95% CI above zero, at least the
    materiality floor in one format, no format materially worse); "v2" forces it, "v1" keeps the original simulator.

    `recency`: "auto" (weight recent events more only if that validates out of sample), "on" or "off"; `recency_scope` "format"
    chooses and tests the half-life per format (the draft stage is never weighted), "pooled" uses one half-life for all.
    `sigma_cv` "time" (forward-chaining folds over event start times) or "random" (original folds) chooses the Sealed stages'
    prior strength; `stack` "auto" also chooses the weight w of q = w M + (1 - w) P on the same folds ("off": deploy M).
    `theta_sigma` "rule" (default) sets the structure terms' prior SD from the card sigma; "cv" (expert) chooses it by the same CV.
    `confirm`: a component must pass on the earlier half of the hold-out events and be confirmed on the later half.
    `attributes`: card-attribute prior (card effects shrunk towards a function of mana value, rarity, types, keywords,
    text tags), same three modes. `crossset`: structure-term prior borrowed from the other sets' models, same modes.
    `synergy` (card-pair interactions), `archcond` (card values conditional on the deck's archetype) and `matchups`
    (card x opponent-color interactions): each deployed in "auto" only if it improves held-out log loss with a 95% CI
    above zero (and is nowhere significantly worse). `matchups` also has "pooled" (the default): "auto", and in each format where
    "auto" does not apply the layer, the other sets' stored hold-out numbers pooled (random effects, at least 5 other sets,
    pre-registered rule) decide, unless this set's own numbers there are materially worse. The layer only feeds the matchup /
    sideboard advice, in the formats where it is applied."""
    from sealed_lab import provisional
    from sealed_lab.ingest.corpus import build_corpus

    set_code = set_code.upper()
    if provisional.applies(set_code):
        # a set with a PremierDraft pick file and NO game file: the provisional model (quick, no validation tests; sealed_lab/provisional.py).
        # A set with any game file never gets here: it is calculated exactly as before.
        with registry.calc_lock(set_code), _calculating(set_code):
            provisional.calculate(set_code, progress=progress, cancel=cancel, n_jobs=n_jobs, n_boot=n_boot, fetch_scryfall=fetch_scryfall)
        _JSON_CACHE.clear()
        _forget_card_caches(set_code)
        if progress:
            progress(1.0, "Done")
        return set_status(set_code)
    if quick:
        from sealed_lab.model.pipeline import QUICK_OPTIONS
        manasim, recency, attributes, extra_draft = (QUICK_OPTIONS[k] for k in ("manasim", "recency", "attributes", "extra_draft"))
    with registry.calc_lock(set_code), _calculating(set_code):   # one calculation per set across processes; readers see it as busy
        last = [0.0]

        def mono(frac: float, msg: str) -> None:
            last[0] = max(last[0], frac)
            if progress:
                progress(last[0], msg)

        build_corpus(set_code, progress=lambda f, m: mono(MODEL_SHARE * 0.35 * f, m), cancel=cancel, n_jobs=n_jobs,
                     fetch_scryfall=fetch_scryfall)
        try:
            from sealed_lab.model.pipeline import calculate
        except ImportError:
            st = set_status(set_code)
            st.warnings.append("model not implemented yet")
            mono(1.0, "Corpus built (model not implemented yet)")
            return st
        calculate(set_code, progress=lambda f, m: mono(MODEL_SHARE * f, m), cancel=cancel, n_jobs=n_jobs, n_boot=n_boot, recency=recency, attributes=attributes,
                  crossset=crossset, synergy=synergy, archcond=archcond, matchups=matchups, manasim=manasim, castability=castability,
                  sigma_cv=sigma_cv, stack=stack, confirm=confirm, recency_scope=recency_scope, leak_free=leak_free,
                  extra_draft=extra_draft, theta_sigma=theta_sigma, playdraw=playdraw, oppflags=oppflags, pickprior=pickprior,
                  quick=quick, draft_formats=draft_formats, draft_boot=draft_boot, themes=themes)
        if draft_formats:
            _mark_draft_calculated(set_code)
        from sealed_lab import bundled

        bundled.clear_marker(set_code)             # the model now comes from the user's own files: no longer a ready-made set
        provisional.clear_leftovers(set_code)      # a provisional model (pick data only) is replaced: nothing of it stays
    mono(MODEL_SHARE, "Preparing the analysis")
    _precompute_analysis(set_code, progress=lambda f, m: mono(MODEL_SHARE + (0.999 - MODEL_SHARE) * f, m), cancel=cancel, n_jobs=n_jobs)
    mono(1.0, "Done")
    return set_status(set_code)


def _calc_signature():
    import inspect

    return inspect.signature(_calculate_set)


calculate_set.__signature__ = _calc_signature()        # its options are `_calculate_set`'s (callers and tests read them)


def _precompute_analysis(set_code: str, *, progress: Progress | None = None, cancel: threading.Event | None = None,
                         n_jobs: int | None = None) -> None:
    """Store the Analysis tab's statistics (both formats) right after a calculation, so the tab never computes them on open.
    A failure here never fails the calculation: the tab then computes them on first open, as before."""
    from sealed_lab import report

    have = (_read_json(config.model_dir(set_code.upper()) / "meta.json") or {}).get("formats")
    for fmt in ("bo1", "bo3"):
        if have is not None and fmt not in have:           # (a set with no Bo1 model, e.g. its Sealed Bo1 was a themed event left out: no Bo1 analysis)
            continue
        try:
            rep = report.get_report(set_code, fmt, refresh=True)
        except Exception:  # noqa: BLE001 - logged; the model itself is fine
            logging.getLogger(__name__).exception("could not precompute the %s analysis of %s", fmt, set_code)
            continue
        try:                                       # the style projector of the pairs' spectra (separate cache file, used by the Pool tab's link)
            from sealed_lab import archetype_link
            from sealed_lab.deck import builder

            archetype_link.forget(set_code)
            archetype_link.proj_path(set_code, fmt).unlink(missing_ok=True)
            archetype_link.get_projectors(set_code, fmt, builder.load_model(set_code.upper()), rep)
        except Exception:  # noqa: BLE001 - fitted on first request instead
            logging.getLogger(__name__).warning("could not precompute the %s archetype projector of %s", fmt, set_code, exc_info=True)
    try:
        from sealed_lab import play_rates

        play_rates.play_rates_df(set_code, refresh=True)
    except Exception:  # noqa: BLE001 - computed lazily on first Deck builder open instead
        logging.getLogger(__name__).warning("could not precompute play rates of %s", set_code, exc_info=True)
    try:
        from sealed_lab import pool_luck as _pl

        for fmt in _pl.FORMATS:
            if have is not None and fmt not in have:
                continue
            _pl.pool_luck(set_code, fmt, refresh=True)
    except Exception:  # noqa: BLE001 - computed lazily on Report tab open instead
        logging.getLogger(__name__).warning("could not precompute pool luck of %s", set_code, exc_info=True)
    try:
        from sealed_lab import splash_economics as _se

        for fmt in _se.FORMATS:
            _se.splash_economics(set_code, fmt, refresh=True)
    except Exception:  # noqa: BLE001 - computed lazily on Report tab open instead
        logging.getLogger(__name__).warning("could not precompute splash economics of %s", set_code, exc_info=True)
    try:
        from sealed_lab import format_compare as _fc

        for pair in _fc.PAIRS:
            _fc.compare(set_code, pair, refresh=True)
    except Exception:  # noqa: BLE001 - computed on first Sealed vs Draft open instead
        logging.getLogger(__name__).warning("could not precompute the Sealed vs Draft comparison of %s", set_code, exc_info=True)
    try:
        from sealed_lab import deck_help as _dh

        _dh.ensure_deck_help(set_code, refresh=True, n_jobs=n_jobs, progress=progress, cancel=cancel)
    except Exception:  # noqa: BLE001 - computed lazily on first Live pick / My Events open instead
        logging.getLogger(__name__).warning("could not precompute deck help of %s", set_code, exc_info=True)
    deck_fit.ensure(set_code, progress, cancel)                      # (the best decks are built with it)
    try:
        from sealed_lab import best_decks as _bd

        _bd.ensure(set_code, refresh=True, n_jobs=n_jobs, progress=progress, cancel=cancel)
    except Exception:  # noqa: BLE001 - computed when the Deck Builder first shows a deck of the set instead
        logging.getLogger(__name__).warning("could not precompute the best decks of other pools of %s", set_code, exc_info=True)
    try:
        from sealed_lab import deck_speed as _ds

        _ds.ensure(set_code, refresh=True, cancel=cancel)
    except Exception:  # noqa: BLE001 - as above
        logging.getLogger(__name__).warning("could not precompute the deck speed of %s", set_code, exc_info=True)


class CalculationError(RuntimeError):
    """A calculation that failed in its child process; the message ends with the child's own error line."""


def _calc_child_cmd(set_code: str, options: dict, cancel_file: str) -> list[str]:
    import os
    import sys

    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        exe = exe.parent / "python.exe"                    # pipes need a console-type interpreter; no window is opened
    arg = json.dumps({"set_code": set_code, "options": options, "cancel_file": cancel_file, "parent_pid": os.getpid()})
    return [str(exe), "-X", "faulthandler", "-m", "sealed_lab.calcproc", arg]


def _run_calc_child(cmd: list[str], progress: Progress | None, cancel: threading.Event | None, cancel_file: str,
                    env: dict[str, str] | None = None) -> tuple[int, str]:
    """Run one calculation child (`env`: added to its environment): forward its progress and log lines, pass a cancel on (by creating `cancel_file`).
    Returns (exit code, last stderr lines)."""
    import collections
    import os
    import subprocess
    import sys

    from sealed_lab.procguard import plain_env

    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                         errors="replace", bufsize=1, creationflags=flags, env=dict(plain_env(), PYTHONIOENCODING="utf-8", **(env or {})))
    tail: collections.deque[str] = collections.deque(maxlen=300)
    child_log = logging.getLogger("sealed_lab.calc")
    done = threading.Event()

    def read_stderr() -> None:
        for line in p.stderr:
            line = line.rstrip("\n")
            tail.append(line)
            child_log.info("%s", line)

    def pass_cancel() -> None:
        while not done.wait(0.5):
            if cancel is not None and cancel.is_set():
                try:
                    Path(cancel_file).touch()
                except OSError:
                    pass
                try:
                    p.wait(timeout=120)                    # stops at its next checkpoint
                except subprocess.TimeoutExpired:
                    p.kill()
                return

    err_t = threading.Thread(target=read_stderr, daemon=True)
    err_t.start()
    threading.Thread(target=pass_cancel, daemon=True).start()
    try:
        for line in p.stdout:
            if line.startswith("P ") and progress is not None:
                frac, _, msg = line[2:].rstrip("\n").partition("\t")
                try:
                    progress(float(frac), msg)
                except ValueError:
                    pass
        rc = p.wait()
    finally:
        done.set()
        if p.poll() is None:
            p.kill()
    err_t.join(timeout=10)
    return rc, "\n".join(tail)


def calculate_set_isolated(set_code: str, progress: Progress | None = None, cancel: threading.Event | None = None,
                           retries: int = 1, **options) -> SetStatus:
    """`calculate_set` in a child process (the GUI's way to calculate). A native crash in a compiled library (access violations
    inside polars were seen in the long-lived GUI process, never in one-calculation processes) then ends only the child, not
    the app: it is retried `retries` times (the ingested corpus and the validation cache make a retry cheaper) and otherwise
    reported with the child's last output. Results are those of `calculate_set`."""
    import os
    import tempfile
    import uuid

    from sealed_lab import calcproc

    set_code = set_code.upper()
    other = _calculating_elsewhere(set_code)      # the child takes the lock itself (taking it here would lock the child out)
    if other is not None:
        raise SetBusy(f"{set_code} is already being calculated (process {other}): wait for it to finish")
    cancel_file = os.path.join(tempfile.gettempdir(), f"sealed_lab_cancel_{os.getpid()}_{uuid.uuid4().hex}")
    with _calculating(set_code):       # readers in this process see the set as busy while the child rewrites it
        for attempt in range(retries + 1):
            try:
                rc, tail = _run_calc_child(_calc_child_cmd(set_code, options, cancel_file), progress, cancel, cancel_file)
            finally:
                with contextlib.suppress(OSError):
                    os.remove(cancel_file)
            if rc == 0:
                _JSON_CACHE.clear()
                _RANGE_CACHE.clear()
                _forget_card_caches(set_code)
                return set_status(set_code)
            if rc == calcproc.EXIT_BUSY:
                raise SetBusy(tail.strip().splitlines()[-1] if tail.strip() else f"{set_code} is already being calculated")
            if rc == calcproc.EXIT_CANCELLED or (cancel is not None and cancel.is_set()):
                raise Cancelled()
            if rc == calcproc.EXIT_ERROR:
                raise CalculationError(tail or f"{set_code}: the calculation failed")
            what = f"{set_code}: the calculation process crashed (exit code {rc & 0xFFFFFFFF:#x}, a native error in a compiled library)"
            if attempt < retries:
                log.warning("%s; retrying\n%s", what, tail[-4000:])
                if progress:
                    progress(0.0, "The calculation process crashed; retrying")
                continue
            raise CalculationError(f"{tail[-8000:]}\n{what}, {retries + 1} times")
    raise AssertionError("unreachable")


def pages_prepared(set_code: str) -> bool:
    """Whether the set's slow pages (Draft report, Format Discovery, ...) are worked out already (see `sealed_lab.prepare`)."""
    from sealed_lab import prepare

    return prepare.pages_prepared(set_code)


def prepare_pages(set_code: str, progress: Progress | None = None, cancel: threading.Event | None = None) -> None:
    """Work them out in a low-priority process of its own."""
    from sealed_lab import prepare

    _guard(set_code)
    prepare.prepare_isolated(set_code, progress=progress, cancel=cancel)


_CARD_INFO_CACHE: dict[str, tuple[int, dict[int, dict]]] = {}


def card_info(set_code: str) -> dict[int, dict]:
    """{card_id: {name, mana_value, is_creature, is_land, colors, rarity, types, cost, is_basic, produces}} for every card
    of the set (basics included).

    Read from the MODEL's own card table when a model exists (its dense ids are the ones the model, the builder and the pool
    parser use; the corpus table can differ after a cancelled or failed Calculate rebuilt the corpus), else from the corpus card
    table (works before a model exists); cached until the table changes."""
    import polars as pl

    mp = config.model_dir(set_code.upper()) / "cards.parquet"
    p = mp if (mp.exists() and (config.model_dir(set_code.upper()) / "meta.json").exists()) else         config.corpus_dir(set_code.upper()) / "cards.parquet"
    if not p.exists():
        return {}
    key = str(p)
    stamp = p.stat().st_mtime_ns
    with _CACHE_LOCK:
        hit = _CARD_INFO_CACHE.get(key)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    try:
        df = pl.read_parquet(p)
    except Exception:  # noqa: BLE001 - a damaged model table: fall back to the corpus
        log.warning("card table %s unreadable; using the corpus card table", p, exc_info=True)
        p = config.corpus_dir(set_code.upper()) / "cards.parquet"
        if not p.exists():
            return {}
        df = pl.read_parquet(p)
        key, stamp = str(p), p.stat().st_mtime_ns

    def cost(r: dict) -> str:
        pips = "".join(c * int(r.get(f"pip_{c}") or 0) for c in "WUBRG")
        gen = int(r.get("generic") or 0)
        return (str(gen) if gen or not pips else "") + pips if not r.get("is_land") else ""

    info = {int(r["card_id"]): dict(name=r["name"], mana_value=float(r["mana_value"] or 0.0), is_creature=bool(r["is_creature"]),
                                    is_land=bool(r["is_land"]), colors=r["colors"] or "", rarity=r.get("rarity") or "",
                                    types=r.get("types") or "", cost=cost(r), is_basic=bool(r.get("is_basic")),
                                    produces=r.get("produces") or "")
            for r in df.iter_rows(named=True)}
    with _CACHE_LOCK:
        _CARD_INFO_CACHE[key] = (stamp, info)
    return info


# ---------------------------------------------------------------------------------------------
# card deck search (read-only over the corpus; sealed_lab/deck_search.py)
# A provisional set (17Lands pick files only) has no corpus: its Deck search reads the draft decks rebuilt from the pick data
# (`provisional.build_pick_decks`, next to the model) through the same calls below; what needs game-by-game data (similar Sealed pools,
# rebuilds, sideboarding) keeps raising `provisional.UNAVAILABLE`.
# ---------------------------------------------------------------------------------------------

def card_play_rates(set_code: str) -> dict[int, dict]:
    """`{card_id: {eligible, played, rate, marker, tip}}` for nonland cards rarely played (< 15% of >= 50 in-color Sealed runs).
    Cached next to the model (`play_rates.parquet`); factual display note only, never alters card values or builder choices."""
    from sealed_lab import play_rates

    _guard(set_code)
    return play_rates.rarely_played_notes(set_code.upper())


def deck_search_cards(set_code: str) -> list[str]:
    """The set's non-basic card names in its corpus, sorted (the search box's autocomplete)."""
    from sealed_lab import deck_search

    _guard(set_code)
    return deck_search.card_names(set_code)


def deck_search_events(set_code: str) -> list[dict]:
    """[{event, label, fmt, bo3, max_wins, n_runs, n_games}]: the 17lands events in the set's corpus, Premier Draft first."""
    from sealed_lab import deck_search

    _guard(set_code)
    return deck_search.events(set_code)


def search_decks(set_code: str, card: str | int | None = None, events: list[str] | None = None, sort: str = "result",
                 min_games: int = 3, min_card_share: float = 0.5, limit: int = 200, offset: int = 0, **filters) -> dict:
    """Real decks (17lands runs) of the set matching card/deck constraints, filtered and sorted, with corpus-wide analytics.
    See `deck_search.search` for all supported filter kwargs.  Raises ValueError for an unknown card name."""
    from sealed_lab import deck_search

    _guard(set_code)
    return deck_search.search(set_code, card, events=events, sort=sort, min_games=min_games, min_card_share=min_card_share,
                              limit=limit, offset=offset, **filters)


def deck_model_scores(set_code: str, progress: Progress | None = None, cancel: threading.Event | None = None) -> int:
    """Score the set's real Sealed decks with its model for the "Model score" sort of `search_decks` (once per model and corpus,
    about a minute or two for a big set; cached).  Returns how many decks have a score.  ValueError when the set has no model."""
    from sealed_lab import deck_search

    _guard(set_code)
    return deck_search.model_scores(set_code, progress=progress, cancel=cancel).height


def has_deck_model_scores(set_code: str) -> bool:
    """True when the "Model score" sort of `set_code` is instant (its decks were already scored for the current model)."""
    from sealed_lab import deck_search

    return deck_search.cached_model_scores(set_code) is not None


def search_similar_pools(set_code: str, pool_counts: dict, events: list[str] | None = None,
                         min_skill: float | None = None, trophy_only: bool = False,
                         limit: int = 50, min_games: int = 3, days: int | None = None) -> dict:
    """Closest real 17Lands Sealed pools to `pool_counts` ({card_name_or_id: copies}), with build color breakdown."""
    from sealed_lab import deck_search

    _guard(set_code)
    _needs_game_data(set_code)
    return deck_search.similar_pools(set_code, pool_counts, events=events, min_skill=min_skill,
                                     trophy_only=trophy_only, limit=limit, min_games=min_games, days=days)


def search_rebuilds(set_code: str, card: str | int | None = None, events: list[str] | None = None,
                    min_skill: float | None = None, rescue_only: bool = False, color_pivot_only: bool = False,
                    limit: int = 200, offset: int = 0, days: int | None = None, min_changes: int = 5,
                    sort_by: str = "default", sort_desc: bool = True) -> dict:
    """Runs where the player meaningfully rebuilt their deck mid-run (`>= min_changes` non-basic cards changed; default 5),
    with per-build Cut/Added diffs and Before -> After model scores when cached."""
    from sealed_lab import deck_search

    _guard(set_code)
    _needs_game_data(set_code)
    return deck_search.search_rebuilds(set_code, card=card, events=events, min_skill=min_skill,
                                       rescue_only=rescue_only, color_pivot_only=color_pivot_only,
                                       limit=limit, offset=offset, days=days, min_changes=min_changes,
                                       sort_by=sort_by, sort_desc=sort_desc)


def search_sideboarding(set_code: str, card: str | int | None = None, events: list[str] | None = None,
                        my_colors: str | None = None, opp_colors: str | None = None,
                        on_play: bool | None = None, min_skill: float | None = None,
                        limit: int = 100, days: int | None = None,
                        pool_cards: list[str | int] | None = None) -> dict:
    """Real Bo3 sideboarding diffs (Game 1 -> Game 2/3) paired with Game 1 opponent colors, sorted by strong-pilot frequency."""
    from sealed_lab import deck_search

    _guard(set_code)
    _needs_game_data(set_code)
    return deck_search.search_sideboarding(set_code, card=card, events=events, my_colors=my_colors,
                                           opp_colors=opp_colors, on_play=on_play, min_skill=min_skill,
                                           limit=limit, days=days, pool_cards=pool_cards)


def deck_search_text(set_code: str, result: dict) -> str:
    """Arena import text of one `search_decks` result (main deck + the sideboard when stored)."""
    from sealed_lab import deck_search

    return deck_search.deck_text(result, set_code.upper())


def deck_draft_availability(set_code: str, event: str) -> tuple[bool, str]:
    """Quick check (registry and event only, no file reads) of whether 'Show draft' can run for `(set_code, event)`."""
    from sealed_lab import deck_draft as _dd

    return _dd.availability(set_code, event)


def deck_draft(set_code: str, event: str, draft_id: str, *, cancel: threading.Event | None = None) -> dict:
    """Pick-by-pick review of one Deck Search draft run from local registered 17Lands pick files.

    Returns the same shape as `my_event_review` plus `disclaimer`, `event`, `draft_id`, `rank`, `wins`, `losses`, `record`,
    `win_rate_bucket`, `win_rate_range`, `pick_two`, and per-row `pack_cards`, `picks`, and `pack_ranked`.
    """
    from sealed_lab import deck_draft as _dd

    _guard(set_code)
    return _dd.deck_draft(set_code, event, draft_id, cancel=cancel)


def report_path(set_code: str) -> Path | None:
    p = config.model_dir(set_code.upper()) / "report.html"
    return p if p.exists() else None


# ---------------------------------------------------------------------------------------------
# deck tools (delegated; implemented in sealed_lab.deck)
# ---------------------------------------------------------------------------------------------

def build_pool(set_code: str, text: str, fmt: str = "bo3", n_decks: int = 3, min_diff: int = 10,
               progress: Progress | None = None, cancel: threading.Event | None = None,
               locked: dict | list | set | None = None, excluded: dict | list | set | None = None,
               name_overrides: dict[str, str] | None = None) -> BuildResult:
    """Deck FAMILIES from an Arena pool export (see deck/families.py): `n_decks` is the maximum number of families returned (the GUI
    uses 5); `BuildResult.decks` are their representatives, best first, `p_best` their P(best) over the model's bootstrap draws,
    `families` the details (core / flex cards, gap to #1 with interval).  With `n_decks=1`, or a model without draws, only the single
    best deck is searched (`min_diff` then only applies to the old "decks >= min_diff cards apart" fallback).
    `locked` ({name or card_id: copies}, or a list = 1 copy each) must be in every returned deck, `excluded` (names or card_ids) in none.
    `name_overrides` ({pasted name: card name the user confirmed, "" = leave the card out}) corrects misspelt names (see `check_pool`);
    when the text is an Arena deck export with Deck and Sideboard sections the Deck is evaluated too (`BuildResult.user_deck`).
    Raises `SetBusy` while the set is being recalculated."""
    _guard(set_code)
    try:
        from sealed_lab.deck import builder
    except ImportError as e:
        raise NotImplementedError("deck builder is not implemented yet") from e
    play_limits.ensure(set_code.upper(), progress, cancel)
    if config.is_draft_format(fmt):
        deck_fit.ensure(set_code, progress, cancel)
    return builder.build_pool(set_code.upper(), text, fmt, n_decks=n_decks, min_diff=min_diff, progress=progress,
                              cancel=cancel, locked=locked, excluded=excluded, name_overrides=name_overrides)


def score_deck(set_code: str, text: str, fmt: str = "bo3", name_overrides: dict[str, str] | None = None,
               search: bool = True) -> ScoreResult:
    """Score a pasted deck (Deck section of the Arena export): 0-100 score, win rates, expected wins.

    `search=False` is the fast path: the sideboard is not searched for a better build (no efficiency / alternative), but
    `ScoreResult.pool` still holds deck + sideboard for the visual builder.  `name_overrides` as in `build_pool`."""
    _guard(set_code)
    try:
        from sealed_lab.deck import score
    except ImportError as e:
        raise NotImplementedError("deck scorer is not implemented yet") from e
    if search:
        play_limits.ensure(set_code.upper())
    if config.is_draft_format(fmt):
        deck_fit.ensure(set_code)
    return score.score_deck(set_code.upper(), text, fmt, name_overrides=name_overrides, search=search)


def export_arena(deck: DeckEval, sideboard: dict[str, int] | None = None, set_code: str | None = None) -> str:
    try:
        from sealed_lab.deck import arena
    except ImportError as e:
        raise NotImplementedError("Arena export is not implemented yet") from e
    text = arena.export_arena(deck, sideboard, set_code)
    return _real_names(text, set_code) if set_code else text


def _real_names(text: str, set_code: str) -> str:
    """Arena spelling for names 17lands wrote with '?' for a lost letter ("Bespoke B?" -> "Bespoke Bō", from `front_name`)."""
    if "?" not in text:
        return text
    try:
        from sealed_lab.deck import builder

        cards = builder.load_model(set_code.upper()).cards
        fix = {n.split(" // ")[0].strip(): f for n, f in zip(cards["name"].to_list(), cards["front_name"].to_list())
               if "?" in n and f and "?" not in f}
    except Exception:  # noqa: BLE001 - the export still works with the 17lands spelling
        log.warning("_real_names: failed, carrying on without it", exc_info=True)
        return text
    out = []
    for line in text.split("\n"):
        head, _, nm = line.partition(" ")
        out.append(f"{head} {fix[nm]}" if head.isdigit() and nm in fix else line)
    return "\n".join(out)


def evaluate_deck(set_code: str, deck: dict[int, int], fmt: str = "bo3") -> DeckEval:
    """Evaluate a deck given as {card_id: copies} (basics included). Fast (~tens of ms): used for live editing."""
    from sealed_lab.deck import builder

    _guard(set_code)
    model = builder.load_model(set_code.upper())
    if fmt not in model.formats:
        raise ValueError(f"format {fmt!r} is not available for {model.set_code}")
    deck = {int(k): int(v) for k, v in deck.items() if v > 0}
    if not deck:
        raise ValueError("the deck is empty")
    return model.evaluate(deck, fmt)


def card_values(set_code: str, fmt: str = "bo3", deck: dict[int, int] | None = None, cids: list[int] | None = None) -> dict[int, dict]:
    """{card_id: {beta, low_data}} for every non-basic card: beta is the per-copy log-odds effect (draw 0).

    With `deck` ({card_id: copies}) every entry (or only `cids`) also carries what ONE ADDED copy would contribute to THIS deck under
    the deployed model: `value_pp` (change of the game win rate), `castable` (its castability in this deck, None for lands or a
    model without the castability layer) and `contrib` (logit: beta x castability + the dead-cards term). It runs the castability
    engine once per card (a few ms each): call it from a background thread."""
    import numpy as np

    from sealed_lab.deck import builder

    _guard(set_code)
    model = builder.load_model(set_code.upper())
    if fmt not in model.formats:
        return {}
    beta = model.card_beta(fmt)
    c = model.cards.sort("card_id")
    basic = c["is_basic"].to_numpy()
    expo = c[f"exposure_{fmt}"].to_numpy() if f"exposure_{fmt}" in c.columns else np.zeros(len(beta))
    ids = range(len(beta)) if cids is None else [int(i) for i in cids if 0 <= int(i) < len(beta)]
    out = {i: dict(beta=float(beta[i]), low_data=bool(expo[i] < 2000)) for i in ids if not basic[i]}
    if deck:
        for i, v in model.add_values({int(k): int(n) for k, n in deck.items() if n > 0}, fmt, list(out)).items():
            out[i].update(value_pp=v["value_pp"], castable=v["castable"], contrib=v["contrib"])
    return out


def set_report(set_code: str, fmt: str = "bo3", refresh: bool = False, progress: Progress | None = None,
               cancel: threading.Event | None = None) -> dict:
    """The "Set report" of a set and Sealed format as a JSON-serialisable dict (see `sealed_lab.report`): game length, color pairs
    and splash (skill-adjusted), cards players misjudge.  Computed from the corpus and the model (read-only), cached in the set's cache
    folder under the model's built-at stamp (`refresh=True` recomputes).  Raises `SetBusy` while the set is being recalculated."""
    from sealed_lab import report
    from sealed_lab.deck import builder

    if not config.is_sealed_queue(fmt):
        raise ValueError("the set report is Sealed-only: there is none for the draft formats and the Arena Direct / Qualifier events")
    _guard(set_code)
    _needs_game_data(set_code)
    model = builder.load_model(set_code.upper())
    return report.get_report(set_code.upper(), fmt, model=model, refresh=refresh, progress=progress, cancel=cancel)


def evidence_pack(set_code: str, refresh: bool = False, progress: Progress | None = None) -> dict:
    """Compact (<= 150 KB) evidence pack for the written set report (see `sealed_lab.evidence_pack`): replicated Strong/Likely
    tables, full `facts`/`noclear` IDs for `report_check`, and local Scryfall `card_context` for referenced cards only.
    Strictly read-only (never writes caches to app home and never makes network calls)."""
    from sealed_lab import evidence_pack as EP

    _guard(set_code)
    _needs_game_data(set_code)
    return EP.build_evidence_pack(set_code.upper(), refresh=refresh, read_only=True, progress=progress)


def mulligan_summary(set_code: str, fmt: str = "bo3", refresh: bool = False) -> dict:
    """Purely descriptive opening-hand (`candidate_hand_1`) keep / mulligan rates per card from replay data (minimum 200 hands,
    95% Wilson intervals; no win rates or causal labels).  Returns `available=False` for sets without replay data (e.g. ECL, FRA)."""
    from sealed_lab import mulligan_summary as M

    _guard(set_code)
    _needs_game_data(set_code)
    return M.mulligan_summary(set_code.upper(), fmt, refresh=refresh)


def draft_sleepers(set_code: str, refresh: bool = False) -> dict:
    """Purely descriptive Draft value-vs-pick-position analysis ("drafted later / earlier than its value" and early-vs-late ATA drift).

    Uses Draft-stage card values when PremierDraft games exist, otherwise `beta_bo1` (including provisional pick-only sets).
    Cached next to the model at `sets/<SET>/model/draft_sleepers.json`; returns `available=False` when no PremierDraft pick file exists."""
    from sealed_lab import draft_insights as D

    _guard(set_code)
    return D.draft_sleepers(set_code.upper(), refresh=refresh)


def pool_luck(set_code: str, fmt: str = "bo1", refresh: bool = False) -> dict:
    """Descriptive 'Pool luck' analysis for a Sealed format: 5-fold out-of-fold pool strength by fifth,
    skill-adjusted best vs worst fifth with 95% range, and 100+-game player comparison when enough events exist."""
    from sealed_lab import pool_luck as PL

    _guard(set_code)
    return PL.pool_luck(set_code.upper(), fmt, refresh=refresh)


def splash_economics(set_code: str, fmt: str = "bo3", refresh: bool = False) -> dict:
    """Observed splash vs no-splash win-rate differences by fixer count (0–2, 3, 4+ fixers), matched on pilot skill,
    main color pair, and non-splash deck quality, plus split-half-replicated per-fixer-card breakdown."""
    from sealed_lab import splash_economics as SE

    _guard(set_code)
    _needs_game_data(set_code)
    return SE.splash_economics(set_code.upper(), fmt, refresh=refresh)


def format_compare(set_code: str, pair: str = "bo1", refresh: bool = False) -> dict:
    """Each card's value in Sealed next to its value in Draft ("Sealed vs Draft" page of the Format Explorer): pair "bo1" (Sealed Bo1 vs
    Premier Draft) or "bo3" (Sealed Bo3 vs Traditional Draft), the difference and how sure the data is about which format is better.
    Purely descriptive: skill-adjusted in-hand effects from each format's own corpus games, with a certainty that allows for the
    number of cards compared (see `sealed_lab.format_compare`); `available=False` with a plain `reason` when a side has no games or
    the set has no game data.  Cached in the set's cache folder."""
    from sealed_lab import format_compare as FC

    _guard(set_code)
    return FC.compare(set_code.upper(), pair, refresh=refresh)


def pair_cards(set_code: str, fmt: str = "draft", refresh: bool = False) -> dict:
    """How each card does in each two-color pair (the Format Explorer chart): skill-adjusted in-hand effects, shrunk toward 0.
    Purely descriptive; the model and the builder do not use it (Live pick's default order uses its plain Draft win rates once your colors are clear).  A set with only 17Lands pick files gets Draft numbers
    from its rebuilt runs (in deck, not in hand); `available=False` without either."""
    from sealed_lab import pair_cards as PC

    _guard(set_code)
    return PC.pair_cards(set_code.upper(), fmt, refresh=refresh)


def pair_specialists(set_code: str, fmt: str = "draft", refresh: bool = False) -> dict:
    """Single-color and colorless cards that do clearly better in some two-color pairs than in others ("Pair specialists" page of the
    Format Discovery tab), with a certainty that allows for many cards being tested at once (see `sealed_lab.pair_specialists`).  Built from
    `pair_cards`; purely descriptive.  `available=False` with a plain `reason` when that data is missing for the format."""
    from sealed_lab import pair_specialists as PS

    _guard(set_code)
    return PS.pair_specialists(set_code.upper(), fmt, refresh=refresh)


def deck_themes(set_code: str, refresh: bool = False) -> dict:
    """Cards whose worth depends on how many cards of one kind the deck has ("Theme cards" view of the Format Discovery tab; see
    `sealed_lab.deck_theme_stats`), from all Draft and Sealed games of the set.  `available=False` with a plain `reason` without them."""
    from sealed_lab import deck_theme_stats as DT

    _guard(set_code)
    sc = set_code.upper()
    d = DT.deck_themes(sc, refresh=refresh)
    try:
        comp = model_components(sc).get("themes")
    except Exception:  # noqa: BLE001 - no model yet: the list stands without the line about the Deck Builder
        return d
    return dict(d, note=f"{d['note']} {DT.use_text(sc, comp)}") if d.get("available") else d


def when_to_play(set_code: str, refresh: bool = False) -> dict:
    """What sets the decks that play a card apart from the decks that leave it in the sideboard ("When to play it" view of the Format Discovery
    tab; see `sealed_lab.when_to_play`), from all Draft and Sealed events of the set.  `available=False` with a plain `reason` without them."""
    from sealed_lab import when_to_play as WP

    _guard(set_code)
    return WP.when_to_play(set_code.upper(), refresh=refresh)


_ASK_CACHE: dict[str, tuple[int, tuple]] = {}


def _ask_words(sc: str) -> tuple:
    """(words, tables, card links) a question about the set needs; the words are kept while the set's card table stays the same."""
    import polars as pl

    from sealed_lab import ask, ask_data
    from sealed_lab.ingest import setinfo

    cd = config.corpus_dir(sc)
    if not all((cd / f"{n}.parquet").exists() for n in ("games", "deck_cards", "cards")):
        raise ValueError(f"{sc} has no 17Lands game data on this computer: questions need the games.")
    t = ask_data.tables(cd)
    stamp = (cd / "games.parquet").stat().st_mtime_ns
    with _CACHE_LOCK:
        hit = _ASK_CACHE.get(sc)
    if hit is None or hit[0] != stamp:
        plays = dict(t.deck_cards.group_by("card_id").agg(pl.col("n").sum()).collect().iter_rows())
        events = tuple(t.games.select(pl.col("event").unique()).collect()["event"].to_list())
        have = [s for s in registry.known_sets() if (config.corpus_dir(s) / "games.parquet").exists()]
        names = {s: str((setinfo.set_metadata([s], fetch=False).get(s) or {}).get("name") or s) for s in have}
        v = ask.Vocab(sc, t.cards, plays, names, events)
        hit = (stamp, (v, ask_data.links(t.cards, v)))
        with _CACHE_LOCK:
            while len(_ASK_CACHE) > 3:
                _ASK_CACHE.pop(next(iter(_ASK_CACHE)))
            _ASK_CACHE[sc] = hit
    v, card_links = hit[1]
    return v, t, card_links


def ask(set_code: str, question: str, fmt: str = "bo1") -> dict:
    """The answer to a question in plain English about a set's 17Lands games ("Ask" page of the Format Discovery tab; see `sealed_lab.ask` for
    the sentences and `sealed_lab.ask_data` for the numbers).  `fmt` ("draft", "bo1", "bo3") is used when the question names no format; a
    question can name another set.  `ok=False` with a plain `message` when it holds nothing to look up or no games answer it."""
    from sealed_lab import ask as A
    from sealed_lab import ask_data

    sc = home = set_code.upper()
    _guard(sc)
    try:
        v, t, card_links = _ask_words(sc)
        other, rest = A.find_set(question, v.sets)
        if other:
            question = rest
        if other and other != sc:
            sc = other
            _guard(sc)
            v, t, card_links = _ask_words(sc)
    except ValueError as e:
        return dict(ok=False, set_code=sc, question=question, read_as="", unread=[], message=str(e), notes=[], counted=[], others=[], next=[])
    d = ask_data.answer(question, v, t, fmt, card_links, _theme_rows(sc))
    if sc != home:                                        # the questions to go on with stay on the set this one named
        d |= {k: [(label, f"{q}, set {sc}") for label, q in d[k]] for k in ("next", "others")}
    return d


def _theme_rows(sc: str) -> list[dict]:
    """The rows of the Theme cards view when it has been worked out (never worked out for a question)."""
    from sealed_lab import deck_theme_stats as DT

    d = DT.cached(sc) or {}
    return d.get("rows") or [] if d.get("available") else []


def ask_examples(set_code: str, fmt: str = "bo1") -> list[str]:
    """Questions to start from, with cards of the set (empty without game data)."""
    from sealed_lab import ask_data

    sc = set_code.upper()
    _guard(sc)
    try:
        v, _t, card_links = _ask_words(sc)
    except ValueError:
        return []
    return ask_data.examples(v, card_links, ask_data.default_format(fmt, v.events))


def discovery(set_code: str, fmt: str = "draft", refresh: bool = False, progress: Progress | None = None) -> dict:
    """The Format Discovery pages' data for one set and format ("draft" = Premier Draft, "bo1" / "bo3" = Sealed): archetypes with
    skill-adjusted effects, popularity and trend, weekly history, archetype profiles and play-rate movers (see
    `sealed_lab.discovery` and docs/format_discovery/PLAN.md).  Purely descriptive; computed once and cached in the set's cache folder.
    `available=False` with a plain `reason` when the format has no model or too few games."""
    from sealed_lab import discovery as DI

    _guard(set_code)
    return DI.discovery(set_code.upper(), fmt, refresh=refresh, progress=progress)


def card_relations(set_code: str, fmt: str, name: str) -> dict:
    """One card in one format: its effect in each color pair, the cards it is most often played with (habit, not strength) and pair
    estimates beyond the two cards' own values, with intervals and a plain note on whether any pair beats chance."""
    from sealed_lab import discovery as DI

    _guard(set_code)
    return DI.card_relations(set_code.upper(), fmt, name)


def archetype_wins(set_code: str, fmt: str = "bo3", refresh: bool = False) -> dict:
    """Purely descriptive 'How each archetype wins' profile from replay data (short <= 7 vs long >= 11 skill-adjusted
    win rates with 95% CI, mean winning turn, mana spent T1-4 vs T5+, creatures cast by T4).  Observed in replay games
    only; the builder does not use these figures.  Returns `available=False` for sets without replay data (e.g. ECL, FRA)."""
    from sealed_lab import archetype_wins as AW

    _guard(set_code)
    _needs_game_data(set_code)
    return AW.archetype_wins(set_code.upper(), fmt, refresh=refresh)


def color_commitment(set_code: str, refresh: bool = False) -> dict:
    """Observed pip-weighted color commitment curve (picks 1..42) and adjusted 'commit early vs stay open' contrast
    from registered PremierDraft pick files.  Cached portably at `sets/<SET>/model/color_commitment.json`."""
    from sealed_lab import color_commitment as CC

    _guard(set_code)
    return CC.color_commitment(set_code.upper(), refresh=refresh)


def draft_rank_picks(set_code: str, refresh: bool = False) -> dict:
    """Purely descriptive Diamond+ vs Bronze–Gold PremierDraft picking differences (Mantel-Haenszel odds ratios stratified by
    calendar week x pack x pick band, minimum 300 sightings per group).  Describes drafting style only — does NOT predict
    undervalued cards.  Returns `available=False` when no PremierDraft pick file is available."""
    from sealed_lab import draft_rank_picks as DRP

    _guard(set_code)
    return DRP.draft_rank_picks(set_code.upper(), refresh=refresh)


def draft_provisional_insights(set_code: str, refresh: bool = False) -> dict:
    """Descriptive PremierDraft pick statistics (ATA, bucketed TWS, wheel probability) available as soon as a PremierDraft
    pick file is registered, plus provisional model values and within-rarity value-vs-pick flags once the provisional
    (or full) model exists."""
    from sealed_lab import draft_provisional as DP

    _guard(set_code)
    return DP.draft_provisional_insights(set_code.upper(), refresh=refresh)


def draft_stats(set_code: str, fmt: str = "bo1", refresh: bool = False) -> dict:
    """Descriptive PremierDraft pick statistics (ATA, pick-band taken-when-seen, wheel probability) paired with model card values
    and value-vs-pick flags (`sealed_lab.draft_stats`).  Returns `available=False` when no PremierDraft pick file or bundled cache exists."""
    from sealed_lab import draft_stats as D

    _guard(set_code)
    return D.draft_stats(set_code.upper(), fmt=fmt, refresh=refresh)


def deck_archetype(set_code: str, fmt: str, deck: dict[int, int]) -> dict:
    """Where a deck sits in the Analysis tab's archetypes (observed in 17lands data; the builder does not use archetypes):
    {available, key, code, label, effect_pp, badge, range, spectrum{shown, end ('a'|'b'|'mid'), a_label, b_label, label, effect_pp, badge,
    states_effect}, text}; {available: False, reason} when there is nothing to say.  Never raises for missing data; reads the STORED report only
    (never computes it) and fits / stores the style projector on first use."""
    if config.is_draft_format(fmt):
        return dict(available=False, reason="The archetype line (it links to the set report) is Sealed-only: not available for draft.")
    if fmt == config.COMPETITIVE_FMT:
        return dict(available=False, reason="The archetype line (it links to the set report) is about the Sealed queues: not available for Arena Direct / Qualifier.")
    try:
        from sealed_lab import archetype_link, report
        from sealed_lab.deck import builder
        from sealed_lab.model import structure

        _guard(set_code)
        sc, deck = set_code.upper(), {int(k): int(v) for k, v in deck.items() if v > 0}
        model = builder.load_model(sc)
        if fmt not in model.formats:
            return dict(available=False, reason=f"No {fmt} model for {sc}.")
        rep = report.read_cached(sc, fmt, report.model_stamp(model))
        if rep is None or rep.get("too_few"):
            return dict(available=False, reason="The analysis of this set and format has not been computed yet.")
        main = structure.deck_colors(deck, model.card_arrays)[0]
        proj = archetype_link.get_projectors(sc, fmt, model, rep)
        return archetype_link.describe(rep, proj, deck, archetype_link._card_vectors(model), main)
    except SetBusy:
        return dict(available=False, reason="The set is being recalculated.")
    except Exception as exc:  # noqa: BLE001 - optional line; logged
        logging.getLogger(__name__).info("deck_archetype failed", exc_info=True)
        return dict(available=False, reason=f"Not available ({type(exc).__name__}).")


def cross_set(sets: list[str] | None = None, refresh: bool = False, progress: Progress | None = None) -> dict:
    """The cross-set lessons (Analysis tab, "All sets"): {facts, lessons, skipped}; see `sealed_lab.cross_set`.  Built from the per-set facts of the sets with a
    model (their STORED analyses only: nothing is calculated).  A set that is being recalculated or has no stored analysis is left out
    and listed in `skipped` ([{set, reason}]).  `refresh` is accepted for compatibility and ignored (it would compute reports)."""
    from sealed_lab import cross_set as X

    return X.build_cross(sets, refresh=False, progress=progress, cached_only=True, busy=lambda s: s in calculating_sets() or _calculating_elsewhere(s) is not None)


def written_report(set_code: str | None = None) -> dict:
    """The written report of a set (Report tab): {text, meta, outdated, available}.  `text`/`meta` are None when the set has none;
    `outdated`: the statistics it was written from differ from the cached analysis now; `available`: sets that have a written report."""
    from sealed_lab import written_report as W

    out: dict = dict(text=None, meta=None, outdated=False, available=W.available())
    if set_code:
        hit = W.load(set_code)
        if hit:
            out.update(text=hit["text"], meta=hit["meta"],
                       outdated=W.outdated(hit["meta"], W.current_stamps(set_code, like=hit["meta"].get("stamp"))))
    return out


def export_set_html(set_code: str) -> str:
    """One self-contained HTML page with the written report and the STORED Analysis (Bo1 and Bo3) of a set (see `sealed_lab.export_html`).
    Never computes anything: a format whose analysis is not stored is listed as "not computed"."""
    from sealed_lab import export_html, report

    sc = set_code.upper()
    st = set_status(sc)
    reports: dict = {}
    for fmt in [x for x in (st.formats or []) if config.is_sealed_queue(x)]:          # (the report is about the Sealed queues only)
        reports[fmt] = report.read_cached(sc, fmt, f"{st.built_at or ''}|v{report.REPORT_VERSION}")
    written = written_report(sc)
    return export_html.export_set_html(sc, written, reports, ((written.get("meta") or {}).get("facts")))


def cheat_sheet(set_code: str, fmt: str = "bo3") -> str:
    """The set's one-page printable cheat sheet (HTML, see `sealed_lab.cheatsheet`) for a Sealed format: from the set report (its cache when
    it is there), the card table and the card values of the deployed model.  Raises `SetBusy` while the set is being recalculated and
    ValueError when the format has no report."""
    from sealed_lab import cheatsheet

    sc = set_code.upper()
    rep = set_report(sc, fmt)
    if rep.get("too_few"):
        raise ValueError(f"not enough {fmt} games of {sc} for a cheat sheet")
    return cheatsheet.cheat_sheet_html(sc, fmt, rep, card_info(sc), card_values(sc, fmt))


def export_archetype_dossier(set_code: str, fmt: str = "bo3") -> str:
    """Standalone, printable per-archetype HTML dossier for a set and Sealed format (see `sealed_lab.dossier`).
    Strictly read-only on the corpus, model, and replay shards.  Raises `SetBusy` while the set is being recalculated and
    ValueError for provisional sets or formats with too few games."""
    from sealed_lab import dossier

    sc = set_code.upper()
    _guard(sc)
    _needs_game_data(sc)
    return dossier.export_archetype_dossier(sc, fmt)


def card_image(set_code: str, name: str, fetch: bool = True) -> str | None:
    """Local path of the card's image (downloaded from Scryfall and cached on first use), or None."""
    from sealed_lab.ingest.images import fetch_image

    p = fetch_image(set_code.upper(), name, fetch=fetch)
    return str(p) if p is not None else None


def prefetch_images(set_code: str, names: list[str]) -> int:
    """Resolve the image URLs of many cards at once (2 API calls per 75 cards) so later card_image calls only hit
    Scryfall's image CDN. Returns how many URLs were added. Never raises."""
    from sealed_lab.ingest.images import resolve_urls

    return resolve_urls(set_code.upper(), list(names))


def build_from_pool(set_code: str, pool: dict[int, int], fmt: str = "bo3", n_decks: int = 1, min_diff: int = 10,
                    progress: Progress | None = None, cancel: threading.Event | None = None,
                    locked: dict | list | set | None = None, excluded: dict | list | set | None = None,
                    colors: str | None = None) -> BuildResult:
    """`build_pool` for a pool already given as {card_id: copies} (the visual builder's "Build" button).  `colors` ("BR"): the
    only colors the deck may use, None or "" for any (colorless cards always; a hybrid card when the colors pay for it).

    Always the same search as the Pool tab (deck families over the bootstrap draws), also for n_decks=1: the classic
    single search is on average 0.5-0.8 pp worse, so a rebuild without locks could otherwise return a weaker deck than
    the one it started from."""
    from sealed_lab.deck import builder

    _guard(set_code)
    play_limits.ensure(set_code.upper(), progress, cancel)
    if config.is_draft_format(fmt):
        deck_fit.ensure(set_code, progress, cancel)
    return builder.build_ids(set_code.upper(), {int(k): int(v) for k, v in pool.items()}, fmt, n_decks=n_decks,
                             min_diff=min_diff, progress=progress, cancel=cancel, locked=locked, excluded=excluded,
                             families=True, colors=colors)


def compare_color_pairs(set_code: str, pool: dict[int, int], fmt: str = "bo3", progress: Progress | None = None,
                        cancel: threading.Event | None = None, locked: dict[int, int] | None = None,
                        excluded: set[int] | list[int] | None = None, on_row: Callable | None = None) -> list:
    """The best deck of each of the ten color pairs (`deck.pairs.PairRow`), highest win rate first; `on_row` gets each one when it is done."""
    from sealed_lab.deck import pairs

    _guard(set_code)
    play_limits.ensure(set_code.upper(), progress, cancel)
    if config.is_draft_format(fmt):
        deck_fit.ensure(set_code, progress, cancel)
    return pairs.compare(set_code.upper(), {int(k): int(v) for k, v in pool.items()}, fmt, progress, cancel, locked=locked or None,
                         excluded=set(excluded or ()) or None, on_row=on_row)


def playable_count(set_code: str, pool: dict[int, int], colors: str) -> int:
    """How many nonland cards of the pool a deck of only `colors` can play (colorless and hybrid cards as in `build_from_pool`)."""
    from sealed_lab.deck import builder

    _guard(set_code)
    return builder.count_playables(builder.load_model(set_code.upper()), {int(k): int(v) for k, v in pool.items()},
                                   builder.normal_colors(colors) or builder.COLORS)


def explain_deck(set_code: str, deck: dict[int, int], fmt: str = "bo3"):
    """`DeckExplanation`: waterfall from the average real build of the format to this deck (see deck/explain.py)."""
    from sealed_lab.deck import builder, explain

    _guard(set_code)
    model = builder.load_model(set_code.upper())
    if fmt not in model.formats:
        raise ValueError(f"format {fmt!r} is not available for {model.set_code}")
    return explain.explain_deck(model, {int(k): int(v) for k, v in deck.items() if v > 0}, fmt)


def swap_analysis(set_code: str, deck: dict[int, int], pool: dict[int, int], fmt: str = "bo3",
                  locked: dict[int, int] | None = None, excluded: set[int] | None = None,
                  cancel: threading.Event | None = None, on_partial: Callable | None = None):
    """`SwapAnalysis`: best replacement of every deck card from the sideboard, best slot of every sideboard card,
    value above replacement and the top suggested swaps (progressive through `on_partial`; raises Cancelled)."""
    from sealed_lab.deck import builder, explain

    _guard(set_code)
    model = builder.load_model(set_code.upper())
    if fmt not in model.formats:
        raise ValueError(f"format {fmt!r} is not available for {model.set_code}")
    return explain.swap_analysis(model, {int(k): int(v) for k, v in deck.items() if v > 0},
                                 {int(k): int(v) for k, v in pool.items() if v > 0}, fmt, locked=locked,
                                 excluded=excluded, cancel=cancel, on_partial=on_partial)


def model_components(set_code: str) -> dict:
    """What the optional model layers did in the last calculation: {name: {applied, mode, reason, gain: {fmt: {gain, lo, hi}}}}
    for 'synergy', 'archcond', 'matchups', 'attributes', 'crossset' and 'recency' (empty dict without a model)."""
    meta = _read_json(config.model_dir(set_code.upper()) / "meta.json") or {}
    return {k: meta[k] for k in ("synergy", "archcond", "matchups", "attributes", "crossset", "recency", "archetypes", "manasim", "castability", "extra_draft", "playdraw", "oppflags", "pickprior", "themes") if k in meta}


def calibration_note(set_code: str, fmt: str) -> dict | None:
    """Absolute-level error of the model's win rates on the newest events (the hold-out of the last Calculate):
    {level_pp (observed minus predicted game win rate, pp), lo, hi (95% CI), logit, n_games, holdout_start, significant,
    base_rate_train, base_rate_holdout}, or None when the format had no hold-out.  Positive = the model UNDER-predicted the level.
    The level matters for absolute numbers (game / match win rate, expected wins); rankings and scores do not depend on it."""
    meta = _read_json(config.model_dir(set_code.upper()) / "meta.json") or {}
    v = (meta.get("validation") or {}).get(fmt) or {}
    cal = v.get("calibration") or {}
    if v.get("status") != "ok" or cal.get("level_pp") is None:
        return None
    lo, hi = cal.get("level_pp_ci") or (None, None)
    return dict(level_pp=float(cal["level_pp"]), lo=lo, hi=hi, logit=cal.get("level_logit"), n_games=cal.get("n"),
                holdout_start=v.get("holdout_start"), significant=bool(lo is not None and (lo > 0 or hi < 0)),
                base_rate_train=v.get("base_rate_train"), base_rate_holdout=v.get("base_rate_holdout"))


def synergies(set_code: str, deck: dict[int, int], pool: dict[int, int] | None = None, fmt: str = "bo3"):
    """`insight.SynergyView`: reliable card-pair synergies inside the deck and sideboard cards that would add one."""
    from sealed_lab.deck import builder, insight

    _guard(set_code)
    model = builder.load_model(set_code.upper())
    return insight.synergy_view(model, {int(k): int(v) for k, v in deck.items() if v > 0},
                                {int(k): int(v) for k, v in (pool or {}).items() if v > 0}, fmt)


def deck_fit_view(set_code: str, deck: dict[int, int], pool: dict[int, int] | None = None, fmt: str = "bo3"):
    """`fitview.FitView`: how often players with such a deck play each card, what it goes with, and the nearest real decks with their records."""
    from sealed_lab.deck import builder, fitview

    _guard(set_code)
    return fitview.view(builder.load_model(set_code.upper()), {int(k): int(v) for k, v in deck.items() if v > 0},
                        {int(k): int(v) for k, v in (pool or {}).items() if v > 0}, fmt)


def archetype_of(set_code: str, deck: dict[int, int], fmt: str = "bo3"):
    """`insight.ArchetypeMatch`: nearest archetype of a deck, similarity, its observed win rate (shrunk, with CI) and the
    signature cards the deck lacks."""
    from sealed_lab.deck import builder, insight

    _guard(set_code)
    model = builder.load_model(set_code.upper())
    return insight.archetype_of(model, {int(k): int(v) for k, v in deck.items() if v > 0}, fmt)


def sideboard_plan(set_code: str, deck: dict[int, int], pool: dict[int, int], fmt: str = "bo3",
                   locked: dict[int, int] | None = None, excluded: set[int] | None = None,
                   cancel: threading.Event | None = None):
    """`matchups.SideboardPlan`: per opponent color pair the reliable in/out swaps for this build, and the sideboard cards to
    mark. status 'not_supported' (with a plain-language message) when the matchup layer did not pass its hold-out test."""
    from sealed_lab.deck import builder, matchups

    _guard(set_code)
    model = builder.load_model(set_code.upper())
    return matchups.plan_for(model, {int(k): int(v) for k, v in deck.items() if v > 0},
                             {int(k): int(v) for k, v in pool.items() if v > 0}, fmt, locked=locked, excluded=excluded, cancel=cancel)


def playdraw_plan(set_code: str, deck: dict[int, int], pool: dict[int, int], fmt: str = "bo3", on_play: bool | None = None,
                  locked: dict[int, int] | None = None, excluded: set[int] | None = None, cancel: threading.Event | None = None):
    """`playdraw.PlayDrawPlan`: Bo3 games-2-3 swaps X -> Y that reliably help on the play / on the draw for this build (>= 0.5 pp and
    P(gain > 0) >= 0.90 over the bootstrap draws). status 'not_supported' when the play/draw layer did not pass its hold-out test."""
    from sealed_lab.deck import builder, playdraw

    _guard(set_code)
    model = builder.load_model(set_code.upper())
    return playdraw.playdraw_plan(model, {int(k): int(v) for k, v in deck.items() if v > 0},
                                  {int(k): int(v) for k, v in pool.items() if v > 0}, fmt, on_play=on_play, locked=locked,
                                  excluded=excluded, cancel=cancel)


def import_arena_log(set_code: str | None = None, log_dir: str | None = None, include_draft: bool = False,
                     course_key: tuple | None = None):
    """`ArenaPool` of the most recent Sealed event in Arena's Player.log (Arena-export text in `.text`); with `include_draft` a draft
    event (Premier / Trad / Quick Draft) that is more recent is imported instead (`.kind` == "draft", `.draft_fmt` "dbo1" / "dbo3");
    with `course_key` (the watcher's offer) exactly that event.

    Raises `sealed_lab.deck.arenalog.ArenaLogError` subclasses with user-facing messages."""
    from sealed_lab.deck import arenalog

    return arenalog.import_pool(set_code.upper() if set_code else None, log_dir=log_dir, include_draft=include_draft,
                                course_key=course_key)


def refresh_my_events(log_dir: str | None = None, http=None, sleep=None) -> dict:
    """Read Arena's logs and merge the Sealed and Draft events they hold into the journal of "My events" (never forgets an event).
    {added, updated, total, warnings, log_found, detailed_logs, last_refresh}; a missing log or detailed logs being off is a warning."""
    from sealed_lab import my_events

    return my_events.update_journal(log_dir, online=True, http=http, sleep=sleep)       # unknown card ids: Scryfall, cached, rate limited


def my_events() -> list[dict]:
    """The journal's events, newest first (see `my_events.list_events`), each with `model_score`: the set model's score of the event's
    deck as the deck scorer gives it (0-100, `SetModel.score_parts`), None when the set has no model, the deck is unknown or the
    model has no such format."""
    from sealed_lab import my_events as _me
    from sealed_lab.deck import builder

    events = _me.list_events()
    for ev in events:
        sc, text = ev.get("set"), _me.deck_text(ev)
        if not sc or not text:
            continue
        try:
            if builder.model_stamp(sc.upper()) is not None:
                ev["model_score"] = float(score_deck(sc, text, ev["fmt"], search=False).deck.score)
        except Exception:  # noqa: BLE001 - a score is optional
            logging.getLogger(__name__).debug("model score of event %s failed", ev.get("key"), exc_info=True)
    return events


NO_PICKS_REASON = ("The picks of this draft are no longer in Arena's logs: Arena keeps only its last few sessions. "
                   "Open My Events within a few days of drafting to keep them.")


def my_event_review(key: str) -> dict:
    """Pick-by-pick review of a draft event of the journal: {available, reason, rows, values_from, note}.  `rows` are
    `live_pick.pick_review` rows (card names from the journal's Arena card names); `available` is False with a `reason` when the event
    is unknown, no draft, has no stored picks, or its set has no model."""
    from sealed_lab import deck_help
    from sealed_lab import live_pick
    from sealed_lab import my_events as _me

    out: dict = dict(available=False, reason="", rows=[], values_from="", note=live_pick.PICK_REVIEW_NOTE,
                     set_code="", values_fmt="", deck_help_pending=False)
    ev = next((e for e in _me.list_events() if e.get("key") == key), None)
    if ev is None:
        out["reason"] = "This event is not in your journal."
    elif ev.get("kind") != "draft":
        out["reason"] = "Only draft events have picks."
    elif not ev.get("picks"):
        out["reason"] = NO_PICKS_REASON
    elif not ev.get("set"):
        out["reason"] = "The set of this event is not known."
    else:
        try:
            rows = live_pick.pick_review(ev["set"], ev.get("fmt") or "dbo1", ev["picks"], names=ev.get("names"))
        except ValueError as e:                            # no model for the set
            out["reason"] = str(e)
        except Exception:  # noqa: BLE001 - the review is optional
            logging.getLogger(__name__).info("pick review of event %s failed", key, exc_info=True)
            out["reason"] = "The pick review could not be made."
        else:
            sc = str(ev["set"]).upper()
            used_fmt = rows[0].get("values_fmt", "") if rows else ""
            pending = bool(used_fmt and deck_help.needs_compute(sc, used_fmt))
            out.update(available=True, rows=rows, values_from=rows[0].get("values_from", "") if rows else "",
                       set_code=sc, values_fmt=used_fmt, deck_help_pending=pending)
    return out


def ensure_deck_help(set_code: str, progress: Progress | None = None, cancel: threading.Event | None = None,
                     n_jobs: int | None = None) -> bool:
    """Compute and cache `deck_help.parquet` for `set_code` if missing or stale (off the GUI thread).

    Returns True when a valid file is available afterwards, False when the set does not use one
    (provisional set or ready-made set without a corpus). Raises `SetBusy` while the set is being calculated."""
    from sealed_lab import deck_help

    _guard(set_code)
    sc = set_code.upper()
    if not deck_help.needs_compute(sc):
        return deck_help.read_cached_df(sc) is not None
    jobs = n_jobs if n_jobs is not None else max(1, min(os.cpu_count() or 1, 6))
    df = deck_help.ensure_deck_help(sc, refresh=False, n_jobs=jobs, progress=progress, cancel=cancel, use_calc_lock=True)
    return df is not None


def refresh_scores(set_code: str, fmt: str, evals: list) -> None:
    """Put the score of already evaluated decks (`DeckEval`, changed in place) on the scale of the set's current files."""
    from sealed_lab.deck import builder

    model = builder.load_model(set_code.upper())
    for d in evals:
        new = model.evaluate({int(c.card_id): int(c.count) for c in d.cards if c.card_id is not None}, fmt)
        for k in ("score", "score_lo", "score_hi", "vs_players", "vs_best", "quality_pp", "quality_rank", "speed"):
            setattr(d, k, getattr(new, k))


def needs_best_decks(set_code: str) -> bool:
    """True when the score of the set's decks still lacks its second half (`best_decks`), or the panel the deck's speed, and it can be computed."""
    from sealed_lab import best_decks, deck_speed

    return best_decks.needs_compute(set_code) or deck_speed.needs_compute(set_code) or deck_fit.needs_compute(set_code)


def ensure_best_decks(set_code: str, progress: Progress | None = None, cancel: threading.Event | None = None, n_jobs: int | None = None) -> bool:
    """Build the best decks of other pools of the set, which the 0-100 score compares with, when they are missing (off the GUI thread, a
    minute or two, once per model), and the numbers behind the deck's speed (seconds).  True when one of them is there afterwards.  Raises
    `SetBusy` while the set is being calculated."""
    from sealed_lab import best_decks, deck_speed

    _guard(set_code)
    speed = False
    if set_code.upper() not in calculating_sets():
        deck_fit.ensure(set_code, cancel=cancel)                     # (first: the best decks are built with it)
        try:
            speed = deck_speed.ensure(set_code, cancel=cancel)
        except (OSError, ValueError, ArithmeticError, pl.exceptions.PolarsError):
            logging.getLogger(__name__).warning("could not work out the deck speed of %s", set_code, exc_info=True)
    if not best_decks.needs_compute(set_code):
        return speed or best_decks.available(set_code)
    return best_decks.ensure(set_code, n_jobs=n_jobs if n_jobs is not None else max(1, min((os.cpu_count() or 2) - 1, 6)), progress=progress, cancel=cancel)


def live_draft_state(log_path: str | None = None) -> dict:
    """Latest live draft pack and already-picked cards parsed from MTG Arena's Player.log.

    Reads the log incrementally (tail-capped); resolving unknown Arena card ids may query Scryfall
    over the network and update the local `arena_ids.json` cache.
    """
    from sealed_lab import live_pick

    return live_pick.live_draft_state(log_path=log_path)


def rank_draft_pack(
    set_code: str,
    pack: list[str | int],
    picked: list[str | int] | None = None,
    fmt: str = "bo1",
    sort: str = "value",
) -> dict:
    """Rank a draft pack by model card value (`beta_<fmt> * 24.75`) and color fit with `picked` (`sort`: one of `live_pick.SORTS`)."""
    from sealed_lab import live_pick

    _guard(set_code)
    return live_pick.rank_pack(set_code.upper(), list(pack), list(picked or []), fmt=fmt, sort=sort)


def card_winrates(set_code: str, fmt: str = "bo1", refresh: bool = False) -> dict:
    """Plain 17Lands-style win rates per card, overall and by deck colors, in the draft queue of `fmt` (see `card_winrates`).  Purely
    descriptive: the model and the default pick order do not use them.  `available=False` with a `reason` without game data."""
    from sealed_lab import card_winrates as CW

    _guard(set_code)
    return CW.card_winrates(set_code.upper(), fmt, refresh=refresh)


def replay_summary(set_code: str, progress: Progress | None = None, cancel: threading.Event | None = None,
                   n_jobs: int | None = None, refresh: bool = False) -> dict:
    """Replay (turn-by-turn) analysis of a set as a JSON-able dict: mana simulator versus real play, tempo / curving out,
    per-card highlights (see `model/replaystats.py`). Ingests the registered replay files incrementally (writes only
    `sets/<SET>/cache/replay/`); cached by file fingerprints. `{"available": False, "reason": ...}` without replay files or corpus."""
    from sealed_lab.model import replaystats

    return replaystats.replay_summary(set_code.upper(), progress, cancel, n_jobs, refresh)


def replay_card_stats(set_code: str, fmt: str = "bo3", n_jobs: int | None = None, refresh: bool = False,
                      progress: Progress | None = None, cancel: threading.Event | None = None) -> dict[int, dict]:
    """{card_id: stats} from replay data for 'bo3' (TradSealed), 'bo1' (Sealed), 'draft' or an event name: n_seen, cast_rate,
    mean_cast_turn, open_cast_turn, wr_cast / wr_deck_nocast (shrunk), cast_gap ... (descriptive, selection-biased)."""
    from sealed_lab.model import replaystats

    return replaystats.replay_card_stats(set_code.upper(), fmt, n_jobs, refresh, progress, cancel)


def render_replay_section(set_code: str, summary: dict | None = None) -> str:
    """HTML fragment (same CSS classes as report.html) for the replay analysis; computes the summary if not given."""
    from sealed_lab.model import replaystats

    return replaystats.render_replay_section(summary if summary is not None else replay_summary(set_code))


# ---------------------------------------------------------------------------------------------
# new 17lands data: check on start, download
# ---------------------------------------------------------------------------------------------

def datasets_data_dir() -> str:
    """Default folder with the 17lands downloads (env SEALED_LAB_DATA_DIR, else the owner's folder, else under the app home)."""
    from sealed_lab.ingest import datasets

    return datasets.default_data_dir()


def check_new_datasets(data_dir: str | None = None, force: bool = False):
    """`datasets.DatasetCheck`: 17lands files that are new, updated (server copy differs from yours) or already on disk but not
    used by the app, for the sets that matter (sets in the app + the newest few; game / replay data of Sealed, TradSealed,
    PremierDraft, TradDraft, draft data optional).  ~2 s, a few requests (HEAD only); never raises: offline gives an empty check
    with `error` set.  `force` ignores the 15-minute cache and the "don't ask again" list."""
    from sealed_lab.ingest import datasets

    return datasets.check(data_dir, force=force)


def download_datasets(items, data_dir: str | None = None, progress: Progress | None = None,
                      cancel: threading.Event | None = None):
    """Download the given `DatasetItem`s (dicts accepted) into `<data_dir>/<SET>/` (stream to `.part`, then rename), register
    them with `add_files` (also the 'unregistered' ones that are already on disk) and report which sets are now stale.
    Returns `datasets.DownloadReport`; a cancel stops cleanly and keeps the files finished so far."""
    from sealed_lab.ingest import datasets

    its = [datasets.DatasetItem(**i) if isinstance(i, dict) else i for i in items]
    rep = datasets.download(its, str(data_dir or datasets.default_data_dir()), progress=progress, cancel=cancel)
    if rep.to_register:
        rep.registered = add_files(rep.to_register)
        sets = sorted({f.set_code for f in rep.registered if f.kind == "game" and f.set_code})
        rep.stale_sets = [s for s in sets if set_status(s).stale]
    return rep


def dismiss_datasets(items) -> None:
    """"Don't ask again for these": the current version of each file stays out of future checks until it changes."""
    from sealed_lab.ingest import datasets

    datasets.dismiss([datasets.DatasetItem(**i) if isinstance(i, dict) else i for i in items])


# ---------------------------------------------------------------------------------------------
# set detection for a pasted pool
# ---------------------------------------------------------------------------------------------

_NAME_INDEX_CACHE: dict[str, tuple[dict, object]] = {}


def _name_index(set_code: str):
    """NameIndex over the set's card table (cached while card_info's table is unchanged); None without a table.

    Built under the cache lock: the set detector and the card-name check of the Pool tab run on two threads at once, and polars
    frames are not safe to construct from several threads at the same time."""
    with _CACHE_LOCK:
        info = card_info(set_code)
        if not info:
            return None
        hit = _NAME_INDEX_CACHE.get(set_code)
        if hit is not None and hit[0] is info:
            return hit[1]
        import polars as pl

        from sealed_lab.deck.names import NameIndex

        ids = sorted(info)
        idx = NameIndex(pl.DataFrame({"card_id": ids, "name": [info[i]["name"] for i in ids],
                                      "is_basic": [bool(info[i].get("is_basic")) for i in ids]}))
        _NAME_INDEX_CACHE[set_code] = (info, idx)
        return idx


def detect_set(text: str) -> dict:
    """Which set does the pasted Arena pool / deck belong to?  {set_code (None: keep the current choice), matched, total,
    runner_up, runner_up_matched, source ('suffix' | 'names' | 'none'), ambiguous, detected_code, message, scores}.

    Order: the `(SET) 123` suffixes of the export (majority vote, mapped to the app's set codes); else name matching against every
    set that has a card table: needs >= 70% of the pool matched and a clear lead over the runner-up (see deck/setdetect.py)."""
    from sealed_lab.deck import setdetect

    indexes = {}
    for s in registry.known_sets():
        idx = _name_index(s)
        if idx is not None:
            indexes[s] = idx
    return setdetect.detect(text, indexes).to_dict()


# ---------------------------------------------------------------------------------------------
# pasted pool: guessed card names
# ---------------------------------------------------------------------------------------------

def check_pool(set_code: str, text: str) -> dict:
    """How the pasted pool / deck reads against the set's card table (see `deck.names.analyse_pool`): {n_copies, matched, guesses
    [{raw, count, section, card_id, name, score, how, candidates [{card_id, name, score}]}], unmatched [...], ignored, has_deck, n_main,
    n_side}.  A guess is a name that only matched approximately; pass the confirmed names to `build_pool(name_overrides=...)`."""
    from sealed_lab.deck import names

    idx = _name_index(set_code.upper())
    if idx is None:
        raise ValueError(f"set {set_code.upper()} has no card table yet: calculate it on the Sets tab")
    return names.analyse_pool(text, idx)


# ---------------------------------------------------------------------------------------------
# tracked data folder
# ---------------------------------------------------------------------------------------------

def set_folders() -> dict[str, str]:
    """{SET: folder} of the sets that read their files from their own folder instead of `<data folder>/<SET>`."""
    from sealed_lab.ingest import folders

    return folders.set_folders()


def set_set_folder(set_code: str, path: str | None) -> None:
    """Point a set at its own folder (None / "" goes back to `<data folder>/<SET>`).  Call `scan_data_folders(track=[set])` afterwards."""
    from sealed_lab.ingest import folders

    folders.set_set_folder(set_code, path)


def scan_data_folders(data_dir: str | None = None, track: list[str] | None = None, skip_sets: list[str] | None = None,
                      progress: Progress | None = None, cancel: threading.Event | None = None):
    """Register the new / changed 17lands files found in the tracked folders (the data folder's sub-folders of the sets the app knows,
    plus per-set folders), cheaply: files whose size and mtime were seen before are skipped.  `track` = sets to start tracking now,
    `skip_sets` = sets being calculated (left alone, reported in `deferred`).  Returns `folders.ScanReport` (added files, changed sets,
    registered files that disappeared = `missing`).  Replay files stay replay files (same detector as `add_files`)."""
    from sealed_lab.ingest import folders

    skip = {s.upper() for s in (skip_sets or ())}
    for s in set(registry.known_sets()) | {t.upper() for t in (track or ())}:      # sets another process is calculating right now
        if s not in skip and _calculating_elsewhere(s) is not None:
            skip.add(s)
    return folders.scan(data_dir or datasets_data_dir(), track=track or (), skip_sets=sorted(skip), progress=progress, cancel=cancel)


def untracked_sets(data_dir: str | None = None) -> list[dict]:
    """Sets that are not tracked yet: [{set_code, folder (a folder with dataset files, or ""), n_local, n_remote, events}] - sub-folders
    of the data folder and sets on 17lands' stored listing (no network)."""
    from sealed_lab.ingest import folders

    return folders.untracked_sets(data_dir or datasets_data_dir())


def untrack_set(set_code: str) -> None:
    """Stop tracking a set: delete what the app keeps for it (APP_HOME/sets/<SET>: registered files, ingested data, model, caches).
    The 17lands files on disk and the set's folder choice are kept, so it can be tracked again.  Raises SetBusy while it is being
    calculated."""
    import shutil

    sc = set_code.upper()
    _guard(sc)
    d = config.set_dir(sc)
    (d / "registry.json").unlink(missing_ok=True)       # untracked from here on, even if a file below cannot be deleted
    _forget_card_caches(sc)
    _JSON_CACHE.clear()
    _RANGE_CACHE.clear()
    try:
        shutil.rmtree(d, ignore_errors=False)
    except FileNotFoundError:
        pass
    except OSError as e:
        raise OSError(f"{sc} is no longer tracked, but some of its files could not be deleted ({e}). "
                      f"Close what uses them and delete {d}") from e


def dataset_files_for_set(set_code: str, data_dir: str | None = None):
    """`DatasetItem`s for the files 17lands lists for a set that are not in the data folder (for the download flow); [] if unlisted."""
    from sealed_lab.ingest import datasets

    return datasets.items_for_set(set_code, data_dir or datasets.default_data_dir())


# ---------------------------------------------------------------------------------------------
# cheap statistics of a set for the Sets tab (registry, corpus manifest, model meta / report: no corpus table is loaded, except
# one column of games.parquet for the date range, cached)
# ---------------------------------------------------------------------------------------------

_JSON_CACHE: dict[str, tuple[int, dict | None]] = {}
_RANGE_CACHE: dict[str, tuple[int, dict]] = {}
_KIND_ORDER = {"game": 0, "replay": 1, "draft": 2, "cards": 3, "scryfall": 4}
COMPONENT_LABELS = {"extra_draft": "Extra draft events (PickTwo / QuickDraft / Contender)", "pickprior": "Cold-start pick prior (LUCE5)",
                    "recency": "Recency weighting", "attributes": "Card-attribute prior", "crossset": "Cross-set prior",
                    "synergy": "Card-pair synergies", "archcond": "Archetype-conditional values", "matchups": "Opponent matchups",
                    "manasim": "Mana simulator v2", "castability": "Castability", "playdraw": "Play/draw card effects",
                    "oppflags": "Opponent color flags", "themes": "Cards that need the right deck (draft)"}


def _file_date(path: str) -> str:
    try:
        return datetime.fromtimestamp(Path(path).stat().st_mtime).strftime("%Y-%m-%d")
    except OSError:
        return ""


def _cached_json(p: Path) -> dict | None:
    try:
        stamp = p.stat().st_mtime_ns
    except OSError:
        return None
    with _CACHE_LOCK:
        hit = _JSON_CACHE.get(str(p))
    if hit is not None and hit[0] == stamp:
        return hit[1]
    d = _read_json(p)
    with _CACHE_LOCK:
        _JSON_CACHE[str(p)] = (stamp, d)
    return d


def _date_ranges(set_code: str) -> dict:
    """{fmt: [first game date, last game date]} from two columns of the corpus games table (cached by file time)."""
    import polars as pl

    p = config.corpus_dir(set_code) / "games.parquet"
    try:
        stamp = p.stat().st_mtime_ns
    except OSError:
        return {}
    with _CACHE_LOCK:
        hit = _RANGE_CACHE.get(str(p))
    if hit is not None and hit[0] == stamp:
        return hit[1]
    out: dict = {}
    try:
        df = (pl.scan_parquet(p).select("fmt", "game_time").filter(pl.col("fmt") != config.EXTRA_SEALED_FMT).group_by("fmt")      # (the extra Sealed events are no model format)
              .agg(pl.col("game_time").min().alias("lo"), pl.col("game_time").max().alias("hi")).collect())
        for r in df.iter_rows(named=True):
            out[str(r["fmt"])] = [str(r["lo"])[:10], str(r["hi"])[:10]]
        lo, hi = (pl.scan_parquet(p).filter((pl.col("fmt") == config.EXTRA_SEALED_FMT) & pl.col("event").is_in(list(config.COMPETITIVE_BO1_EVENTS)))
                  .select(pl.col("game_time").min().alias("lo"), pl.col("game_time").max().alias("hi")).collect().row(0))
        if lo is not None:                                                # the days of the competitive events' own model
            out[config.COMPETITIVE_FMT] = [str(lo)[:10], str(hi)[:10]]
    except Exception:  # noqa: BLE001 - cosmetic
        log.debug("date range of %s unavailable", set_code, exc_info=True)
    with _CACHE_LOCK:
        _RANGE_CACHE[str(p)] = (stamp, out)
    return out


def _top_cards(set_code: str, meta: dict, n: int = 5) -> dict[str, list[dict]]:
    """Best cards per format by the per-copy effect of the model (value of one added copy to an average deck, pp); cards with enough
    data first, cards flagged low_data only to fill up to `n` (and marked)."""
    import math

    import polars as pl

    p = config.model_dir(set_code) / "cards.parquet"
    try:
        df = pl.read_parquet(p)
    except Exception:  # noqa: BLE001
        log.warning("_top_cards: failed, carrying on without it", exc_info=True)
        return {}
    out: dict[str, list[dict]] = {}
    for fmt in meta.get("formats", []):
        col = f"beta_{fmt}"
        if col not in df.columns:
            continue
        ref = ((meta.get("ref") or {}).get(fmt) or {}).get("reference_wr")
        q = min(max(float(ref), 0.05), 0.95) if ref else 0.55
        base = math.log(q / (1 - q))

        def pp(b: float) -> float:
            return 100.0 * (1 / (1 + math.exp(-(base + b))) - q)
        d = df.filter(~pl.col("is_land")).sort(col, descending=True)
        low = f"low_data_{fmt}"
        flags = d[low].to_list() if low in d.columns else [False] * d.height
        rows = d.to_dicts()
        ok = [r for r, f in zip(rows, flags) if not f][:n]
        poor = [r for r, f in zip(rows, flags) if f][:max(0, n - len(ok))]          # only when fewer than n cards have enough data
        out[fmt] = [dict(name=r["name"], pp=pp(float(r[col])), beta=float(r[col]), exposure=int(r.get(f"exposure_{fmt}") or 0),
                         low_data=r in poor) for r in ok + poor]
    return out


def set_overview(set_code: str) -> dict:
    """Facts about a set for the Sets tab, read from the registry, the corpus manifest, the model's meta.json / report.json (cached by
    file time).  Keys: set_code, n_cards, games {fmt: n}, events {fmt: n}, date_range {fmt: [first, last]}, replay_games, files
    [{name, path, kind, event, size, missing}], model (None without a model, else built_at, seconds, formats, n_boot, code_version,
    components [{key, label, applied, mode, reason}], validation {fmt: {...}}, deployed, castability, lam {stage: {lam, lam_se, source}},
    top_cards {fmt: [{name, pp, ...}]}, degraded, has_report)."""
    from sealed_lab.ingest import folders

    set_code = set_code.upper()
    man = _cached_json(config.corpus_dir(set_code) / "manifest.json") or {}
    meta = _cached_json(config.model_dir(set_code) / "meta.json")
    files = registry.files(set_code, include_shared=False)
    gone = set(folders.missing_files(set_code))
    out: dict = dict(set_code=set_code, n_cards=(meta or {}).get("n_cards") or man.get("n_cards"),
                     games=dict(((meta or {}).get("n_games")) or ((man.get("audit") or {}).get("n_games_by_fmt")) or {}),
                     events={}, date_range=_date_ranges(set_code) if man else {}, replay_games=None,
                     files=[dict(name=Path(f.path).name, path=f.path, kind=f.kind, event=f.event or "", fmt=f.fmt or "",
                                 size=f.size, note=f.note, date=_file_date(f.path), missing=f.path in gone) for f in
                            sorted(files, key=lambda f: (_KIND_ORDER.get(f.kind, 9), f.event or "", f.path))],
                     model=None)
    from sealed_lab.ingest import corpus as corpus_mod

    for f in ("bo1", "bo3"):                         # a Sealed format whose games were all themed events left out has no row (Sets tab: "Left out")
        if not out["games"].get(f) and corpus_mod.no_sealed_reason(set_code, f, man):
            out["games"].pop(f, None)
    rs = _cached_json(config.cache_dir(set_code) / "replay" / "summary.json")
    if rs and rs.get("events"):
        out["replay_games"] = sum(int(e.get("n_games") or 0) for e in rs["events"])
    if not meta:
        return out
    stages = meta.get("stages") or {}
    out["events"] = {f: int(st.get("n_events") or 0) for f, st in stages.items() if st.get("n_events") is not None}
    report = _cached_json(config.model_dir(set_code) / "report.json") or {}
    val: dict[str, dict] = {}
    for fmt in meta.get("formats", []):
        v = ((meta.get("validation") or {}).get(fmt)) or {}
        rv = ((report.get("validation") or {}).get(fmt)) or {}
        b0 = (((rv.get("metrics") or {}).get("B0") or {}).get("vs_M") or {}).get("logloss") or {}
        if not b0 and v.get("ci_vs_B0"):                                  # ("bo1c": kept in the model's meta, the report is about the Sealed queues)
            b0 = dict(diff=v.get("gain_vs_B0"), lo=v["ci_vs_B0"][0], hi=v["ci_vs_B0"][1])
        cal = v.get("calibration") or rv.get("calibration") or {}
        val[fmt] = dict(status=v.get("status"), reason=v.get("reason"),
                        gain_vs_B0=b0.get("diff"), lo_vs_B0=b0.get("lo"), hi_vs_B0=b0.get("hi"),
                        gain_vs_B1=v.get("gain_vs_B1"), ci_vs_B1=v.get("ci"), logloss=v.get("model_logloss"), auc=v.get("model_auc"),
                        calibration_slope=v.get("calibration_slope"), level_pp=cal.get("level_pp"), level_ci=cal.get("level_pp_ci"),
                        n_holdout_games=rv.get("n_holdout_games") or v.get("n_holdout_games"), holdout_start=v.get("holdout_start") or rv.get("holdout_start"))
    comps = []
    for key, label in COMPONENT_LABELS.items():
        c = meta.get(key)
        if not isinstance(c, dict) or c.get("available") is False:         # (extra draft events: nothing to decide in most sets)
            continue
        comps.append(dict(key=key, label=label, applied=bool(c.get("applied")), mode=c.get("mode"), reason=c.get("reason") or "",
                          **({k_: c[k_] for k_ in ("applied_formats", "source") if k_ in c} if key == "matchups" else {})))
    cast = meta.get("castability") if isinstance(meta.get("castability"), dict) else None
    out["model"] = dict(
        built_at=meta.get("built_at"), seconds=meta.get("seconds"), formats=list(meta.get("formats", [])), n_boot=meta.get("n_boot"), quick=bool(meta.get("quick")),
        code_version=meta.get("code_version"), components=comps, validation=val, deployed=meta.get("deployed"),
        castability=None if cast is None else dict(applied=bool(cast.get("applied")), mode=cast.get("mode"), reason=cast.get("reason") or "",
                                                   rule=cast.get("rule")),
        lam={st: dict(lam=info.get("lam"), lam_se=info.get("lam_se"), source=info.get("lam_from"), sigma=info.get("sigma"))
             for st, info in stages.items()},
        top_cards=_top_cards(set_code, meta), degraded=list(meta.get("degraded") or []), provisional=meta.get("provisional") or None,
        has_report=(config.model_dir(set_code) / "report.html").exists())
    return out


def folder_set_codes(path: str) -> dict[str, int]:
    """{SET: number of 17lands dataset files} under a folder (a folder dropped on the window: one set = its folder, several = register all)."""
    from sealed_lab.ingest import folders

    return folders.set_codes_in(Path(path))


# ---------------------------------------------------------------------------------------------
# Sealed Pool Trainer (blind practice build -> grade vs model #1 & real top 17Lands pilot)
# ---------------------------------------------------------------------------------------------

def deck_logit_draws(set_code: str, deck: dict[int, int], fmt: str = "bo3") -> list[float]:
    """Model logit of `deck` across all draws `[draw0, draw1..drawB]`, as decks are compared (`SetModel.safe_logit`; used by Pool trainer
    draw-based grading)."""
    from sealed_lab.deck import builder

    _guard(set_code)
    model = builder.load_model(set_code.upper())
    return [float(x) for x in model.safe_logit({int(k): int(v) for k, v in deck.items() if int(v) > 0}, fmt, draws=True)]


def sample_trainer_pool(set_code: str, fmt: str = "bo3", min_skill: float = 0.62,
                        seed: int | None = None, exclude_ids: list[str] | None = None, *,
                        mode: str = "standard", progress: Progress | None = None,
                        cancel: threading.Event | None = None) -> dict:
    """Sample a real, pool-invariant Sealed pool piloted by a strong (`skill >= min_skill`) 17Lands player."""
    from sealed_lab import trainer

    _guard(set_code)
    _needs_game_data(set_code)
    return trainer.sample_trainer_pool(set_code.upper(), fmt=fmt, min_skill=min_skill, seed=seed,
                                       exclude_ids=exclude_ids, mode=mode, progress=progress, cancel=cancel)


def grade_trainer_build(set_code: str, fmt: str, pool: dict[int, int], user_deck: dict[int, int],
                        pilot: dict, max_families: int = 5, progress: Progress | None = None,
                        cancel: threading.Event | None = None) -> dict:
    """Grade a blind user build against the model's #1 deck family and the real 17Lands pilot's build."""
    import sys
    from sealed_lab import trainer

    _guard(set_code)
    return trainer.grade_trainer_build(sys.modules[__name__], set_code.upper(), fmt=fmt, pool=pool, user_deck=user_deck,
                                       pilot=pilot, max_families=max_families, progress=progress, cancel=cancel)
