"""Parity check for Task Y (docs/deck_help/RULE.md): proves the app code matches the tested L1 arm.

    python scripts/deck_help_parity.py --halves HALVES_DIR --saved-help SAVED_HELP_DIR [--sets TRK FRA HOB MSH SOS] [--part all|help|packs] [--jobs N]

Part 1 (`help`):
    For each set and half (A, B), loads the half model read-only, runs `sealed_lab.deck_help.compute`
    with `before = cut`, and compares every card's `help` and `n` against `<SAVED_HELP_DIR>/<SET>_<HALF>.json`.
    Every card must agree within 0.0001 (the saved JSON files are rounded to 4 decimals).

Part 2 (`packs`):
    For each set and half (A, B), generates 200 random packs (100 per half, or 200 per set) with random
    earlier picks and verifies that the top card of `sealed_lab.live_pick.rank_pack_from_rows` equals
    `deck_help_sim.choose(..., "L1", ...)` every time, given the same values, help, and floor.

Strictly read-only on `HALVES_DIR` and `SAVED_HELP_DIR`: writes nothing there.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_ROOT = HERE.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import deck_aware_pick_split as das  # noqa: E402
import deck_help_sim as dhs  # noqa: E402
import soft_color_sim as scs  # noqa: E402

from sealed_lab import deck_help, live_pick as lp  # noqa: E402
from sealed_lab.model.artifact import SetModel  # noqa: E402

SETS_DEFAULT = ("TRK", "FRA", "HOB", "MSH", "SOS")
HALVES_DEFAULT = ("A", "B")
TOL = 1e-4
PACKS_PER_SET = 200


def _load_half_model_readonly(halves_dir: Path, set_code: str, half: str) -> tuple[SetModel, Path, Path]:
    home = Path(das._home(str(halves_dir), set_code, half))
    old = os.environ.get("SEALED_LAB_HOME")
    os.environ["SEALED_LAB_HOME"] = str(home.resolve())
    try:
        model = SetModel.load(set_code)
    finally:
        if old is None:
            os.environ.pop("SEALED_LAB_HOME", None)
        else:
            os.environ["SEALED_LAB_HOME"] = old
    set_root = home / "sets" / set_code
    return model, set_root / "corpus", set_root / "cache"


def check_help_parity(
    halves_dir: Path,
    saved_help_dir: Path,
    sets: list[str],
    halves: list[str],
    jobs: int | None = None,
) -> tuple[list[dict], bool]:
    """Compare `deck_help.compute(..., before=cut)` against saved `<SET>_<HALF>.json` files."""
    rows: list[dict] = []
    all_ok = True
    for sc in sets:
        sc = sc.upper()
        for h in halves:
            t0 = time.time()
            saved_path = saved_help_dir / f"{sc}_{h}.json"
            saved_doc = json.loads(saved_path.read_text(encoding="utf-8"))
            fmt = str(saved_doc["fmt"])
            cut = str(saved_doc["cut"])
            saved_cards = {int(k): v for k, v in saved_doc["cards"].items()}

            model, corpus_dir, cache_dir = _load_half_model_readonly(halves_dir, sc, h)
            got = deck_help.compute(
                model,
                corpus_dir,
                fmt,
                before=cut,
                n_jobs=jobs,
                cache_dir=cache_dir,
            )

            keys_saved = set(saved_cards)
            keys_got = set(got)
            missing = sorted(keys_saved - keys_got)
            extra = sorted(keys_got - keys_saved)

            max_diff = 0.0
            max_diff_card = ""
            n_mismatches = len(missing) + len(extra)
            n_count_mismatches = 0
            for cid in sorted(keys_saved & keys_got):
                s_rec = saved_cards[cid]
                g_rec = got[cid]
                diff = abs(float(g_rec["help"]) - float(s_rec["help"]))
                if diff > max_diff:
                    max_diff = diff
                    max_diff_card = f"{cid}:{s_rec.get('name', '')}"
                if diff > TOL:
                    n_mismatches += 1
                if int(g_rec["n"]) != int(s_rec["n"]):
                    n_count_mismatches += 1
                    n_mismatches += 1

            ok = n_mismatches == 0 and max_diff <= TOL
            if not ok:
                all_ok = False
            dt = time.time() - t0
            rec = dict(
                set=sc,
                half=h,
                fmt=fmt,
                n_cards=len(saved_cards),
                max_diff=max_diff,
                max_diff_card=max_diff_card,
                n_mismatches=n_mismatches,
                n_count_mismatches=n_count_mismatches,
                missing=len(missing),
                extra=len(extra),
                seconds=round(dt, 1),
                ok=ok,
            )
            rows.append(rec)
            status = "OK" if ok else "MISMATCH"
            print(
                f"[help] {sc}_{h} ({fmt}): cards={len(saved_cards)}, max_diff={max_diff:.6f} ({max_diff_card}), "
                f"mismatches={n_mismatches} (n_cnt_diff={n_count_mismatches}), {dt:.1f}s -> {status}",
                flush=True,
            )
    return rows, all_ok


def check_pack_parity(
    halves_dir: Path,
    saved_help_dir: Path,
    sets: list[str],
    packs_per_set: int = PACKS_PER_SET,
    seed: int = 1215,
) -> tuple[list[dict], bool]:
    """Compare top card of `live_pick.rank_pack_from_rows` vs `deck_help_sim.choose(..., 'L1', ...)` on random packs."""
    rows: list[dict] = []
    all_ok = True
    out_parent = saved_help_dir.parent

    for sc in sets:
        sc = sc.upper()
        t0 = time.time()
        fmt = dhs.FMT.get(sc, "bo1")
        scs._fit.cache_clear()
        dhs._winit(str(halves_dir), sc, str(out_parent))

        rng = random.Random(f"{seed}:{sc}")
        mismatches = 0
        sample_err = ""
        n_checked = 0

        for idx in range(packs_per_set):
            half = "A" if idx < packs_per_set // 2 else "B"
            W = das._W[half]
            cards_map = scs._C[half]
            help_doc = dhs.load_help(str(out_parent), sc, half)
            help_by_id = {int(cid): float(rec["help"]) for cid, rec in help_doc.items()}

            # All nonbasic known card names for packs; all known cards (incl. nonbasics) for earlier picks.
            nonbasic_names = sorted({
                str(r["name"])
                for r in W["rows"]
                if not lp.is_basic_land(r, str(r["name"]))
            })
            all_names = sorted({str(r["name"]) for r in W["rows"]})
            n_taken = rng.randint(0, 41)
            n_pack = rng.randint(1, min(14, len(nonbasic_names)))
            taken = rng.choices(all_names, k=n_taken)
            pack = rng.sample(nonbasic_names, k=n_pack)

            want = dhs.choose(half, "L1", pack, taken)
            floor = float(W["shift"])
            ranked = lp.rank_pack_from_rows(
                sc,
                W["rows"],
                pack,
                taken,
                fmt=fmt,
                sort=lp.SORT_DEFAULT,
                provisional=W["prov"],
                arena_ids=W["aids"],
                land_shift_pp=floor * lp.LAND_SHIFT_SCALE,
                floor_pp=floor,
                help_pp=help_by_id,
                safest_first=False,
            )
            got = ranked["cards"][0]["name"] if ranked.get("cards") else ""
            n_checked += 1
            if got != want:
                mismatches += 1
                if not sample_err:
                    sample_err = f"half={half} idx={idx} got={got!r} want={want!r}"

        ok = mismatches == 0
        if not ok:
            all_ok = False
        dt = time.time() - t0
        rec = dict(
            set=sc,
            fmt=fmt,
            packs=n_checked,
            mismatches=mismatches,
            sample_err=sample_err,
            seconds=round(dt, 1),
            ok=ok,
        )
        rows.append(rec)
        status = "OK" if ok else f"MISMATCH ({sample_err})"
        print(f"[packs] {sc} ({fmt}): {n_checked} packs, mismatches={mismatches}, {dt:.1f}s -> {status}", flush=True)
    return rows, all_ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Parity check for Task Y (deck_help.compute and live_pick L1 order).")
    ap.add_argument("--halves", required=True, help="Read-only path to split-half models directory")
    ap.add_argument("--saved-help", required=True, help="Read-only path to saved <SET>_<HALF>.json help directory")
    ap.add_argument("--sets", nargs="+", default=list(SETS_DEFAULT))
    ap.add_argument("--halves-list", nargs="+", default=list(HALVES_DEFAULT))
    ap.add_argument("--part", choices=("all", "help", "packs"), default="all")
    ap.add_argument("--packs", type=int, default=PACKS_PER_SET)
    ap.add_argument("--jobs", type=int, default=None)
    args = ap.parse_args(argv)

    halves_dir = Path(args.halves)
    saved_help_dir = Path(args.saved_help)
    ok_all = True

    if args.part in ("all", "help"):
        _hrows, ok_h = check_help_parity(halves_dir, saved_help_dir, args.sets, args.halves_list, jobs=args.jobs)
        ok_all = ok_all and ok_h
    if args.part in ("all", "packs"):
        _prows, ok_p = check_pack_parity(halves_dir, saved_help_dir, args.sets, packs_per_set=args.packs)
        ok_all = ok_all and ok_p

    if not ok_all:
        print("PARITY CHECK FAILED", file=sys.stderr)
        return 1
    print("PARITY CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
