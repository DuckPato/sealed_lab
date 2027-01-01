"""Generate real-card showcase GIFs and PNG stills for README.md and GETTING_STARTED.md.

Runs the real app (`sealed_lab.api`, never `fake_api`) offscreen at 1280x800 against a **byte copy**
of the local app home under the system temp folder, using real public 17Lands TRK data and cached
real card art. Never touches My Events, never reads Player.log, never writes to the real app home
(verified by a before/after snapshot of every file's size and mtime), and deletes its scratch folder
before exiting.

GIF assembly runs Pillow inside a throwaway `uv run --with pillow` subprocess so Pillow is never
added to the app's own dependencies.

Usage:
    python scripts/showcase_captures.py [OUTDIR] [--only PART ...]         (default: docs/showcase, every part)

`SEALED_LAB_HOME` chooses the app folder the sets are copied from (default: the app's own), `SEALED_LAB_SHOWCASE_IMAGES` the folder with the
card pictures when that one has none.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
WIN_SIZE = (1280, 800)
GIF_WIDTH = 980
MAX_GIF_BYTES = 5 * 1024 * 1024
SHOWN_DATA_DIR = r"C:\Users\you\Documents\17lands"

# Public anonymous 17Lands TRK events (verified to have 100% real cached art and rich showcase states)
HERO_POOL_DRAFT_ID = "0014ec34633a45a7ac063cb230e31475"
EVENT_SET, EVENT_POOL_DRAFT_ID = "FRA", "00109c564279434a80c7b982d477eaa2"          # an Arena Direct pool
LIVE_DRAFT_ID = "d8b62a947cc54cae80a0d9366d10a0b0"
EXPLORER_PAIR = "WR"
ASK_QUESTION = "graph win rate of Conquest Mission against number of artifacts in deck"
ASK_STILL = "win rate with and without Locutus by number of artifacts"
PARTS = ("sets", "builder", "event", "draft", "report", "explorer", "discovery", "ask")
SETS = ("TRK", "FRA", "HOB", "MSH", "SOS")          # the newest five, as a release ships them: TRK whole, the others for the Sets tab only

# Standalone Pillow GIF encoder invoked via `uv run --with pillow python ...` (zero app dependency)
_GIF_ENCODER_PY = r"""
import json, sys
from pathlib import Path
from PIL import Image

spec_path = Path(sys.argv[1])
spec = json.loads(spec_path.read_text(encoding="utf-8"))
out_gif = Path(spec["out"])
target_w = spec.get("width")
max_bytes = int(spec["max_bytes"])
items = spec["frames"]

raw = []
durations = []
src_w = None
for item in items:
    im = Image.open(item["path"]).convert("RGB")
    if src_w is None:
        src_w = im.width
    # Keep 1:1 native pixels whenever target_w is omitted or >= im.width; enforce <= 15% shrink otherwise
    if target_w is not None and int(target_w) < im.width:
        w = int(target_w)
        ratio = w / im.width
        if ratio < 0.85:
            raise SystemExit(f"{out_gif.name}: shrink {100*(1-ratio):.1f}% exceeds 15% limit ({im.width} -> {w})")
        h = int(round(im.height * ratio))
        im = im.resize((w, h), Image.Resampling.LANCZOS)
    raw.append(im)
    durations.append(int(item["ms"]))

width, sample_h = raw[0].width, raw[0].height
shrink_pct = 100.0 * (1.0 - width / src_w) if src_w else 0.0

# Sample up to 8 spread-out frames into a single contact sheet so one shared global palette
# represents the entire workflow cleanly, enabling Pillow's bounding-box delta compression
# (keeps cursor-glide frames to ~2 KB each and preserves razor-sharp UI text with zero dither).
idxs = sorted({int(round(i * (len(raw) - 1) / max(1, min(7, len(raw) - 1)))) for i in range(min(8, len(raw)))})
sheet = Image.new("RGB", (width, sample_h * len(idxs)))
for k, idx in enumerate(idxs):
    sheet.paste(raw[idx], (0, k * sample_h))

for colors in (256, 192, 160, 128, 96, 64):
    pal_img = sheet.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal_frames = [im.quantize(palette=pal_img, dither=Image.Dither.NONE) for im in raw]
    pal_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    sz = out_gif.stat().st_size
    if sz <= max_bytes:
        scale_note = "1:1" if shrink_pct < 0.05 else f"-{shrink_pct:.1f}%"
        print(f"GIF {out_gif.name}: {len(raw)} frames, {sum(durations)/1000:.2f}s, {width}x{sample_h} ({scale_note}), {colors} colors, {sz/1024/1024:.2f} MB")
        sys.exit(0)

raise SystemExit(f"{out_gif.name} still {out_gif.stat().st_size} bytes > {max_bytes} even at 64 colors")
"""


def _real_app_home() -> Path:
    env = os.environ.get("SEALED_LAB_HOME")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "sealed_lab"
    return Path.home() / ".sealed_lab"


def _snapshot_tree(root: Path, subdirs: tuple[str, ...] = ("sets", "images")) -> dict[str, tuple[int, int]]:
    """Snapshot `(size, mtime_ns)` for every file under `root` (top-level files + listed subdirs)."""
    out: dict[str, tuple[int, int]] = {}
    if not root.is_dir():
        return out
    for p in root.iterdir():
        if p.is_file():
            st = p.stat()
            out[p.name] = (st.st_size, st.st_mtime_ns)
    for sub in subdirs:
        sp = root / sub
        if not sp.is_dir():
            continue
        for p in sp.rglob("*"):
            if p.is_file():
                st = p.stat()
                out[str(p.relative_to(root))] = (st.st_size, st.st_mtime_ns)
    return out


def _copy_dir_bytes(src: Path, dst: Path) -> None:
    """Pure byte copy via `shutil.copy2` (never links)."""
    if not src.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.rglob("*"):
        rel = p.relative_to(src)
        target = dst / rel
        if p.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif p.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)


def _find_pick_csv_from_registry(real_home: Path, set_code: str) -> Path | None:
    reg_p = real_home / "sets" / set_code / "registry.json"
    if not reg_p.is_file():
        return None
    try:
        reg = json.loads(reg_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for f in reg.get("files") or []:
        if f.get("kind") == "draft" and f.get("event") == "PremierDraft" and f.get("path"):
            p = Path(str(f["path"]))
            if p.is_file():
                return p
    return None


def _extract_public_draft(pick_csv: Path, draft_id: str) -> list[dict[str, Any]]:
    """Read P1P1..P1P14 and P2P1 of one public anonymous 17Lands PremierDraft from the CSV (read-only)."""
    recs: dict[tuple[int, int], dict[str, Any]] = {}
    with gzip.open(pick_csv, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        rdr = csv.reader(fh)
        hdr = next(rdr)
        i_did = hdr.index("draft_id")
        i_pk = hdr.index("pack_number")
        i_pi = hdr.index("pick_number")
        i_pick = hdr.index("pick")
        pack_cols = [(i, h[len("pack_card_"):]) for i, h in enumerate(hdr) if h.startswith("pack_card_")]
        for row in rdr:
            if row[i_did] != draft_id:
                continue
            p = int(row[i_pk]) + 1
            k = int(row[i_pi]) + 1
            if p > 2 or (p == 2 and k > 1):
                continue
            pc: list[str] = []
            for ci, nm in pack_cols:
                v = row[ci]
                if v and v != "0":
                    pc.extend([nm] * int(v))
            recs[(p, k)] = dict(pack=p, pick=k, pack_cards=pc, picked=row[i_pick])
            if len(recs) == 15:
                break
    missing = [s for s in [(1, k) for k in range(1, 15)] + [(2, 1)] if s not in recs]
    if missing:
        raise RuntimeError(f"Public draft {draft_id} missing slots {missing} in {pick_csv.name}")
    return [recs[(1, k)] for k in range(1, 15)] + [recs[(2, 1)]]


def _build_scratch_home(real_home: Path, scratch_home: Path, set_codes: tuple[str, ...], whole: tuple[str, ...] = ()) -> None:
    """Create an isolated byte copy of the requested sets, card art, icons, and sanitized metadata."""
    scratch_home.mkdir(parents=True, exist_ok=True)
    # Copy top-level non-personal JSON caches (NEVER my_events, NEVER set_folders with personal paths)
    for fn in ("scryfall_sets.json", "datasets_state.json"):
        src_f = real_home / fn
        if src_f.is_file():
            shutil.copy2(src_f, scratch_home / fn)
    _copy_dir_bytes(real_home / "set_icons", scratch_home / "set_icons")
    (scratch_home / "written_reports").mkdir(exist_ok=True)
    for src_f in (real_home / "written_reports").glob("TRK.*"):          # the Report's Summary (the text every release ships)
        shutil.copy2(src_f, scratch_home / "written_reports" / src_f.name)

    for sc in set_codes:
        src_set = real_home / "sets" / sc
        if not src_set.is_dir():
            continue
        dst_set = scratch_home / "sets" / sc
        dst_set.mkdir(parents=True, exist_ok=True)
        _copy_dir_bytes(src_set / "model", dst_set / "model")
        _copy_dir_bytes(src_set / "cache", dst_set / "cache")
        if sc == "TRK" or sc in whole:
            # Full TRK corpus so Deck Builder, Report (Pool luck), and Deck Search all run natively
            _copy_dir_bytes(src_set / "corpus", dst_set / "corpus")
            _copy_dir_bytes(Path(os.environ.get("SEALED_LAB_SHOWCASE_IMAGES") or real_home / "images") / sc, scratch_home / "images" / sc)
        else:
            # Other sets only need manifest for clean Sets tab status (fast & lightweight)
            man = src_set / "corpus" / "manifest.json"
            if man.is_file():
                (dst_set / "corpus").mkdir(parents=True, exist_ok=True)
                shutil.copy2(man, dst_set / "corpus" / "manifest.json")
        if (src_set / "settings.json").is_file():
            shutil.copy2(src_set / "settings.json", dst_set / "settings.json")
        # Mark scratch copies cleanly as ready-made sets with sanitized metadata (zero personal paths,
        # zero "source file not found" clutter in the Sets tab still)
        (dst_set / "registry.json").write_text(json.dumps({"version": 1, "files": []}, indent=1), encoding="utf-8")
        meta_dst = dst_set / "model" / "meta.json"
        if meta_dst.is_file():
            meta_d = json.loads(meta_dst.read_text(encoding="utf-8"))
            meta_d["source_files"] = []
            meta_dst.write_text(json.dumps(meta_d, indent=1), encoding="utf-8")
            (dst_set / "bundled.json").write_text(
                json.dumps({"set_code": sc, "built_at": meta_d.get("built_at", ""), "formats": meta_d.get("formats") or []}),
                encoding="utf-8",
            )
        man_dst = dst_set / "corpus" / "manifest.json"
        if man_dst.is_file():
            man_d = json.loads(man_dst.read_text(encoding="utf-8"))
            man_d["files"] = []
            man_dst.write_text(json.dumps(man_d, indent=1), encoding="utf-8")


def _find_uv() -> str:
    found = shutil.which("uv")
    if found:
        return found
    for cand in (
        Path.home() / ".local" / "bin" / "uv.exe",
        Path.home() / ".local" / "bin" / "uv",
        Path.home() / ".cargo" / "bin" / "uv.exe",
    ):
        if cand.is_file():
            return str(cand)
    raise RuntimeError("uv executable not found; install uv to encode GIFs with throwaway Pillow")


def _encode_gif(uv_exe: str, tmp_dir: Path, frames: list[tuple[Path, int]], out_gif: Path, *, width: int | None = None) -> None:
    spec_path = tmp_dir / f"spec_{out_gif.stem}.json"
    spec = {
        "out": str(out_gif),
        "width": width,
        "max_bytes": MAX_GIF_BYTES,
        "frames": [{"path": str(p), "ms": int(ms)} for p, ms in frames],
    }
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    enc_script = tmp_dir / "encode_gif.py"
    enc_script.write_text(_GIF_ENCODER_PY, encoding="utf-8")
    res = subprocess.run(
        [uv_exe, "run", "--with", "pillow", "python", str(enc_script), str(spec_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"GIF encoding failed for {out_gif.name}:\n{res.stdout}\n{res.stderr}")
    for line in res.stdout.strip().splitlines():
        print(" ", line)


def _draw_cursor(pm, pos: tuple[float, float] | None, *, click: bool = False) -> None:
    """Overlay a crisp standard arrow cursor (and optional subtle click ring) onto a grabbed QPixmap."""
    if pos is None:
        return
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPolygonF

    x, y = float(pos[0]), float(pos[1])
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    if click:
        p.setPen(QPen(QColor(25, 113, 194, 210), 2.5))
        p.setBrush(QBrush(QColor(25, 113, 194, 55)))
        p.drawEllipse(QPointF(x, y), 13.0, 13.0)
    # Classic pointer polygon anchored at tip (x, y)
    pts = [
        (0.0, 0.0),
        (0.0, 19.0),
        (4.8, 14.8),
        (8.0, 21.5),
        (10.8, 20.2),
        (7.5, 13.5),
        (13.8, 13.5),
    ]
    poly = QPolygonF([QPointF(x + dx, y + dy) for dx, dy in pts])
    p.setPen(QPen(QColor("#ffffff"), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(QBrush(QColor("#1e2024")))
    p.drawPolygon(poly)
    p.end()


def _ease_points(p0: tuple[float, float], p1: tuple[float, float], steps: int) -> list[tuple[float, float]]:
    if steps <= 1:
        return [p1]
    out = []
    for i in range(1, steps + 1):
        t = i / steps
        # Smoothstep easing for believable hand movement
        s = t * t * (3.0 - 2.0 * t)
        out.append((p0[0] + (p1[0] - p0[0]) * s, p0[1] + (p1[1] - p0[1]) * s))
    return out


def _center_in(win, widget) -> tuple[float, float]:
    pt = widget.mapTo(win, widget.rect().center())
    return float(pt.x()), float(pt.y())


def _widget_point(win, widget, rel_x: float, rel_y: float) -> tuple[float, float]:
    from PySide6.QtCore import QPoint

    pt = widget.mapTo(win, QPoint(int(round(rel_x)), int(round(rel_y))))
    return float(pt.x()), float(pt.y())


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("outdir", nargs="?", type=Path, default=ROOT / "docs" / "showcase")
    ap.add_argument("--only", nargs="+", choices=PARTS, default=list(PARTS), help="only these parts (parts can run side by side, one process each)")
    args = ap.parse_args()
    out_dir = args.outdir.resolve()

    def want(part: str) -> bool:
        return part in args.only

    out_dir.mkdir(parents=True, exist_ok=True)
    uv_exe = _find_uv()

    real_home = _real_app_home()
    if not (real_home / "sets" / "TRK" / "model" / "cards.parquet").is_file():
        raise SystemExit(f"TRK model not found in {real_home}")

    pick_csv = _find_pick_csv_from_registry(real_home, "TRK")
    if pick_csv is None and want("draft"):
        raise SystemExit("TRK PremierDraft pick CSV not found via sets/TRK/registry.json")

    print("Snapshotting real app home (read-only verification)...")
    before_snap = _snapshot_tree(real_home)
    public_draft = _extract_public_draft(pick_csv, LIVE_DRAFT_ID) if want("draft") else []

    scratch_root = Path(tempfile.mkdtemp(prefix="sealed_lab_showcase_"))
    scratch_home = scratch_root / "home"
    frames_root = scratch_root / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    try:
        print("Building pure byte copy of TRK (+ the other sets' status) in scratch temp home...")
        _build_scratch_home(real_home, scratch_home, SETS, (EVENT_SET,) if want("event") else ())

        # Configure completely isolated environment BEFORE importing sealed_lab
        os.environ["SEALED_LAB_HOME"] = str(scratch_home)
        os.environ["SEALED_LAB_SETTINGS"] = str(scratch_root / "settings.ini")
        os.environ["SEALED_LAB_NO_UPDATE_CHECK"] = "1"
        os.environ["SEALED_LAB_NO_DATASET_CHECK"] = "1"
        (scratch_root / "no_arena_logs").mkdir()
        os.environ["SEALED_LAB_ARENA_LOG_DIR"] = str(scratch_root / "no_arena_logs")      # the Arena log watchers find nothing: never the owner's log
        os.environ.pop("SEALED_LAB_FAKE_API", None)
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        if os.path.isdir(r"C:\Windows\Fonts"):
            os.environ["QT_QPA_FONTDIR"] = r"C:\Windows\Fonts"

        sys.path.insert(0, str(ROOT))
        import polars as pl
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtGui import QPainter
        from PySide6.QtWidgets import QApplication, QLabel, QPushButton

        from sealed_lab import api
        from sealed_lab.gui.app import MainWindow
        from sealed_lab.gui.card_grid import CardGrid
        from sealed_lab.gui.deckbuilder import ImageStore, PileView
        from sealed_lab.gui.format_explorer import PointItem
        from sealed_lab.gui.widgets import apply_theme, new_settings

        # Precompute TRK Bo1 Pool luck inside scratch home (~1.3s) so Report shows Pool luck natively
        print("Precomputing TRK Bo1 Pool luck inside scratch home...")
        pl_res = api.pool_luck("TRK", "bo1")
        if not pl_res.get("available"):
            raise RuntimeError(f"TRK Bo1 pool_luck unavailable: {pl_res}")

        # Build the public TRK Sealed pool export text directly from scratch corpus pools.parquet
        c_df = pl.read_parquet(scratch_home / "sets" / "TRK" / "corpus" / "cards.parquet")
        id_to_name = {int(r["card_id"]): str(r["name"]) for r in c_df.iter_rows(named=True)}
        p_df = pl.read_parquet(scratch_home / "sets" / "TRK" / "corpus" / "pools.parquet").filter(
            pl.col("draft_id") == HERO_POOL_DRAFT_ID
        )
        pool_lines = ["Deck"]
        for r in p_df.sort("card_id").iter_rows(named=True):
            nm = id_to_name[int(r["card_id"])]
            pool_lines.append(f"{int(r['n'])} {nm}")
        hero_pool_text = "\n".join(pool_lines) + "\n"

        # Seed an existing scratch data folder so SetsTab shows normal muted text (no "folder not found"),
        # then scrub_paths displays it as the neutral placeholder SHOWN_DATA_DIR.
        fake_data_dir = scratch_root / "17lands"
        fake_data_dir.mkdir(parents=True, exist_ok=True)
        st_cfg = new_settings()
        st_cfg.clear()
        st_cfg.setValue("datasets/data_dir", str(fake_data_dir))
        st_cfg.sync()

        app = QApplication([])
        apply_theme(app, "light")
        store = ImageStore.for_api(api)

        def pump(seconds: float = 0.25) -> None:
            t0 = time.monotonic()
            while time.monotonic() - t0 < seconds:
                app.processEvents()
                time.sleep(0.004)

        def until(pred: Callable[[], bool], timeout: float = 45.0, what: str = "") -> None:
            t0 = time.monotonic()
            while time.monotonic() - t0 < timeout:
                app.processEvents()
                if pred():
                    app.processEvents()
                    return
                time.sleep(0.005)
            raise RuntimeError(f"Timed out after {timeout}s waiting for: {what}")

        def scrub_paths(win) -> None:
            variants = {
                str(fake_data_dir),
                str(fake_data_dir).replace("\\", "/"),
                str(scratch_home),
                str(scratch_home).replace("\\", "/"),
                str(scratch_root),
                str(scratch_root).replace("\\", "/"),
            }
            for lab in win.findChildren(QLabel):
                full = lab.full_text() if hasattr(lab, "full_text") else lab.text()
                new = full
                for v in variants:
                    new = new.replace(v, SHOWN_DATA_DIR)
                if new != full:
                    lab.setText(new)

        def collect_visible_cards(win) -> list[tuple[str, str]]:
            """Collect every `(set_code, card_name)` currently visible across PileViews, CardGrids, PairCharts, and previews."""
            found: list[tuple[str, str]] = []
            for pv in win.findChildren(PileView):
                if pv.isVisible() and pv.set_code and pv.ids:
                    for cid in dict.fromkeys(pv.ids):
                        nm = str((pv.info.get(cid) or {}).get("name") or "")
                        if nm:
                            found.append((pv.set_code, nm))
            for cg in win.findChildren(CardGrid):
                if cg.isVisible():
                    for t in cg.tiles:
                        nm = str(t.card.get("name") or "")
                        if t.set_code and nm:
                            found.append((t.set_code, nm))
            fe = getattr(win, "format_explorer_tab", None)
            if fe is not None and fe.isVisible() and fe.pair_page.isVisible():
                ch = fe.pair_page.chart
                sc = ch.set_code
                if sc:
                    for it in ch.scene().items():
                        if isinstance(it, PointItem):
                            nm = str(it.info["card"].get("name") or "")
                            if nm:
                                found.append((sc, nm))
            # Deduplicate preserving order
            return list(dict.fromkeys(found))

        def ensure_all_visible_images(win, extra: list[tuple[str, str]] | None = None, timeout: float = 30.0) -> None:
            """Request and wait until EVERY visible card image is loaded in ImageStore (fail loudly on any placeholder!)."""
            req = collect_visible_cards(win) + list(extra or [])
            req = list(dict.fromkeys((sc, nm) for sc, nm in req if sc and nm))
            for sc, nm in req:
                store.pixmap(sc, nm, 130, 1.0)
            t0 = time.monotonic()
            while True:
                app.processEvents()
                missing = [ck for ck in req if ck in store._missing]
                if missing:
                    raise RuntimeError(f"Card art missing (would render placeholder!): {missing[:8]}")
                unloaded = [
                    ck for ck in req
                    if ck not in store._images or store._images[ck].isNull()
                ]
                if not unloaded and not store._pending and store._q.empty():
                    break
                if time.monotonic() - t0 > timeout:
                    raise RuntimeError(
                        f"Timed out waiting for real card art: unloaded={unloaded[:8]}, pending={len(store._pending)}"
                    )
                time.sleep(0.01)
            # Trigger fresh repaints with loaded pixmaps
            for w in win.findChildren(PileView):
                if w.isVisible():
                    w.update()
            for w in win.findChildren(CardGrid):
                if w.isVisible():
                    for t in w.tiles:
                        t.update()
            fe = getattr(win, "format_explorer_tab", None)
            if fe is not None and fe.isVisible() and fe.pair_page.isVisible():
                fe.pair_page.chart.viewport().update()
            pump(0.12)

        def grab_checked(
            win,
            *,
            win_size: tuple[int, int] = WIN_SIZE,
            crop: tuple[int, int, int, int] | None = None,
            cursor: tuple[float, float] | None = None,
            click: bool = False,
            extra_cards: list[tuple[str, str]] | None = None,
            popup: tuple[Any, tuple[int, int]] | None = None,
        ):
            """Grab window (or cropped action region) ONLY after guaranteeing zero pending/placeholder card images."""
            if (win.width(), win.height()) != win_size:
                win.resize(*win_size)
                pump(0.15)
            win.statusBar().clearMessage()
            if want("draft"):          # (no Arena here: the line reads as it does while Arena runs)
                win.draft_assistant_tab.live_panel.watch_status.setText("● Watching Arena: each new pack appears here by itself")
            scrub_paths(win)
            ensure_all_visible_images(win, extra=extra_cards)
            pm = win.grab()
            if popup is not None:
                pop_w, (px, py) = popup
                q = QPainter(pm)
                q.drawPixmap(int(px), int(py), pop_w.grab())
                q.end()
            _draw_cursor(pm, cursor, click=click)
            if crop is not None:
                cx, cy, cw, ch = crop
                pm = pm.copy(int(cx), int(cy), int(cw), int(ch))
            return pm

        class GifRecorder:
            def __init__(
                self,
                name: str,
                *,
                win_size: tuple[int, int] = WIN_SIZE,
                crop: tuple[int, int, int, int] | None = None,
                out_width: int | None = None,
            ):
                self.name = name
                self.win_size = win_size
                self.crop = crop
                self.out_width = out_width
                self.dir = frames_root / name
                self.dir.mkdir(parents=True, exist_ok=True)
                self.frames: list[tuple[Path, int]] = []
                self.cursor: tuple[float, float] = (win_size[0] * 0.5, win_size[1] * 0.5)

            def add(self, pm, ms: int) -> Path:
                p = self.dir / f"f_{len(self.frames):04d}.png"
                if not pm.save(str(p)):
                    raise RuntimeError(f"Failed to save frame {p}")
                self.frames.append((p, int(ms)))
                return p

            def hold(self, win, ms: int, *, click: bool = False, extra_cards=None, popup=None) -> Path:
                pm = grab_checked(
                    win,
                    win_size=self.win_size,
                    crop=self.crop,
                    cursor=self.cursor,
                    click=click,
                    extra_cards=extra_cards,
                    popup=popup,
                )
                return self.add(pm, ms)

            def move_to(self, win, target: tuple[float, float], *, steps: int = 3, step_ms: int = 60, extra_cards=None, popup=None) -> None:
                pts = _ease_points(self.cursor, target, steps)
                # Grab uncropped base once during pure pointer glide, then draw cursor & crop each step
                base = grab_checked(
                    win,
                    win_size=self.win_size,
                    crop=None,
                    cursor=None,
                    extra_cards=extra_cards,
                    popup=popup,
                )
                for pt in pts:
                    pm = base.copy()
                    _draw_cursor(pm, pt, click=False)
                    if self.crop is not None:
                        cx, cy, cw, ch = self.crop
                        pm = pm.copy(int(cx), int(cy), int(cw), int(ch))
                    self.add(pm, step_ms)
                self.cursor = target

            def save(self, out_gif: Path) -> None:
                _encode_gif(uv_exe, scratch_root, self.frames, out_gif, width=self.out_width)

        win = MainWindow(api, auto_refresh=True, auto_check=False)
        win.pool_tab.detector.timer.setInterval(5)
        win.resize(*WIN_SIZE)
        win.show()
        until(lambda: win.sets_tab.set_table.rowCount() >= 1 and not win.sets_tab.busy, 30.0, "sets listed")

        if want("sets"):
            # ------------------------------------------------------------------
            # Bonus still: Sets tab (TRK Ready with real icons & clean path)
            # ------------------------------------------------------------------
            print("\n[Still] Capturing sets_ready.png...")
            win.tabs.setCurrentWidget(win.sets_tab)
            win.sets_tab._select_code("TRK")
            until(lambda: "TRK" in win.sets_tab.overviews, 20.0, "TRK overview")
            pump(0.4)
            grab_checked(win).save(str(out_dir / "sets_ready.png"))

        if want("builder"):
            # ------------------------------------------------------------------
            # GIF 1 (Hero): Sealed — pool already pasted -> Build (<1s) -> the best deck ->
            #               hover 2 cards with big preview -> atomic 40-card swap -> Reset to build (ends high!)
            # ------------------------------------------------------------------
            print("\n[GIF 1] Recording sealed_builder.gif (1:1 cropped hero workflow)...")
            win.set_mode("sealed")
            win.tabs.setCurrentWidget(win.pool_tab)
            pt = win.pool_tab
            # Paste real public TRK Sealed pool BEFORE recording so frame 0 has no empty screen!
            pt.text.setPlainText(hero_pool_text)
            until(lambda: pt.set_code == "TRK" and pt._check_snapshot == ("TRK", hero_pool_text) and not pt.check_task.running, 30.0, "TRK pool detected")
            pt.fmt_bo1.click()
            pump(0.35)

            # Size window tightly around Deck + Win-rate panel for crisp 1:1 native pixels (0% shrink!)
            gif1_win = (1012, 748)
            gif1_crop = (6, 74, 1000, 666)
            win.resize(*gif1_win)
            pump(0.35)

            rec1 = GifRecorder("sealed_builder", win_size=gif1_win, crop=gif1_crop, out_width=None)
            build_pos = _center_in(win, pt.build_btn)
            rec1.cursor = (build_pos[0] + 100.0, build_pos[1] - 90.0)
            # Frame 0: pool already pasted & detected, ready to build!
            rec1.hold(win, 450)
            # Move to Build best decks and click well within the first second (~0.63s)
            rec1.move_to(win, build_pos, steps=3, step_ms=60)
            rec1.hold(win, 160, click=True)
            pt.build_btn.click()
            until(lambda: pt.result is not None and not pt.task.running and len(pt.builders) >= 1, 90.0, "TRK sealed deck built")
            ed = pt.builders[0]
            ed.wait_idle(15000, swaps=True)
            # Fit all 6 MV columns cleanly with zero horizontal scroll beside the Win-rate box at exact 1:1 pixels
            ed.size_slider.setValue(94)
            pump(0.45)

            # Payoff frame: Best deck (#1 BG+r) held ~1.6s!
            rec1.hold(win, 1600)

            # Pick 2 strong iconic cards in DIFFERENT MV columns that are FULLY visible inside deck_pile viewport
            deck_vals = ed._values("deck")
            deck_cids_sorted = sorted(
                [cid for cid in ed.deck if not ed._is_basic(cid) and cid in deck_vals],
                key=lambda cid: -deck_vals[cid][0],
            )
            vis_r = ed.deck_pile.visibleRegion().boundingRect()
            vp_tl = ed.deck_pile.mapTo(win, vis_r.topLeft())
            vp_br = ed.deck_pile.mapTo(win, vis_r.bottomRight())
            vp_right = vp_br.x()
            vp_bot = vp_br.y()

            def _deck_card_pt(cid: int) -> tuple[float, float] | None:
                r = next((rect for rect, c in ed.deck_pile._items if c == cid), None)
                if r is None:
                    return None
                p = _widget_point(win, ed.deck_pile, r.center().x(), r.top() + 26)
                if not (vp_tl.x() + 18 <= p[0] <= vp_right - 22 and vp_tl.y() + 12 <= p[1] <= vp_bot - 12):
                    return None
                return p

            hover_cids: list[tuple[int, tuple[float, float]]] = []
            used_x: list[float] = []
            for cid in deck_cids_sorted:
                pt_c = _deck_card_pt(cid)
                if pt_c is None:
                    continue
                if any(abs(pt_c[0] - ux) < 75 for ux in used_x):
                    continue
                hover_cids.append((cid, pt_c))
                used_x.append(pt_c[0])
                if len(hover_cids) == 2:
                    break
            if len(hover_cids) < 2:
                raise RuntimeError("Could not locate 2 well-separated visible cards in built deck for hover previews")

            cx1, cy1, cw1, ch1 = gif1_crop

            def _popup_pos_in_crop(pop_w, card_pt: tuple[float, float]) -> tuple[int, int]:
                # Place floating card preview cleanly inside the crop over the left/middle deck area
                # so the right-hand Win-rate box remains 100% visible!
                pw, ph = pop_w.width(), pop_w.height()
                max_right_x = min(vp_right - pw - 6, cx1 + 640 - pw)
                if card_pt[0] + 45 + pw <= max_right_x + pw:
                    px = int(card_pt[0] + 45)
                else:
                    px = max(cx1 + 14, int(card_pt[0] - pw - 40))
                px = max(cx1 + 14, min(max_right_x, px))
                py = max(cy1 + 78, min(cy1 + ch1 - ph - 16, int(card_pt[1] - 30)))
                return px, py

            for idx_h, (hcid, hpt) in enumerate(hover_cids):
                cname = str(ed.info[hcid]["name"])
                rec1.move_to(win, hpt, steps=3, step_ms=60)
                ensure_all_visible_images(win, extra=[("TRK", cname)])
                ed._on_hover(hcid, "deck")
                pump(0.25)
                # Ensure FloatingCardPreview has rendered the full card image at native sharpness
                pt.hover_popup.show_card("TRK", cname, ed.preview_caption.text(), QPoint(0, 0))
                pump(0.25)
                ppos = _popup_pos_in_crop(pt.hover_popup, hpt)
                rec1.hold(win, 1400 if idx_h == 0 else 1350, extra_cards=[("TRK", cname)], popup=(pt.hover_popup, ppos))
                pt.hover_popup.hide()
                pump(0.1)

            # Atomic 40-card swap: move an in-color sideboard card IN and cut a strong deck card OUT in ONE step
            # so the deck stays at 40/40 cards (never 41 cards, never showing the red "Estimate less reliable" warning!)
            # (its main colors: 5 or more cards; a splash color has too few lands for one more card)
            color_n = {ch: sum(n for cid, n in ed.deck.items() if ch in str((ed.info.get(cid) or {}).get("cost") or "")) for ch in "WUBRG"}
            deck_colors = {ch for ch, n in color_n.items() if n >= 5}
            print("  deck:", pt.tabs.tabText(0), color_n)
            side_items = [(r, cid) for r, cid in ed.side_pile._items if not ed._is_basic(cid)]
            side_vals = ed._values("side")

            def _is_in_color_spell(cid: int) -> bool:
                inf = ed.info.get(cid) or {}
                if inf.get("is_land"):
                    return False
                cost_cols = {ch for ch in str(inf.get("cost") or "") if ch in "WUBRG"}
                return cost_cols.issubset(deck_colors)

            chosen_side = None
            for r, cid in sorted(
                [rc for rc in side_items if _is_in_color_spell(rc[1])],
                key=lambda rc: -abs(side_vals.get(rc[1], (0.0, False))[0]),
            ):
                pt_w = _widget_point(win, ed.side_pile, r.center().x(), r.top() + 18)
                if cy1 + 80 < pt_w[1] < cy1 + ch1 - 24 and cx1 + 20 < pt_w[0] < cx1 + 640:
                    chosen_side = (r, cid, pt_w)
                    break
            if chosen_side is None:
                r, cid = side_items[0]
                chosen_side = (r, cid, _widget_point(win, ed.side_pile, r.center().x(), r.top() + 18))
            _, swap_in_cid, side_pt = chosen_side
            cut_cid = next((c for c in deck_cids_sorted[1:] if c in ed.deck and c != swap_in_cid), deck_cids_sorted[0])

            rec1.move_to(win, side_pt, steps=3, step_ms=60)
            rec1.hold(win, 160, click=True)
            # Perform both moves atomically before grabbing so 41-card state is never displayed
            ed.move(swap_in_cid, "side")
            ed.move(cut_cid, "deck")
            ed.wait_idle(15000, swaps=False)
            pump(0.35)
            if sum(ed.deck.values()) != 40:
                raise RuntimeError(f"Expected 40 cards after atomic swap, got {sum(ed.deck.values())}")
            if ed.support_box.isVisible():
                print("  warning after the swap:", swap_in_cid, cut_cid, list(getattr(ed, "deck", {}).items())[:3], [w.text() for w in ed.support_box.findChildren(QLabel)])
                raise RuntimeError("Red 'Estimate less reliable' warning appeared after atomic 40-card swap!")
            rec1.hold(win, 1400)

            # End on a HIGH: click Reset to build to snap right back to the builder's best deck!
            reset_pt = _center_in(win, ed.reset_btn)
            rec1.move_to(win, reset_pt, steps=3, step_ms=60)
            rec1.hold(win, 160, click=True)
            ed.reset_btn.click()
            ed.wait_idle(15000, swaps=False)
            pump(0.4)
            rec1.hold(win, 1900)
            rec1.save(out_dir / "sealed_builder.gif")

            # Capture full-window 1280x800 stills of Deck Builder (Day, Night, Details) for README & GETTING_STARTED
            print("[Stills] Capturing sealed_builder.png, showcase_night.png, builder_details.png at 1280x800...")
            win.resize(*WIN_SIZE)
            ed.size_slider.setValue(130)
            pump(0.45)
            ed._on_hover(hover_cids[0][0], "deck")
            pt.hover_popup.hide()
            pump(0.25)
            top_name = str(ed.info[hover_cids[0][0]]["name"])
            grab_checked(win, cursor=None, extra_cards=[("TRK", top_name)]).save(str(out_dir / "sealed_builder.png"))
            apply_theme(app, "dark")
            pump(0.35)
            grab_checked(win, cursor=None, extra_cards=[("TRK", top_name)]).save(str(out_dir / "showcase_night.png"))
            apply_theme(app, "light")
            pump(0.35)
            pt.tabs.widget(0).setCurrentIndex(1)
            pump(0.45)
            grab_checked(win).save(str(out_dir / "builder_details.png"))
            pt.tabs.widget(0).setCurrentIndex(0)
            pump(0.3)

        if want("event"):
            print("\n[Still] Capturing event_choice.png...")
            corpus = scratch_home / "sets" / EVENT_SET / "corpus"
            ev_names = dict(pl.read_parquet(corpus / "cards.parquet").select("card_id", "name").iter_rows())
            ev_pool = pl.read_parquet(corpus / "pools.parquet").filter(pl.col("draft_id") == EVENT_POOL_DRAFT_ID).sort("card_id")
            win.resize(*WIN_SIZE)
            win.set_shared_choice(EVENT_SET, "sealed", "bo1")
            win.tabs.setCurrentWidget(win.pool_tab)
            pt = win.pool_tab
            pt.show_input()
            text = "Deck\n" + "".join(f"{n} {ev_names[c]}\n" for c, n in ev_pool.select("card_id", "n").iter_rows())
            pt.text.setPlainText(text)
            until(lambda: pt.set_code == EVENT_SET and pt._check_snapshot == (EVENT_SET, text) and not pt.check_task.running, 30.0, "pool detected")
            pt.fmt_bo1.click()
            pump(0.35)
            pt.event_choice.setCurrentIndex(1)
            pt._on_format_clicked(str(pt.event_choice.currentData()))
            pump(0.35)
            pt.build_btn.click()
            until(lambda: pt.result is not None and not pt.task.running and len(pt.builders) >= 1, 120.0, "Arena Direct deck built")
            pt.builders[0].wait_idle(15000, swaps=True)
            pt.show_input()
            pump(0.6)
            grab_checked(win).save(str(out_dir / "event_choice.png"))

        if want("draft"):
            # ------------------------------------------------------------------
            # GIF 2: Draft — Live pick (1:1 cropped to pack + details; ~1.25s hold per pack; fewer travel frames)
            # ------------------------------------------------------------------
            print("\n[GIF 2] Recording draft_live_pick.gif (1:1 cropped pack + details)...")
            win.set_mode("draft")
            win.tabs.setCurrentWidget(win.draft_assistant_tab)
            da = win.draft_assistant_tab
            win.set_shared_choice("TRK", "draft", "bo1")
            lp = da.live_panel
            da.colors_btn.setChecked(False)
            pump(0.4)

            orig_live_state = api.live_draft_state
            current_replay_state: dict[str, Any] = {}

            def _replay_live_state(log_path=None):
                return dict(current_replay_state)

            api.live_draft_state = _replay_live_state
            try:
                gif2_win = (1000, 880)
                win.resize(*gif2_win)
                lp.grid.slider.setValue(140)
                lp.split.setSizes([640, 336])
                pump(0.4)

                # Compute exact crop right from pack_header top to bottom of vsplit (1:1 pixels, 988 px wide,
                # tall enough to show two crisp rows of cards + full right details chart!)
                hdr_top = lp.pack_header.mapTo(win, QPoint(0, 0)).y()
                vs_bot = lp.vsplit.mapTo(win, QPoint(0, lp.vsplit.height())).y()
                crop2_y = max(0, hdr_top - 6)
                crop2_h = min(gif2_win[1] - crop2_y - 4, max(600, vs_bot - crop2_y + 4))
                gif2_crop = (6, crop2_y, 988, crop2_h)

                rec2 = GifRecorder("draft_live_pick", win_size=gif2_win, crop=gif2_crop, out_width=None)
                rec2.cursor = (300.0, crop2_y + 180.0)
                picked_so_far: list[str] = []
                history_so_far: list[dict[str, Any]] = []
                shown_steps = [0, 1, 2, 4, 14]  # P1P1, P1P2, P1P3, P1P5, P2P1 — crisp ~1.25s+ hold on every pack!

                for step_idx, entry in enumerate(public_draft):
                    pnum, knum = entry["pack"], entry["pick"]
                    pack_cards = list(entry["pack_cards"])
                    chosen_card = str(entry["picked"])

                    if step_idx in shown_steps:
                        current_replay_state = {
                            "available": True,
                            "reason": "",
                            "source": "17Lands public TRK PremierDraft",
                            "detailed_logs": True,
                            "event_name": "PremierDraft_TRK",
                            "kind": "human",
                            "set_code": "TRK",
                            "draft_id": f"public_trk_{LIVE_DRAFT_ID[:8]}",
                            "pack_number": pnum,
                            "pick_number": knum,
                            "pack_grp_ids": [],
                            "pack_cards": pack_cards,
                            "missing_seen_pick": 0,
                            "missing_grp_ids": [],
                            "missing_cards": [],
                            "missing_own_pick_known": True,
                            "picked_grp_ids": [],
                            "picked_cards": list(picked_so_far),
                            "pick_history": list(history_so_far),
                            "unknown_ids": [],
                            "completed": False,
                            "timestamp": "",
                            "warnings": [],
                        }
                        lp.read_arena_log(quiet=False)
                        until(
                            lambda p=pnum, k=knum: not lp.log_task.running
                            and not lp.rank_task.running
                            and not lp.stats_task.running
                            and (lp.draft_state or {}).get("pack_number") == p
                            and (lp.draft_state or {}).get("pick_number") == k
                            and len(lp.grid.tiles) > 0,
                            30.0,
                            f"Live pick P{pnum}P{knum}",
                        )
                        if knum <= 6:
                            until(
                                lambda: not lp.stats_task.running and any("Comes back:" in t.text() for t in lp.grid.tiles),
                                20.0,
                                f"Comes back P{pnum}P{knum}",
                            )
                        pump(0.3)

                        if step_idx == 1:
                            # P1P2: firm close call + unsure Vulcan Mind-Meld!
                            uns_tile = next((t for t in lp.grid.tiles if t.card.get("name") == "Vulcan Mind-Meld"), lp.grid.tiles[0])
                            top_tile = lp.grid.tiles[0]
                            rec2.hold(win, 1250)
                            rec2.move_to(win, _center_in(win, uns_tile), steps=2, step_ms=60)
                            lp._on_card_hovered(uns_tile.card)
                            pump(0.3)
                            rec2.hold(win, 1500, extra_cards=[("TRK", uns_tile.card["name"])])
                            # Capture full-window 1280x800 PNG still of P1P2 too
                            win.resize(*WIN_SIZE)
                            lp.grid.slider.setValue(130)
                            pump(0.35)
                            grab_checked(win, cursor=None, extra_cards=[("TRK", uns_tile.card["name"])]).save(str(out_dir / "draft_live_pick.png"))
                            win.resize(*gif2_win)
                            lp.grid.slider.setValue(140)
                            lp.split.setSizes([640, 336])
                            pump(0.3)
                            top_tile = lp.grid.tiles[0]
                            rec2.move_to(win, _center_in(win, top_tile), steps=2, step_ms=55)
                            rec2.hold(win, 150, click=True)
                        elif step_idx == 14:
                            # P2P1: Colors so far filled in + open lane tag!
                            rec2.hold(win, 1250)
                            lane_tile = next((t for t in lp.grid.tiles if "open" in t.text() or "taken" in t.text()), lp.grid.tiles[0])
                            rec2.move_to(win, _center_in(win, lane_tile), steps=2, step_ms=60)
                            lp._on_card_hovered(lane_tile.card)
                            pump(0.3)
                            rec2.hold(win, 1850, extra_cards=[("TRK", lane_tile.card["name"])])
                            # ... and the colors are clear: a still of the order by win rate in them, on its first card
                            if (lp.last_result or {}).get("sort") != "pair_rate":
                                raise RuntimeError("the showcase draft's colors are not clear at P2P1: choose another draft for draft_your_colors.png")
                            win.resize(*WIN_SIZE)
                            lp.grid.slider.setValue(130)
                            pump(0.35)
                            lp._on_card_hovered(lp.grid.tiles[0].card)
                            pump(0.3)
                            grab_checked(win, cursor=None, extra_cards=[("TRK", lp.grid.tiles[0].card["name"])]).save(str(out_dir / "draft_your_colors.png"))
                            win.resize(*gif2_win)
                            lp.grid.slider.setValue(140)
                            lp.split.setSizes([640, 336])
                            pump(0.3)
                        else:
                            rec2.hold(win, 1250)
                            target_tile = next((t for t in lp.grid.tiles if t.card.get("name") == chosen_card), lp.grid.tiles[0])   # (after the hold: the tiles can be made again while it runs)
                            rec2.move_to(win, _center_in(win, target_tile), steps=2, step_ms=55)
                            lp._on_card_hovered(target_tile.card)
                            pump(0.2)
                            rec2.hold(win, 150, click=True, extra_cards=[("TRK", target_tile.card["name"])])

                    picked_so_far.append(chosen_card)
                    history_so_far.append(
                        dict(pack=pnum, pick=knum, pack_cards=pack_cards, picked=chosen_card, picked_all=[chosen_card])
                    )

                rec2.save(out_dir / "draft_live_pick.gif")

                # Full-window 1280x800 stills for GETTING_STARTED.md: Colors so far
                print("[Stills] Capturing draft_colors.png at 1280x800...")
                win.resize(*WIN_SIZE)
                lp.grid.slider.setValue(130)
                da.show_colors()
                pump(0.4)
                grab_checked(win).save(str(out_dir / "draft_colors.png"))
            finally:
                api.live_draft_state = orig_live_state

        if want("report"):
            # ------------------------------------------------------------------
            # GIF 3: Report — 1:1 cropped strictly to the visual charts (Color-pair bars -> Card hover popup -> Pool luck bars)
            # ------------------------------------------------------------------
            print("\n[GIF 3] Recording set_report.gif (1:1 cropped to charts & card popup, skipping text walls)...")
            win.set_mode("sealed")
            win.tabs.setCurrentWidget(win.report_tab)
            win.resize(*WIN_SIZE)
            rt = win.report_tab
            rt.select_set("TRK")
            rt.fmt_bo1.click()
            until(
                lambda: rt._loaded_key == ("TRK", "bo1") and not rt.task.running and "pool_luck" in rt._secs,
                45.0,
                "TRK Bo1 report with Pool luck",
            )
            pump(0.5)
            # The page as it opens: the tiles and the written Summary
            grab_checked(win).save(str(out_dir / "report_summary.png"))
            for key in ("pairs", "cards", "pool_luck", "splash_economics"):          # (sections start folded)
                if key in rt._secs:
                    rt._secs[key].set_open(True)
            pump(0.5)

            # Capture full-window 1280x800 stills first
            sbar = rt.scroll.verticalScrollBar()
            sbar.setValue(max(0, rt._secs["pairs"].y() - 10))
            rt._select_nav("pairs")
            pump(0.3)
            grab_checked(win).save(str(out_dir / "set_report.png"))
            sbar.setValue(max(0, rt._secs["pool_luck"].y() - 10))
            rt._select_nav("pool_luck")
            pump(0.3)
            grab_checked(win).save(str(out_dir / "report_pool_luck.png"))

            # Now size cleanly so the Report chart pane is 960 px wide at exact 1:1 native pixels!
            gif3_win = (1186, 756)
            win.resize(*gif3_win)
            pump(0.4)
            vp_tl = rt.scroll.viewport().mapTo(win, QPoint(0, 0))
            vp_w = rt.scroll.viewport().width()
            vp_h = rt.scroll.viewport().height()
            crop3_w = min(960, vp_w)
            crop3_h = min(588, vp_h)
            gif3_crop = (vp_tl.x(), vp_tl.y(), crop3_w, crop3_h)
            cx3, cy3, cw3, ch3 = gif3_crop

            y_pairs = max(0, rt._secs["pairs"].y() - 6)
            y_cards = max(0, rt._secs["cards"].y() - 6)
            y_pl = max(0, rt._secs["pool_luck"].y() - 6)

            rec3 = GifRecorder("set_report", win_size=gif3_win, crop=gif3_crop, out_width=None)
            rec3.cursor = (cx3 + 80.0, cy3 + 120.0)

            # Beat 1: Color-pair win-rate bars + How sure? badges + Splashes bars (skip paragraphs above!)
            sbar.setValue(y_pairs)
            rt._select_nav("pairs")
            pump(0.3)
            rec3.hold(win, 2250)

            # Smooth 3-step scroll directly to Cards: where players misjudge + giant 1:1 card art popup!
            for frac in (0.35, 0.72, 1.0):
                sbar.setValue(int(y_pairs + (y_cards - y_pairs) * frac))
                pump(0.08)
                rec3.hold(win, 85)
            rt._select_nav("cards")
            pump(0.25)

            cards_sec = rt._secs["cards"]
            vis_link = None
            for lk in rt._card_links:
                if cards_sec.isAncestorOf(lk) and lk.isVisible():
                    pt_lk = _center_in(win, lk)
                    if cy3 + 40 < pt_lk[1] < cy3 + ch3 - 60 and cx3 + 10 < pt_lk[0] < cx3 + cw3 - 40:
                        vis_link = (lk, pt_lk)
                        break
            if vis_link is None:
                raise RuntimeError("No visible CardLink in Report Cards section for hover popup")
            lk, lk_pt = vis_link
            rec3.move_to(win, lk_pt, steps=2, step_ms=65)
            ensure_all_visible_images(win, extra=[("TRK", lk.name)])
            rt.hover_popup.show_card("TRK", lk.name, lk.caption, QPoint(0, 0))
            pump(0.25)
            pop_x = max(cx3 + 16, min(cx3 + cw3 - rt.hover_popup.width() - 16, int(lk_pt[0]) + 32))
            pop_y = max(cy3 + 16, min(cy3 + ch3 - rt.hover_popup.height() - 16, int(lk_pt[1]) - 50))
            rec3.hold(win, 2200, extra_cards=[("TRK", lk.name)], popup=(rt.hover_popup, (pop_x, pop_y)))
            rt.hover_popup.hide()
            pump(0.12)

            # Smooth 3-step scroll directly to Pool luck blue bars + Splash economics red bars!
            for frac in (0.35, 0.72, 1.0):
                sbar.setValue(int(y_cards + (y_pl - y_cards) * frac))
                pump(0.08)
                rec3.hold(win, 85)
            rt._select_nav("pool_luck")
            pump(0.25)
            rec3.hold(win, 2400)
            rec3.save(out_dir / "set_report.gif")

        if want("explorer"):
            # ------------------------------------------------------------------
            # GIF 4: Format Explorer — 1:1 cropped to Cards by color pair chart + comparison panel
            # ------------------------------------------------------------------
            print("\n[GIF 4] Recording format_explorer.gif (1:1 cropped chart + comparison panel)...")
            fe = win.format_explorer_tab
            win.tabs.setCurrentWidget(fe)
            win.resize(*WIN_SIZE)
            fe.show_pair_cards()
            pp = fe.pair_page
            win.set_shared_choice("TRK", "sealed", "bo1")
            until(lambda: not pp.task.running and pp.pair_buttons[EXPLORER_PAIR].isEnabled(), 30.0, "TRK Format Explorer loaded")
            pp.pair_buttons[EXPLORER_PAIR].click()
            until(lambda: not pp.task.running and len(pp.shown) >= 40, 30.0, "TRK WR cards shown")
            pump(0.45)

            gif4_win = (1000, 900)
            win.resize(*gif4_win)
            pp.body_split.setSizes([660, 316])
            pump(0.45)
            ensure_all_visible_images(win)

            # Crop cleanly around the scatter chart + right comparison panel (1:1 pixels, 988 px wide,
            # tall enough to show the full card art below the Comparing table uncut!)
            bs_tl = pp.body_split.mapTo(win, QPoint(0, 0))
            bs_bot = pp.body_split.mapTo(win, QPoint(0, pp.body_split.height())).y()
            crop4_y = max(0, bs_tl.y() - 6)
            crop4_h = min(gif4_win[1] - crop4_y - 4, max(580, bs_bot - crop4_y + 4))
            gif4_crop = (6, crop4_y, 988, crop4_h)

            point_by_name = {}
            for it in pp.chart.scene().items():
                if isinstance(it, PointItem):
                    point_by_name[str(it.info["card"]["name"])] = it

            wanted_pair = [
                "Captain James T. Kirk",
                "Captain Jean-Luc Picard",
                "U.S.S. Enterprise-A, Free Spirit",
                "Hologram Janeway",
            ]
            chosen_pts = [point_by_name[nm] for nm in wanted_pair if nm in point_by_name][:2]
            if len(chosen_pts) < 2:
                by_eff = sorted(point_by_name.values(), key=lambda it: -float(it.info["row"].get("eff") or 0.0))
                chosen_pts = by_eff[:2]

            def item_win_pt(it: PointItem) -> tuple[float, float]:
                name = it.info["card"]["name"]                       # (a redrawn chart has new points: the one of this card now)
                it = next(x for x in pp.chart.scene().items() if isinstance(x, PointItem) and x.info["card"]["name"] == name)
                vp = pp.chart.mapFromScene(it.pos())
                wp = pp.chart.viewport().mapTo(win, vp)
                return float(wp.x()), float(wp.y())

            rec4 = GifRecorder("format_explorer", win_size=gif4_win, crop=gif4_crop, out_width=None)
            rec4.cursor = (330.0, crop4_y + 240.0)
            rec4.hold(win, 1100)

            # Glide to card #1 -> hover -> Ctrl+click to pin & compare (#1 orange badge)
            it1 = chosen_pts[0]
            pt1 = item_win_pt(it1)
            rec4.move_to(win, pt1, steps=3, step_ms=65)
            pp._on_hover(it1.info)
            pump(0.25)
            rec4.hold(win, 650, extra_cards=[("TRK", it1.info["card"]["name"])])
            rec4.hold(win, 160, click=True, extra_cards=[("TRK", it1.info["card"]["name"])])
            pp._on_click(it1.info)
            pp.toggle_compare(it1.info)
            pump(0.35)
            rec4.hold(win, 1300, extra_cards=[("TRK", it1.info["card"]["name"])])

            # Glide to card #2 -> hover -> Ctrl+click to compare side-by-side (#2 blue badge + Comparing table)
            it2 = chosen_pts[1]
            pt2 = item_win_pt(it2)
            rec4.move_to(win, pt2, steps=3, step_ms=65)
            pp._on_hover(it2.info)
            pump(0.25)
            rec4.hold(win, 600, extra_cards=[("TRK", it2.info["card"]["name"])])
            rec4.hold(win, 160, click=True, extra_cards=[("TRK", it2.info["card"]["name"])])
            pp._on_click(it2.info)
            pp.toggle_compare(it2.info)
            pump(0.4)
            rec4.hold(win, 2400, extra_cards=[("TRK", it2.info["card"]["name"])])
            rec4.save(out_dir / "format_explorer.gif")

            # Full-window 1280x800 stills for GETTING_STARTED.md: Format Explorer + Deck Search
            print("[Stills] Capturing format_explorer.png and deck_search.png at 1280x800...")
            win.resize(*WIN_SIZE)
            pump(0.4)
            grab_checked(win, cursor=None, extra_cards=[("TRK", it2.info["card"]["name"])]).save(str(out_dir / "format_explorer.png"))

            win.show_deck_search_tab()
            ds = win.deck_search_tab
            until(lambda: ds.set_combo.count() >= 1 and ds._meta_ok() and not ds.task.running, 30.0, "deck search ready")
            idx_ds = ds.set_combo.findData("TRK")
            if idx_ds >= 0:
                ds.set_combo.setCurrentIndex(idx_ds)
            until(lambda: ds._meta_ok() and not ds.task.running, 30.0, "TRK deck search meta")
            ds.card_edit.setText("Captain James T. Kirk")
            ds.search_btn.click()
            until(lambda: not ds.task.running and ds._pending is None and ds.searched is not None, 30.0, "TRK deck search results")
            pump(0.5)
            grab_checked(win).save(str(out_dir / "deck_search.png"))

        # ------------------------------------------------------------------
        # Stills: Meta map, When to play it and Theme cards (Premier Draft: the format with the most games)
        # ------------------------------------------------------------------
        if want("discovery"):
            print("\n[Stills] Capturing meta_map.png, when_to_play.png and theme_cards.png at 1280x800...")
            fe = win.format_explorer_tab
            win.tabs.setCurrentWidget(fe)
            win.set_shared_choice("TRK", "draft", "bo1")
            fe.show_meta_map()
            until(lambda: fe.pair_page.set_code() == "TRK" and not fe.discovery_ctrl.task.running and fe.meta_page.stack.currentIndex() == 0, 90.0, "TRK Meta map")
            pump(0.6)
            grab_checked(win).save(str(out_dir / "meta_map.png"))
            fe.show_when_to_play()
            wp = fe.when_page
            until(lambda: not wp.task.running and len(wp.visible_rows()) >= 10, 90.0, "TRK when to play it")
            pump(0.6)
            grab_checked(win).save(str(out_dir / "when_to_play.png"))
            fe.show_theme_cards()
            tp = fe.themes_page
            until(lambda: not tp.task.running and len(tp.visible_rows()) >= 10, 90.0, "TRK theme cards")
            pump(0.6)
            grab_checked(win).save(str(out_dir / "theme_cards.png"))

        # ------------------------------------------------------------------
        # GIF 5: Ask — a question is typed, answered as a chart, and one of the offered next questions is clicked
        # ------------------------------------------------------------------
        if want("ask"):
            print("\n[GIF 5] Recording ask.gif...")
            fe = win.format_explorer_tab
            win.tabs.setCurrentWidget(fe)
            win.set_shared_choice("TRK", "draft", "bo1")
            fe.show_ask()
            ap_ = fe.ask_page
            until(lambda: ap_.chips() and not ap_.task.running, 60.0, "Ask examples")
            gif5_win = (1040, 720)
            win.resize(*gif5_win)
            pump(0.45)
            top5 = ap_.edit.mapTo(win, QPoint(0, 0)).y() - 8
            gif5_crop = (6, top5, gif5_win[0] - 12, gif5_win[1] - top5 - 6)
            rec5 = GifRecorder("ask", win_size=gif5_win, crop=gif5_crop, out_width=None)
            rec5.cursor = (gif5_win[0] * 0.55, top5 + 260.0)
            rec5.hold(win, 900)
            words = ASK_QUESTION.split(" ")
            for k in range(1, len(words) + 1):
                ap_.edit.setText(" ".join(words[:k]))
                pump(0.03)
                rec5.hold(win, 130)
            rec5.move_to(win, _center_in(win, ap_.ask_btn), steps=3, step_ms=60)
            rec5.hold(win, 160, click=True)
            ap_.ask_btn.click()
            until(lambda: ap_.answer.get("ok") and not ap_.task.running, 60.0, "the answer")
            pump(0.5)
            rec5.hold(win, 3200)
            nxt = next((b for b in ap_.next.findChildren(QPushButton) if b.isVisible() and "skill" in b.text().lower()), None)
            if nxt is None:
                raise RuntimeError("No 'At equal player skill' button under the answer")
            first = dict(ap_.answer)
            rec5.move_to(win, _center_in(win, nxt), steps=3, step_ms=60)
            rec5.hold(win, 160, click=True)
            nxt.click()
            until(lambda: ap_.answer.get("ok") and ap_.answer.get("read_as") != first.get("read_as") and not ap_.task.running, 60.0, "the next answer")
            pump(0.5)
            rec5.hold(win, 3000)
            rec5.save(out_dir / "ask.gif")

            print("[Still] Capturing ask.png at 1280x800...")
            win.resize(*WIN_SIZE)
            ap_.ask(ASK_STILL)
            until(lambda: ap_.answer.get("ok") and ap_.question == ASK_STILL and not ap_.task.running, 60.0, "the still's answer")
            pump(0.5)
            grab_checked(win).save(str(out_dir / "ask.png"))

        win.set_mode("sealed")
        win.close()
        pump(0.2)

    finally:
        shutil.rmtree(scratch_root, ignore_errors=True)

    # Strict post-check: real app home MUST be 100% untouched!
    after_snap = _snapshot_tree(real_home)
    added = set(after_snap) - set(before_snap)
    removed = set(before_snap) - set(after_snap)
    changed = {k for k in set(before_snap) & set(after_snap) if before_snap[k] != after_snap[k]}
    print(f"\nReal app home integrity check: added={len(added)}, removed={len(removed)}, changed={len(changed)}")
    if added or removed or changed:
        raise RuntimeError(f"Real app home modified! added={added}, removed={removed}, changed={changed}")

    print("\n=== Showcase outputs ===")
    total_bytes = 0
    out_files = []
    for p in sorted(out_dir.iterdir()):
        if p.is_file():
            sz = p.stat().st_size
            total_bytes += sz
            out_files.append(p.name)
            print(f"  {p.name:28s} {sz / 1024:8.1f} KB")
    print(f"  TOTAL: {total_bytes / 1024 / 1024:.2f} MB")

    # Privacy scan every generated showcase image/GIF
    sys.path.insert(0, str(ROOT / "tools"))
    import export_public

    hits = export_public.scan(out_files, root=out_dir)
    if hits:
        raise RuntimeError(f"Personal strings found in showcase outputs: {hits}")
    print(f"Privacy scan clean across {len(out_files)} showcase files.")


if __name__ == "__main__":
    main()
