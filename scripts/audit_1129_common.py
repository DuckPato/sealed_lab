"""Shared helpers for the Task T pre-release audit (docs/audit_1129/)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sealed_lab import config  # noqa: E402
from sealed_lab import provisional as prov  # noqa: E402
from sealed_lab.ingest import registry  # noqa: E402

# The 5 bundled sets, newest first in every table (Task T rule)
SETS = ["TRK", "FRA", "HOB", "MSH", "SOS"]
FULL_SETS = ["FRA", "HOB", "MSH", "SOS"]
FORMATS = ("bo1", "bo3")
PP = 24.75


def check_home_not_real() -> None:
    """Refuse to run against the owner's real app home (%LOCALAPPDATA%/sealed_lab)."""
    home = config.app_home().resolve()
    la = os.environ.get("LOCALAPPDATA")
    if la and home == (Path(la) / "sealed_lab").resolve():
        raise RuntimeError(f"refusing to run on the real app home {home}: set SEALED_LAB_HOME to a byte-copy scratch home")


def check_out_not_home(out: Path) -> None:
    home = config.app_home().resolve()
    out_r = out.resolve()
    if out_r == home or home in out_r.parents:
        raise RuntimeError(f"refusing to write inside app home {home}")


def _tree(root: Path) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    if not root.exists():
        return out
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            try:
                s = os.stat(p)
                out[p] = (s.st_size, s.st_mtime_ns)
            except OSError:
                pass
    return out


def snapshot_all(sets: list[str] = SETS) -> dict[str, dict[str, tuple[int, int]]]:
    """Snapshot sizes and mtimes of real app home, scratch home, and all registered raw/pick files of `sets`."""
    snap: dict[str, dict[str, tuple[int, int]]] = {}
    la = os.environ.get("LOCALAPPDATA")
    snap["real_home"] = _tree(Path(la) / "sealed_lab") if la else {}
    snap["scratch_home"] = _tree(config.app_home())
    raw: dict[str, tuple[int, int]] = {}
    picks: dict[str, tuple[int, int]] = {}
    for sc in sets:
        for f in registry.files(sc, include_shared=False):
            p = Path(f.path)
            if not p.exists():
                continue
            s = p.stat()
            if f.kind == "draft":
                picks[str(p)] = (s.st_size, s.st_mtime_ns)
            else:
                raw[str(p)] = (s.st_size, s.st_mtime_ns)
        for f in prov.pick_files(sc):
            p = Path(f.path)
            if p.exists():
                s = p.stat()
                picks[str(p)] = (s.st_size, s.st_mtime_ns)
    snap["raw_files"] = raw
    snap["pick_files"] = picks
    return snap


def compare_snapshots(before: dict[str, dict], after: dict[str, dict]) -> dict[str, dict]:
    """Compare two snapshots, sanitizing paths so no local user folder ever enters saved JSON."""
    home_r = config.app_home().resolve()
    res: dict[str, dict] = {}
    for k in before:
        changed = sorted(p for p in set(before[k]) | set(after[k]) if before[k].get(p) != after[k].get(p))
        clean = []
        for p in changed[:40]:
            pp = Path(p)
            try:
                clean.append(str(pp.resolve().relative_to(home_r)).replace("\\", "/"))
            except ValueError:
                clean.append(pp.name)
        res[k] = dict(n_files=len(before[k]), n_changed=len(changed), changed=clean)
    return res


def json_default(o: Any):
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple, frozenset)):
        return list(o)
    return str(o)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=json_default), encoding="utf-8")
