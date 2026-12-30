"""The test of docs/play_limits/RULE_WIN_RATE.md, from the sums per event that `play_limits_check.py one` saved.

    python scripts/play_limits_win_rate.py OUT.npz [OUT.npz ...]
"""
from __future__ import annotations

import sys
from statistics import NormalDist

import numpy as np

DECIDE = ("TRK", "FRA", "HOB", "MSH", "SOS")
REPS, SEED, MIN_GAMES, KEEP = 2000, 1231, 30, 0.9


def against(t: np.ndarray) -> tuple[float, float]:
    """(d, standard error) of the card against the weakest three from sums per event; events are kept together."""
    d, inf = 0.0, np.zeros(len(t))
    for i, sign in ((0, 1), (2, -1), (8, -1), (10, 1)):                      # card drawn / not, weakest three drawn / not
        n = t[:, i].sum()
        m = t[:, i + 1].sum() / n
        d += sign * m
        inf += sign * (t[:, i + 1] - m * t[:, i]) / n
    return float(d), float(np.sqrt((inf**2).sum()))


def spread(d: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    """(m, t) of the limits' true values (DerSimonian-Laird)."""
    w = 1 / s**2
    q = (w * (d - (w * d).sum() / w.sum()) ** 2).sum()
    t2 = max(0.0, (q - len(d) + 1) / (w.sum() - (w**2).sum() / w.sum()))
    w = 1 / (s**2 + t2)
    return float((w * d).sum() / w.sum()), float(np.sqrt(t2))


def pulled(d, s, m, t):
    """(pulled value, chance that the true one is above 0)."""
    if t == 0:
        return m, float(m > 0)
    v = 1 / (1 / s**2 + 1 / t**2)
    e = v * (d / s**2 + m / t**2)
    return e, NormalDist().cdf(e / np.sqrt(v))


def main(files: list[str]) -> None:
    rows = [r for f in files for r in np.load(f, allow_pickle=True)["rows"] if r["low"]]
    full = [(r, *against(r["sums"])) for r in rows if min(r["sums"][:, 0].sum(), r["sums"][:, 2].sum()) >= MIN_GAMES]
    half = []
    for r in rows:
        a, b = (r["sums"][r["ev"] % 2 == k] for k in (0, 1))
        if min(a[:, 0].sum(), a[:, 2].sum(), b[:, 0].sum(), b[:, 2].sum()) >= MIN_GAMES:
            half.append((r["set"], r["name"], against(a), against(b)))
    sets = np.array([h[0] for h in half])
    gain, weight, picks = np.zeros((2, len(half))), np.zeros((2, len(half))), []
    for k in (0, 1):
        X, Y = (np.array([h[2 + j] for h in half]) for j in (k, 1 - k))
        for i, h in enumerate(half):
            m, t = spread(*X[sets != h[0]].T)
            e, p = pulled(*X[i], m, t)
            gain[k, i] = (Y[i, 0] - m) ** 2 - (Y[i, 0] - e) ** 2
            weight[k, i] = 1 / (Y[i, 1] ** 2 + t**2)
            if p > 0.5:
                picks.append((h[0], h[1], k, X[i], round(p, 2), Y[i]))
    rng = np.random.default_rng(SEED)
    for what, idx in (("all 12 sets", np.arange(len(half))), ("five newest", np.flatnonzero(np.isin(sets, DECIDE)))):
        f = lambda j: (gain[:, j] * weight[:, j]).sum() / weight[:, j].sum()  # noqa: E731
        b = [f(rng.choice(idx, len(idx))) for _ in range(REPS)]
        print(f"line 1, {what}: {len(idx)} limits, squared error lower by {f(idx):+.2f} ({np.quantile(b, .025):+.2f} to {np.quantile(b, .975):+.2f})")
        q = np.array([y for s, *_, y in picks if what[0] == "a" or s in DECIDE]).reshape(-1, 2)
        if len(q):
            w = 1 / q[:, 1] ** 2
            print(f"line 2, {what}: {len(q)} picks, mean d in the other half {(w * q[:, 0]).sum() / w.sum():+.2f} +- {w.sum() ** -.5:.2f}")
    for s, n, k, x, p, y in picks:
        print(f"   {s} {n} (half {k}): {x[0]:+.1f}+-{x[1]:.1f}, chance {p}; other half {y[0]:+.1f}+-{y[1]:.1f}")
    m, t = spread(*np.array([(d, s) for _, d, s in full]).T)
    print(f"full data: m {m:.2f}, t {t:.2f}, {len(full)} limits; chance above 30%:")
    for r, d, s in sorted(full, key=lambda z: -pulled(z[1], z[2], m, t)[1]):
        e, p = pulled(d, s, m, t)
        if p > 0.3:
            print(f"   {r['set']} {r['name']} ({r['need']} {r['label']}): d {d:+.2f}+-{s:.2f}, pulled {e:+.2f}, chance {p:.2f}{'  -> goes' if p >= KEEP else ''}")


if __name__ == "__main__":
    main(sys.argv[1:])
