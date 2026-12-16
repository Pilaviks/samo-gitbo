"""Reproduction check (Amendment 8): our GIT-BO components vs the original code on Ackley D = 100.

Reads the per-seed CSVs that `run_ours.py` and `run_original.py` write
(``ours__ackley__D100__seed<s>.csv``, ``original__ackley__D100__seed<s>.csv``), and:

- plots best-so-far Ackley (lower is better; ``best_ackley = -best_so_far``), mean ± std over seeds,
  for both implementations in one figure;
- prints mean ± std, min and max at iterations 50, 100 and 200 ("iteration k" = after k BO
  iterations, i.e. CSV row ``iteration == k - 1``);
- states whether Amendment 8's pre-declared criterion is met: (i) our mean best-so-far at iteration 200
  lies within the original's per-seed range (min to max), and (ii) at each of iterations 50, 100 and 200,
  ``|mean_ours - mean_orig| <= sqrt((sd_orig^2 + sd_ours^2) / 2)`` (sample SDs over seeds, ddof = 1);
- reports the paired Wilcoxon signed-rank test (pairs by seed: both use the same initial design) on the
  per-seed final values for description only: with 5 pairs its smallest two-sided p is 0.0625, so it
  cannot decide anything.

Nothing is tuned or re-run here; incomplete inputs are reported, not filled in.

    .venv/bin/python experiments/repro/compare.py --dir <folder with the CSVs> [--out <figure path>]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

IMPLS = ("original", "ours")
CHECKPOINTS = (50, 100, 200)
FINAL = 200


def load(folder: Path, dim: int) -> pd.DataFrame:
    """All per-seed CSVs as one frame; columns impl, seed, iteration, best_ackley."""
    frames = []
    for impl in IMPLS:
        for f in sorted(folder.glob(f"{impl}__ackley__D{dim}__seed*.csv")):
            d = pd.read_csv(f)
            frames.append(d.assign(impl=impl)[["impl", "seed", "iteration", "best_ackley"]])
    if not frames:
        raise SystemExit(f"no {'/'.join(IMPLS)}__ackley__D{dim}__seed*.csv in {folder}")
    return pd.concat(frames, ignore_index=True)


def at(df: pd.DataFrame, impl: str, k: int) -> pd.Series:
    """Per-seed best-so-far Ackley after ``k`` iterations (seeds that reached it), indexed by seed."""
    d = df[(df.impl == impl) & (df.iteration == k - 1)]
    return d.set_index("seed").best_ackley.sort_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--out", type=Path, default=None, help="figure path (default <dir>/repro_ackley_D<dim>.png)")
    a = ap.parse_args()
    df = load(a.dir, a.dim)

    print("Runs found (seed: iterations done)")
    for impl in IMPLS:
        n = df[df.impl == impl].groupby("seed").iteration.max() + 1
        print(f"  {impl:9s}", ", ".join(f"{s}: {k}" for s, k in n.items()) or "none")

    print("\nBest-so-far Ackley (lower is better): mean ± std [min, max] over seeds")
    rows = []
    for k in CHECKPOINTS:
        for impl in IMPLS:
            v = at(df, impl, k)
            rows.append(dict(iteration=k, impl=impl, n=len(v),
                             summary="not reached" if v.empty else
                             f"{v.mean():.4f} ± {v.std(ddof=1) if len(v) > 1 else 0:.4f} [{v.min():.4f}, {v.max():.4f}]"))
    print(pd.DataFrame(rows).pivot(index="iteration", columns="impl", values="summary").to_string())
    print("  (n per cell: " + ", ".join(f"it {r['iteration']} {r['impl']} {r['n']}" for r in rows) + ")")

    print("\nAmendment 8 criterion")
    n_final = min(len(at(df, "original", FINAL)), len(at(df, "ours", FINAL)))
    if n_final < 2:
        print(f"  not evaluable: fewer than 2 seeds reached iteration {FINAL} in both implementations")
    else:
        o, u = at(df, "original", FINAL), at(df, "ours", FINAL)
        lo, hi = o.min(), o.max()
        cond1 = bool(lo <= u.mean() <= hi)
        print(f"  (i)  our mean at iteration {FINAL}, {u.mean():.4f}, within the original's per-seed range "
              f"[{lo:.4f}, {hi:.4f}]: {'yes' if cond1 else 'NO'}")
        cond2 = True
        for k in CHECKPOINTS:
            ok, uk = at(df, "original", k), at(df, "ours", k)
            gap = abs(uk.mean() - ok.mean())
            pooled = float(np.sqrt((ok.std(ddof=1) ** 2 + uk.std(ddof=1) ** 2) / 2))
            hold = bool(gap <= pooled)
            cond2 &= hold
            print(f"  (ii) iteration {k:3d}: |mean_ours - mean_orig| = {gap:.4f} <= pooled SD {pooled:.4f}: "
                  f"{'yes' if hold else 'NO'}  (n = {len(ok)} / {len(uk)})")
        n_all = min(len(at(df, impl, k)) for impl in IMPLS for k in CHECKPOINTS)
        if n_all < 5:
            print(f"  WARNING: only {n_all} of 5 seeds at some checkpoint; the Amendment 8 verdict needs all 5")
        print(f"  => {'CONSISTENT' if cond1 and cond2 else 'NOT CONSISTENT: report as a limitation'}"
              + ("" if n_all >= 5 else " (provisional)"))

        paired = sorted(set(o.index) & set(u.index))
        po, pu = o.loc[paired], u.loc[paired]
        if np.all((pu - po).to_numpy() == 0):
            print("  Wilcoxon (description only): all paired differences are zero")
        else:
            p = float(wilcoxon(pu, po, alternative="two-sided", method="exact").pvalue)
            print(f"  Wilcoxon signed-rank on final values, paired by seed, two-sided, exact (description only): "
                  f"p = {p:.4f}, n = {len(paired)}; the smallest possible p with n = {len(paired)} is "
                  f"{2 / 2 ** len(paired):.4f}, so it cannot decide anything")

    out = a.out or a.dir / f"repro_ackley_D{a.dim}.png"
    fig, ax = plt.subplots(figsize=(5.0, 3.2), constrained_layout=True)
    for impl, color, ls in (("original", "#eb6834", "--"), ("ours", "#2a78d6", "-")):
        g = df[df.impl == impl].groupby("iteration").best_ackley
        m, s, n = g.mean(), g.std(ddof=1).fillna(0.0), g.size()
        it = m.index.to_numpy() + 1
        ax.fill_between(it, m - s, m + s, color=color, alpha=0.2, lw=0)
        ax.plot(it, m, color=color, ls=ls, lw=1.6,
                label=f"{'original GIT-BO (b840861)' if impl == 'original' else 'ours'} (n = {n.max()})")
    for k in CHECKPOINTS:
        ax.axvline(k, color="0.8", lw=0.6, ls=":")
    ax.set_xlabel("BO iterations (after 50 initial points)")
    ax.set_ylabel("best-so-far Ackley (lower is better)")
    ax.set_title(f"Ackley D = {a.dim}: mean ± std over seeds")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out, dpi=200)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
