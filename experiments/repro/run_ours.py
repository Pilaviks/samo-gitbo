"""Reproduction check, our side: unconstrained single-objective GIT-BO built from OUR components.

Same problem and settings as the original code's defaults (`rosenyu304/GITBO` @ `b840861`,
`scripts/run_GITBO.py`), so the two can be compared on one benchmark:

- Ackley, maximising ``-Ackley(-5 + 15 x)`` for ``x in [0, 1]^D`` (their `TestProblems_Utils/Ackley.py`:
  bounds [-5, 10], BoTorch Ackley with ``negate=True``); D = 100 by default
- initial design: 50 points ``torch.rand(50, D)`` after ``np.random.seed(seed); torch.manual_seed(seed)``
  on the run's device, exactly as their `GITBO()` draws it, so both start from the same points
- 200 iterations, one evaluation each; 5,000 candidates; ``r = 15`` (``RANK_R``); ``s = 0.2`` (``SAMPLE_SCALE``)

Our components, unchanged: `TabPFNSurrogate` (TabPFN v2, one raw forward pass) and its
`mean_gradient`, `subspace.build_subspace` (gradients at the observations), `subspace.generate_candidates`
around the observations' centroid, and deterministic UCB ``mu + 2.33 sigma`` (`acquisition.ucb`).
No feasibility model, no scalarisation.

Known differences from the original, by design (Amendment 4): their acquisition is ``SamplingUCB``
(max of 512 normal draws); their subspace uses gradients at the previous iteration's candidates and
their first iteration draws Sobol candidates over the whole box; ours does neither.

Output: ``<out>/ours__ackley__D<D>__seed<s>.csv`` with one row per iteration: ``best_so_far`` (max of
``-Ackley`` over everything evaluated so far, initial design included — their ``MAX_ARR``),
``best_ackley`` (= ``-best_so_far``), ``y`` and ``time_s``, rewritten after every iteration (rows =
iterations done). A ``.npz`` checkpoint is written every iteration and the run resumes from it.

    .venv/bin/python experiments/repro/run_ours.py --seed 0 --device cuda --out <dir>
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from botorch.test_functions import Ackley

from gitbo.acquisition import ucb, select
from gitbo.subspace import build_subspace, centroid, generate_candidates
from gitbo.surrogates import TabPFNSurrogate


def ackley(X: np.ndarray, dim: int) -> np.ndarray:
    """``-Ackley`` at ``x in [0, 1]^dim`` scaled to [-5, 10]^dim, as the original's Ackley."""
    fun = Ackley(dim=dim, negate=True).to(dtype=torch.double)
    fun.bounds[0, :].fill_(-5)
    fun.bounds[1, :].fill_(10)
    Xt = torch.as_tensor(np.atleast_2d(X), dtype=torch.double) * 15.0 - 5.0
    with torch.no_grad():
        return fun(Xt).numpy()


def initial_design(n: int, dim: int, seed: int, device: str) -> np.ndarray:
    """Their `GITBO()`: seeds, then ``torch.rand(n, dim)`` in float32 on the run's device."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    return torch.rand(n, dim, device=torch.device(device), dtype=torch.float32).cpu().double().numpy()


def write_csv(csv: Path, seed: int, y: np.ndarray, n0: int, times: list) -> np.ndarray:
    """One row per iteration done so far; returns the best-so-far trace."""
    best = np.maximum.accumulate(y)[n0:]
    pd.DataFrame(dict(method="ours", seed=seed, iteration=np.arange(len(best)), best_so_far=best,
                      best_ackley=-best, y=y[n0:], time_s=times)).to_csv(csv, index=False)
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--n-init", type=int, default=50)
    ap.add_argument("--rank", type=int, default=15)
    ap.add_argument("--n-cand", type=int, default=5000)
    ap.add_argument("--scale", type=float, default=0.2)
    ap.add_argument("--beta", type=float, default=2.33)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"ours__ackley__D{a.dim}__seed{a.seed}"
    ckpt, csv = out / f"{stem}.npz", out / f"{stem}.csv"

    X0 = initial_design(a.n_init, a.dim, a.seed, a.device)
    if ckpt.exists():  # resume
        z = np.load(ckpt)
        X, y, times = z["X"], z["y"], list(z["times"])
        if not np.array_equal(X[:a.n_init], X0):
            raise SystemExit(f"{ckpt} does not start with this seed's initial design")
    else:
        X, y, times = X0, ackley(X0, a.dim), []

    for it in range(len(times), a.iters):
        t = time.perf_counter()
        s = TabPFNSurrogate(device=a.device, seed=a.seed, chunk=a.chunk).fit(X, y)
        V, _ = build_subspace([s.mean_gradient(X)], r=a.rank)
        Xc = generate_candidates(V, centroid(X), m=a.n_cand, s=a.scale,
                                 rng=np.random.default_rng([a.seed, it]))
        mu, sd = s.predict_mean_std(Xc)
        x = Xc[select(Xc, ucb(mu, sd, a.beta))]
        y_new = ackley(x, a.dim)
        X, y = np.vstack([X, x]), np.append(y, y_new)
        times.append(time.perf_counter() - t)
        np.savez(ckpt, X=X, y=y, times=np.array(times))
        write_csv(csv, a.seed, y, a.n_init, times)
        print(f"[ours D{a.dim} s{a.seed}] it {it}: Ackley {-y_new[0]:.4f}  best {-y.max():.4f}  {times[-1]:.1f} s",
              flush=True)

    best = write_csv(csv, a.seed, y, a.n_init, times)
    print(f"wrote {csv}: final best Ackley {-best[-1]:.4f}")


if __name__ == "__main__":
    main()
