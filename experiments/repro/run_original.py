"""Reproduction check, their side: run the ORIGINAL GIT-BO code unmodified on Ackley.

Calls their `algorithms._GITBO.GITBO` with exactly the arguments their `scripts/run_GITBO.py` passes
at its defaults (``ACQ = SamplingUCB``, ``N_PENDING = 5000``, ``N_SAMPLE = 1``, ``RANK_R = 15``,
``SAMPLE_SCALE = 0.2``, ``GI_SUBSPACE = True``, 50 uniform initial points), with ``ITER``,
``DIM`` and ``TRIAL`` (the seed) from the command line. Run it with the interpreter of the separate
venv that has their requirements and their vendored ``tabpfn`` (2.0.3) installed.

Their TabPFN loads ``tabpfn/model/tabpfn-v2-regressor.ckpt`` relative to the working directory (their
README: download it there and run from the repository root), so this script changes into ``--clone``.

Only two local-test shims, both inactive on a CUDA machine such as Colab:
- without CUDA, ``torch.cuda.reset_peak_memory_stats / empty_cache / max_memory_allocated`` (called
  unconditionally in their `compute_acquisition_values`) become no-ops;
- if ``xgboost`` cannot load (macOS without libomp), a stub module is installed: only their
  ``Ackley53Mixed`` uses it, and their package imports every problem at load.

Output: their own ``.pt`` under ``<out>/original_raw/``, and ``<out>/original__ackley__D<D>__seed<s>.csv``
with the same columns as `run_ours.py`: ``best_so_far`` is their ``MAX_ARR`` (best ``-Ackley`` so far,
initial design included), ``time_s`` the per-iteration difference of their ``TIME_ARR``. Their code
saves only at the end, so an interrupted run starts over.

    <venv_gitbo>/bin/python experiments/repro/run_original.py --clone <GITBO dir> --seed 0 --device cuda --out <dir>
"""

import argparse
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clone", required=True, help="the rosenyu304/GITBO checkout")
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--device", default="cpu", help="cpu, or cuda (used for DEVICE and GPU_DEVICE)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if not torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats = lambda *args, **kw: None
        torch.cuda.empty_cache = lambda *args, **kw: None
        torch.cuda.max_memory_allocated = lambda *args, **kw: 0
    try:
        import xgboost  # noqa: F401
    except Exception:  # noqa: BLE001 — only Ackley53Mixed needs it
        sys.modules["xgboost"] = types.SimpleNamespace(XGBRegressor=None)

    out = Path(a.out).resolve()
    clone = Path(a.clone).resolve()
    if not (clone / "tabpfn/model/tabpfn-v2-regressor.ckpt").exists():
        raise SystemExit(f"put tabpfn-v2-regressor.ckpt under {clone}/tabpfn/model/ (their README)")
    os.chdir(clone)
    sys.path.insert(0, str(clone))
    from TestProblems_Utils import Function_selector  # noqa: E402
    from algorithms._GITBO import GITBO  # noqa: E402

    raw = out / "original_raw"
    Function = Function_selector("Ackley", a.dim, CONSTRAINED=False)
    GITBO(Function, a.seed, Trail_N=a.seed, N_iterations=a.iters, Acquisition="SamplingUCB",
          INITIAL_DIR=None, SAVE_DIR=str(raw), N_PENDING=5000, N_CANDIDATES=1,
          DEVICE=a.device, GPU_DEVICE=a.device, GI_SUBSPACE=True, rank_r=15, scale=0.2)

    pt = raw / f"GITBO_SamplingUCB/Ackley_DIM_{a.dim}" / f"_trial_{a.seed}_rankR_15_iters_{a.iters}_pend_5000.pt"
    d = torch.load(pt, map_location="cpu")
    best = d["MAX_ARR"].double().numpy().reshape(-1)
    cum = d["TIME_ARR"].double().numpy().reshape(-1)
    csv = out / f"original__ackley__D{a.dim}__seed{a.seed}.csv"
    pd.DataFrame(dict(method="original", seed=a.seed, iteration=np.arange(len(best)), best_so_far=best,
                      best_ackley=-best, time_s=np.diff(cum, prepend=0.0))).to_csv(csv, index=False)
    print(f"wrote {csv}: final best Ackley {-best[-1]:.4f}")


if __name__ == "__main__":
    main()
