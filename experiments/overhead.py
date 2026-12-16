"""Per-iteration method overhead: the 26 Sep gate (Amendment 1, change 4; SPEC §7, §13).

Times the surrogate work of one SAMO-GIT-BO iteration at the published scale — 100 observations,
5,000 candidates (Amendment 4), D = 32 — with one `TabPFNSurrogate` (TabPFN v2, float32, as in GIT-BO):

    fit        store the context and z-score y (TabPFN is in-context: no training)
    predict    predict_mean_std on the 5,000 candidates (the transformer runs here)
    gradient   mean_gradient at the 100 observations (forward + backward)
    total      the three above, timed end to end

Observations are the shared seeded LHS design (`problem.initial_design`) labelled with
`fake_evaluate`'s f1; candidates are uniform in the unit box. The simulator is not timed.
One untimed warm-up iteration (model load, allocator, kernel selection), then ``--repeats``
timed ones; the median and min/max are reported per stage.

This times **one** surrogate. An iteration of the method fits more than one model (the
scalarised objective, the feasibility classifier, and per-objective gradients for the subspace),
so the method's overhead is a small multiple of these numbers, not equal to them.

Results go to ``results/overhead__<machine>__<device>.json``, so runs on different machines and
devices never overwrite each other.

Usage::

    .venv/bin/python experiments/overhead.py                      # CPU, 5 repeats
    python experiments/overhead.py --device cuda --repeats 10     # Colab GPU
"""

import argparse
import json
import os
import platform
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tabpfn
import torch

from gitbo.fake import fake_evaluate
from gitbo.problem import initial_design
from gitbo.results import git_sha
from gitbo.surrogates import TABPFN_CHECKPOINT, TabPFNSurrogate

REPO = Path(__file__).resolve().parents[1]
N_OBS, N_CAND, DIM, SEED = 100, 5_000, 32, 0
STAGES = ("fit", "predict", "gradient", "total")


def cpu_model() -> str:
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
        if platform.system() == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def machine_info(device: str) -> dict:
    return dict(
        machine=platform.node(), cpu=cpu_model(), cpu_count=os.cpu_count(),
        platform=platform.platform(), python=platform.python_version(),
        torch=torch.__version__, tabpfn=tabpfn.__version__ if hasattr(tabpfn, "__version__") else "?",
        checkpoint=TABPFN_CHECKPOINT, device=device,
        gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
        torch_threads=torch.get_num_threads(),
        load_average_1_5_15=list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        git_sha=git_sha(), timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def one_iteration(device: str, X: np.ndarray, y: np.ndarray, Xc: np.ndarray) -> dict[str, float]:
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    t = {}
    sync()
    t0 = time.perf_counter()
    s = TabPFNSurrogate(device=device, seed=SEED).fit(X, y)
    sync()
    t1 = time.perf_counter()
    s.predict_mean_std(Xc)
    sync()
    t2 = time.perf_counter()
    s.mean_gradient(X)
    sync()
    t3 = time.perf_counter()
    t.update(fit=t1 - t0, predict=t2 - t1, gradient=t3 - t2, total=t3 - t0)
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested, but torch sees no CUDA device")

    X = initial_design(N_OBS, DIM, SEED)
    y = np.array([fake_evaluate(x, "fake", SEED)[0] for x in X])
    Xc = np.random.default_rng(SEED).random((N_CAND, DIM))

    info = machine_info(args.device)
    print(f"Machine: {info['machine']}  |  CPU: {info['cpu']} ({info['cpu_count']} cores)"
          + (f"  |  GPU: {info['gpu']}" if info["gpu"] else ""))
    print(f"torch {info['torch']}, tabpfn {info['tabpfn']} ({info['checkpoint']}), device {args.device}, "
          f"{info['torch_threads']} torch threads, load average {info['load_average_1_5_15']}")
    print(f"One iteration: {N_OBS} observations, {N_CAND:,} candidates, D = {DIM}.")

    t = time.perf_counter()
    one_iteration(args.device, X, y, Xc)
    print(f"Warm-up iteration (not counted): {time.perf_counter() - t:.2f} s")

    runs = []
    for i in range(args.repeats):
        runs.append(one_iteration(args.device, X, y, Xc))
        print(f"  repeat {i + 1}/{args.repeats}: total {runs[-1]['total']:.3f} s")

    summary = {k: dict(median=float(np.median([r[k] for r in runs])),
                       min=float(min(r[k] for r in runs)), max=float(max(r[k] for r in runs)))
               for k in STAGES}
    print(f"\nTimes in seconds over {args.repeats} repeats:")
    print(f"  {'stage':<10}{'median':>10}{'min':>10}{'max':>10}")
    for k in STAGES:
        print(f"  {k:<10}{summary[k]['median']:>10.3f}{summary[k]['min']:>10.3f}{summary[k]['max']:>10.3f}")

    safe = re.sub(r"[^A-Za-z0-9.-]+", "-", info["machine"]).strip("-") or "unknown"
    out = REPO / "results" / f"overhead__{safe}__{args.device}.json"
    out.write_text(json.dumps(dict(info, n_obs=N_OBS, n_candidates=N_CAND, dimension=DIM,
                                   repeats=args.repeats, summary_seconds=summary,
                                   runs_seconds=runs), indent=2) + "\n")
    print(f"\nSaved to {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
