"""The evaluation cache and joblib parallelism, on top of the pure `evaluate_raw` (contract 4).

Contract 3 — the cache key (SPEC §5)
------------------------------------
::

    key = sha256( x rounded to 6 decimals, patient, seed, scenario_id, sim_version )

``scenario_id`` comes from `scenario.py` and ``sim_version`` is the pinned simglucose commit.
Leave either out and a scenario or simulator change silently reuses stale results — plausible
curves that mean nothing, and nothing ever crashes.

Storage and process safety
--------------------------
One small JSON file per key under ``results/cache/<key[:2]>/<key>.json`` (git-ignored, derived).
Each file is written to a temporary name in the same directory, fsynced, and moved into place
with ``os.replace``, which is atomic: a reader sees the whole entry or no entry, never half of
one. Two workers that miss on the same key both evaluate and both write the same value, which is
harmless because `evaluate_raw` is deterministic. No locks are needed. An unreadable entry (say,
from a crash on a filesystem without atomic rename) is treated as a miss and recomputed.

Two guards against silently wrong values:

- **Only the real black box writes to the real cache.** A test double (``evaluate_fn``, e.g.
  `fake.fake_evaluate`) must be given its own ``cache_dir``; with the default one it raises.
- **The scenario is resolved once, in the caller.** joblib workers re-import `scenario.py` from
  disk, so a scenario changed at runtime in the parent would not reach them. `evaluate_batch`
  passes the parent's ``SCENARIO_ID`` explicitly and each worker refuses to evaluate under a
  different one.

Gate (SPEC §10): a miss costs the timed evaluation (~10 s), a hit costs milliseconds, and the
cache is safe under joblib.
"""

import hashlib
import json
import numbers
import os
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
from joblib import Parallel, delayed

from gitbo import scenario

SIM_VERSION: str = "a6f6777586c860457a2a1e6cce6d0bd3fd33d1cc"
"""The simglucose commit SHA — the simulator's identity (the version string ``0.2.11`` is not).
Must match the pin in ``requirements.txt``; `test_cache.py` checks that it does."""

CACHE_DIR: Path = Path(__file__).resolve().parents[1] / "results" / "cache"

Evaluate = Callable[[np.ndarray, str, int], tuple[float, float, float]]


def cache_key(x: np.ndarray, patient: str, seed: int, scenario_id: str | None = None,
              sim_version: str = SIM_VERSION) -> str:
    """Contract 3. ``scenario_id`` defaults to the current `scenario.SCENARIO_ID`."""
    scenario_id = scenario.SCENARIO_ID if scenario_id is None else scenario_id
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("x must be a finite 1-D array")
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        raise TypeError(f"seed must be an int, got {seed!r}")
    # Fixed-point text at 6 decimals, so float-repr noise below 1e-6 cannot split a key (values
    # within a hair of a rounding half-way point still can; that only costs a duplicate entry).
    # Adding 0.0 turns -0.0 into 0.0.
    xs = ",".join(f"{v:.6f}" for v in np.round(x, 6) + 0.0)
    payload = json.dumps([xs, patient, int(seed), scenario_id, sim_version])
    return hashlib.sha256(payload.encode()).hexdigest()


def _path(key: str, cache_dir: Path) -> Path:
    return Path(cache_dir) / key[:2] / f"{key}.json"


def lookup(x: np.ndarray, patient: str, seed: int, cache_dir: Path = CACHE_DIR,
           scenario_id: str | None = None) -> tuple[float, float, float] | None:
    """The cached ``(f1, f2, c)`` for this point, or ``None`` on a miss."""
    p = _path(cache_key(x, patient, seed, scenario_id), cache_dir)
    try:
        entry = json.loads(p.read_text())
        return float(entry["f1"]), float(entry["f2"]), float(entry["c"])
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError):  # truncated or garbled: recompute, don't crash
        p.unlink(missing_ok=True)
        return None


def cached_evaluate(x: np.ndarray, patient: str, seed: int, cache_dir: Path = CACHE_DIR,
                    evaluate_fn: Evaluate | None = None,
                    scenario_id: str | None = None) -> tuple[float, float, float]:
    """`evaluate_raw` behind the cache.

    ``evaluate_fn`` is for tests (e.g. a fake black box) and needs its own ``cache_dir``.
    ``scenario_id``, if given, must equal this process's `scenario.SCENARIO_ID` (see above).
    """
    if evaluate_fn is not None and Path(cache_dir).resolve() == CACHE_DIR.resolve():
        raise ValueError("a substitute evaluate_fn must not write to the real cache; pass cache_dir")
    if scenario_id is not None and scenario_id != scenario.SCENARIO_ID:
        raise RuntimeError(f"caller's scenario {scenario_id!r} != this process's "
                           f"{scenario.SCENARIO_ID!r}: the evaluation would run the wrong scenario")
    hit = lookup(x, patient, seed, cache_dir)
    if hit is not None:
        return hit
    if evaluate_fn is None:
        from gitbo.evaluate import evaluate_raw as evaluate_fn  # imports simglucose; only on a miss
    f1, f2, c = (float(v) for v in evaluate_fn(np.asarray(x, dtype=float), patient, seed))

    key = cache_key(x, patient, seed)
    p = _path(key, cache_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    entry = dict(f1=f1, f2=f2, c=c, x=np.asarray(x, dtype=float).tolist(), patient=patient,
                 seed=int(seed), scenario_id=scenario.SCENARIO_ID, sim_version=SIM_VERSION)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{key}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(entry, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)  # atomic: readers never see a partial entry
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return f1, f2, c


def evaluate_batch(X: np.ndarray, patient: str, seed: int, n_jobs: int = -1,
                   cache_dir: Path = CACHE_DIR,
                   evaluate_fn: Evaluate | None = None) -> np.ndarray:
    """Evaluate the rows of ``X`` in parallel across cores, through the cache. Returns ``(n, 3)``.

    Uses joblib's process backend; rows come back in the order of ``X``. The scenario id is
    fixed here, in the caller, and checked in every worker.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    sid = scenario.SCENARIO_ID if evaluate_fn is None else None  # fakes don't run a scenario
    out = Parallel(n_jobs=n_jobs)(
        delayed(cached_evaluate)(x, patient, seed, cache_dir, evaluate_fn, sid) for x in X
    )
    return np.array(out, dtype=float).reshape(len(X), 3)
