"""`fake_evaluate`: a stand-in black box with `evaluate_raw`'s exact signature, for testing.

Deterministic and smooth in ``x``, so surrogates and the method have something learnable, with a
small seed-dependent jitter like sensor noise. Values are in plausible ranges for this problem
(TIR ~0.5–0.95, CV ~0.15–0.40, TBR ~0–0.25), and more basal means more time below range, as in
the simulator. ``delay`` imitates the real cost (~10 s per 3-day evaluation).

Never used to produce a results row: rows come from `evaluate_raw` only.
"""

import time
import zlib

import numpy as np


def fake_evaluate(x: np.ndarray, patient: str, seed: int,
                  delay: float = 0.0) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    if delay:
        time.sleep(delay)
    rng = np.random.default_rng(zlib.crc32(f"{patient}|{int(seed)}".encode()))
    jitter = rng.normal(0.0, 0.005, 3)
    basal, cr, cf = x[:24].mean(), x[24:28].mean(), x[28:32].mean()
    c = float(np.clip(0.30 * (basal - 0.35) ** 2 * (basal > 0.35) * 4 + 0.05 * (0.5 - cr) + jitter[2], 0, 1))
    f1 = float(np.clip(0.95 - 0.6 * (basal - 0.6) ** 2 - 0.1 * (cr - 0.4) ** 2 - 1.5 * c + jitter[0], 0, 1))
    f2 = float(np.clip(0.18 + 0.3 * (1 - f1) + 0.2 * c + 0.05 * abs(cf - 0.5) + jitter[1], 0.05, 1))
    return f1, f2, c
