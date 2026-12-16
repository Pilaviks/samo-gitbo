"""Shared helpers for the analysis scripts in ``experiments/`` (calibration, filter/alignment,
held-out robustness).

These scripts read the run files in ``results/runs/`` directly. They never call `merge_runs`,
because that rewrites ``results/results.parquet``, which is built once from all runs.
Outputs go to ``results/analysis/``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gitbo.results import RUNS_DIR, read_results

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "results" / "analysis"
N_INITIAL = 20
TAU = 0.04
E2_PREFIX = "adult#"  # simglucose patients; every other problem name is an E1 benchmark


def load_runs(runs_dir: Path = RUNS_DIR) -> pd.DataFrame:
    """Every run file, with an ``experiment`` column: ``E1`` (synthetic) or ``E2`` (simglucose).

    E1 problems are told apart by name (``c2dtlz2``, ``c2dtlz2s`` from Amendment 7, ...) and by
    D; the scripts never pool two E1 problems.
    """
    df = read_results(runs_dir)
    df["experiment"] = np.where(df.patient.str.startswith(E2_PREFIX), "E2", "E1")
    return df


def parse_json(v):
    """A JSON text cell to a float or a list of floats; null stays None."""
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return None
    return json.loads(v) if isinstance(v, str) else v


def mean_sd(x: pd.Series, digits: int = 3) -> str:
    """``mean ± sd`` (sd with ddof = 1; just the mean when there is a single value)."""
    x = pd.to_numeric(x, errors="coerce").dropna()
    if len(x) == 0:
        return "–"
    if len(x) == 1:
        return f"{x.iloc[0]:.{digits}f}"
    return f"{x.mean():.{digits}f} ± {x.std(ddof=1):.{digits}f}"


def to_markdown(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """A GitHub markdown table, without the optional ``tabulate`` dependency."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "–" if np.isnan(v) else format(v, floatfmt)
        return str(v)

    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def write_md(path: Path, title: str, sections: list[tuple[str, str]], notes: str = "") -> None:
    """A markdown report: a title, an optional note block, then ``(heading, body)`` sections."""
    text = [f"# {title}", ""]
    if notes:
        text += [notes.strip(), ""]
    for heading, body in sections:
        text += [f"## {heading}", "", body, ""]
    path.write_text("\n".join(text))
