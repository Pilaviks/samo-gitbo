# SAMO-GIT-BO: Safety-Aware Multi-Objective GIT-BO

Code, experiment configurations and result files for the paper

> A. Taiyr, R. Nabidolla and H. M. Rai, "Safety-Aware Multi-Objective GIT-BO for High-Dimensional
> Treatment-Protocol Optimization," preprint, 2026. [link to be added]

SAMO-GIT-BO extends GIT-BO (Yu, Picard and Ahmed, ICLR 2026; original code:
[rosenyu304/GITBO](https://github.com/rosenyu304/GITBO)), a high-dimensional Bayesian optimiser that
uses the tabular foundation model TabPFN v2 as its surrogate, to constrained two-objective problems. It
adds augmented Chebyshev scalarisation, a subspace built from the gradients of both objectives, and a
TabPFN safety classifier that weights and filters candidates. The method is evaluated on 32-dimensional
insulin-pump protocol optimisation in the [simglucose](https://github.com/jxx123/simglucose) type 1
diabetes simulator (UVA/Padova 2008 model) and on a shifted C2DTLZ2 synthetic benchmark.

**All results come from simulation, not from patients. Nothing here is medical advice.**

Code comments refer to sections of the project specification ("SPEC §n") and to numbered design
decisions and amendments. These internal planning documents are not part of this repository.

## Repository layout

| Path | Contents |
|---|---|
| `gitbo/` | The package: problem encoding, simulator wrapper and cache, TabPFN and GP surrogates, safety classifier, subspace, scalarisation, acquisition, baselines (BoTorch), the BO loop, the CLI (`run.py`), tests, figure scripts (`gitbo/figures/`) |
| `experiments/` | Analysis scripts: the paper's figures (`paper_figures.py`), Wilcoxon tests (`stats_wilcoxon.py`), mean ± std tables (`bo_summary.py`), held-out robustness (`robustness_heldout.py`), safety-classifier evaluation (`classifier_eval/`), reproduction check against the original GIT-BO code (`repro/`), the E2 grid launcher (`launch_e2.py`) |
| `results/runs/` | One Parquet file per run, one row per evaluation |
| `results/results.parquet` | All runs combined (35,760 evaluations) |
| `results/analysis/`, `results/figures/` | Tables and figures computed from the run files; `results/figures/paper/` holds the paper's figures |
| `scripts/` | The documented one-off de-duplication of the results on 13 Oct 2026 |

## Installation

Python 3.11 is required. The exact pins, including the simglucose commit, are in `requirements.txt`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest                             # unit tests
```

## Running

One command runs one (method, patient, seed) cell and appends its rows to `results/runs/`. Runs resume
from their last saved iteration.

```bash
# Main experiment (E2): insulin protocols, D = 32
python -m gitbo.run --method samo-gitbo --patient adult#001 --seed 0 --dimension 32

# Synthetic benchmark (E1)
python -m gitbo.run --method samo-gitbo --problem c2dtlz2 --seed 0 --dimension 30 --anchor fallback
```

`python -m gitbo.run --help` lists all methods and options. `experiments/launch_e2.py` runs the full
E2 grid in parallel. A three-day simulation takes about 10–20 s on one CPU core, and the full set of
experiments took about 124 CPU hours.

The tables, statistics and figures in the paper can be recomputed from the committed result files
without rerunning any optimisation, using the scripts in `experiments/`. The paper's figures are
drawn by

```bash
python experiments/paper_figures.py      # writes results/figures/paper/
```

except the ROC curves, which are `results/analysis/classifier_eval/lopo/roc_lopo.png` from
`experiments/classifier_eval/lopo_figures.py`.

## Citation

```bibtex
@misc{taiyr2026samogitbo,
  title  = {Safety-Aware Multi-Objective {GIT-BO} for High-Dimensional Treatment-Protocol Optimization},
  author = {Taiyr, Aidos and Nabidolla, Ramazan and Rai, Hari Mohan},
  year   = {2026},
  note   = {Preprint}
}
```

## License

MIT, see `LICENSE`. simglucose, BoTorch, TabPFN and the original GIT-BO code are separate projects
under their own licenses and are not included in this repository.
