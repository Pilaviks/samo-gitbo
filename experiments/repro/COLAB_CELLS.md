# Reproduction check on Colab (Amendment 8)

Our GIT-BO components vs the original code (`rosenyu304/GITBO` @ `b840861`) on Ackley D = 100,
seeds 0–4, the original code's defaults (50 uniform initial points, 200 iterations, `r = 15`,
5,000 candidates, `s = 0.2`). GPU runtime. Run the cells in order; cells 1–3 are safe to re-run.

Before you start, on your local machine: commit, then recreate the bundle so it contains `experiments/repro/`:

```bash
git bundle create "<path-to-your-Google-Drive>/samo-gitbo/colab_run/gitbo.bundle" main
```

Wait until Drive shows the new bundle as synced before running cell 1.

---

## Cell 1: Drive, our code from the bundle, our venv

```python
from google.colab import drive
drive.mount('/content/drive')

import os
os.environ["MPLBACKEND"] = "Agg"
BUNDLE = "/content/drive/MyDrive/samo-gitbo/colab_run/gitbo.bundle"

!if [ -d /content/gitbo-safe/.git ]; then git -C /content/gitbo-safe pull --ff-only "{BUNDLE}" main; else git clone -b main "{BUNDLE}" /content/gitbo-safe; fi
!git -C /content/gitbo-safe log --oneline -1
!ls /content/gitbo-safe/experiments/repro

%cd /content/gitbo-safe
!pip -q install uv
![ -x .venv/bin/python ] || uv venv -p 3.11.17 .venv
!uv pip install -q -p .venv -r requirements.txt
!uv pip install -q -p .venv -e .
!.venv/bin/python -c "import sys, torch, gitbo; print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
```

Expect `python 3.11.17 ... | cuda True` and the five files of `experiments/repro/`.

---

## Cell 2: the original code in its own venv, and the checkpoint

```bash
%%bash
set -euo pipefail
cd /content

# 1. their code, pinned
if [ ! -d /content/GITBO/.git ]; then git clone -q https://github.com/rosenyu304/GITBO.git /content/GITBO; fi
git -C /content/GITBO checkout -q b840861
echo "GITBO at $(git -C /content/GITBO rev-parse --short HEAD)"

# 2. separate venv (their vendored TabPFN 2.0.3 needs Python < 3.12), with pip for the editable install
if [ ! -x /content/venv_gitbo/bin/python ]; then uv venv -q --seed -p 3.11.17 /content/venv_gitbo; fi
uv pip install -q -p /content/venv_gitbo -r /content/GITBO/GITBO_requirements.txt "scikit-learn==1.6.1"

# 3. their modified TabPFN, editable, as their README says
/content/venv_gitbo/bin/pip install -q -e /content/GITBO/tabpfn

# 4. the TabPFN v2 regressor checkpoint where their code loads it, verified
CKPT=/content/GITBO/tabpfn/model/tabpfn-v2-regressor.ckpt
EXPECTED=2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736
if [ ! -f "$CKPT" ]; then
  wget -q -O "$CKPT" "https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/main/tabpfn-v2-regressor.ckpt"
fi
GOT=$(sha256sum "$CKPT" | cut -d' ' -f1)
if [ "$GOT" != "$EXPECTED" ]; then
  echo "ERROR: checkpoint SHA-256 mismatch: got $GOT, expected $EXPECTED. Deleting it; re-run this cell." >&2
  rm -f "$CKPT"
  exit 1
fi
echo "checkpoint OK ($GOT)"

/content/venv_gitbo/bin/python -c "import torch, sklearn, botorch; print('their venv: torch', torch.__version__, '| sklearn', sklearn.__version__, '| botorch', botorch.__version__, '| cuda', torch.cuda.is_available())"
```

Expect `sklearn 1.6.1`, `cuda True` and `checkpoint OK`. The cell stops with an error if the checksum differs.

---

## Cell 3: 2-iteration GPU smoke test of both implementations

```python
import glob, os, shutil, subprocess
import pandas as pd

SMOKE = "/content/repro_smoke"
shutil.rmtree(SMOKE, ignore_errors=True)
os.makedirs(SMOKE)
cmds = {
    "original": ["/content/venv_gitbo/bin/python", "experiments/repro/run_original.py", "--clone", "/content/GITBO",
                 "--seed", "0", "--iters", "2", "--device", "cuda", "--out", SMOKE],
    "ours": ["/content/gitbo-safe/.venv/bin/python", "experiments/repro/run_ours.py",
             "--seed", "0", "--iters", "2", "--device", "cuda", "--out", SMOKE],
}
for name, cmd in cmds.items():
    r = subprocess.run(cmd, cwd="/content/gitbo-safe", capture_output=True, text=True)
    print(f"== {name}: exit code {r.returncode}")
    print(r.stdout[-800:])
    if r.returncode:
        print(r.stderr[-4000:])

for f in sorted(glob.glob(f"{SMOKE}/*__ackley__D100__seed0.csv")):
    d = pd.read_csv(f)
    print(f"{os.path.basename(f)}: seconds per iteration {d.time_s.round(2).tolist()}, "
          f"best Ackley {d.best_ackley.iloc[-1]:.4f}")

# our side loads the same checkpoint from TabPFN's cache: its SHA-256 must be the same
path = subprocess.run(["/content/gitbo-safe/.venv/bin/python", "-c",
                       "from gitbo.surrogates import TABPFN_CHECKPOINT; from tabpfn.model_loading import prepend_cache_path;"
                       "print(prepend_cache_path(TABPFN_CHECKPOINT))"], capture_output=True, text=True).stdout.strip()
print("our checkpoint:", path)
!sha256sum "{path}"
```

Expect two CSVs with two rows each, both exit codes 0, and our checkpoint's SHA-256 equal to
`2ab5a07d…0736`. The first iteration of each includes model loading. The seconds per iteration ×
200 gives the run time per seed.

---

## Cell 4: launch the 10 runs in the background

```python
import os, subprocess

OUT = "/content/drive/MyDrive/samo-gitbo/colab_run/repro"
P = 4  # runs at once on the GPU; lower it if the GPU runs out of memory

os.makedirs(f"{OUT}/logs", exist_ok=True)
launcher_log = open(f"{OUT}/logs/launcher.log", "a")
proc = subprocess.Popen(["bash", "experiments/repro/colab_repro.sh"], cwd="/content/gitbo-safe",
                        env={**os.environ, "OUT": OUT, "P": str(P)},
                        stdout=launcher_log, stderr=subprocess.STDOUT, start_new_session=True)
print("launcher started, pid", proc.pid)
```

`colab_repro.sh` runs original and ours for seeds 0–4, `P` at a time, each logging to
`<OUT>/logs/<impl>__ackley__D100__seed<s>.log`; the launcher prints one line per finished run to
`<OUT>/logs/launcher.log`. Re-running this cell after a disconnect: ours resumes from its `.npz`
checkpoint; the original saves only at the end and starts over.

---

## Cell 5: progress

```python
import glob, os
import pandas as pd

OUT = "/content/drive/MyDrive/samo-gitbo/colab_run/repro"
for impl in ("original", "ours"):
    for s in range(5):
        csv = f"{OUT}/{impl}__ackley__D100__seed{s}.csv"
        rows = len(pd.read_csv(csv)) if os.path.exists(csv) else 0
        note = "" if impl == "ours" else "  (the original writes its CSV only when it finishes)"
        print(f"{impl:9s} seed {s}: {rows:3d} / 200 rows{note}")

print("\n== launcher.log")
!tail -n 12 "{OUT}/logs/launcher.log"
print("\n== last line of each run log")
for f in sorted(glob.glob(f"{OUT}/logs/*__ackley__D100__seed*.log")):
    with open(f) as h:
        last = [l.rstrip() for l in h.readlines() if l.strip()][-1:]  # noqa: E741
    print(f"{os.path.basename(f)}: {last[0][-160:] if last else '(empty)'}")
!ps aux | grep -E "run_(ours|original)\.py" | grep -v grep | wc -l
!nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv
```

The `ps` count is the number of runs still going; the launcher is done when `launcher.log` has
ten `exit` lines.

---

## After the runs, on your local machine

Copy the ten CSVs from Drive to a local folder (Drive's local copies can lag; the import procedure
validates copies, not the Drive folder), then:

```bash
.venv/bin/python experiments/repro/compare.py --dir <local folder with the 10 CSVs>
```

It prints the iteration 50 / 100 / 200 table, the paired Wilcoxon test and the Amendment 8 verdict,
and writes `repro_ackley_D100.png` next to the CSVs.
