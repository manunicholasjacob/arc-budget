"""Build the public companion notebook: every figure and statistic, regenerated.

The writeup attaches a solver notebook, which shows what was run but proves
nothing about the numbers. This one loads the committed traces and reproduces
each quoted figure and p-value in about a minute, on CPU, with no GPU quota and
no competition data. It is the artifact a reader can actually check.

    python kaggle/build_analysis_notebook.py
    kaggle kernels push -p kaggle/arc-budget-analysis
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "kaggle", "arc-budget-analysis")

INTRO = '''
# # Where the twelve hours go
#
# Companion notebook for the ARC Prize 2026 Paper Track writeup. It regenerates
# every figure and every statistic the writeup quotes, from the committed
# measurement traces. CPU only, about a minute, no competition data needed.
#
# The measurements come from two runs:
#
# * **reference trace** - a faithful reproduction of the ARC Prize 2025 winning
#   solution, instrumented and run on 4xL4 over the public evaluation split.
#   Each task is decomposed into its test-time-training stage and each decode
#   batch, with every candidate grid logged alongside its scores and whether it
#   was correct. Logging candidates per batch is what lets a smaller decode
#   budget be *replayed* rather than re-run.
# * **training-budget ladder** - 21 evaluation tasks at 16/32/64/128/256
#   test-time-training samples, decode held fixed, run on a single A100. Each
#   record carries the likelihood the adapted model assigns to the correct grid.
#   That uses labels, so it is a diagnostic and not something a submission could
#   do; it is what makes the dose-response readable at n=21.
#
# The solver core is NVARC, the 2025 winning solution. That work is not ours and
# is attributed in the writeup; the instrumentation, the budget controller, the
# symbolic control solver and all of this analysis are.
'''

SETUP = r'''
import os, sys, glob, shutil, subprocess
import numpy as np

WORK = "/kaggle/working"

# Locate the dataset rather than assuming its mount name, and if it is genuinely
# absent say what IS mounted. The first run of this notebook failed here because
# the dataset was still being created, and the bare assertion said nothing useful.
# Kaggle nests attached datasets under /kaggle/input/datasets/<owner>/<slug>,
# the same way it nests competitions, so a flat glob on the slug finds nothing.
# Search for the directory that actually contains the payload instead.
CANDIDATES = [os.path.dirname(p) for p in
              glob.glob("/kaggle/input/**/traces/*.jsonl", recursive=True)]
CANDIDATES = sorted({os.path.dirname(d) for d in CANDIDATES})
SRC = next((d for d in CANDIDATES if os.path.isdir(os.path.join(d, "traces"))), None)
if SRC is None:
    raise SystemExit(
        "Could not find the artifacts dataset. Attach "
        "manunicholasjacob/arc-budget-artifacts via + Add Input. "
        f"Found under /kaggle/input: {glob.glob('/kaggle/input/*/*/*')[:20]}")
print("artifacts:", SRC)

# The analysis modules expect the repository's layout, so rebuild it here.
for pkg in ("experiments", "arcbudget"):
    dst = os.path.join(WORK, pkg)
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(os.path.join(SRC, pkg), dst)
    open(os.path.join(dst, "__init__.py"), "a").close()

os.makedirs(f"{WORK}/runs/colab_ttt", exist_ok=True)
os.makedirs(f"{WORK}/runs/trace_v2", exist_ok=True)
os.makedirs(f"{WORK}/results", exist_ok=True)
shutil.copy(f"{SRC}/traces/reference_trace_87.json", f"{WORK}/runs/trace_v2/trace_all.json")
shutil.copy(f"{SRC}/traces/ttt_sweep_21x5.jsonl", f"{WORK}/runs/colab_ttt/ttt_sweep.jsonl")
shutil.copy(f"{SRC}/profiles/symbolic_training_1000.json",
            f"{WORK}/results/profile_training_cap60000_d3.json")
shutil.copy(f"{SRC}/profiles/symbolic_evaluation_120.json",
            f"{WORK}/results/profile_evaluation_cap60000_d3.json")
os.chdir(WORK)
sys.path.insert(0, WORK)

def run(*argv):
    p = subprocess.run([sys.executable, "-m", *argv], capture_output=True, text=True)
    print(p.stdout)
    if p.returncode:
        print(p.stderr[-2000:])
print("ready")
'''

CELLS = [
    ("# ## 1. The statistics agree with scipy and scikit-learn\n"
     "# The analysis uses scipy for the paired tests. This checks it on 300\n"
     "# randomised cases each, including ties, before any result is shown. An\n"
     "# earlier hand-rolled Wilcoxon failed exactly this check.\n"
     'run("experiments.test_stats")'),

    ("# ## 2. Where the budget goes\n"
     "# Decomposition of the reference run, the marginal value of each decode\n"
     "# batch, and the out-of-sample screening test.\n"
     'run("experiments.gpu_trace", "runs/trace_v2/trace_all.json")'),

    ("# ## 3. The main result\n"
     "# The training-budget ladder. Section 6 is the finding: training reduces\n"
     "# demonstration loss in both groups, and degrades the likelihood of the\n"
     "# correct answer only in the group the system cannot solve. Section 7 is\n"
     "# the counterintuitive corollary - a cheaper probe is a *better* screen,\n"
     "# because evidence gets less diagnostic as the model gets more certain.\n"
     'run("experiments.sweep")'),

    ("# ## 4. Roofline, and the staged policy priced from measurement\n"
     "# 15 tasks ran the identical workload on both an L4 and an A100.\n"
     'run("experiments.twostage")'),

    ("# ## 5. The symbolic control solver\n"
     "# 61 parameter-free primitives, breadth-first to depth 3. It solves 74 of\n"
     "# 1000 training tasks and 0 of 120 evaluation tasks. Its role is the\n"
     "# contrast: the same screening idea fails here, because its only evidence\n"
     "# of progress is a demonstration-consistent program, which is success\n"
     "# itself, so it can never warn early.\n"
     'run("experiments.allocate", "results/profile_training_cap60000_d3.json")'),

    ("# ## 6. Allocation under a deadline, on the symbolic solver\n"
     "# Budget in expansions, so it is hardware-independent, and the search is\n"
     "# monotone in its budget so every smaller budget replays exactly.\n"
     'run("experiments.deadline", "results/profile_training_cap60000_d3.json")\n'
     'run("experiments.theory", "results/profile_training_cap60000_d3.json")'),

    ("# ## 7. Figures\n"
     'run("experiments.figures_llm")\n'
     "from IPython.display import Image, display\n"
     "for f in sorted(glob.glob('paper/figures/*.png')):\n"
     "    print(f)\n"
     "    display(Image(filename=f))"),
]


def cell(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.splitlines(keepends=True)}


def main():
    cells = [cell(INTRO), cell(SETUP)] + [cell(c) for c in CELLS]
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"language": "python", "display_name": "Python 3",
                                      "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 4}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "arc-budget-analysis.ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    meta = {
        "id": "manunicholasjacob/arc-budget-analysis",
        "title": "ARC Budget analysis",
        "code_file": "arc-budget-analysis.ipynb",
        "language": "python", "kernel_type": "notebook",
        "is_private": True,          # flip at submission time
        "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": ["manunicholasjacob/arc-budget-artifacts"],
        "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }
    json.dump(meta, open(os.path.join(OUT, "kernel-metadata.json"), "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
