"""Assemble the CPU-solver Kaggle notebook from the package sources.

Generating the notebook from the same files the local experiments import keeps
the submitted code and the measured code identical - there is no separately
maintained notebook copy to drift out of sync.
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "arcbudget")
OUT_DIR = os.path.join(ROOT, "kaggle", "arc-budget-cpu")

MODULES = ["core.py", "prims.py", "search.py"]

HEADER = """\
# Budgeted program search for ARC-AGI-2 - CPU baseline
#
# A parameter-free primitive set searched breadth-first over composition depth,
# under an explicit expansion budget. The budget is counted in *expansions* (one
# primitive applied to the whole state), which is hardware-independent, so the
# accuracy-vs-budget curve this produces means the same thing on any machine.
#
# This notebook is the uniform-allocation baseline: every task gets an identical
# cap. It exists to be beaten by the adaptive allocation policy.
"""

RUNNER = r'''
import os, sys, json, time, glob
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, "/kaggle/working")

from core import to_grid, to_list
from search import Budget, search, two_attempts

# Kaggle has moved competition inputs between two layouts; accept either.
CANDIDATES = [
    "/kaggle/input/competitions/arc-prize-2026-arc-agi-2",
    "/kaggle/input/arc-prize-2026-arc-agi-2",
]
BASE = next((p for p in CANDIDATES if os.path.isdir(p)), None)
if BASE is None:
    hits = glob.glob("/kaggle/input/**/arc-agi_test_challenges.json", recursive=True)
    BASE = os.path.dirname(hits[0]) if hits else None
assert BASE, "could not locate the competition data"
print("data dir:", BASE, flush=True)

RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN")
TEST = os.path.join(BASE, "arc-agi_test_challenges.json")
if not RERUN and not os.path.exists(TEST):
    TEST = os.path.join(BASE, "arc-agi_evaluation_challenges.json")

with open(TEST) as f:
    CH = json.load(f)
print(f"{len(CH)} tasks", flush=True)

# --- budget ------------------------------------------------------------------
# 12 h limit; target well under it. Expansion cap is the primary knob, the
# per-task wall-clock guard only exists so one pathological grid cannot eat the
# whole run.
CAP = 200_000
TASK_SECONDS = 40.0
MAX_DEPTH = 3
PROCS = max(1, min(4, os.cpu_count() or 1))
DEADLINE = time.time() + 10.5 * 3600


def solve(item):
    key, task = item
    demo_in = [to_grid(p["input"]) for p in task["train"]]
    demo_out = [to_grid(p["output"]) for p in task["train"]]
    test_in = [to_grid(p["input"]) for p in task["test"]]
    if time.time() > DEADLINE:
        att = [[np.zeros((1, 1), dtype=np.int8)] * 2 for _ in test_in]
        return key, [{"attempt_1": to_list(a[0]), "attempt_2": to_list(a[1])} for a in att], 0, 0
    b = Budget(CAP, TASK_SECONDS)
    try:
        r = search(demo_in, demo_out, test_in, b, max_depth=MAX_DEPTH)
        att = two_attempts(r.hits, len(test_in))
        n_hits, used = len(r.hits), r.used
    except Exception as e:
        print(f"[{key}] {type(e).__name__}: {e}", flush=True)
        att = [[np.zeros((1, 1), dtype=np.int8)] * 2 for _ in test_in]
        n_hits, used = 0, 0
    return key, [{"attempt_1": to_list(a[0]), "attempt_2": to_list(a[1])} for a in att], n_hits, used


if __name__ == "__main__":
    t0 = time.time()
    items = list(CH.items())
    submission = {}
    n_hit = 0
    total_used = 0
    with Pool(PROCS) as pool:
        for i, (key, preds, nh, used) in enumerate(pool.imap_unordered(solve, items, chunksize=1)):
            submission[key] = preds
            n_hit += (nh > 0)
            total_used += used
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(items)}  any-hit={n_hit}  {time.time()-t0:.0f}s", flush=True)

    # every task id must be present, with both attempts
    for key, task in CH.items():
        if key not in submission or len(submission[key]) != len(task["test"]):
            submission[key] = [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in task["test"]]

    with open("/kaggle/working/submission.json", "w") as f:
        json.dump(submission, f)

    print(f"wrote submission.json: {len(submission)} tasks, "
          f"{n_hit} with >=1 demo-consistent program, "
          f"{total_used} expansions, {time.time()-t0:.0f}s", flush=True)
'''

VERIFY = r'''
# The runner executes as a subprocess, so re-derive the paths here rather than
# relying on its namespace.
import os, json, glob

CANDIDATES = [
    "/kaggle/input/competitions/arc-prize-2026-arc-agi-2",
    "/kaggle/input/arc-prize-2026-arc-agi-2",
]
BASE = next((p for p in CANDIDATES if os.path.isdir(p)), None)
if BASE is None:
    hits = glob.glob("/kaggle/input/**/arc-agi_test_challenges.json", recursive=True)
    BASE = os.path.dirname(hits[0])
TEST = os.path.join(BASE, "arc-agi_test_challenges.json")
if not os.getenv("KAGGLE_IS_COMPETITION_RERUN") and not os.path.exists(TEST):
    TEST = os.path.join(BASE, "arc-agi_evaluation_challenges.json")

with open("/kaggle/working/submission.json") as f:
    sub = json.load(f)
with open(TEST) as f:
    ch = json.load(f)
assert set(sub) == set(ch), "task id mismatch"
for k, task in ch.items():
    assert len(sub[k]) == len(task["test"]), f"{k}: wrong number of test outputs"
    for entry in sub[k]:
        assert "attempt_1" in entry and "attempt_2" in entry, f"{k}: missing attempt"
        for a in (entry["attempt_1"], entry["attempt_2"]):
            assert isinstance(a, list) and a and isinstance(a[0], list) and a[0], f"{k}: bad grid"
            assert all(len(r) == len(a[0]) for r in a), f"{k}: ragged grid"
            assert all(isinstance(v, int) and 0 <= v <= 9 for r in a for v in r), f"{k}: bad colour"
print("submission.json passes every structural check:", len(sub), "tasks")
'''


def cell(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.splitlines(keepends=True)}


def main():
    cells = [cell(HEADER)]
    for m in MODULES:
        body = open(os.path.join(PKG, m), encoding="utf-8").read()
        # flatten the package-relative imports; the notebook writes flat modules
        body = body.replace("from .core import", "from core import")
        body = body.replace("from .prims import", "from prims import")
        body = body.replace("from .search import", "from search import")
        cells.append(cell(f"%%writefile {m}\n" + body))
    cells.append(cell("%%writefile runner.py\n" + RUNNER))
    cells.append(cell("!cp *.py /kaggle/working/ 2>/dev/null; python runner.py"))
    cells.append(cell(VERIFY))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"language": "python", "display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    nb_path = os.path.join(OUT_DIR, "arc-budget-cpu.ipynb")
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    meta = {
        "id": "manunicholasjacob/arc-budget-cpu",
        "title": "ARC Budget: CPU program search (uniform baseline)",
        "code_file": "arc-budget-cpu.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["arc-prize-2026-arc-agi-2"],
        "kernel_sources": [],
        "model_sources": [],
    }
    with open(os.path.join(OUT_DIR, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("wrote", nb_path)


if __name__ == "__main__":
    main()
