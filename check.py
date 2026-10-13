"""Run everything and fail loudly if anything is broken.

The ARC Prize rules require the submission to be open sourced and reproducible.
A repository whose analysis scripts no longer run is a Completeness failure that
is entirely avoidable, so this runs the whole chain against the committed
artifacts and checks the headline numbers still come out where the writeup says
they do.

    python check.py            # everything
    python check.py --fast     # skip the slow profiling-dependent steps
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

PY = sys.executable
ROOT = os.path.dirname(os.path.abspath(__file__))

# (label, argv, required input) - steps whose input is missing are skipped, not failed,
# so a fresh clone without the GPU traces still checks what it can.
STEPS = [
    ("stats agree with scipy/sklearn",
     [PY, "-m", "experiments.test_stats"], None, False),
    ("budget replay is exact",
     [PY, "-m", "experiments.test_replay", "--n", "8", "--deep", "15000"],
     "data/arc-agi_training_challenges.json", True),  # re-runs the search: needs the competition data
    ("deadline allocation",
     [PY, "-m", "experiments.deadline", "results/profile_training_cap60000_d3.json"],
     "results/profile_training_cap60000_d3.json", True),
    ("optimal-cap theory",
     [PY, "-m", "experiments.theory", "results/profile_training_cap60000_d3.json"],
     "results/profile_training_cap60000_d3.json", True),
    ("deep symbolic search still solves nothing",
     [PY, "-m", "experiments.allocate", "results/profile_evaluation_deep_d4.json"],
     "results/profile_evaluation_deep_d4.json", False),
    ("screening on the symbolic solver",
     [PY, "-m", "experiments.allocate", "results/profile_training_cap60000_d3.json"],
     "results/profile_training_cap60000_d3.json", True),
    ("TTT sweep + out-of-sample screen",
     [PY, "-m", "experiments.sweep"], "runs/colab_ttt/ttt_sweep.jsonl", False),
    ("GPU trace",
     [PY, "-m", "experiments.gpu_trace", "runs/reference_full/trace_all.json"],
     "runs/reference_full/trace_all.json", False),
    ("roofline + two-stage",
     [PY, "-m", "experiments.twostage"], "runs/reference_full/trace_all.json", False),
    ("figures",
     [PY, "-m", "experiments.figures_llm"], "runs/colab_ttt/ttt_sweep.jsonl", False),
    ("v3 writeup numbers",
     [PY, "-m", "experiments.claims_v3"], "runs/reference_full/trace_all.json", False),
    ("selection replay (group index)",
     [PY, "-m", "experiments.selection", "--out", os.path.join("results", "selection.json")],
     "runs/reference_full/trace_all.json", False),
]

# Numbers the writeup quotes, and where to find them in the output.
CLAIMS = [
    ("TTT sweep + out-of-sample screen", "p = 0.012 on never-solved tasks", "0.012"),
    ("TTT sweep + out-of-sample screen", "AUC 0.648 out of sample at n=120", "0.648"),
    ("GPU trace", "62.6% of time on tasks that never produce a correct candidate", "62.6"),
    ("roofline + two-stage", "L4 fit R2 = 0.994", "0.994"),
    ("GPU trace", "selection leaves 6.39 points on the table", "6.39"),
    ("TTT sweep + out-of-sample screen", "probe AUC falls as the probe gets more training", "0.977"),
    ("deep symbolic search still solves nothing", "0 of 120 solvable at depth 4", "0 solvable"),
    # added 12 Oct 2026 (v3 claims ledger): numbers v2 got wrong or never checked
    ("v3 writeup numbers", "120-task cost quartiles solve 12/10/10/12", "solved per quartile: 12/10/10/12"),
    ("v3 writeup numbers", "cheapest quartile 10.7% of wall clock", "share of wall clock 10.7%"),
    ("v3 writeup numbers", "dearest quartile 45.3% of wall clock", "share of wall clock 45.3%"),
    ("v3 writeup numbers", "runtime AUC 0.510 (120 tasks)", "AUC total seconds 0.510"),
    ("v3 writeup numbers", "prompt-length AUC 0.506", "AUC prompt tokens 0.506"),
    ("v3 writeup numbers", "training-time AUC 0.507", "AUC TTT seconds   0.507"),
    ("v3 writeup numbers", "11 tasks lose credit to selection", "selection-loss tasks: 11"),
    ("GPU trace", "5 of 11 selection misses at rank 3", "5/11 sit at rank 3"),
    ("v3 writeup numbers", "8 of 12 never-solved best at smallest budget", "best-at-min: 8/12"),
    ("v3 writeup numbers", "staged: 44 -> 35, 3 gained 12 lost, p 0.0352", "gained 3 lost 12 exact p 0.0352"),
    ("v3 writeup numbers", "staged wall clock -44.9%", "(-44.9%)"),
    ("v3 writeup numbers", "staged solves/hour +44.4%", "solves/hour +44.4%"),
    ("v3 writeup numbers", "probe recall 34/44", "probe recall 34/44"),
    ("v3 writeup numbers", "hidden scores differ by one task of 120", "difference: 1.00 task-credit"),
    ("roofline + two-stage", "roofline on 21 shared tasks", "21 shared tasks"),
    ("roofline + two-stage", "L4/A100 length sensitivity 17.1x", "17.1x"),
    ("TTT sweep + out-of-sample screen", "training loss 0.0377 -> 0.0058 (6.5x)", "0.0058"),
    ("TTT sweep + out-of-sample screen", "never-solved +5.37 nats", "+5.37"),
    ("selection replay (group index)", "replay agrees with gpu_trace: deployed 26.11%", "deployed rule 31.33 = 26.11%"),
    ("selection replay (group index)", "CV linear scorer no better than deployed", "out-of-sample gain:    -0.50"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()

    os.chdir(ROOT)
    results, outputs = [], {}
    for label, argv, need, slow in STEPS:
        if need and not os.path.exists(need):
            results.append((label, "SKIP", "input missing: " + need, 0.0))
            continue
        if slow and a.fast:
            results.append((label, "SKIP", "--fast", 0.0))
            continue
        t0 = time.time()
        p = subprocess.run(argv, capture_output=True, text=True)
        dt = time.time() - t0
        outputs[label] = p.stdout + p.stderr
        if p.returncode != 0:
            tail = (p.stderr or p.stdout).strip().split("\n")[-1][:110]
            results.append((label, "FAIL", tail, dt))
        else:
            results.append((label, "ok", "", dt))

    w = max(len(r[0]) for r in results)
    print("steps")
    for label, status, note, dt in results:
        print(f"  {label:<{w}}  {status:<4} {dt:>6.1f}s  {note}")

    print("\nheadline numbers still present in the output")
    claim_fail = 0
    for step, desc, needle in CLAIMS:
        out = outputs.get(step)
        if out is None:
            print(f"  {desc:<58} SKIP (step not run)")
            continue
        hit = needle in out
        claim_fail += not hit
        print(f"  {desc:<58} {'ok' if hit else 'MISSING (' + needle + ')'}")

    fails = [r for r in results if r[1] == "FAIL"]
    print()
    if fails or claim_fail:
        for label, _, note, _ in fails:
            print(f"--- {label} ---")
            print(outputs[label][-1500:])
        print(f"FAIL: {len(fails)} broken step(s), {claim_fail} missing claim(s)")
        sys.exit(1)
    skipped = sum(1 for r in results if r[1] == "SKIP")
    print(f"PASS: {len(results)-skipped} steps ran, {skipped} skipped")


if __name__ == "__main__":
    main()
