"""Package the measurement artifacts and analysis code as a Kaggle dataset.

The writeup has to attach a public notebook, and a notebook that only contains
the solver proves nothing about the numbers in the paper. This packages the raw
traces, the profiles and every analysis script so that the companion notebook can
regenerate each figure and each quoted statistic from the committed data - which
is what "reproducible" has to mean when the runs themselves cost GPU hours a
reader will not spend.

Created private. Flip to public at submission time, not before.

    python kaggle/build_artifact_dataset.py
    kaggle datasets create -p kaggle/arc-budget-artifacts --dir-mode zip
    # subsequent updates:
    kaggle datasets version -p kaggle/arc-budget-artifacts -m "..." --dir-mode zip
"""
from __future__ import annotations

import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "kaggle", "arc-budget-artifacts")

FILES = [
    # measurements
    ("runs/reference_full/trace_all.json", "traces/reference_full_120.json"),
    ("runs/trace_v2/trace_all.json", "traces/reference_trace_87.json"),
    ("runs/colab_ttt/ttt_sweep.jsonl", "traces/ttt_sweep_21x5.jsonl"),
    ("runs/staged_smoke/trace_all.json", "traces/staged_smoke_10.json"),
    ("runs/staged_full/trace_all.json", "traces/staged_full_120.json"),
    ("results/profile_training_cap60000_d3.json", "profiles/symbolic_training_1000.json"),
    ("results/profile_evaluation_cap60000_d3.json", "profiles/symbolic_evaluation_120.json"),
    ("results/profile_evaluation_deep_d4.json", "profiles/symbolic_evaluation_deep_d4.json"),
    # analysis
    ("experiments/allocate.py", "experiments/allocate.py"),
    ("experiments/deadline.py", "experiments/deadline.py"),
    ("experiments/theory.py", "experiments/theory.py"),
    ("experiments/robustness.py", "experiments/robustness.py"),
    ("experiments/sweep.py", "experiments/sweep.py"),
    ("experiments/gpu_trace.py", "experiments/gpu_trace.py"),
    ("experiments/twostage.py", "experiments/twostage.py"),
    ("experiments/figures_llm.py", "experiments/figures_llm.py"),
    ("experiments/figures.py", "experiments/figures.py"),
    ("experiments/test_stats.py", "experiments/test_stats.py"),
    ("experiments/paired.py", "experiments/paired.py"),
    ("experiments/test_replay.py", "experiments/test_replay.py"),
    ("arcbudget/core.py", "arcbudget/core.py"),
    ("arcbudget/prims.py", "arcbudget/prims.py"),
    ("arcbudget/search.py", "arcbudget/search.py"),
    ("arcbudget/harness.py", "arcbudget/harness.py"),
    ("arcbudget/profile.py", "arcbudget/profile.py"),
    ("LICENSE", "docs/LICENSE.txt"),
]

README = """\
# Test-time compute allocation on ARC-AGI-2 - measurement artifacts

Raw measurements and analysis code for the ARC Prize 2026 Paper Track writeup.
Everything here is MIT-0 (see LICENSE); the third-party solver components it
describes are attributed in the writeup and in the source headers.

## traces/

**reference_trace_87.json** - the reference configuration (a faithful
reproduction of the ARC Prize 2025 winning solution) instrumented and run on
4xL4 for 4 hours over the public evaluation split. 87 tasks served of 120. Each
record decomposes the task into its test-time-training stage and each decode
batch, and logs every candidate grid with its beam score, its augmentation
rescoring, and whether it was correct. Because candidates are logged per batch,
a smaller decode budget can be replayed exactly rather than re-run.

**ttt_sweep_21x5.jsonl** - a paired test-time-training ladder: 21 evaluation
tasks at 16, 32, 64, 128 and 256 training samples, decode held fixed. Each record
additionally carries `truth_nll`, the negative log-likelihood the adapted model
assigns to the *correct* grid under 8 augmentations. That is a diagnostic using
labels, not something a submission could compute, and it is what makes the
dose-response curve readable at n=21.

**staged_full_120.json** - all 120 evaluation tasks under the staged allocator
(one eighth of the training budget, one decode batch, finish only if that
produced a candidate). Paired against `reference_trace_87.json` on the 87 tasks
both cover, this is the head-to-head that decided the policy. It is a negative
result: the probe's recall is 74%, 26% of solvable tasks were screened out, and
the configuration loses seven solves while halving the wall clock. The
prediction and the failure criterion were fixed in advance; see the writeup.

**staged_smoke_10.json** - 10 tasks under the staged allocator, the earlier
smoke run that validated the code path.

## profiles/

**symbolic_evaluation_deep_d4.json** is the same searcher at composition depth 4
with a 2,000,000-expansion cap: 82.6M expansions and 14.6 CPU-hours over the 120
evaluation tasks, still zero demonstration-consistent programs. Note that
`stopped = "space"` there means the frontier drained, not that the depth-4 space
was exhausted - the search stops queueing past 60,000 discovered states, and 118
of 120 tasks exceeded that.

Per-task cost ladders for the symbolic control solver (61 parameter-free grid
primitives, breadth-first to composition depth 3), on the 1000 training tasks and
the 120 evaluation tasks. Budget is counted in *expansions* - one primitive
applied to the whole state - which is hardware-independent. The search is
deterministic and monotone in its budget, so each ladder replays the outcome at
any smaller budget exactly.

## experiments/

The analysis. `sweep.py` produces the main result, `gpu_trace.py` the budget
decomposition, `twostage.py` the roofline comparison and the staged policy
pricing, `deadline.py` and `theory.py` the symbolic allocation study, and
`test_stats.py` checks the statistics against scipy and scikit-learn.
"""


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    missing = []
    for src, dst in FILES:
        s = os.path.join(ROOT, src)
        if not os.path.exists(s):
            missing.append(src)
            continue
        d = os.path.join(OUT, dst)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copy2(s, d)

    os.makedirs(os.path.join(OUT, "docs"), exist_ok=True)
    open(os.path.join(OUT, "docs", "README.md"), "w", encoding="utf-8").write(README)
    meta = {
        "title": "ARC-AGI-2 test-time compute: traces and analysis",
        "id": "manunicholasjacob/arc-budget-artifacts",
        "licenses": [{"name": "CC0-1.0"}],
    }
    json.dump(meta, open(os.path.join(OUT, "dataset-metadata.json"), "w"), indent=2)

    total = sum(os.path.getsize(os.path.join(r, f))
                for r, _, fs in os.walk(OUT) for f in fs)
    n = sum(len(fs) for _, _, fs in os.walk(OUT))
    print(f"staged {n} files, {total/1e6:.1f} MB -> {OUT}")
    if missing:
        print("MISSING (skipped):")
        for m in missing:
            print("   ", m)


if __name__ == "__main__":
    main()
