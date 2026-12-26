# arc-budget: where test-time compute goes in an ARC-AGI-2 system

Code, traces and analysis behind the ARC Prize 2026 Paper Track writeup "Most of the Budget Buys Nothing, and a
Fifth of What It Finds Is Thrown Away" by Manu Nicholas Jacob (Independent Researcher).

An ARC-AGI-2 submission gets twelve hours, no internet and a fixed machine (4x L4). This repository instruments a
faithful reproduction of NVARC, the ARC Prize 2025 winning solution, traces all 120 public evaluation tasks end to
end under that budget, and asks where the twelve hours go and what a better allocation would be worth. The full
experimental record, including dead ends, bugs and corrections, is in [LAB_NOTEBOOK.md](LAB_NOTEBOOK.md).

## Findings (each one re-derived by `check.py`)

- **Runtime carries no information about success.** By cost quartile the 30 cheapest tasks use 11% of the wall
  clock and 12 are solved; the 30 most expensive use 45% and 12 are solved. Runtime, prompt length and training
  time all predict solving at AUC of about 0.51. 63% of the wall clock goes to tasks that never produce a correct
  candidate.
- **More test-time training makes unsolved tasks worse.** Over a 16x range of training budgets (21 tasks), the
  likelihood of the correct output is flat on tasks solved at some budget (-0.10 nats, p = 1.00, n = 9) and worsens
  monotonically on tasks never solved (+5.37 nats, p = 0.012, n = 12), while training loss falls in both groups.
- **Selection discards a fifth of the credit.** Scored credit is 26.1%; picking perfectly among candidates already
  generated would give 32.5%. A cross-validated linear scorer over four candidate features does no better than the
  deployed rule.
- **A pre-registered screening policy lost accuracy** (9 fewer tasks solved, exact p = 0.035), which is reported as
  a negative result with its two implementation confounds.
- **Cost predictability belongs to the accelerator**: per-task cost is linear in prompt length on an L4
  (R^2 = 0.994) and mostly fixed on an A100, a 17x difference in length sensitivity.

## Linked Kaggle code submissions

ARC-AGI-2 Kaggle leaderboard scores; final private scores are published 4 Dec 2026.

| submission | configuration | leaderboard score |
|---|---|---|
| 55343440 | reference: NVARC reproduced unchanged, instrumented | 29.72 |
| 55384637 | same compute, selection rule `score_full_probmul_3` instead of `score_kgmon` | 28.89 |

The exact notebook behind 55343440 is public on Kaggle:
[arc-budget-reference-configuration](https://www.kaggle.com/code/manunicholasjacob/arc-budget-reference-configuration).

## Reproduce

### 1. Every number in the writeup (no GPU, about three minutes on a laptop)

```bash
pip install -r requirements.txt
python check.py            # all steps; python check.py --fast (under a minute) skips the slow ones
```

`check.py` runs every analysis script against the committed traces and then checks that each number the writeup
quotes still appears in the output (27 claims). Steps whose input is missing are skipped, not failed.
`experiments/test_stats.py` checks the statistics against scipy and scikit-learn on randomised cases including ties;
`experiments/test_replay.py` checks that a capped symbolic search is the exact prefix of a deeper one, which every
replayed budget depends on.

### 2. The checks that need the competition data

The ARC-AGI-2 task files are not included here. Accept the competition rules on Kaggle, then:

```bash
pip install kaggle
kaggle competitions download -c arc-prize-2026-arc-agi-2 -p data && unzip -o data/*.zip -d data
python check.py
```

Only the budget-replay test, the multi-output count and the local public-split scores need it. The traces in `runs/`
store candidate hashes, scores and correctness flags, not grids.

Three result files do contain ARC-AGI-2 grids, encoded as hexadecimal strings. The `truth` field of
`results/profile_evaluation_cap60000_d3.json` and `results/profile_evaluation_deep_d4.json` holds the 172 test outputs
of the public evaluation set, and `results/profile_training_cap60000_d3.json` holds the 1,076 test outputs of the
training set. The training file also holds 167 grids predicted by the symbolic search (`preds`). The solutions are
published by the ARC Prize Foundation at github.com/arcprize/ARC-AGI-2 under the Apache License 2.0
(`LICENSES/Apache-2.0.txt`). Leave these three files out of anything used to train or evaluate a model on ARC-AGI-2.

### 3. Re-run the GPU experiments (Kaggle, 4x L4, about 10 hours of a 12-hour budget)

```bash
python gpu/fetch_upstream.py                          # NVARC's unchanged files, hash-checked
python gpu/rebuild_derived.py                         # the two instrumented files, rebuilt and hash-checked
python kaggle/build_gpu_notebook.py submission_ref    # or: compete, submission_staged, trace, smoke
```

Edit `id` in the generated `kaggle/<slug>/kernel-metadata.json` to your own Kaggle username, then
`kaggle kernels push -p kaggle/<slug>`. Notebooks regenerated from `gpu/` include the batch-index fix and the
configuration knobs added after the August runs; with default settings they run the reference configuration. The
notebook that produced submission 55343440, byte for byte, is the public Kaggle notebook linked above.

The A100 training-budget ladder (`runs/colab_ttt/`) is rebuilt with `python colab/build_colab_ttt_sweep.py`; the
notebook asks for your Kaggle access token at run time to download the model and data.

## What is here

    arcbudget/           symbolic program search used as a control instrument (61 primitives)
    gpu/                 instrumented NVARC solver (see THIRD_PARTY_NOTICES.md)
      derived_edits.json     the instrumented solver (per-task, per-stage, per-decode-group telemetry and
                             the budget controller) and starter (queue ordering), as edits to NVARC's files
      rebuild_derived.py     rebuilds arc_solver_traced.py and starter_traced.py from them, hash-checked
      arc_paths.py           input discovery
      fetch_upstream.py      downloads NVARC's arc_loader.py and arc_decoder.py and checks their hashes
    experiments/
      gpu_trace.py       where the time goes; what the selection stage discards
      claims_v3.py       cost quartiles and AUCs, selection-loss task count, staged comparison
      sweep.py           test-time-training budget ladder (16 to 256 samples, 21 tasks)
      twostage.py        L4 vs A100 cost roofline on 21 shared tasks
      selection.py       offline replay of selection rules, cross-validated
      paired.py          pre-registered reference vs staged comparison
      allocate.py, deadline.py, theory.py, robustness.py, run_profile.py   symbolic-solver allocation study
      figures.py, figures_llm.py   figures
      test_stats.py, test_replay.py   correctness tests
    kaggle/              notebook builders and kernel metadata (no data, no credentials)
    colab/               builder for the A100 training-budget sweep notebook
    results/             analysis outputs and symbolic-solver profiles
    runs/                traces: reference_full (120 tasks, L4x4), compete (probmul rule),
                         staged_full (pre-registered staged screening), colab_ttt (A100 ladder)
    paper/               both pre-registrations and the figures

## Known limitations (also stated in the writeup)

- The staged screening run predates a batch-index fix: its probe decoded only the first test output of multi-output
  tasks (49 of 120) before screening the whole task, and each stage restarts the optimiser schedule. The negative
  result is about this implementation, not about screening in general. The fix is in `gpu/arc_solver_traced.py`.
- The probmul rule's public-split gain (26.11% to 28.19%, separate decode runs) did not transfer to the Kaggle
  leaderboard (29.72 vs 28.89, one task's credit out of 120).

## Related work

- NVARC (Sorokin and Puget, ARC Prize 2025): github.com/1ytic/NVARC. The system measured here.
- The ARChitects (ARC Prize 2024): github.com/da-fr/arc-prize-2024. The test-time-training pipeline NVARC builds on.
- arc2026-nvarc-harness (github.com/Actualjudgepresident/arc2026-nvarc-harness): concurrent, independent
  measurement of NVARC's coverage-versus-selection gap across random seeds.

## Licence and citation

This project's own code: MIT-0 (see `LICENSE`). NVARC's code, the base model and the ARC-AGI-2 grids in three result
files are third-party work; see `THIRD_PARTY_NOTICES.md`. To cite this repository, use `CITATION.cff` (GitHub's "Cite
this repository" button).
