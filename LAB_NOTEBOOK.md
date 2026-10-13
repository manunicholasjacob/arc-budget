# ARC Prize 2026 - Paper Track - Lab Notebook

Owner: Manu Nicholas Jacob (Kaggle: manunicholasjacob)
Started: 2026-08-06

## Binding facts (verified 2026-08-06)

| Item | Value | Source |
|---|---|---|
| ARC-AGI-2 code deadline | 2026-11-02 23:59 UTC | Kaggle CLI `competitions list` |
| ARC-AGI-3 code deadline | 2026-11-02 23:59 UTC | Kaggle CLI |
| Paper Track deadline | 2026-11-09 23:59 UTC (Kaggle) / Nov 8 (arcprize.org) -> **work to Nov 8** | Kaggle CLI + arcprize.org/competitions/2026 |
| Results announced | 2026-12-04 | arcprize.org |
| Paper prize pool | $450,000 ($75k main + $375k bonus for any paper >4.5/5) | prompt brief |
| ARC-AGI-2 teams | 1385 | Kaggle CLI 2026-08-06 |
| ARC-AGI-3 teams | 2101 | Kaggle CLI 2026-08-06 |
| Paper track teams | 121 | Kaggle CLI 2026-08-06 |
| Open-source requirement | all submitter-authored code must be CC0 or MIT-0 | arcprize.org/competitions/2026 |

Time remaining as of start: ~88 days to code deadline.

## Environment

- Python 3.11: `python` (3.11) (numpy 2.3.3, pandas 3.0.1)
- **Kaggle CLI lives under Python 3.14**: `C:\Python314\python.exe -m kaggle` (CLI 2.2.4). `python311 -m kaggle` fails - no module.
- Local machine is CPU-class. Heavy runs -> Kaggle notebooks.

## Log

### 2026-08-06 - Phase 1 start
- Confirmed all three competitions exist and are open; `userHasEntered = False` for all.
- `kaggle competitions download -c arc-prize-2026-arc-agi-2` -> **403 Forbidden**. Rules not accepted. Must join via web UI.
- ARC-AGI-2 data files (from `competitions files`, no join needed to list):
  - `arc-agi_training_challenges.json` (4.0 MB)
  - `arc-agi_training_solutions.json` (659 KB)
  - `arc-agi_evaluation_challenges.json` (985 KB)
  - `arc-agi_evaluation_solutions.json` (224 KB)
  - `arc-agi_test_challenges.json` (1.0 MB)
  - `sample_submission.json` (20 KB)
  - All dated 2026-03-10.

### SOTA survey (initial, 2026-08-06)
- ARC Prize 2025 paper winners: TRM (7M params, ~45% ARC-AGI-1, ~8% ARC-AGI-2); SOAR (self-improving evolutionary program synthesis, 52% ARC-AGI-1).
- 2025 Kaggle leaderboard: ARChitects (2D-aware masked-diffusion LLM + recursive self-refinement); MindsAI 15.42% ARC-AGI-2 (TTT pipeline).
- Reported convergence: **all top-5 2025 entries used pretrained LLM + per-task test-time adaptation + heavy augmentation + multi-GPU**.
- Frontier-model (unconstrained, API) ARC-AGI-2: Gemini 3.1 Pro 77.1%, GPT-5.2 Pro 54.2% - not achievable under Kaggle's no-internet + 12h compute limit.
- Gap noticed: everybody reports *accuracy*. Almost nobody reports *accuracy per unit of test-time compute* with a controlled budget sweep. That is the opening.

### Hard constraints of the ARC-AGI-2 code track (verified from the Kaggle overview page)
- CPU **or** GPU notebook, **<= 12 hours run-time**.
- **No internet access.** External data & pretrained models allowed (as Kaggle datasets/models).
- Output must be `submission.json`; 2 attempts per test output; score = mean over test outputs.
- Machines: **L4x4, 96 GB GPU memory**, restricted to notebooks attached to this competition, and they burn GPU quota at **2x** the T4x2/P100 rate. A single full 12 h L4x4 run therefore costs ~24 h of weekly quota.
- Entry (rules-acceptance) deadline **Oct 26 2026**; final submission **Nov 2 2026**.
- Joined ARC-AGI-2 and Paper Track on 2026-08-06; `userHasEntered = True` for both, confirmed via CLI.

### Dataset shape (local)
| split | tasks | test outputs | demos/task (mean) | max grid |
|---|---|---|---|---|
| training | 1000 | 1076 | 3.23 | 30x30 |
| evaluation (public, labelled) | 120 | 172 | 2.98 | 30x30 |
| test (placeholder) | 240 | 259 | 3.20 | 30x30 |

Eval grids are noticeably bigger than training grids (mean height 17.4 vs 11.0) - the public eval split is harder/larger than the training split.

### Public leaderboard, 2026-08-06
Top = **nvbanana 67.50**. Then 47.78, 37.22, 34.58, and then a **dense cluster at 32.6-33.9 spanning ranks ~5 through 25+**.
That cluster is a shared public notebook: **NVARC**, the ARC Prize 2025 winning solution, reproduced by many. Top-voted competition notebooks confirm it (`[Baseline]NVARC ARC'25 Winning Solution (for T4x2)` 190 votes; `Reproduce NVARC 2025 Results` 166; `NVARC winning solution 2025 - 4xL4s` 54; `ARC AGI2 LB33.89 Minimal Perfpatch` 48).

### NVARC anatomy (pulled `kaiserm/nvarc-winning-solution-2025-4xl4s`, split into `refs_l4/src/`)
Base model: `sorokin/qwen3_4b_grids15_sft139` (Qwen3-4B SFT'd on grid tasks). Unsloth + PEFT.
Per task, per GPU worker:
1. Reset LoRA to the SFT'd default weights.
2. **TTT**: LoRA (r=256, all proj + embed + lm_head, rsLoRA, lr 5e-5, 1 epoch, batch 1) on `augment(n=16)` of the task's own demos.
3. **Decode**: `augment(n=2)` -> 16 augmented views of each test input, grouped into 4 batches of 4; custom `turbo_dfs` - a depth-first beam over the 12-token ARC vocab with a fixed NLL threshold `max_score = -log(0.2)`.
4. **Rescore**: each candidate grid re-scored under 8 further augmentations (`calc_scores`).
5. Selection: two voting functions (`score_full_probmul_3`, `score_kgmon`) pick attempt_1 / attempt_2.

**Allocation structure - this is the opening.** `starter.py` builds one FIFO `mp.Manager().Queue()` of all task keys and forks 4 workers. Every task gets **identical** treatment: same 16 TTT augmentations, same 4 decode batches, same 1200 s per-task cap, same 540 s inner DFS cap. Workers stop the moment `time.time() > end_time` (12 h - 600 s).

Consequences, which nobody appears to have measured:
- Budget per task is **uniform**, but ARC task difficulty is anything but.
- The queue is **FIFO** and the deadline is **global**: any task still queued when the clock expires receives *zero* compute and scores 0. Arrival order is arbitrary (JSON key order).
- 240 test tasks / 4 GPUs = 60 tasks per worker in 12 h = **720 s per task on average**, yet the per-task cap is **1200 s**. So a run of slow tasks can and does starve the tail of the queue.

That is a scheduling problem dressed as a reasoning problem, and it is squarely in the "prove where the budget goes with numbers" lane.

### Working thesis for the paper
> Test-time compute on ARC is allocated **uniformly** across tasks, but its **marginal value is wildly non-uniform**. A label-free difficulty signal - computable from the demonstration pairs alone, before any answer is known - lets the same total budget be re-allocated for a strictly better accuracy/compute Pareto front.

Two things make this defensible rather than glib:
1. It is measurable with **trace-driven simulation**: instrument one run to log each task's full trajectory, then replay arbitrary allocation policies offline against that trace. This is standard systems methodology and costs no extra GPU quota - which matters, because quota is the binding constraint here.
2. It should be demonstrated on **two structurally unrelated solvers** (a symbolic budgeted program searcher and the LLM+TTT pipeline). If the result holds for both, it is a property of the task distribution, not of one architecture. That is the Universality criterion.

Risk to be honest about up front: if the accuracy-vs-budget curve per task turns out to be a step function that saturates almost immediately for every task, there is nothing to re-allocate and the thesis is dead. **That is the first thing to test.**

### 2026-08-06 - results index
| artifact | what it is |
|---|---|
| `results/profile_evaluation_cap60000_d3.json` | per-task cost ladders, 120 public eval tasks |
| `results/profile_training_cap60000_d3.json` | per-task cost ladders, 1000 training tasks |
| `results/alloc_training.json` | allocation frontiers derived from the training profile |
| `runs/cpu_v1/` | first Kaggle CPU run (submission.json + log) |
| `runs/trace_v1/` | first GPU trace attempt (failed, model path) |

### 2026-08-06 - Phase 2 start: local symbolic instrument
Building a CPU program-synthesis solver first. Not because it will score well (ARC-AGI-2 is explicitly built to defeat DSL search - expect low single digits), but because it is a fully controllable instrument: exact, hardware-independent budget accounting, runs locally, thousands of configurations without touching GPU quota.


---

## 2026-08-06 - Symbolic instrument: results

### Coverage (the honest baseline)
`arcbudget` = 61 parameter-free primitives, breadth-first over composition depth <= 3, plus two
fitted tails (per-colour recolouring, constant output). Budget unit = one *expansion* (one
primitive applied to the whole state). Cap 60,000 expansions / 20 s per task.

| split | tasks | >=1 demo-consistent program | solved (2 attempts) |
|---|---|---|---|
| public evaluation | 120 | **0** | **0** |
| training | 1000 | 84 (8.4%) | 74 (7.4%) |
| test placeholder (Kaggle run) | 240 | 18 (7.5%) | unknown until scored |

**0 out of 120 on the public evaluation split.** Not "few" - zero. The same searcher gets 7.4%
on the training split. This is a clean quantitative confirmation of ARC-AGI-2's design claim:
the evaluation split is categorically, not just quantitatively, harder for compositional
program search. Worth reporting as such.

### The cost distribution is extremely skewed
Over the 74 solvable training tasks, the budget at which the task first becomes correct:

    min 0   median 46   p90 1,797   max 30,612 expansions

Three orders of magnitude between the median and the max. And:

> **91.5% of all compute is spent on tasks that are never solved at any budget.**

That number is the whole motivation. It is also almost exactly the wrong lesson to draw
naively, which is what the next section is about.

### Negative result: the screening policy does not beat uniform allocation
Two-phase policy: screen every task at a small budget `s`, promote by a label-free rule, spend
the rest on promoted tasks. Signal quality looked excellent:

| signal at s=2000 | AUC for "solvable at any budget" |
|---|---|
| leave-one-out demo agreement | 0.965 |
| any demo-consistent program found by s | 0.956 |
| best partial demo agreement by s | 0.862 |
| all demo shapes matched | 0.556 |
| number of demos | 0.503 |
| mean input area | 0.315 |

High AUC, and yet **no rule improved the accuracy-per-expansion Pareto front over uniform.**
At a matched budget of ~2.0M expansions, uniform solves 68 and the best screened policy also
solves 68; at ~5.6M uniform solves 72 while the best screened policy solves 71.

The reason is a recall/cost trade-off that the AUC hides. The only strong early signal is
"a demo-consistent program has already been found", i.e. the signal *is* the answer. Its recall
at a genuinely cheap screening budget is too low (77% at s=500), so screening throws away
solvable tasks; and pushing `s` high enough for good recall (96% at s=5000) costs 5M expansions
in screening alone, which is more than uniform needs to reach the same score.

Stated plainly: **on this substrate the oracle gap is enormous but almost entirely
unrealizable.** An oracle that funds each solvable task at exactly its solve cost reaches all 74
for a small fraction of the 27.3M expansions uniform needs. None of that is reachable by any
signal measured here.

Two cost-accounting caveats found while writing this up, both of which must be fixed before the
number goes anywhere near the paper:
1. `loo_score` was computed once at a fixed probe cap (3,000 expansions per held-out demo), so
   quoting its AUC "at s=500" is meaningless - the probe is not free and its real cost is
   recorded in `loo_cost`. Charge it.
2. The frontier assumed the budget is exactly consumed. The real system has a **global
   deadline** and a queue: if the per-task cap is too generous, the tail of the queue is never
   served and scores zero. That effect is absent from this model and is likely the dominant one.

Next: redo the analysis under a deadline model, and test policies that need no predictive signal
at all (cap tuning, successive widening, queue ordering).

---

## 2026-08-06 - The deadline model, and the actual result

The first analysis was wrong in a way that mattered: it assumed a budget that is always exactly
consumed. Real submissions have a **hard wall-clock deadline and a queue**. A per-task cap that
is too generous does not just waste compute - the tail of the queue is never reached and scores
zero. Re-ran everything under that model (`experiments/deadline.py`).

Setup: 1000 training tasks; running every one to natural termination costs 35.16M expansions;
unbounded-budget ceiling is 75.0/1000 credit (7.50%); a cheapest-first oracle reaches 74.0.
"Credit" is fractional per test output, so it matches the competition metric.

### 1. Under a deadline, the per-task cap is worth more than any predictive signal

| total budget | reference (one pass, deep cap) | best fixed cap | successive widening | oracle |
|---|---|---|---|---|
| 1.76M (5%) | 4.0 (served 49/1000) | 62.5 (cap 2000) | **67.5** | 74.0 |
| 3.52M (10%) | 10.0 (served 113/1000) | 68.5 (cap 2000) | **70.5** | 74.0 |
| 7.03M (20%) | 15.5 (served 212/1000) | 71.5 (cap 5000) | **72.5** | 74.0 |
| 17.58M (50%) | 42.5 (served 500/1000) | 73.5 (cap 10000) | 73.5 | 74.0 |

Successive widening - one cheap pass over everything, then passes at 3x, 9x, ... over whatever
has not yet produced a demonstration-consistent program - reaches **95% of the oracle at 10% of
the full budget**, and needs no predictive signal and no tuning of the cap.

So the picture from the earlier screening experiment inverts. It is not that adaptivity fails.
It is that **the useful adaptivity is in the schedule, not in a difficulty predictor.**

### 2. The single most transferable number: the optimal cap ratio

Let `r = per-task cap / (total budget / number of tasks)`. `r` is dimensionless, so it carries
across systems measured in expansions or in seconds.

| budget | r=0.25 | 0.4 | 0.6 | 0.8 | 1.0 | 1.25 | 1.67 | 2.5 | 5.0 | 10.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 175,819 | 33.0 | 48.0 | 52.0 | **54.0** | 54.0 | 45.0 | 33.0 | 20.0 | 11.0 | 8.0 |
| 703,279 | 54.0 | 54.0 | **56.0** | 56.0 | 56.0 | 49.0 | 37.5 | 26.5 | 13.5 | 9.0 |
| 1,758,198 | 56.0 | 56.0 | 60.5 | 64.5 | **66.5** | 58.5 | 44.5 | 29.5 | 14.5 | 9.0 |
| 3,516,396 | 59.0 | 64.5 | 68.5 | **69.5** | 69.5 | 61.5 | 47.5 | 29.5 | 14.5 | 10.0 |
| 7,032,792 | 66.5 | 69.5 | 71.5 | 71.5 | **72.5** | 63.5 | 49.5 | 31.5 | 17.5 | 15.5 |
| 12,307,386 | 69.5 | 71.5 | 72.5 | **73.5** | 73.5 | 63.5 | 50.5 | 40.5 | 26.5 | 26.5 |

`r* = 0.6 to 1.0`, **median 0.8**, stable over a 100x range of total budget.

**The loss is sharply asymmetric about r = 1.** Everything in `r` in [0.25, 1.0] is within a few
percent of optimal; above r = 1 the score falls off a cliff. Undershooting wastes a little
compute; overshooting starves the queue tail, and a starved task scores exactly zero.

NVARC runs at **r ~ 1.67** (1200 s per-task cap against 240 tasks / 4 GPUs / 12 h = 720 s per
task). At that ratio this model says it gives up **27-39% of achievable credit**, and that
figure barely moves across the whole budget range.

*Caveat, to be settled by measurement, not argument:* the cap only binds for tasks that actually
reach it. If most NVARC tasks finish well inside 1200 s, its effective `r` is lower than 1.67
and the penalty is smaller. **The per-task wall-clock distribution is the thing to measure**, and
it is exactly what the instrumented GPU run is for. Do not put the 27-39% figure in the paper as
a claim about NVARC until that distribution is in hand.

### 3. Queue order matters only when the cap is already wrong
At budget 1.76M:

| cap | given order | small-first | large-first | random (8 seeds) |
|---|---|---|---|---|
| 500 | 56.0 | 56.0 | 56.0 | 56.0 +- 0.0 |
| 2,000 | 62.5 | 62.5 | 35.5 | 61.1 +- 2.2 |
| 60,000 | 4.0 | **12.0** | 5.0 | 3.2 +- 2.2 |

Shortest-job-first triples the score in the starved regime and does nothing at all once the cap
is set sensibly. Ordering is a patch for a misconfigured cap, not an independent lever.

### 4. Widening does not depend on being able to resume
Restart-from-scratch widening (no checkpointing, the honest cost model for a solver that cannot
resume) still beats the best fixed cap: 61.5 vs 62.5 at B=1.76M, 69.5 vs 68.5 at B=3.52M. The
iterative-deepening overhead of eta/(eta-1) is affordable. For NVARC, resuming is genuinely
available - the LoRA adapter can be cached - so the checkpointed numbers are the relevant ones
there.

### What this means for the paper
The contribution is not "a difficulty predictor for ARC". It is:

> Test-time compute for ARC is spent under a hard deadline, and the field's per-task caps are set
> above the point where the deadline starts destroying score. The loss around the optimal cap is
> strongly asymmetric, so a signal-free successive-widening schedule captures most of the
> available gain without needing to predict anything.

Still to establish: whether the same shape holds for the LLM+TTT pipeline, where per-task cost is
dominated by a fixed TTT stage rather than by a search that can be stopped anywhere. That is a
real structural difference and it could break the result. Measuring it next.

---

## 2026-08-06 - Why the cap sits where it does (`experiments/theory.py`)

A curve is not a mechanism. Derivation, then check.

N tasks share budget B under a hard deadline. Task i consumes X_i if run to natural
termination and becomes correct at cost S_i. A uniform policy picks one cap c; task i costs
min(c, X_i).

    tasks served    n(c) = min(N, B / E[min(c, X)])
    solved if served p(c) = P(S <= c)
    score           V(c) = n(c) * p(c)

Below the critical cap every task is served, n = N, and V = N*p(c): a plateau that rises only as
fast as the solve-cost CDF, which is nearly flat because that distribution is heavily
right-skewed. Above it, n(c) = B/E[min(c,X)] and - since in the relevant range almost every task
exhausts its cap, so E[min(c,X)] ~ c - the score falls as ~1/c. The critical cap solves
E[min(c, X)] = B/N, which for a cost distribution dominated by non-terminating tasks gives

    c* ~ B/N,   r* = c*/(B/N) ~ 1.

Measured against the training profile:

| budget | B/N | r* predicted | r* measured (argmax) | V(r*) | V(r=1.67) |
|---|---|---|---|---|---|
| 351,639 | 352 | 1.00 | 0.90 | 55.0 | 34.0 |
| 703,279 | 703 | 1.00 | 0.51 | 56.0 | 37.5 |
| 1,758,198 | 1,758 | 1.00 | 0.90 | 65.5 | 44.5 |
| 3,516,396 | 3,516 | 1.00 | 0.72 | 69.5 | 47.5 |
| 7,032,792 | 7,033 | 1.00 | 0.90 | 72.5 | 49.5 |
| 12,307,386 | 12,307 | 1.01 | 0.72 | 73.5 | 50.5 |
| 17,581,980 | 17,582 | 1.02 | 0.51 | 73.5 | 53.5 |

Predicted r* = 1.00-1.02 over a 50x range of budget. Measured argmax averages 0.74, mean absolute
error 0.27 - the prediction locates the *cliff* correctly, and the argmax lands below it because
the plateau is flat enough that its exact peak is noise. State it that way; do not claim the
argmax is predicted to two decimals.

Asymmetry, which is the part that actually matters in practice:

    median V(r*/2) / V(r*) = 0.96      halving the cap costs ~4%
    median V(2r*) / V(r*) = 0.77       doubling it costs ~23%

Roughly a 6x asymmetry. Under a deadline you should undershoot the per-task cap.

Also worth recording: only **4.0%** of tasks run all the way to the 60,000 deep cap; the rest
terminate on their own at a median of 34,660 expansions. That does not weaken the derivation,
because every cap in the interesting range (352 to 17,582) is far below 34,660, so
min(c, X) = c for essentially every task there. It does mean the "E[min(c,X)] ~ c" step is a
statement about the operating range, not about the solver in general. Say so.

### Status at end of day 1
- Joined ARC-AGI-2 and Paper Track (both `userHasEntered = True`).
- **Submission 55305834** on the ARC-AGI-2 leaderboard (CPU baseline), PENDING. Eligibility path
  for the paper track is live. Note: **only 1-2 submissions per day** on this competition, so
  submissions are a scarce resource - plan them.
- GPU trace run: first attempt died in 2.5 min on a wrong model mount path; path discovery now
  self-resolving; smoke test running.
- Local: 1000-task and 120-task profiles complete; deadline + theory analyses complete.

---

## 2026-08-06 - Robustness (`experiments/robustness.py`)

Three ways the headline could have been an artifact, plus a bootstrap.

**Split-half** (two disjoint random halves of the 1000 tasks):

| budget frac | half 1: r* / penalty at r=1.67 | half 2: r* / penalty |
|---|---|---|
| 0.02 | 0.6 / 38% | 0.25 / 20% |
| 0.05 | 1.0 / 41% | 0.8 / 20% |
| 0.10 | 0.6 / 39% | 0.8 / 28% |
| 0.20 | 0.6 / 40% | 1.0 / 33% |
| 0.35 | 0.4 / 40% | 0.8 / 35% |

The penalty replicates on both halves. The r* *argmax* does not replicate tightly (0.25-1.0) -
again because the plateau is flat. Report the penalty, not the argmax.

**eta sensitivity of successive widening** (credit; best fixed cap in brackets):

| budget | 1.5 | 2.0 | 3.0 | 5.0 | 8.0 | [best fixed] |
|---|---|---|---|---|---|---|
| 703,279 | 58.0 | 58.5 | 61.5 | 61.5 | 61.5 | [56.0] |
| 1,758,198 | 66.5 | 67.5 | 67.5 | 68.5 | 66.5 | [66.5] |
| 3,516,396 | 70.5 | 69.5 | 70.5 | 71.5 | 69.5 | [69.5] |
| 7,032,792 | 72.5 | 71.5 | 72.5 | 72.5 | 72.5 | [72.5] |

**Ordering sensitivity** of widening: given 67.5, small-first 66.5, large-first 65.5,
random 66.2 +- 1.1 (at B=1.76M). Widening is order-robust, which follows from it never starving
the tail.

**Bootstrap** (120 resamples over tasks, budget = 10% of full cost):

    credit lost at r=1.67 vs r*      median 38.1%   95% CI [26.7%, 52.5%]
    widening gain over best fixed    median +3.0%   95% CI [+0.0%, +9.5%]

### Correction to yesterday's reading of the widening result
Earlier in the day I wrote that widening "reaches 95% of the oracle" and treated that as the
finding. With eta swept and a bootstrap attached, the honest statement is narrower:

> Successive widening **matches** a well-tuned fixed cap (+3%, CI touching zero) and is
> insensitive to eta over 1.5-8 and to queue order. Its value is that it needs **no tuning** -
> it gets the tuned cap's score without knowing the right cap in advance. It is not a way to
> beat a correctly configured system.

That is a weaker claim than the one the first pass suggested, and it is the one the data
supports. The cap result is the strong one; widening is the practical way to get it without an
oracle for the cap.

### Claims ranked by how well the evidence supports them
1. **Strong.** Under a deadline the per-task cap dominates every other allocation lever;
   running at r = 1.67 costs a median 38% of achievable credit (CI 27-53%).
2. **Strong.** The loss around r* is asymmetric - halving costs ~4%, doubling ~23%. Undershoot.
3. **Moderate.** Successive widening matches the best fixed cap without tuning; robust to eta
   and to ordering.
4. **Negative.** Label-free difficulty screening does not improve the accuracy/compute frontier,
   despite AUC up to 0.97, because recall at genuinely cheap screening budgets is too low.
5. **Context.** The 61-primitive searcher solves 0/120 public evaluation tasks and 74/1000
   training tasks - the evaluation split is categorically harder for program search.

All five are measured on the symbolic solver. **Whether (1) transfers to the LLM+TTT pipeline is
the open question**, and it is the one that decides whether this is a paper about a toy or about
the systems people actually run.

---

## 2026-08-06 - GPU pipeline live; the smoke run inverts the hypothesis

### Getting it running
Attempt 1 died after 2m31s: `Unsloth: No config file found` - the hard-coded model mount path
`/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1` was wrong. Fixed by discovering
the mount (`gpu/arc_paths.py`: search for a `config.json` with weights beside it) and by adding a
diagnostic cell that resolves data, model and GPU count *before* anything expensive runs. Also
added a `smoke` mode (8 tasks, 0.6 h) so a broken run costs ~20 min of quota instead of 6 h.

Confirmed environment: **4x NVIDIA L4, 22.0 GB each**, Unsloth 2025.9.7, Transformers 4.55.4,
Torch 2.8.0+cu128, bf16, FA2. Docker image pinned to the one from the most recently verified
public NVARC run.

**Startup overhead: 275 s.** The ranks stagger their model loads (rank *k* waits for rank *k-1*'s
sentinel file, to dodge an Unsloth patching race), so four 8 GB loads happen in series. Negligible
over 12 h; worth knowing for short runs.

### Smoke run, 8 public-eval tasks - small n, but the direction is unambiguous

    per-task seconds   mean 420   median 439   p90 528   max 601
    TTT                208 s/task, 50% of all time
    decode             211 s/task, 50% of all time
    tasks that hit the 1200 s cap:  0 / 8
    time on tasks that never produced a correct candidate:  61.8%

**This inverts the working hypothesis.** With a mean of 420 s per task, 240 test tasks on 4 GPUs
need 240 x 420 / 4 = 25,200 s = **7.0 hours** of a 12 hour budget. The queue is not
oversubscribed - the reference configuration finishes with roughly **40% of its compute unused**.
NVARC's effective cap ratio is nowhere near 1.67; the 1200 s cap essentially never binds.

So the prescription for this system runs the other way: not "shrink the cap to save the tail" but
"the budget is under-spent - spend it". The framework is the same either way, and this is exactly
the branch anticipated in the objections list: *a proportional-share controller adapts in both
directions; a constant cap adapts in neither.* Good - the claim survives the measurement going
against the initial guess, which is the point of measuring.

### Two further signals worth chasing at n=120
1. **The last two decode batches appear to be negative value.** Credit by number of decode
   batches: 2.5 (1 batch), 2.5 (2), 2.0 (3), 2.0 (4). Batches 3 and 4 cost 26% more time per task
   and *lost* half a point, because the extra candidates outvoted a correct answer under the
   `score_kgmon` selection rule. n=8, so this is a hint, not a result. If it survives at n=120 it
   is a strong finding: part of the compute budget is actively harmful.
2. **Generated-but-not-selected.** 3 of 8 tasks produced a correct candidate somewhere, but
   credit was only 2.0. Selection lost one. That is a different loss channel from compute
   allocation and worth quantifying separately.

Early-exit rules on label-free signals (same credit, less time): "continue unless unanimous or
empty" ran 4/8 tasks to completion, cut wall-clock 0.93 h -> 0.76 h, and left credit unchanged -
credit/hour 2.15 -> 2.65. Again n=8.

### Trace run launched
Version 2 of the trace notebook: **4 hours, all 120 labelled public-eval tasks, reference
configuration verbatim** (TASK_SECONDS=1200, CAP_ALPHA=0, 16 TTT augmentations, 4 decode batches).
Budgeted at 4 h rather than 3.5 so coverage is complete; costs 8 h of the 30 h weekly quota.

### Quota ledger
| item | GPU-h charged | note |
|---|---|---|
| failed trace v1 | ~0.1 | died in 2.5 min |
| smoke | ~1.2 | 0.6 h wall x 2 |
| trace v2 | ~8.0 | 4 h wall x 2 |
| **remaining of 30** | **~20** | one 12 h submission run costs 24 - so the next full run needs a fresh week, or a shorter run |

That last row matters: **a full 12 h submission run costs 24 h of quota and I have ~20 left this
week.** Plan the submission run for the quota reset, and use the remaining 20 h for configuration
sweeps at 2-3 h each.

---

## 2026-08-06 - Methodology check, and the submission design

### The replay assumption is verified, not assumed
Every allocation frontier in this project is derived from **one deep run per task**, on the claim
that the search is deterministic and monotone in its budget - a run capped at `c` is exactly the
prefix of a run capped at `C > c`. If that were false, every replayed number would be fiction.

`experiments/test_replay.py` tests it directly: run at caps {200, 1000, 5000, 20000} and compare
both the hit ladder and the two chosen attempts against what the deep run predicts. Sampled from
the 84 tasks with a non-empty ladder, since an empty ladder passes trivially.

    checked 30 tasks (27 with a non-empty ladder)  ->  PASS

### Colab handoff
Manu has ~4 h of A100 and 10-15 h of T4. The **decode** budget is replayable offline from the
Kaggle trace, so it needs no extra GPU. The **TTT** budget is not - changing the number of
augmented training samples changes the adapter, which changes every downstream candidate - so it
has to be re-run per setting. That is what the A100 is for.
`colab/arc_ttt_sweep_colab.ipynb` sweeps `n_train_aug` over {2,4,8,16,32} on a size-stratified
sample of 12 eval tasks, decode held fixed at 2 batch groups, self-budgeted and resumable.
T4 is not useful here: it is Turing, so no native bf16, and the 4B model would need a different
quantisation path that would make the numbers incomparable with the Kaggle runs.

Portability fixes this forced: `find_data`/`find_model` now search a configurable root list
instead of hard-coding `/kaggle/input`, and the decoded-candidate directory is a config value.
Same solver file now runs in both places, which is the point - a measurement taken on Colab has
to describe the thing that gets submitted.

### Correction: the TTT knob is 8x coarser than its name
`augment(n=16)` does **not** produce 16 training samples. `ArcDataset.augment` crosses n colour
permutations with transpose and three rotations, so it produces **8n = 128**. Confirmed against
the smoke trace (`n_samples: 128`). Any statement about "16 augmentations" in the paper has to say
128 gradient steps.

Also measured: TTT wall-clock tracks prompt length nearly linearly - 876 tokens -> 96 s,
3857 tokens -> 402 s. So per-task cost is **predictable before running the task**, which makes
shortest-job-first ordering trivially accurate for this system if it is ever needed.

### Decode batches look redundant (n=8, needs the full trace)

| batch | candidates | new grids | novelty | mean s | tasks where a *correct* grid appears first here |
|---|---|---|---|---|---|
| 0 | 23 | 14 | 0.61 | 91 | **3** |
| 1 | 16 | 7 | 0.44 | 71 | 0 |
| 2 | 9 | 3 | 0.33 | 47 | 0 |
| 3 | 12 | 6 | 0.50 | 60 | 0 |

Every correct grid was found in batch 0. Batches 1-3 cost ~180 s per task and produced no new
correct answers - and, worse, credit *fell* from 2.5 to 2.0 because the extra candidates outvoted
a correct one under `score_kgmon`. If this holds at n=120 it is the sharpest result in the
project: **part of the standard compute budget is not merely wasted but actively harmful.**

### Submission design, and why
Two notebooks built (not yet pushed - quota):

| | reference | reallocated |
|---|---|---|
| decode batch groups | 4 | **2** |
| passes | 1 | **3**, pass-major |
| per-task cap | 1200 s | 900 s |
| model, code, total budget | identical | identical |

The reallocation rests on a mechanism, not a hunch: later decode batches sample from the *same*
adapter, so their candidates are correlated with the earlier ones - measured novelty falls from
0.61 to 0.33. A repeat pass re-runs test-time training under a different augmentation seed, so
its candidates are decorrelated, and the decoder already pools by task id and votes over the
union. Spending the freed time on a fresh adapter should therefore buy more independent samples
per second than spending it on more decode from a stale one.

Pass-major ordering matters: every task gets pass 1 before any gets pass 2, so hitting the
deadline drops bonus passes rather than starving tasks. That is successive widening at the system
level, and it is why `CAP_ALPHA` stays 0 here - the proportional controller earns its place when
the queue is oversubscribed, and the measurement says this one is not. It stays in the code as a
safety net if the private test set is much larger than the public one.

**Not yet validated:** the multi-pass code path has never executed. Smoke it (0.6 h, ~1.2 h quota)
before committing 24 h to a full run. Same discipline that turned a 6 h failure into a 20 min one.

### Submission 55305834 scored: **0.00**
The CPU program-search baseline scores exactly zero on the private test set. Predicted - it
solved 0/120 on the public evaluation split - and useful in three ways:
1. The submission machinery is validated end to end: notebook -> scored rerun -> leaderboard.
   Paper-track eligibility is live.
2. It is a clean, citable data point: a 61-primitive compositional program search, given 200,000
   expansions and 40 s per task, scores **0.00** on ARC-AGI-2. Not "low" - zero.
3. It is the uniform-allocation reference the paper is written against.

It is emphatically **not** the submission the paper will link. That will be the NVARC-based run,
where "Accuracy" on the rubric has something to score.

---

## 2026-08-06 - Colab notebook v2: credentials, and a much better experiment

Manu asked for the token baked in. Done, with the obvious guard: the keyed notebook is
`colab/arc_ttt_sweep_colab_KEYED.ipynb`, and `.gitignore` excludes `colab/*KEYED*.ipynb` because
this repository has to be open sourced under MIT-0. The clean build (no credential) is what ships.
`colab/validate_notebook.py` asserts both properties on every build.

### Bugs found and fixed
1. **kagglehub would not have authenticated.** The credential is a `KGAT_` *access token*;
   kagglehub's path is KAGGLE_USERNAME + KAGGLE_KEY, an older and different credential format.
   Verified against `kagglesdk/kaggle_env.py`: the `kaggle` package resolves access tokens from
   `KAGGLE_API_TOKEN` or `~/.kaggle/access_token`. Rewrote all downloads to use the CLI and
   confirmed the exact model path works (`kaggle models instances versions files
   sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1` lists the two 7.3 GB shards).
2. **One model load per job.** `worker()` loads the 7.3 GB checkpoint on every call. At 60 jobs
   that is over an hour of pure loading inside a 3.4 h budget. Now one call per *setting* with the
   whole task list - 5 loads instead of 60.
3. **A single failing task killed the whole worker.** This one matters far beyond Colab: in a
   12 h Kaggle run, one unhandled exception in one task ended that GPU's run and forfeited every
   task still queued. Extracted the per-task body into `solve_one()` and wrapped the call, so a
   failure now costs one task and is recorded in the trace. This was a live bug in every run so
   far, and it would eventually have cost a submission.

### The experiment got better, not just fixed
The original design would have measured a **binary** outcome (was the task solved) on whatever
number of tasks happened to fit. With ~10 tasks that has essentially no statistical power.

Added `ARCB_SCORE_TRUTH`: after test-time training, score the **correct** grid under the adapted
model and log its negative log-likelihood, using the pipeline's existing `calc_scores` under eight
augmentations. That is a *continuous* dose-response outcome - it moves smoothly with the training
budget rather than flipping at a threshold, so a ten-task paired sweep can actually resolve the
curve. It uses labels, so it is a diagnostic and not something a submission could do; the paper
must say so plainly.

### Sizing the sweep from the cost model rather than guessing
Fitted on the Kaggle trace:

    prompt tokens        ~= 0.9467 * len(prompt text)      max resid 102 tokens
    TTT seconds          ~= 0.000809 * tokens * n_samples  max resid 13 s over a 4x size range
    decode seconds       NOT predictable from length (corr -0.44), mean 53 s per batch group

**TTT cost is essentially exactly predictable before the task runs; decode cost is not.** That is
a finding in its own right - a scheduler can plan the training half perfectly and must treat
decode as stochastic.

Using it to size the matrix (3.4 h budget, 110 s per model load):

| settings | decode groups | task pool | tasks that fit |
|---|---|---|---|
| 2,4,8,16,32 | 2 | all | 6 |
| 2,4,8,16,32 | 1 | all | 8 |
| **2,4,8,16,32** | **1** | **shortest 75%** | **11** |
| 2,4,8,16 | 1 | shortest 75% | 19 |

Chose 11 tasks x 5 settings. Dropping 32 would buy 19 tasks, but 16 is the standard setting and
without a point *above* it the sweep cannot answer whether the standard configuration is already
past the knee - which is the question. The matrix is sized to complete, so the comparison stays
paired; a ragged matrix would confound the setting with which tasks happened to finish.

Added `SWEEP_KEYS` as an override: once the 120-task trace identifies tasks sitting near the
decision boundary at the default setting, a second sweep can concentrate there, where changing
the budget can actually flip an outcome.

---

## 2026-08-06 - Colab run failed at `import unsloth`; root cause and fix

The A100 run got as far as the plan (22 tasks x 5 settings, 3.34 h estimate, TTT recalibrated to
0.405 ms per token-sample) and then died importing the solver:

    RuntimeError: Direct module loading failed for UnslothGKDTrainer:
    parameter without a default follows parameter with a default (UnslothGKDTrainer.py, line 714)

**Cause: my dependency pins, specifically `trl<0.12`.** Unsloth code-generates a wrapper around
every TRL trainer at import time (`unsloth/models/llama.py` -> `PatchFastRL` ->
`patch_trl_rl_trainers`). Given a trl whose trainer signatures it does not expect, the generated
source is syntactically invalid and `import unsloth` fails. `trl<0.12` pins a 2024-era trl against
a September 2025 unsloth. I guessed that pin instead of checking; that is the whole bug.

**Ground truth, from the utility kernel the working Kaggle notebooks depend on**
(`sorokin/pip-install-unsloth-flash-patch`, pulled to `refs_env/`):

    pip install unsloth==2025.9.7 unsloth_zoo==2025.9.9 numpy==2.2.6 matplotlib==3.10.6 scikit-learn==1.7.2
    pip install --no-deps <flash_attn-2.8.2+cu128torch2.8-cp311 wheel>
    patch /kaggle/working/unsloth/models/qwen3.py qwen3.patch

Two things I had wrong: **`unsloth_zoo` was not pinned at all** (and the failure came from
`unsloth_zoo/compiler.py`), and **trl and transformers should not be pinned** - the working setup
leaves both to pip.

### Fix
The install cell now installs `unsloth==2025.9.7 unsloth_zoo==2025.9.9` and then *probes* for a
working trl rather than guessing: it tries no-pin, then 0.22.2, 0.21.0, 0.19.1, testing
`import unsloth` after each. Each probe runs in a **subprocess**, because a failed `import unsloth`
leaves half-initialised modules in `sys.modules` and an in-process retry would be testing a
poisoned interpreter. It stops at the first combination that imports and prints the resolved
versions, so whatever works gets recorded rather than rediscovered.

Also fixed: unsloth is now imported in the install cell, before anything pulls in transformers.
The run had warned about this ("Unsloth should be imported before transformers"); harmless for
correctness, but it costs optimisations.

### Known difference from Kaggle, and a guard for it
Colab runs **without** the flash-attention wheel and the `qwen3.py` attention patch - the wheel is
built for cp311 and Colab is on Python 3.12. Consequences:
- **Timings from Colab are not comparable to Kaggle timings.** That is fine for this experiment,
  whose outcome measure is the ground-truth NLL, and the run recalibrates its own speed anyway.
  But no Colab wall-clock number may be quoted alongside a Kaggle one in the paper.
- Small risk that the decode path behaves differently. Added a **sanity gate** after the first
  setting: if zero candidates and zero ground-truth scores came back, the run raises immediately
  instead of spending three more hours producing nothing.

### Standing lesson
Every pin in that install list should trace to something observed, not to a plausible guess. The
Kaggle utility kernel is the reference and `refs_env/` now holds a copy of it.

### Colab attempt 2: past the import, died in `get_peft_model`
The trl probe worked and selected a combination:

    unsloth 2025.9.7 | trl 0.22.2 | transformers 4.55.4 | torch 2.11.0+cu128 | FA2 = False

Then:

    ImportError: Found an incompatible version of torchao.
    Found version 0.10.0, but only versions above 0.16.0 are supported
      peft/import_utils.py:143 is_torchao_available()
      <- peft/tuners/lora/torchao.py:142 dispatch_torchao
      <- get_peft_model

Colab ships **torchao 0.10.0**; the peft that came along wants >0.16.0 and its
`is_torchao_available()` **raises** instead of returning False, so peft's LoRA dispatcher blows up
even though nothing here is quantized. Fixed by uninstalling torchao - the adapters are plain
bf16, so it is dead weight. Upgrading instead would drag in a large wheel pinned against a
different torch.

Three fixes, all aimed at the *class* of problem rather than this instance:
1. **The probe now tests what actually breaks**, not just `import unsloth`: it also calls
   `peft.import_utils.is_torchao_available()`, which is the exact function that raised. The
   earlier probe passed while the environment was still broken, which is the worst kind of check.
2. **Reordered the trl candidates** to try the now-known-good 0.22.2 first.
3. **Circuit breaker in the solver** (`MAX_FAILS`, default 4). Isolating a failure is right for a
   bad task and wrong for a bad environment, where every task fails identically and the loop
   spends the whole budget rediscovering that. Four consecutive failures now stop the worker.
   This applies to the 12 h Kaggle runs too.

Also fixed a bug in my own sanity gate: it opened the results file unconditionally and died with
`FileNotFoundError`, burying the real traceback under a spurious one. It now reports "the solver
never completed a task, the real cause is above".

Environment note for the record: **torch 2.11.0+cu128 on Colab vs torch 2.8 on Kaggle**, and no
flash-attention on Colab. Another reason no Colab wall-clock number may sit beside a Kaggle one.

---

## 2026-08-07 - The two GPU datasets landed. The result changed.

Two independent datasets now in hand:

| dataset | what | n |
|---|---|---|
| `runs/trace_v2/` | Kaggle L4x4, reference configuration, 4 h | 87 tasks served of 120 |
| `runs/colab_ttt/ttt_sweep.jsonl` | Colab A100, paired TTT budget ladder | 21 tasks x 5 settings = 105 runs |

### First: a correction to something I wrote from the 8-task smoke run
I recorded that decode batches 3 and 4 "add nothing and may be actively harmful". **That is
refuted at n=87.** Credit by number of decode batches: 18.5, 23.5, 23.3, 26.3. Batch 4 adds 3.0
credit. Counting where a *correct* grid first appears: batch 0 gives 24, batch 1 gives 8, batch 2
gives 3, batch 3 gives 7 - the later batches contribute 18 of 42. What *is* true is that
efficiency falls monotonically: credit per hour 2.72, 2.69, 2.20, 2.08. Marginal, not worthless.
The n=8 reading was noise, which is exactly why it was logged as a hint rather than a result.

### Where the 12 hours actually go (n=87, reference configuration)

    per-task seconds     mean 630   median 539   p90 1194   max 1356
    TTT                  203 s/task   32% of all time
    decode               426 s/task   68% of all time
    tasks with a correct candidate anywhere   35/87 (40.2%)
    credit at 4 batches                       26.3/87 = 30.3%
    time on tasks that never produce a correct candidate   58.8%

30.3% on the public evaluation split - consistent with the 32.6-33.9 leaderboard cluster, so the
reproduction is faithful and the measurements describe the real system.

The smoke run's 50/50 TTT/decode split and 420 s mean were both wrong; decode dominates at 68%
and the mean is 630 s. Eight tasks were not a sample.

**Queue occupancy, corrected.** 87 tasks in 13,700 s per worker x 4 workers = 630 GPU-s per task.
A 12 h run on 240 test tasks needs 240 x 630 / 4 = 37,800 s = **10.5 h of the 12**. It fits, with
~12% slack - not the ~40% the smoke run implied. The queue is not oversubscribed, but it is much
closer to the edge than I said. 10.3% of tasks hit the 1200 s cap.

### The main result: test-time training does nothing for the tasks it can solve, and
### makes the tasks it cannot solve worse

The paired ladder, with the *continuous* readout (negative log-likelihood of the correct grid
under the adapted model; lower is better):

| aug | samples | TTT s | decode s | total s | train loss | truth NLL | solved |
|---|---|---|---|---|---|---|---|
| 2 | 16 | 11 | 39 | 51 | 0.0377 | 13.07 | 4/21 |
| 4 | 32 | 17 | 44 | 63 | 0.0229 | 13.37 | 3/21 |
| 8 | 64 | 31 | 59 | 92 | 0.0131 | 15.19 | 6/21 |
| 16 | 128 | 57 | 62 | 121 | 0.0086 | 16.10 | 8/21 |
| 32 | 256 | 111 | 64 | 178 | 0.0058 | 18.29 | 5/21 |

Training loss falls monotonically by 6.5x while the likelihood of the correct answer gets
steadily **worse**. That aggregate is misleading though, and splitting it is the actual finding:

| aug | NLL, solvable tasks (n=9) | NLL, hopeless tasks (n=12) |
|---|---|---|
| 2 | 4.94 | 19.17 |
| 4 | 5.48 | 19.29 |
| 8 | 5.52 | 22.45 |
| 16 | **4.84** | 24.54 |
| 32 | 7.57 | 26.32 |

Paired Wilcoxon, cheapest vs standard (aug=2 -> aug=16):

    solvable   mean dNLL  -0.10   p = 1.000   (n=9)   flat
    hopeless   mean dNLL  +5.37   p = 0.012   (n=12)  significantly worse
    all        mean dNLL  +3.03   p = 0.042   (n=21)  driven entirely by the hopeless group

And the per-task argmin: for hopeless tasks, **8 of 12** have their best likelihood at the
*minimum* training budget. For solvable tasks the optimum is scattered (3 at aug=2, 3 at aug=16)
with no consistent location.

So: 57% of tasks are never solved at any budget, they receive the same test-time training as
everything else, and that training makes the model **confidently wrong** on them. This is
overfitting to the demonstrations, measured directly rather than inferred.

### The apparent contradiction, and what it means
Solve counts peak at the standard setting (4, 3, 6, 8, 5) while NLL on solvable tasks is flat.
Both can hold: test-time training sharpens the distribution enough that a *bounded depth-first
search* reaches the correct grid, without making that grid more likely in absolute terms.

> Test-time training on ARC appears to work by concentrating probability mass enough for a
> bounded search to find the answer, not by making the answer more probable.

Stated as a hypothesis, because the solve-count evidence is weak: McNemar against aug=16 is
gains-only from every other setting (4, 5, 3, 3 gained, 0-1 lost) but p = 0.062 to 0.625. The
direction is perfectly consistent; the significance is not there at n=21.

### The screening rule: survives out of sample, but much weaker
In-sample on the sweep, candidate count at the cheapest setting separated solvable from hopeless
almost perfectly. Pre-registering threshold >= 1 and testing it unchanged on the 85-task trace:

| threshold | kept | dropped | solvable lost | hopeless dropped | time freed |
|---|---|---|---|---|---|
| **1** | 70 | 15 | **1** | 14 | 9.6% |
| 2 | 68 | 17 | 2 | 15 | 12.2% |
| 3 | 62 | 23 | 2 | 21 | 16.4% |
| 4 | 56 | 29 | 3 | 26 | 20.7% |

**AUC 0.701**, not the perfect separation seen at n=21. Candidates after one decode batch: 4.8 on
solved tasks, 3.1 on unsolved. The effect is real and survived an honest out-of-sample test, but
it shrank a long way - as predicted when the threshold was fitted by eye on 21 points. Report the
0.701, not the in-sample separation.

### What this does to the paper
The thesis holds and gets sharper, but the mechanism is different from the one the symbolic study
suggested. It is not "spend the budget somewhere better". It is:

> A majority of ARC tasks are insensitive to test-time compute, they consume the same budget as
> every other task, and on those tasks the compute is not merely wasted - it degrades the model.

Two independent measurements agree on the size of it: 58.8% of wall-clock on tasks that never
produce a correct candidate (trace, n=87) and 57% of tasks never solved at any training budget
(sweep, n=21).

### Consequences for the submission configuration
- **Do not raise the TTT budget.** aug=32 is worse on both readouts. The standard 16 is at or
  past the point of diminishing returns.
- **Lowering it is defensible and cheap**: aug=4 costs 63 s against 121 s per task and is
  statistically indistinguishable on solved count (5 gained / 0 lost for 16, p=0.062 - the
  weakest evidence against it, so this needs care rather than assumption).
- **Do not cut decode to 2 groups** as planned. That was based on the refuted n=8 reading;
  batches 3-4 contribute 10 of 42 first-correct grids.
- The early-exit rules all *lose* credit at fixed task count (26.3 -> 24.8 for 18% less time), so
  they only pay if the freed time is redeployed - which is what the multi-pass design is for and
  is still untested.

---

## 2026-08-07 - The overlap between the two machines pays off twice

15 tasks ran the **identical** test-time-training workload (128 samples) on both an A100-40GB and
an L4. That accident of scheduling turned out to be the most informative data in the project.

### 1. The same workload sits on opposite sides of the roofline knee

    A100-40GB   seconds = 49.3 + 0.0055 * prompt_tokens    R2 = 0.591
    L4          seconds = 22.5 + 0.0855 * prompt_tokens    R2 = 0.993

    length sensitivity ratio L4 / A100 = 15.5x

On the **L4**, 94% of the cost is length-dependent and the fit is essentially perfect
(R2 = 0.993): the job is compute/bandwidth-bound, and per-task cost is predictable *before the
task runs*. On the **A100**, 85% of the cost is fixed and length barely matters (R2 = 0.591): the
job is **latency-bound**. NVARC trains at `per_device_train_batch_size=1`, so each of the 128
samples pays full per-step launch and optimiser latency, and on a fast accelerator the tensor
work no longer fills that.

Two consequences worth stating in the paper:
- **Cost predictability is a property of the hardware, not the workload.** A scheduler that plans
  from prompt length works on an L4 and is nearly useless on an A100. Any claim of the form
  "per-task cost is predictable" has to name the accelerator.
- **Batch size 1 leaves a large factor on the table on faster accelerators.** ~49 s of the ~55 s
  A100 training time is overhead. This is a hypothesis with strong supporting evidence, not a
  measured speedup - batching changes the optimisation (128 steps of 1 becomes 16 steps of 8),
  and the sweep says the *amount* of training barely matters for solvable tasks, so it is worth
  testing. Do not claim the speedup until it is measured.

This is the roofline framing from the edge-inference work applied to test-time training, and it
arrived from measurement rather than from wanting it to be true.

### 2. Two-stage allocation, evaluated without running anything new
Those 15 tasks have a measured outcome at a cheap budget (16 samples, 1 decode batch) and at the
full one (128 samples, 4 batches). That is enough to price a policy that probes cheaply and
promotes only the promising. Costs in **L4 seconds** (the machine the competition runs on);
cheap-stage training priced at `trace_ttt / 8`, i.e. proportional to sample count - the
compute-bound assumption, which the R2 = 0.993 fit above justifies *for the L4 specifically*.

| policy | solved | L4 hours | solved/hour | vs reference |
|---|---|---|---|---|
| reference (everything at full budget) | 6 | 2.36 | 2.54 | - |
| **promote if cheap-stage candidates >= 1** | **6** | **1.89** | **3.17** | **+25%** |
| promote if >= 2 | 5 | 1.14 | 4.39 | +73% |
| promote if >= 3 | 5 | 0.87 | 5.73 | +125% |

The `>= 1` rule **loses nothing and frees 20% of the wall clock**. The stricter rules trade one
solve for far more time, which only pays if the freed time has somewhere to go.

**n = 15.** Nowhere near enough to size the effect. What makes it worth a run is that three
independent things now point the same way:
1. mechanism - training measurably *degrades* hopeless tasks (dNLL +5.37, p = 0.012);
2. an out-of-sample signal - candidate count predicts solvability at AUC 0.701 on 85 tasks;
3. this cost accounting - the freed time is large and the lossless threshold is the permissive one.

### Reference-configuration run launched
`arc-budget-reference-configuration`, NVARC verbatim (16 TTT augmentations, 4 decode groups,
1200 s cap, fixed cap, single pass, given order, no diagnostics). 12 h budget.

Quota arithmetic that made this affordable: the **scoring rerun is Kaggle's compute, not the
user's** - only the commit run bills quota. In commit mode the notebook runs the 120-task *eval*
split, which at the measured 630 s/task takes ~5.5 h, not 12. So the cycle costs ~11 h of the
30 h quota rather than 24, leaving room for the improved configuration in the same week.

It also yields a **complete 120-task trace** rather than the partial 87, which is worth having on
its own.

---

## 2026-08-07 - Novelty check. The framing has to narrow.

I should have done this earlier. Adaptive test-time compute allocation is **not** a new idea, and
a judge in this field will know it cold. What the literature already contains:

- **Snell et al. 2024, "Scaling LLM Test-Time Compute Optimally"** - the canonical result.
  Allocates test-time compute as a function of prompt difficulty by binning questions and picking
  the best strategy per bin per FLOP budget; up to 4x less compute than best-of-N. This is the
  direct ancestor of anything I say about difficulty-aware allocation.
- **arXiv 2604.14853**, "Adaptive Test-Time Compute Allocation for Reasoning LLMs via Constrained
  Policy Optimization", and **arXiv 2602.03975**, "Adaptive Test-Time Compute Allocation via
  Learned Heuristics over Categorical Structure" - 2026 work, so the space is actively worked.
- The general observation that "hard inputs that would benefit from more compute are starved at
  the same level as easy inputs, and redistributing compute yields higher aggregate accuracy at
  the same total budget" is **already stated** in this literature.
- On ARC specifically: **all** top LLM transduction approaches use test-time training, and no
  static transduction solution exceeds 11%. And arXiv 2507.15877 reports that *"relative to
  pattern tasks, TTT is less susceptible to overfitting on ARC-AGI"*.

**So "allocate compute by difficulty" is not the contribution and must not be presented as one.**

What survives as genuinely new, stated narrowly:

1. **The compute is gradient-based, and that changes the sign.** The allocation literature scales
   *sampling* and *reasoning tokens*; you cannot overfit by sampling more. Here the budget buys
   gradient steps on the task's own demonstrations, and the measurement is that on tasks the
   system never solves, more training makes the correct answer **less** likely - monotonically
   over a 16x budget range, dNLL +5.37, p = 0.012. That is a qualitatively different failure mode
   from "compute wasted on easy questions", and it runs against the published claim that TTT is
   relatively overfitting-resistant on ARC. Note carefully: my result is subpopulation-specific
   (never-solved tasks) and system-specific (NVARC / Qwen3-4B), so it *refines* that claim rather
   than refuting it. Say exactly that.
2. **The budget is a shared wall-clock deadline over a task set, not a per-question FLOP cap.**
   That is what creates the per-task cap as a free parameter, the queue-tail starvation, and the
   asymmetric loss around r* = 1. The published work optimises a per-question budget; nobody
   appears to have treated the competition's own 12 h constraint as the object of study.
3. **Cost predictability is a property of the accelerator, not the workload.** Same job,
   R2 = 0.993 linear in prompt length on an L4 and R2 = 0.591 with 85% fixed cost on an A100 -
   a 15.5x difference in length sensitivity. Any scheduler that plans from prompt length works on
   one and not the other. I have not seen this stated anywhere in the test-time-compute
   literature.
4. **A negative result with a mechanism.** The same screening approach *fails* on a symbolic
   solver, and the reason is structural: its only evidence of progress is a demonstration-consistent
   program, which is success itself, so it can never warn early. A neural system emits graded
   evidence before it is correct. That contrast is what makes the two-system design earn its place.
5. Measured end to end on a real competition system with a leaderboard number attached, rather
   than on a held-out benchmark split.

**Framing to write to:** not "adaptive allocation helps" (known, and Snell owns it) but "what
adaptive allocation looks like when the budget is a shared deadline and the compute is gradient
descent - including where it fails and why". Cite Snell in the opening, not the related work.

---

## 2026-08-07 - The cleanest statement of the whole thesis

Sorting the 87 traced tasks into cost quartiles:

| quartile | mean seconds | solved | share of total wall clock |
|---|---|---|---|
| Q1 (cheapest) | 263 | **9**/22 | 11% |
| Q2 | 429 | **8**/21 | 16% |
| Q3 | 687 | **9**/22 | 28% |
| Q4 (most expensive) | 1130 | **9**/22 | 45% |

**The most expensive quarter of tasks consumes 45% of the budget and solves exactly as many as
the cheapest quarter, which consumes 11%.** Nine, eight, nine, nine. No statistics needed.

Cost is not a predictor of success at all:

| signal | AUC for "produces a correct candidate" |
|---|---|
| total seconds | 0.525 |
| decode seconds | 0.534 |
| TTT seconds | 0.454 |
| prompt tokens | 0.449 |
| **candidates after one decode batch** | **0.701** |

Everything about how expensive a task is carries essentially no information about whether it will
be solved. The only thing that does is the system's own cheap early output.

### The system cannot tell when it has already won
For the 35 tasks that produce a correct candidate, replaying when that candidate first appeared:

    time to first correct candidate   mean 355 s
    total runtime of those tasks      mean 645 s

**45% of the time spent on solved tasks is spent after the answer has already been found.** The
correct grid is sitting in the candidate set while the system keeps decoding, because selection
happens only at the end.

State this carefully: that 45% is an **oracle** bound, not an achievable saving. "The answer has
been found" is not the same as "we know the answer is right", and the earlier early-exit rules
that tried to act on confidence all *lost* credit (26.3 -> 25.3). It bounds what a perfect
stopping rule could recover, which is worth knowing precisely because it is large.

### Accuracy vs a uniform wall-clock cap, replayed exactly from the trace

| cap | tasks fully served | solves kept | total time | vs uncapped |
|---|---|---|---|---|
| 1200 s (the deployed value) | 78/87 | 35/35 | 15.03 h | 99% |
| **1000 s** | 69/87 | **35/35** | 14.36 h | **94%** |
| 800 s | 61/87 | 32/35 | 13.12 h | 86% |
| 600 s | 48/87 | 28/35 | 11.40 h | 75% |
| 400 s | 31/87 | 25/35 | 8.78 h | 58% |
| 300 s | 14/87 | 23/35 | 6.98 h | 46% |

A 1000 s cap is free: every solve survives and 6% of the clock comes back. Below that the curve
bends - 600 s costs 7 of 35 solves for 25% of the time.

Note what this does **not** show. On a queue that is not oversubscribed, freed time has nowhere
to go, so capping alone is worth little. The value of freeing time is entirely conditional on
having something to spend it on - which is what the staged allocator and repeat passes are for.
That conditionality has to be stated in the paper; a cap sweep on its own would be a misleading
result.

### Figures rebuilt around the LLM findings
- `paper/figures/fig1_cover_overfit.png` - **new cover.** Training loss falls 6.5x while the
  likelihood of the correct grid rises, split by solvable vs never-solved. The whole effect lives
  in the tasks the system cannot solve.
- `fig3_roofline.png` - the same job compute-bound on an L4 and latency-bound on an A100.
- `fig4_where_time_goes.png` - per-task stacked TTT/decode for all 87 tasks with solves marked,
  plus the 59% share. The solve markers are visibly scattered across the whole cost range, which
  is the quartile result made visual.
- The old symbolic cap-ratio figure (`fig1_cap_ratio.png`) demotes to a supporting figure. It is
  still a good result, but it is no longer what the paper is about.

---

## 2026-08-07 - Tightening the overfitting claim, and a better screen

I nearly wrote "the model overfits the demonstrations" without checking which comparison I meant.
Two distinct things were being conflated, and separating them makes the claim stronger, not weaker.

**Longitudinal, within the never-solved group (n=12), 16 -> 128 training samples:**

    train loss   -0.0551   p = 0.000   falls
    truth NLL    +5.37     p = 0.012   rises

Both directions significant on the same tasks. That is the overfitting signature, unambiguously.

**Control, within the solved group (n=9), same comparison:**

    train loss   -0.0306   p = 0.004   falls just as much
    truth NLL    -0.10     p = 1.000   does not move

So the training is equally effective at reducing demonstration loss in both groups. Only in the
group it cannot solve does the held-out answer get worse. That is a much sharper statement than
"more compute is wasted".

**Cross-sectional, and sample-dependent - handle with care.** At the standard budget the sweep's
21 tasks show essentially identical training loss between groups (0.0086 solved vs 0.0083 unsolved,
ratio 0.97). The 87-task trace shows a real gap (0.0085 vs 0.0193). The sweep drew from the
*shortest 75%* of evaluation tasks, so it under-represents the large hard ones. **Report the trace
figure for anything cross-sectional and say the sweep subsample is size-biased.** Not doing so
would be an easy way to be wrong in public.

### A cheaper and better screen
Training loss is available *before any decoding*, so if it carries signal it is the cheapest
possible screen. On the 87-task trace:

| signal | AUC |
|---|---|
| candidates after one decode batch | 0.701 |
| final training loss (inverted) | 0.619 |
| **candidates, minus normalised log training loss** | **0.735** |

Combining them beats either. Modest - 0.701 -> 0.735 - but free, since both quantities are already
computed. Worth a v2 configuration; **not** changing the running smoke test to chase it, because
the current staged run is the one that pairs with the reference and churning the config mid-flight
would leave nothing comparable.

A pure pre-decode screen on training loss alone (AUC 0.619) would save more - it skips decoding
entirely, which is 68% of task time rather than 75% of the decode portion - but 0.619 is weak
enough that it would cost real solves. Noted as future work, not acted on.

---

## 2026-08-07 - Staged smoke: the code works, and two things it taught me

10 tasks, staged allocation, on Kaggle L4x4. The mechanism does what it was designed to do:
promoted tasks reach **128 samples across 2 chunks** (16 + 112), so the incremental training
genuinely costs the same total as a single-shot run. 4 promoted, 6 screened out.

### Controlled comparison, same 10 tasks, same hardware, from the reference trace

    wall clock          110.6 min -> 48.5 min   (-56%)
    correct candidates  4 -> 2
    solves per hour     2.17 -> 2.47            (+14%)
    time on screened-out tasks   73.3 min -> 6.7 min

Two solves lost, and they have **different causes**, which is why the per-task table matters:
- `1ae2feb7` was **screened out** and the reference solved it. A genuine screening failure.
- `142ca369` was **promoted**, ran the full budget, and still missed. That cannot be screening.

### Confound found in my own design, and fixed
`142ca369` differed because the staged path trained on 16 samples from seed 1 plus 112 from
seed 7, while the reference used 128 from seed 1. **Same sample count, different samples.** So
"identical total training, only the timing differs" was not literally true, and any outcome
difference was partly attributable to the training data rather than the schedule.

Fixed: the full augmented training set is now generated **once** and the stages consume slices of
it in order. A staged run now trains on exactly the same samples in exactly the same order as an
unstaged one; it just pauses in the middle to look. That makes the comparison clean.

### The counterintuitive finding: the cheap probe is the BETTER screen
I expected a probe at 1/8 of the training budget to be a weak version of the full-training screen.
On the sweep's 21 paired tasks it is the opposite:

| probe budget | samples | TTT paid | AUC | kept at thr>=1 | solvable lost |
|---|---|---|---|---|---|
| **aug=2** | **16** | **12%** | **0.977** | 13/21 | **0** |
| aug=4 | 32 | 25% | 0.963 | 15/21 | 0 |
| aug=8 | 64 | 50% | 0.778 | 16/21 | 0 |
| aug=16 | 128 | 100% | 0.773 | 20/21 | 0 |
| aug=32 | 256 | 200% | 0.676 | 19/21 | 0 |

**AUC falls monotonically as the probe gets more training.** And the mechanism is the same one
behind the overfitting result: with little training the model only emits candidates for tasks it
has some grip on; with more training it confidently emits candidates for everything, including
tasks it will get wrong. The evidence gets *less* diagnostic as the model gets more certain.

That is a genuinely counterintuitive and useful claim - the cheapest screen is also the most
accurate one - and it falls straight out of the overfitting mechanism rather than being a separate
observation.

### Two samples disagree, and the disagreement is unresolved
- Sweep (n=21, drawn from the shortest 75% of eval tasks): probe at 16 samples loses **0** of 8
  tasks the standard budget solves.
- Smoke (n=10, first 10 by key order): the same probe loses **1** of 4.

Both n are far too small, and they are differently biased samples. **Do not report either as the
recall.** The decisive test is the staged configuration over all 120 evaluation tasks against the
reference run over the same 120 - which is exactly the pair now in flight and queued. Until then
the screening recall is an open number.

---

## 2026-08-07 - Auditing my own statistics. Found a bug.

Every claim in the paper rests on numbers produced by three functions I wrote by hand - `auc`,
`wilcoxon`, `mcnemar` - to avoid a scipy dependency in the analysis path. scipy and scikit-learn
are installed locally even though the analysis does not import them, so there was no excuse for
not checking. `experiments/test_stats.py` now does, on 300 randomised cases each.

**Result: the Wilcoxon implementation was wrong.** It disagreed with scipy's exact test by up to
**0.19 in p**, on **273 of 273** disagreeing cases - every one of which contained tied absolute
differences. The cause was assigning ranks 1..n by sort order instead of averaging the ranks of
tied magnitudes.

Averaging the tied ranks fixed the statistic but not the exact-null lookup (the tail index is
computed from a now-fractional rank sum against an integer distribution). At that point
reimplementing a well-specified test stopped being worth the risk. `wilcoxon` and `mcnemar` now
call scipy directly. `auc` was already exact to 1.1e-16 against `sklearn.roc_auc_score` including
ties, so it stays.

    AUC vs sklearn                max |diff| = 1.1e-16
    Wilcoxon vs scipy exact       max |diff| = 0.0
    McNemar vs scipy exact        max |diff| = 0.0

**The reported numbers did not change.** Recomputed with scipy:

    never solved  n=12   dNLL +5.37   p = 0.0122   | train loss -0.0551  p = 0.0005
    solved        n=9    dNLL -0.10   p = 1.0000   | train loss -0.0306  p = 0.0039

The arrays behind the headline claims happen to contain no tied differences - continuous NLL
values rarely tie - so the bug never touched them. That is luck, not diligence. It would have
touched the McNemar-style comparisons and any future analysis with discrete outcomes.

Lesson worth keeping: the reason to test statistical code is not that the current numbers look
wrong, it is that there is no way to tell by looking.

---

## 2026-08-07 - `check.py`: run everything, verify the claims still come out

Added a single command that runs every analysis script against the committed artifacts and then
greps the output for the specific numbers the writeup quotes. The ARC Prize rules require the
submission to be open sourced and reproducible; a repository whose scripts no longer run, or whose
scripts no longer produce the numbers in the paper, is an avoidable Completeness failure.

**It found a real gap on its first run.** The claim `p = 0.012` - the single most important number
in the paper - was **MISSING** from every committed script's output. It had been computed in a
throwaway shell snippet during analysis and never written into `experiments/sweep.py`. The paper
would have quoted a p-value that nobody could regenerate from the repository.

Fixed by adding two sections to `experiments/sweep.py`:
- `split_by_solvability()` - the main result, with the paired change in training loss and in
  answer likelihood for each group and their p-values.
- `probe_strength()` - the probe-quality-vs-probe-cost table, which was also only ever in a
  throwaway script.

Also fixed a display bug in the latter: it expressed probe cost as a fraction of the *largest*
setting swept (256 samples) rather than of the standard budget (128), understating every figure by
half. Nobody would have caught that from the numbers alone.

Current state:

    stats agree with scipy/sklearn    ok
    TTT sweep + out-of-sample screen  ok
    GPU trace                         ok
    roofline + two-stage              ok
    figures                           ok

    p = 0.012 on never-solved tasks                      ok
    AUC 0.701 out of sample                              ok
    58.8% of time on tasks that never solve              ok
    L4 fit R2 = 0.993                                    ok

Two bugs in two hours, both found by tests rather than by reading: a Wilcoxon that was wrong
whenever magnitudes tied, and a headline number with no committed provenance. Neither was
detectable by looking at the output, which is the whole argument for writing the checks.

---

## 2026-08-07 - Reproducibility artifacts for the writeup

The Paper Track requires an attached public notebook. A notebook containing only the solver shows
what was run but proves nothing about the numbers, so there are now two.

**Dataset `manunicholasjacob/arc-budget-artifacts`** (private until submission, CC0): the
reference trace (87 tasks, per-batch candidate logs), the 21x5 training-budget ladder with
ground-truth likelihoods, the staged smoke run, both symbolic profiles, and every analysis
script. 2.2 MB.

**Notebook `manunicholasjacob/arc-budget-analysis`** (private until submission): regenerates every
figure and every quoted statistic from that dataset. CPU only, about a minute, no competition data
and no GPU quota. This is the artifact a reader can actually check - the GPU runs behind it cost
hours nobody is going to spend re-running.

Kaggle CLI gotcha worth recording: `datasets create --dir-mode zip` **fails on any bare file at
the dataset root**. It builds a temp path that embeds the source directory and never creates the
parent, so the upload dies after the directories have already gone up. Directories zip and upload
fine. Fix: put everything in subdirectories - `docs/README.md`, `docs/LICENSE.txt`. Absolute vs
relative `-p` makes no difference; the path is mangled either way.

`check.py` and the two test scripts are now documented at the top of the README, above the
reproduction instructions, because "does it still work" should be the first thing a reader can
answer.

### The companion notebook works end to end
`manunicholasjacob/arc-budget-analysis` (v4) now runs clean on Kaggle CPU from the artifacts
dataset alone: statistics check passes, all three figures regenerate, and every quoted number
comes out - `p = 0.0122`, `AUC 0.701`, `58.8%`, `R2 = 0.993`.

Three failures to get there, each worth recording:
1. **Dataset not ready.** Pushed the notebook seconds after `datasets create` returned; Kaggle was
   still building it. The bare `assert os.path.isdir(...)` said only "attach the dataset", which
   was actively misleading - it *was* attached.
2. **Broken string literals.** The heredoc used to patch the builder mangled `\n` inside Python
   string literals into real newlines, and version 2 shipped syntactically invalid cells. Added an
   `ast.parse` check over every cell to the build step; it catches this class instantly. Lesson:
   stop patching Python source through shell heredocs, use the editor.
3. **Wrong mount path.** Kaggle nests attached datasets under
   `/kaggle/input/datasets/<owner>/<slug>`, the same way it nests competitions, so a flat glob on
   the slug finds nothing. The improved error message printed
   `Currently mounted under /kaggle/input: ['datasets']` and the fix was immediate.

That second attempt is the one worth generalising: the diagnostic I added after failure 1 is what
made failure 3 take one iteration instead of several. An error message that prints what it *did*
find is worth more than one that restates what it wanted.

---

## 2026-08-08 - A second, independent loss channel: selection throws away answers it already has

Chasing why credit fell between decode batches 2 and 3 (23.5 -> 23.3) turned up something bigger
than the anomaly itself.

### The voting rule discards correct answers it already found

    credit as scored (kgmon vote, 2 attempts)   26.33 / 87  = 30.27%
    credit if selection were perfect            31.83 / 87  = 36.59%
    gap left by SELECTION alone                  5.50       = 6.32 points, +21% relative

**Six percentage points, at zero additional compute.** The candidates are already generated,
already re-scored under eight augmentations, already in memory. On 6 of the 35 tasks where the
system produced a correct grid (17%), the vote picked something else.

Verified my `select_at` reimplementation against `arc_decoder.getter_kgmon` line by line -
`len(guesses) - mean(mean(score_aug))`, top 2 - so this is the deployed rule, not a strawman.

### And the misses are not near-misses
When the vote misses, where the correct grid sat in its own ranking:

    3dc255db  6 of 10        20270e3b  4 of 11        78332cb0  5 of 13
    a395ee82  4 of 10        58490d8a  7 of 11        78332cb0  1 of 12
    142ca369  4 of 9         8f215267  7 of 11

Only **1 of 8** was in the top 3. So this is not "the beam was one wider than allowed" - the
augmentation-consensus score genuinely *misranks* correct answers to 4th-7th of ~10. A third
attempt would not fix it, and the competition allows two anyway. The fix has to be a better
scorer, not a wider one.

### The selection rule is also not monotone in evidence
Adding a decode batch changed credit downward on 2 tasks (and upward on 14):

    142ca369  batches 2->3:  0.50 -> 0.00
    78332cb0  batches 2->3:  1.00 -> 0.50

More evidence made the answer worse. Rare - 2 of 87 - but it means the marginal decode batch has
genuinely negative expected value on some tasks, and it explains the dip in the batch ladder that
started this.

### What it does to the paper
There are now **two independent loss channels**, and they compose into a much better story than
either alone:

1. **Allocation** - 59% of the wall clock goes to tasks that never produce a correct candidate,
   and on those tasks the training actively degrades the model (p = 0.012).
2. **Selection** - of the answers it does find, 17% are then discarded by the vote, worth 6.3
   points and a 21% relative gain for free.

Put together: the system spends twelve hours generating candidates, wastes most of that time on
tasks that cannot produce one, and then throws away a fifth of the correct ones it did produce.
Neither channel needs a better model to fix.

This is the strongest "Progress" material in the project - it tells anyone chasing 85% exactly
where several free points are sitting - and it arrived from following an anomaly rather than from
looking for it.

---

## 2026-08-08 - The staged run landed. By my own pre-registered criterion it is a NEGATIVE RESULT.

`paper/PREREGISTRATION.md` was written before either run finished and said:

> Screening loses more than 20% of solvable tasks -> the AUC-0.70 signal is too weak to act on,
> the staged policy is a negative result, and the paper says so.

**It lost 26%.** Reporting it as a negative result.

### The paired comparison, 87 tasks measured under both configurations

    reference   35 solves   15.21 h   630 s/task   2.30 solves/hour
    staged      28 solves    7.99 h   331 s/task   3.50 solves/hour
    delta       -7 solves   -47%      -299 s       +52%

    screened out 45/87 (52%), of which 80% were tasks the reference also missed
    solvable tasks lost to screening: 9 of 35 = 26%
    paired wall-clock change  -299 s/task  Wilcoxon p = 0.0000
    solve changes             4 gained, 11 lost   exact p = 0.1185

So: a large, unambiguous efficiency win and a net accuracy loss. On a queue with slack, that
trade is simply bad - which is exactly what the pre-registration predicted the *direction* of,
though it underestimated the size of the loss.

### Predictions scored against outcomes

| prediction | outcome | |
|---|---|---|
| tasks screened out 35-55% | **52%** | correct |
| wall clock -30% to -50% | **-47%** | correct |
| solvable lost 0-15% | **26%** | **wrong, and it is the one that matters** |
| solves/hour +10% to +60% | **+52%** | correct |
| staged at or slightly below reference | **7 solves below** | correct in direction |

### Probe recall, finally measured properly

    sweep  (n=21)   100%   <- small-sample artifact
    smoke  (n=10)    75%
    paired (n=87)    74%   <- the real number

The lab notebook already said "two samples disagree, do not report either as the recall". Good
that it did; the sweep's flattering 100% would have been embarrassing in print.

**And threshold tuning cannot fix it.** All 9 lost tasks produced **zero** candidates in the
probe, so no threshold on this signal recovers them. The only lever is a *larger* probe, i.e.
more training before the screening decision - which directly trades away the saving.

### Two things that are not what they look like
- The 4 tasks staged solved and the reference did not were **not** outvoted by the reference;
  it never produced a correct candidate for any of them. The explanation is that staged decodes
  batch 0 from a 16-sample adapter and the rest from a 128-sample one, so it samples from **two
  different model states**. Staging buys candidate diversity as a side effect. That is worth
  noting, not overselling: 4 tasks.
- Staging overhead on promoted tasks is **nil** at scale (7.28 h -> 7.27 h). The +12% seen on the
  10-task smoke was noise. Good: the incremental-training design does what it claimed.

### The real lesson, and the fix
Both configurations have enormous slack on this split: staged finished all 120 tasks in **2.9 h
of a 12 h budget**, the reference needs about 5.25 h. Freed time with nowhere to go is worth
nothing, which is precisely why the policy loses.

Extrapolating to the private split's 240 tasks:

    reference   10.5 h of 12   -> a second pass is impossible
    staged       5.7 h of 12   -> a second pass fits

**That reframes the contribution.** The point of screening is not that it beats the reference
head to head - measured, it does not. The point is that it makes a *second full pass affordable
inside the same deadline*, which the reference cannot afford at all. And a second pass attacks
the 26% recall failure directly: a task screened out in pass 1 is re-probed in pass 2 under a
different augmentation seed, so per-pass recall of 74% compounds to ~93% over two passes.

Next configuration: staged + 2 passes. That is the one that should beat the reference, and it is
a genuinely different claim from the one just refuted - so it needs its own pre-registration
before it runs, not after.

### Why the sweep said 100% recall and the real answer is 74% - tested, not guessed
Obvious hypothesis: the sweep drew from the **shortest 75%** of the split, so if the probe fails
on large tasks the sweep would hide exactly that.

**Refuted.**

    solvable tasks the probe kept (n=26): median 1622 prompt tokens
    solvable tasks the probe lost (n=9):  median 1710 prompt tokens
    Mann-Whitney (lost larger): p = 0.3052
    prompt length predicting screened-out, all 87 tasks: AUC 0.493

Length carries no signal at all. I had already written "a size-scaled probe is the targeted fix"
into the analysis output before running the test; it was wrong, and the only reason it is not in
the paper is that the test came before the writing.

So the sweep's 100% was **ordinary small-sample optimism**: 9 solvable tasks that happened to be
probe-detectable, not a systematic bias I can correct for. 74% at n=35 is the number.

This weakens pre-registration 2's compounding argument, and the pre-registration already says so:
the 9 lost tasks produced *exactly zero* candidates, and in the sweep solvable tasks typically
produce 3-9, so a zero looks like an unusual event rather than a coin flip that a second seed
would re-roll. Whether it re-rolls is the thing the next run tests, and my stated prior is that
it mostly does not.

### Configuration built, not yet pushed
`submission_staged_multi`: staged screening, 3 passes enqueued pass-major, `ARCB_LIMIT=60` on the
commit run only. Quota is at 14:17 of 30 with the reference still running, and this costs ~11 h,
so it waits for the reset rather than competing with a run in flight.

New in `starter_traced.py`: the task limit now applies **only when not in rerun mode**. Kaggle
scores a submission by re-executing the notebook against the hidden test set, and a limit leaking
into that would silently truncate the submission itself. Worth stating loudly because it is the
kind of optimisation that saves quota and costs the competition if it is wrong.

---

## 2026-08-08 - A confound in the staged design that I had explicitly claimed was absent

I explained the 4 tasks staged solved and the reference missed as candidate diversity: staged
decodes batch 0 from a 16-sample adapter and the rest from a 128-sample one, so it samples two
model states. **Tested it. Wrong.**

    of 35 staged tasks with a correct candidate:
      found ONLY by the 16-sample probe adapter :  0
      found by both adapters                    : 20
      found only after full training            : 15

The under-trained adapter never finds anything the trained one misses. Zero out of thirty-five.
So the diversity story is dead, and the 4 gains need another explanation.

### The real explanation, and it is a flaw in my experiment
`run_ttt` is called twice for a promoted task, and **each call constructs a fresh
`UnslothTrainer`**. That means:
- the AdamW moment estimates are reset at the stage boundary;
- the cosine learning-rate schedule **restarts**, so a promoted task runs two decaying schedules
  (16 steps, then 112) where the reference runs one (128).

I wrote in this notebook that a staged run "trains on exactly the same samples in exactly the same
order - it just pauses in the middle to look". The samples and order are identical; **the
optimisation is not**. That claim was wrong and it is the second time I have had to retract a
version of it.

### What it costs the paper
The staged-versus-reference comparison is confounded: the measured difference is *schedule change
plus optimiser restart*, and nothing in the data separates them. So:
- The negative result **stands** - staged loses 7 solves and halves the wall clock, and that is
  what the configuration does regardless of mechanism.
- The *attribution* does not. I cannot claim the loss is caused by screening rather than by
  restarting the optimiser twice per promoted task.
- The paper must say this. "Same model, same code, same total training samples in the same order,
  only the schedule differs" has to become "...with the optimiser and learning-rate schedule
  restarting at the stage boundary, which is a second difference and is not separable here."

### The clean version, for next week
Set `lr_scheduler_type="constant"` and `warmup_ratio=0` in **both** configurations. That removes
the schedule restart; the residual Adam-moment reset after 16 steps is small. Both runs then
deviate from NVARC's published cosine schedule in the same way, so they stay comparable to each
other even though neither is bit-identical to the original.

Cost: re-running both, ~22 h of quota. Worth it - the whole point of the paired design was a clean
attribution, and right now it does not have one.

### Also worth recording
15 of 35 correct candidates appear only *after* full training. So the full training budget is not
useless: it is doing real work on nearly half the tasks it succeeds on. That sits comfortably
beside the main finding - training helps where the task is learnable and hurts where it is not -
but it is a useful corrective to reading "most compute buys nothing" as "training does nothing".

---

## 2026-08-08 - Deep symbolic search: still zero, at 23x the budget

The "0 of 120" claim was previously measured at 60,000 expansions and depth 3 - thin enough that a
reviewer could reasonably say the searcher was simply not tried hard enough. Re-ran it at **depth
4, a 2,000,000-expansion cap and 600 s per task**.

|  | evaluation, shallow | evaluation, deep | training, shallow |
|---|---|---|---|
| cap / depth | 60k / 3 | **2M / 4** | 60k / 3 |
| expansions used, median | 28,986 | **693,658** | 34,660 |
| distinct states explored, median | 8,075 | **178,520** | 9,238 |
| total effort | 3.5M expansions | **82.6M expansions, 14.6 CPU-hours** | 35.2M |
| best demonstration agreement, max | 0.987 | 0.988 | 1.000 |
| tasks with a demonstration-consistent program | **0** | **0** | 84 / 1000 |

**23.3x the compute, and it found exactly as much: nothing.** The best any evaluation task ever
reaches is 98.8% cell agreement with its demonstrations, and **not one task reaches 0.99**. On the
training split the same searcher reaches 1.000 on 84 tasks.

### An overclaim I nearly made
86 of the 120 deep runs report `stopped = "space"`, which reads as "exhausted the reachable state
space at depth 4" - a far stronger statement. It is wrong. `search()` stops queueing new states
once `states_seen` passes `max_states = 60,000`, so the frontier drains rather than the space
being covered, and **118 of 120 tasks exceeded that cap** (median 178,520 states seen). The
correct claim is about effort expended, not completeness, and the draft says effort.

Worth noting how close this came to print: "exhaustive to depth 4" was the phrase I had in mind
before checking what `stopped` actually means in my own code.

### What it is worth to the paper
One sentence, and a well-supported one: a 61-primitive compositional search given 82.6M
expansions and 14.6 CPU-hours solves **zero** ARC-AGI-2 evaluation tasks while solving 8.4% of
the training split. That is a clean, quantitative measure of how far the evaluation split has
moved beyond the program-search regime, and it is the strongest version of that claim I can make
without a fundamentally better DSL.

It also sharpens the contrast the symbolic solver exists for: this is a system whose only evidence
of progress is a demonstration-consistent program, it never gets one, and therefore no amount of
screening could ever have helped it - which is exactly why screening works on the neural system
and cannot work here.

---

## 2026-08-08 - Both full runs landed. Definitive numbers, and several moved.

`reference_full` (120 tasks, 44 with a correct candidate, 619 s/task, 5.17 h) and `staged_full`
(120 tasks, 341 s/task, 2.93 h). The 87-task partial trace is now superseded for everything.

### The pre-registered comparison, full split

    reference   44 solves   20.63 GPU-h   619 s/task   2.13 solves/hour
    staged      35 solves   11.37 GPU-h   341 s/task   3.08 solves/hour
    delta       -9          -45%          -278 s       +44%

    screened out 58/120 (48%), of which 83% the reference also missed
    solvable tasks lost to screening: 10/44 = 23%   (threshold fixed in advance: 20%)
    solve changes: 3 gained, 12 lost   exact p = 0.0352

The negative result is now **statistically significant**, not merely directional. The
pre-registration's prediction band was right on screened fraction (35-55% vs 48%) and wall clock
(-30% to -50% vs -45%), and wrong on the one that mattered (0-15% lost vs 23%).

Staging overhead on promoted tasks is **+2%** at n=62 - small, real, and worth quoting honestly
rather than the "nil" the 87-task subset suggested.

### Numbers that changed from the 87-task partial

| | 87 tasks | **120 tasks** |
|---|---|---|
| credit as scored | 30.27% | **25.42%** |
| time on tasks that never solve | 58.8% | **62.6%** |
| selection gap | 6.32 pts (+21%) | **7.08 pts (+28%)** |
| decode batch ladder | 18.5, 23.5, 23.3, 26.3 | **22.0, 26.3, 31.0, 30.5** |

The 33 tasks the 4 h trace never reached are harder than average, which is unsurprising - they
were the tail of a FIFO queue that ran out of time. Every headline should use the 120-task figure.

**The fourth decode batch is now clearly net negative**: 31.0 -> 30.5 credit for an extra 77 s per
task. On the 87-task subset this looked like noise; at n=120 the last quarter of the decode budget
costs time and loses accuracy.

### A reporting bug in my own analysis, caught by an impossible number
The misrank list contained entries at **rank 1** - the correct grid ranked first and supposedly
still missed. Impossible, and the cause was that I recorded a rank for *every* test output of any
task that lost credit, including outputs the vote had selected correctly. A two-output task that
gets one right and one wrong was contributing a spurious "miss at rank 1".

Corrected, and the conclusion changes materially:

    ranks where the vote actually missed: 3, 3, 3, 3/15, 4, 4, 5, 5, 6, 7
    4 of 10 sit at rank 3 - one place outside the two attempts allowed
    6 of 10 rank 4th or worse - only a better scorer helps those

My earlier phrasing ("a wider beam does not fix this") was too strong: for 40% of the misses a
third guess would suffice, and the competition simply does not allow one. The remaining 60% need
a better scoring function. Both halves are worth saying; neither alone is accurate.

### What stands
The selection channel is now the largest single free gain in the system: **7.08 points, a 28%
relative improvement, from candidates already generated and already scored.** That is bigger than
anything the allocation work found, and it needs no extra compute at all.

---

## 2026-08-08 - Repointing everything at the 120-task trace, and a headline that did not survive

All defaults now use `runs/reference_full/trace_all.json`. Two claims moved, and one of them was
about to go into the paper as a counterintuitive highlight.

### "The cheaper probe is the better screen" - half right, and the wrong half was the headline
The sweep (n=21, drawn from the shortest 75%) showed AUC falling monotonically as the probe got
more training: 0.977 at 16 samples down to 0.676 at 256. I wrote that up as a mechanism - evidence
gets less diagnostic as the model gets more certain - and it was going in the paper.

At n=120, comparing the two screens on the *same* tasks with the *same* ground truth:

    screen                    AUC     emits zero    zeros among the 44 solvable
    128 samples (full)       0.648        20                    2
    16 samples (probe)       0.764        58                   10

The cheap probe still **ranks** better. It **filters** far worse, because it emits nothing at all
on 10 of 44 solvable tasks against 2 of 44 for the full screen. And restricted to tasks where the
probe does produce something, its count is much more informative (AUC 0.717 vs 0.443).

So the honest statement is: **the cheap signal is sharper where it exists; its problem is absence
of evidence, not miscalibration.** That is precisely why no threshold repairs it - all 10 lost
tasks sit at zero - and why only more training before the decision can.

That is a better result than the one I was going to publish, and it is nearly the opposite of it.
The sweep's monotone-AUC table stays in the repository with a caution attached rather than being
deleted, because the disagreement between the two samples is itself informative.

### Other numbers that moved with the full trace
- screening AUC out of sample: 0.701 (n=87) -> **0.648** (n=120)
- roofline: L4 R2 0.993 -> **0.994**, A100 0.591 -> **0.559**, ratio 15.5x -> **17.1x**, now on 21
  shared tasks rather than 15
- `check.py` claims updated to the n=120 values; all seven pass.

### Submission
`55343440` - the reference configuration, submitted to the leaderboard. Only **1 submission per
day** on this competition, so the staged configuration goes tomorrow. Reference first because it
is the paper's baseline and the likely higher scorer.

### Tally of claims corrected by testing, this session
1. Wilcoxon disagreed with scipy on every tied case.
2. A headline p-value with no committed provenance.
3. Probe-cost column understating by half.
4. "Identical training, only timing differs" - the optimiser and LR schedule restart too.
5. "The probe fails on large tasks" - refuted, AUC 0.493.
6. "Staging buys candidate diversity" - refuted, 0 of 35.
7. "Exhaustive to depth 4" - the frontier drains at 60k states, 118/120 exceeded it.
8. Misrank list containing rank-1 entries, which are impossible.
9. "The cheaper probe is the better screen" - ranks better, filters much worse.

Nine. Not one was visible by reading the output.

---

## 2026-08-08 - The reference configuration scored: **29.72**

Submission `55343440`, public leaderboard, hidden test split. The pre-registration predicted
**28-34%**; it landed at 29.72.

### It is below the public NVARC cluster, and I should say why rather than hope nobody notices
The cluster of reproductions sits at **32.6-33.9**. This run is ~3 points under it. Candidate
explanations, in the order I would bet on them:

1. **Instrumentation cost.** This notebook logs every candidate grid with its beam score, its
   eight augmentation scores, its hash, its shape and its correctness, per decode batch, per task.
   That is bz2 compression plus JSON serialisation inside the decode loop. It buys the entire
   paper - none of the measurements exist without it - but it is not free, and time spent
   serialising is time not spent decoding under a hard deadline.
2. **Run-to-run variance.** One sample. The public leaderboard is scored on roughly half the
   hidden set, so the sampling error on a ~30% score over ~120 outputs is a couple of points on
   its own.
3. **Environment drift.** The pinned image is from July; the cluster's runs span months.

I cannot separate these without an uninstrumented control run, which costs another ~11 h of
quota. Worth doing before the paper is final, because "our reproduction scores 29.72 where others
report 32.6-33.9" invites exactly one question and I would rather have the answer than the
excuse. Adding it to the queue behind the constant-learning-rate pair.

### What it does and does not change
- **Accuracy criterion:** the paper now has a real linked submission with a real number instead of
  a placeholder. That was the single largest gap.
- **Everything else:** unchanged. All the measurement findings were computed on the public
  evaluation split from the traces, not from the leaderboard, and none of them depend on this
  number.
- **The prediction band held**, which is a small independent check that the cost model built on
  the public split transfers to the hidden one: predicted 10.3 h of execution for 240 tasks, and
  the run completed inside its 12 h budget.

### Still queued
- staged configuration - one submission per day, slot opens ~23:40 UTC
- constant-LR pair - isolates the optimiser-restart confound, needs the weekly quota reset
- uninstrumented control - new, to explain the 3-point gap against the public cluster

---

## 2026-08-08 - Chasing a higher score. The win came from a rule NVARC already shipped.

Target: top 10, which needs roughly 33.5 against our 29.72. Searched for score offline against the
120-task trace, which logs every candidate with its scores and correctness, so any selection rule
can be evaluated exactly without a GPU.

### What worked: `score_full_probmul_3` instead of `score_kgmon`
NVARC ships **two** selection rules and defaults to `score_kgmon`. On the reference trace:

    kgmon (deployed)   30.50 credit = 25.42%
    full_probmul_3     32.50 credit = 27.08%     +2.00 credit, +1.67 points

Bootstrap over tasks, 2000 resamples: **+2.00 credit, 95% CI [-0.50, +5.50], P(better) 88%.**

Neither rule was fitted by me - choosing between two published rules is a one-bit decision, not a
search, so this carries almost none of the overfitting risk that a tuned scorer would.

### What did not work, and is recorded as such
- **A fitted linear scorer.** A 130-point grid over four weights (log count, mean augmentation
  NLL, best augmentation NLL, mean beam NLL), 5-fold cross-validated: **25.00% held out versus the
  deployed 25.42%.** It fits the split, not the problem. Best in-sample was 27.08% - identical to
  probmul, which is a good illustration of why in-sample selection numbers are worthless here.
- **Two-attempt ensembles.** Spending attempt 1 on kgmon and attempt 2 on probmul's top distinct
  grid: 26.25%, worse than probmul alone. The reverse ordering was bit-identical to the deployed
  rule.
- **Seven parameter-free variants** (count only, mean-aug only, best-aug only, best-beam only,
  n*(3-aug), 3log(1+n)-aug, Borda rank-sum of the two published rules). None beat probmul; five
  were worse than the deployed rule.

### What the budget rules out
The decode ladder is monotone under probmul (18.33 -> 21.94 -> 25.00 -> 27.08) where it peaks at
3 batches under kgmon, so more decode should help. It does not fit: the reference already uses
**10.3 h of its 11.8 h** budget once the ~99 s/task of dataset preparation outside the timed
TTT and decode windows is counted. A fifth batch adds ~85 s/task, which is ~11.7 h - over the
safe margin. Added `ARCB_DECODE_AUG_N` and generalised the batch grouping anyway, arranged so
that extra views only ever *append* batches and `DECODE_AUG_N=2` reproduces NVARC bit-identically.

### The `compete` configuration
Compute-identical to `submission_ref` in every respect - same training, same decode, same cap,
same views - differing **only** in the selection rule. That makes it simultaneously the
best-scoring configuration available and a controlled leaderboard test of the paper's largest
claim: that selection discards accuracy the system already paid for.

Expected around **31.4** (29.72 + 1.67). Honest assessment: that is short of top 10. The remaining
selection headroom is real - oracle 30.69% against probmul's 27.08% - but the cross-validation
says I cannot reach it by fitting a rule on 120 tasks, and I would rather report the gap than
publish a scorer that only works on the split it was tuned on.

### Also fixed while here
The submission cell runs in the notebook kernel, not the solver subprocess, so it never saw the
`ARCB_*` environment. Configuration values are now emitted into that cell explicitly. Without it
the selection rule would have silently stayed on the default and the whole run would have been a
duplicate of the reference.

---

## 2026-08-08 - A real bug in the batch index. It corrupted several published numbers AND the staged experiment.

Chasing a hypothesis about unaccounted per-task time (which turned out to be 1 s, not the 99 s I
inferred) exposed the actual cause: **my batch index was wrong.**

The solver emits one batch record per **(decode group, test output)**. A two-output task therefore
produces records interleaved as `[g0t0, g0t1, g1t0, g1t1, ...]` with flat indices 0..7. Every
analysis filtered on that flat index as though it meant "decode group", which for multi-output
tasks mixes groups with outputs and silently truncates the later outputs.

**41% of the evaluation split is multi-output** (46 tasks with 2, 3 with 3). 333 of 667 batch
records have a flat index that differs from their true group index. This is not a corner case.

### Numbers that were wrong, and what they actually are

| | reported | **corrected** |
|---|---|---|
| credit at 4 decode groups | 25.42% | **26.11%** |
| selection headroom | 7.08 pts, +28% | **6.39 pts, +24%** |
| decode ladder (kgmon) | 22.0, 26.3, 31.0, 30.5 | **27.0, 29.0, 32.5, 31.3** |
| probmul gain over deployed | +1.67 pts | **+1.3 pts** |
| misses at rank 3 | 4 of 10 | **5 of 11** |

**The qualitative claims survive.** kgmon still loses credit at the fourth decode group
(32.5 -> 31.3); probmul is still monotone and still best (32.83 = 27.4%); selection still leaves
six points on the table; novelty still decays (0.67, 0.51, 0.43, 0.38) and first-correct
contributions still collapse after the first group (33, 8, 5, 2). But every figure moved, and
publishing the old ones would have been publishing arithmetic errors.

### The same bug crippled the staged experiment
`decode_batches(batches[:1], 0)` was meant to be "probe with one decode group". For a multi-output
task it probed **only the first output**, and then screened the whole task - including outputs it
had never decoded - on that single piece of evidence. 41% of tasks were screened on partial
evidence.

That is very likely part of the 23% recall failure, and it means the staged negative result is
confounded by an implementation bug on top of the optimiser-restart confound already recorded.
**The negative result is not safe to report as a property of screening.** It has to be re-run.

Fixed: the probe now covers group 0 of every test output (`batches[:len(groups[0])]`), the
promote stage resumes from there, and every batch record now carries an explicit `"g"` group index
so no downstream analysis can confuse the two again.

### Why this was found at all
Only because a number was impossible: overhead of 99 s/task that showed no correlation with
anything, then measured at 1 s. Chasing the contradiction rather than explaining it away is what
surfaced it. The earlier rank-1-in-a-misrank-list catch had exactly the same shape.

### Status of the run in flight
`arc-budget-compete` is **unaffected** - it uses all four groups with no staging and no early
exit, so the flat/group distinction never arises. It remains a valid probmul-vs-kgmon test at
identical compute. Expected gain now +1.3 points rather than +1.67.

---

## 2026-08-08 - compete submitted. Selection change confirmed worth +2.08 points on public eval.

`arc-budget-compete` finished (5h25m, L4x4) and is submitted. Verified before spending the slot:

    submission.json    120 tasks, ids match, no wrong test counts, 156/172 non-trivial
    differs from the reference submission on 114 of 172 test outputs (66%)
    -> the selection rule definitely took effect; identical output would have meant it did not

Scored both submissions locally against the published evaluation solutions:

    reference (score_kgmon)          31.33 credit = 26.11%
    compete   (score_full_probmul_3) 33.83 credit = 28.19%
    delta                            +2.50 credit = +2.08 points

Larger than the +1.3 predicted from the trace replay. Part of that is the selection rule and part
is a fresh decode with its own random outcome - the two runs are separate executions, so the
+2.08 is the configuration difference, not a clean isolation of the rule. The trace-replay
estimate (+1.3) is the one to quote for the *rule specifically*; +2.08 is what the configuration
delivered end to end. Both belong in the writeup, labelled.

If it transfers to the hidden split, expect roughly 29.72 + 2 = **~31.8**.

### Realistic ceiling, stated plainly
Top 5 needs ~34.5 and top 10 ~33.5. The ledger:

    29.72   reference, measured on the hidden split
    +2.0    selection rule, measured on public eval
    +0.2    raising the per-task cap to 1500s (compete_v2, built)
    ------
    ~31.9   realistic best from this approach

The remaining 6.4 points of selection headroom is measured and real, but cross-validation says it
cannot be captured by fitting a scorer on 120 tasks, and every compute lever is blocked by the
budget: the run already uses 10.3 h of 11.8.

The gap to the leaders is not a tuning gap. Every NVARC reproduction on the public board sits in
the same 32-34 band; `nvbanana` at 67.5 is more than double that, which is a different method
rather than a better-configured one. Reaching top 5 would mean replacing the solver, not
reallocating its budget - a different project from the one the paper is about.

---

## 2026-10-12 - Pre-writeup audit: corrections and what check.py now covers

A claim-by-claim re-run of the writeup numbers against the committed traces found defects in the old
draft and in three scripts. None changes a qualitative finding.

- **Unsourced quote.** The 2026-08-07 literature entry attributes "relative to pattern tasks, TTT is less
  susceptible to overfitting on ARC-AGI" to arXiv 2507.15877. That text is in neither arXiv version of
  that paper (full-text search of v1 and v2). Treat it as unsourced; the writeup no longer uses it.
- **Superseded 87-task numbers.** The cost-quartile and cost-AUC numbers in the 2026-08-07 entries come
  from the partial 87-task trace. On the full 120-task trace: quartiles take 10.7/17.3/26.7/45.3% of the
  wall clock and solve 12/10/10/12; AUCs are 0.510 (runtime), 0.506 (prompt tokens), 0.507 (TTT seconds).
- **Selection misses.** 11 tasks lose credit to the vote (not 10); 5 of the 11 misses sit at rank 3.
- **Roofline.** 21 tasks are shared between the L4 trace and the A100 sweep (not 15); length-sensitivity
  ratio 17.1x. The figure caption was hard-coded from an earlier partial run; it is now computed.
- **Cover figure.** The annotation paired the 16-to-256 change (+7.1 nats) with the 16-to-128 p-value
  (0.012). It now reads "+5.4 nats, 16 to 128, p = 0.012", matching the text.
- **experiments/selection.py** still filtered on the flat batch index (the 2026-08-08 bug) and printed a
  deployed 25.42%. Ported to the per-output group index: deployed 26.11% (agrees with gpu_trace),
  probmul replay 27.36% (+1.25, the "+1.3" above), cross-validated linear scorer 25.69% (no better than
  deployed).
- **Leaderboard.** The probmul submission scored 28.89 against the reference's 29.72: one task's credit
  out of 120 in the other direction. The public-split gain did not transfer measurably.
- **check.py** now runs `experiments/claims_v3.py` and the selection replay and checks 27 quoted numbers
  (was 7). `test_replay` is skipped, not failed, when the competition data is absent.
