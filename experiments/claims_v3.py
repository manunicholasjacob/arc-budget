"""Numbers the v3 writeup quotes that the other analysis scripts do not print.

Folded in from the round-4 verification script (12 Oct 2026). Read-only: it
writes nothing. check.py runs it and greps the output for each quoted number.

    python -m experiments.claims_v3

Covers:
  - cost quartiles and cost AUCs on the full 120-task reference trace
    (the 87-task partial trace numbers are superseded);
  - the number of TASKS that lost credit to selection (distinct from the
    per-output misrank list printed by gpu_trace);
  - "8 of the 12 never-solved ladder tasks have their best likelihood at the
    smallest budget";
  - the staged paired comparison (results/paired_full.json);
  - the multi-output share of the evaluation split (needs data/; skipped if absent);
  - local public-split scores of both leaderboard submissions (needs data/);
  - hidden leaderboard scores expressed as task credit out of 120.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.allocate import auc  # noqa: E402

TRACE = "runs/reference_full/trace_all.json"
COMPETE = "runs/compete/submission.json"
REFSUB = "runs/reference_full/submission.json"
PAIRED = "results/paired_full.json"
SWEEP = "runs/colab_ttt/ttt_sweep.jsonl"
SOL = "data/arc-agi_evaluation_solutions.json"

# Hidden-split leaderboard scores of the two linked submissions (Kaggle CLI,
# `kaggle competitions submissions arc-prize-2026-arc-agi-2`).
HIDDEN = [("reference 55343440", 29.72), ("probmul 55384637", 28.89)]


def cost_section():
    recs = json.load(open(TRACE))["records"]
    y = np.array([bool(r["any_correct"]) for r in recs])
    tot = np.array([r["total_seconds"] for r in recs])
    print(f"A. cost vs success on {len(recs)} tasks, {int(y.sum())} with a correct candidate")
    order = np.argsort(tot)
    solved = []
    for i, ix in enumerate(np.array_split(order, 4)):
        solved.append(int(y[ix].sum()))
        print(f"  cost quartile Q{i+1}: n={len(ix)} mean {tot[ix].mean():.0f}s solved {y[ix].sum()} "
              f"share of wall clock {100*tot[ix].sum()/tot.sum():.1f}%")
    print(f"  solved per quartile: {'/'.join(map(str, solved))}")
    print(f"  AUC total seconds {auc(tot, y):.3f}")
    pt = np.array([r["ttt"]["prompt_tokens"] for r in recs], dtype=float)
    ts = np.array([r["ttt"]["seconds"] for r in recs], dtype=float)
    print(f"  AUC prompt tokens {auc(pt, y):.3f}")
    print(f"  AUC TTT seconds   {auc(ts, y):.3f}")
    return recs


def selection_tasks(recs):
    """Distinct tasks where a correct grid was generated but the vote lost credit."""
    from experiments.gpu_trace import credit_at  # same scoring gpu_trace uses
    lost = []
    for r in recs:
        nt = r.get("n_test") or 1
        by_test = defaultdict(list)
        for b in r["batches"]:
            for c in b["cands"]:
                by_test[c["test_idx"]].append(c)
        ok = sum(1 for cs in by_test.values() if any(c.get("correct") for c in cs))
        if ok / nt > credit_at(r, 4):
            lost.append(r["key"])
    print(f"\nB. selection: {len(lost)} tasks lost credit to the vote "
          f"despite a correct candidate")
    print(f"  selection-loss tasks: {len(lost)}")


def ladder_section():
    by = defaultdict(dict)
    for line in open(SWEEP, encoding="utf-8"):
        r = json.loads(line)
        if "ttt" in r and "error" not in r:
            by[r["sweep_aug"]][r["key"]] = r
    settings = sorted(by)
    common = sorted(set.intersection(*[set(by[a]) for a in settings]))
    never = [k for k in common if not any(by[a][k]["any_correct"] for a in settings)]
    best_at_min = sum(1 for k in never
                      if min(settings, key=lambda a: by[a][k]["truth_nll"]["mean"]) == settings[0])
    print(f"\nC. ladder: {len(common)} tasks, {len(never)} never solved; "
          f"best likelihood at the smallest budget on {best_at_min} of {len(never)}")
    print(f"  best-at-min: {best_at_min}/{len(never)}")


def staged_section():
    d = json.load(open(PAIRED))
    r, s = d["ref_hit"], d["staged_hit"]
    gain = sum(1 for a, b in zip(r, s) if b and not a)
    loss = sum(1 for a, b in zip(r, s) if a and not b)
    p = binomtest(gain, gain + loss).pvalue
    rs, ss = sum(d["ref_seconds"]), sum(d["staged_seconds"])
    kept = sum(1 for a, pr in zip(r, d["promoted"]) if a and pr)
    print(f"\nD. staged vs reference: ref {sum(r)} staged {sum(s)} gained {gain} lost {loss} "
          f"exact p {p:.4f}")
    print(f"  wall clock {rs/3600:.2f} h -> {ss/3600:.2f} h ({100*(ss/rs-1):.1f}%); "
          f"solves/hour {100*((sum(s)/ss)/(sum(r)/rs)-1):+.1f}%")
    print(f"  probe recall {kept}/{sum(r)} = {100*kept/sum(r):.0f}%; "
          f"solvable screened out {sum(r)-kept}")


def data_section():
    if not os.path.exists(SOL):
        print(f"\nE. SKIP: {SOL} missing (download the competition data, see README)")
        return
    sol = json.load(open(SOL))
    c = Counter(len(v) for v in sol.values())
    multi = sum(v for k, v in c.items() if k > 1)
    print(f"\nE. multi-output tasks {multi}/{len(sol)} ({100*multi/len(sol):.0f}%)")

    def score(path):
        sub = json.load(open(path))
        ta, oh, on = 0.0, 0, 0
        for k, gt in sol.items():
            hits = [(sub[k][i]["attempt_1"] == o or sub[k][i]["attempt_2"] == o)
                    for i, o in enumerate(gt)]
            ta += sum(hits) / len(gt)
            oh += sum(hits)
            on += len(gt)
        return ta, 100 * ta / len(sol), oh, on

    for name, path in [("reference", REFSUB), ("probmul", COMPETE)]:
        if os.path.exists(path):
            ta, pct, oh, on = score(path)
            print(f"  public split {name}: {ta:.2f}/120 = {pct:.2f}%; per-output {oh}/{on}")


def hidden_section():
    print("\nF. hidden leaderboard scores as task credit (120 tasks)")
    for name, sc in HIDDEN:
        print(f"  {name}: {sc} -> {sc*1.2:.2f} task-credit of 120")
    print(f"  difference: {(HIDDEN[0][1]-HIDDEN[1][1])*1.2:.2f} task-credit")


def main():
    recs = cost_section()
    selection_tasks(recs)
    ladder_section()
    staged_section()
    data_section()
    hidden_section()


if __name__ == "__main__":
    main()
