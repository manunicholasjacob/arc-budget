"""Search for a better candidate-selection rule, offline, against the trace.

The trace logs every candidate grid with its beam score, its eight augmentation
scores and whether it was correct. So any selection rule can be scored exactly
without re-running anything - and the measured headroom is large: the deployed
vote takes 26.11% where perfect selection from the same candidates would take
32.50%. (Before 12 Oct 2026 this file filtered on the flat batch index, the bug
recorded in LAB_NOTEBOOK.md on 2026-08-08, and printed 25.42%; it now uses the
per-output decode-group index from experiments.gpu_trace.group_index.)

The obvious danger is fitting a rule to 120 tasks and calling the improvement
real. Everything here is therefore reported under **grouped k-fold
cross-validation**: the rule's free parameters are chosen on the training folds
and scored only on the held-out fold, so the number printed is out-of-sample.
In-sample numbers are printed alongside purely to show the size of the gap.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from collections import defaultdict

import numpy as np

from experiments.gpu_trace import group_index


def load(path):
    return [r for r in json.load(open(path))["records"] if "ttt" in r]


def group_candidates(rec, max_batch=4):
    """Per test output, the distinct grids and the candidate list backing each."""
    per_test = defaultdict(lambda: defaultdict(list))
    # Decode-group index per test output, NOT the flat record index b["i"]:
    # the solver emits one record per (group, test output), so on multi-output
    # tasks the flat index mixes groups with outputs (LAB_NOTEBOOK 2026-08-08).
    for b, g in group_index(rec["batches"]):
        if g >= max_batch:
            continue
        for c in b["cands"]:
            per_test[c["test_idx"]][c["hash"]].append(c)
    return per_test


def feats(cands):
    """Features of one distinct grid, from the candidates that proposed it."""
    aug = np.array([np.mean(c["aug"]) for c in cands], dtype=float)
    aug_min = np.array([np.min(c["aug"]) for c in cands], dtype=float)
    beam = np.array([c["beam"] for c in cands], dtype=float)
    return {
        "n": float(len(cands)),
        "aug_mean": float(aug.mean()),
        "aug_best": float(aug_min.min()),
        "aug_std": float(aug.std()) if len(aug) > 1 else 0.0,
        "beam_mean": float(beam.mean()),
        "beam_best": float(beam.min()),
    }


# ---------------------------------------------------------------- rules

def rule_kgmon(f, _):
    """The deployed rule: vote count minus mean augmentation NLL."""
    return f["n"] - f["aug_mean"]


def rule_probmul(f, _):
    """NVARC's other published rule."""
    return (3 - f["beam_mean"]) * f["n"] + 8 * (3 - f["aug_mean"])


def make_linear(w):
    def r(f, _):
        return (w[0] * np.log1p(f["n"]) - w[1] * f["aug_mean"] - w[2] * f["aug_best"]
                - w[3] * f["beam_mean"] - w[4] * f["beam_std_placeholder"]
                if False else
                w[0] * np.log1p(f["n"]) - w[1] * f["aug_mean"] - w[2] * f["aug_best"]
                - w[3] * f["beam_mean"])
    return r


def credit(recs, rule, max_batch=4):
    """Fractional credit under a selection rule, exactly as the competition scores."""
    tot = 0.0
    for r in recs:
        nt = r.get("n_test") or 1
        per_test = group_candidates(r, max_batch)
        ok = 0
        for ti, groups in per_test.items():
            scored = sorted(((rule(feats(cs), r), any(c.get("correct") for c in cs))
                             for cs in groups.values()), key=lambda x: -x[0])
            if any(c for _, c in scored[:2]):
                ok += 1
        tot += ok / nt
    return tot


def oracle(recs, max_batch=4):
    tot = 0.0
    for r in recs:
        nt = r.get("n_test") or 1
        per_test = group_candidates(r, max_batch)
        ok = sum(1 for groups in per_test.values()
                 if any(c.get("correct") for cs in groups.values() for c in cs))
        tot += ok / nt
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="runs/reference_full/trace_all.json")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="results/selection.json")
    a = ap.parse_args()

    recs = load(a.trace)
    n = len(recs)
    print(f"{n} tasks; deployed rule {credit(recs, rule_kgmon):.2f} "
          f"= {100*credit(recs, rule_kgmon)/n:.2f}%; "
          f"oracle {oracle(recs):.2f} = {100*oracle(recs)/n:.2f}%\n")

    print("published rules, in sample")
    for name, rule in (("kgmon (deployed)", rule_kgmon), ("full_probmul_3", rule_probmul)):
        c = credit(recs, rule)
        print(f"  {name:<20} {c:>6.2f} = {100*c/n:.2f}%")

    # ---- a small, deliberately rigid family --------------------------------
    # Four weights on log-count, mean augmentation NLL, best augmentation NLL and
    # mean beam NLL. Kept tiny on purpose: with 120 tasks a flexible scorer would
    # fit the split rather than the problem.
    grid = []
    for wn in (0.0, 0.5, 1.0, 2.0, 4.0):
        for wa in (0.0, 0.5, 1.0):
            for wb in (0.0, 0.5, 1.0):
                for wm in (0.0, 0.25, 0.5):
                    if wa == wb == wm == 0:
                        continue
                    grid.append((wn, wa, wb, wm))

    def make(w):
        def r(f, _):
            return (w[0] * np.log1p(f["n"]) - w[1] * f["aug_mean"]
                    - w[2] * f["aug_best"] - w[3] * f["beam_mean"])
        return r

    print(f"\ngrid of {len(grid)} weightings, {a.folds}-fold cross-validated")
    rng = np.random.default_rng(0)
    order = rng.permutation(n)
    folds = np.array_split(order, a.folds)

    # out-of-sample credit: pick weights on the other folds, score on this one
    oos = 0.0
    picks = []
    for f_i, fold in enumerate(folds):
        tr = [recs[i] for i in order if i not in set(fold.tolist())]
        te = [recs[i] for i in fold]
        best_w, best_c = None, -1
        for w in grid:
            c = credit(tr, make(w))
            if c > best_c:
                best_c, best_w = c, w
        got = credit(te, make(best_w))
        oos += got
        picks.append(best_w)
        print(f"  fold {f_i}: weights {best_w}  held-out {got:.2f}/{len(te)} "
              f"(kgmon {credit(te, rule_kgmon):.2f})")

    base = credit(recs, rule_kgmon)
    print(f"\n  cross-validated total: {oos:.2f} = {100*oos/n:.2f}%")
    print(f"  deployed rule:         {base:.2f} = {100*base/n:.2f}%")
    print(f"  out-of-sample gain:    {oos-base:+.2f} points of credit "
          f"= {100*(oos-base)/n:+.2f} percentage points")

    # the single best in-sample weighting, for reference only
    best_w, best_c = max(((w, credit(recs, make(w))) for w in grid), key=lambda x: x[1])
    print(f"\n  best in-sample weighting {best_w}: {best_c:.2f} = {100*best_c/n:.2f}% "
          f"(optimistic - this is the number NOT to trust)")
    from collections import Counter
    print(f"  weights chosen per fold: {Counter(picks).most_common()}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"n": n, "deployed": base, "oracle": oracle(recs),
               "cv_total": oos, "best_in_sample": best_c,
               "best_w": list(best_w), "fold_picks": [list(p) for p in picks]},
              open(a.out, "w"))
    print(f"\n  wrote {a.out}")


if __name__ == "__main__":
    main()
