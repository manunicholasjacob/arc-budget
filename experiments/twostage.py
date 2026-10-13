"""Two things the overlap between the A100 sweep and the L4 trace makes possible.

**Roofline.** The tasks shared by both runs (21 in the final data) ran the identical test-time-training workload on both
an A100 and an L4. On the A100 the time barely moves with prompt length; on the
L4 it scales with it. The same workload therefore sits on opposite sides of the
roofline knee depending on the accelerator: latency-bound on one, bandwidth or
compute-bound on the other. That matters here because per-task cost
predictability is what a scheduler runs on, and it turns out to be a property of
the hardware rather than of the workload.

**Two-stage allocation.** Those same shared tasks have an outcome at a cheap
training budget (16 samples, one decode batch) and at the full one (128 samples,
four decode batches). That is exactly what is needed to evaluate a policy that
gives every task a cheap probe first and only promotes the promising ones -
without running anything new.

Cost is accounted in L4 seconds throughout, because the L4 is the machine the
competition actually runs on. The cheap stage's training cost is taken as
trace_ttt/8, i.e. proportional to sample count. That is the compute-bound
assumption, and it is the right one for the L4 specifically: the linear scaling
with prompt length measured below is what compute-bound looks like.
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def load(sweep_path, trace_path):
    sweep = [json.loads(l) for l in open(sweep_path, encoding="utf-8")]
    sweep = [r for r in sweep if "ttt" in r]
    trace = json.load(open(trace_path))["records"]
    return sweep, trace


def roofline(sweep, trace):
    s16 = {r["key"]: r for r in sweep if r["sweep_aug"] == 16}
    tr = {r["key"]: r for r in trace}
    keys = sorted(set(s16) & set(tr))
    tok = np.array([s16[k]["ttt"]["prompt_tokens"] for k in keys], float)
    a100 = np.array([s16[k]["ttt"]["seconds"] for k in keys], float)
    l4 = np.array([tr[k]["ttt"]["seconds"] for k in keys], float)

    def fit(y):
        A = np.vstack([np.ones(len(tok)), tok]).T
        c, m = np.linalg.lstsq(A, y, rcond=None)[0]
        pred = c + m * tok
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        return c, m, r2

    print(f"ROOFLINE: identical workload (128 training samples), {len(keys)} shared tasks")
    for name, y in (("A100-40GB", a100), ("L4", l4)):
        c, m, r2 = fit(y)
        span = m * (tok.max() - tok.min())
        print(f"  {name:<10} seconds = {c:6.1f} + {m:.4f} * prompt_tokens   "
              f"R2={r2:.3f}")
        print(f"  {'':<10} fixed {c:.0f}s, variable {span:.0f}s over the observed "
              f"token range -> {100*span/(c+m*tok.mean()):.0f}% of mean cost is length-dependent")
    ca, ma, _ = fit(a100)
    cl, ml, _ = fit(l4)
    print(f"\n  length sensitivity ratio L4/A100: {ml/ma:.1f}x")
    print(f"  -> on the A100 the same job is essentially length-independent: it is bound by")
    print(f"     per-step latency, not by the tensor work. NVARC trains at batch size 1, so")
    print(f"     each of the 128 samples pays that latency separately.")
    print(f"  -> on the L4 cost tracks length, which is why per-task cost is predictable there")
    print(f"     and a schedule can be planned in advance.")
    return keys


def two_stage(sweep, trace, keys, cheap_aug=2, thresholds=(1, 2, 3)):
    s = {r["key"]: r for r in sweep if r["sweep_aug"] == cheap_aug}
    tr = {r["key"]: r for r in trace}
    keys = [k for k in keys if k in s]

    rows = []
    for k in keys:
        t, c = tr[k], s[k]
        n_test = t.get("n_test") or 1
        b0 = next((b["seconds"] for b in t["batches"] if b["i"] == 0), 0.0)
        rest = sum(b["seconds"] for b in t["batches"] if b["i"] > 0)
        rows.append(dict(
            key=k,
            # cheap stage, priced on the L4: training scales with sample count
            probe_cost=t["ttt"]["seconds"] / 8 + b0,
            # promotion completes the training and runs the remaining decode
            promote_cost=t["ttt"]["seconds"] * 7 / 8 + rest,
            full_cost=t["ttt"]["seconds"] + b0 + rest,
            n_cand_cheap=c["screen_final"]["n_cand"],
            cheap_correct=bool(c.get("any_correct")),
            full_correct=bool(t.get("any_correct")),
        ))

    ref_c = sum(r["full_correct"] for r in rows)
    ref_t = sum(r["full_cost"] for r in rows)
    print(f"\nTWO-STAGE ALLOCATION on {len(rows)} tasks with both budgets measured")
    print(f"  reference (everything at the full budget): "
          f"{ref_c} solved in {ref_t/3600:.2f} L4-hours "
          f"= {3600*ref_c/ref_t:.2f} solved/hour")
    print(f"\n  {'rule':<26} {'solved':>7} {'L4 hours':>9} {'solved/h':>9} {'vs ref':>8}")
    for thr in thresholds:
        c = t_ = 0.0
        for r in rows:
            if r["n_cand_cheap"] >= thr:
                c += r["full_correct"]
                t_ += r["full_cost"]
            else:
                c += r["cheap_correct"]
                t_ += r["probe_cost"]
        print(f"  {'promote if cands >= ' + str(thr):<26} {c:>7.0f} {t_/3600:>9.2f} "
              f"{3600*c/t_:>9.2f} {100*(3600*c/t_)/(3600*ref_c/ref_t)-100:>+7.0f}%")

    # what the freed time is worth only matters if there is somewhere to put it
    best = max(thresholds, key=lambda thr: sum(
        (r["full_correct"] if r["n_cand_cheap"] >= thr else r["cheap_correct"]) for r in rows)
        / max(1e-9, sum((r["full_cost"] if r["n_cand_cheap"] >= thr else r["probe_cost"])
                        for r in rows)))
    saved = ref_t - sum((r["full_cost"] if r["n_cand_cheap"] >= best else r["probe_cost"])
                        for r in rows)
    lost = ref_c - sum((r["full_correct"] if r["n_cand_cheap"] >= best else r["cheap_correct"])
                       for r in rows)
    print(f"\n  best rule (>= {best}): frees {100*saved/ref_t:.0f}% of the wall clock "
          f"at a cost of {lost:.0f} solved of {ref_c}")
    print(f"  n = {len(rows)}. Far too small to size the effect; enough to show the")
    print(f"  direction and to justify spending a run on it.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="runs/colab_ttt/ttt_sweep.jsonl")
    ap.add_argument("--trace", default="runs/reference_full/trace_all.json")
    a = ap.parse_args()
    sweep, trace = load(a.sweep, a.trace)
    keys = roofline(sweep, trace)
    two_stage(sweep, trace, keys)


if __name__ == "__main__":
    main()
