"""The paired reference-vs-staged comparison, exactly as pre-registered.

Written before either run finished (see paper/PREREGISTRATION.md) so that the
analysis is fixed in advance and the result cannot be shaped by what the data
turns out to say. It reports the four quantities named there and nothing else as
a headline; anything further is printed under an explicit "exploratory" heading.

    python -m experiments.paired \
        --ref runs/reference_full/trace_all.json \
        --staged runs/staged_full/trace_all.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy import stats as sps


def load(path):
    blob = json.load(open(path))
    recs = [r for r in blob["records"] if "ttt" in r]
    workers = blob.get("workers", [])
    return {r["key"]: r for r in recs}, workers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--staged", required=True)
    ap.add_argument("--out", default="results/paired_comparison.json")
    a = ap.parse_args()

    R, rw = load(a.ref)
    S, sw = load(a.staged)
    keys = sorted(set(R) & set(S))
    print(f"reference {len(R)} tasks | staged {len(S)} tasks | paired on {len(keys)}\n")
    for name, w in (("reference", rw), ("staged", sw)):
        if w:
            print(f"  {name}: served {sum(x['tasks_served'] for x in w)}, "
                  f"queue left {max(x['queue_left_at_exit'] for x in w)}, "
                  f"worker seconds {max(x['worker_seconds'] for x in w):.0f}")

    # ---------------------------------------------------- 1. solves and wall clock
    rh = np.array([bool(R[k].get("any_correct")) for k in keys])
    sh = np.array([bool(S[k].get("any_correct")) for k in keys])
    rt = np.array([R[k]["total_seconds"] for k in keys])
    st = np.array([S[k]["total_seconds"] for k in keys])

    print(f"\n1. solves and wall clock")
    print(f"  {'':<12} {'solves':>8} {'hours':>8} {'s/task':>8} {'solves/hour':>12}")
    for name, h, t in (("reference", rh, rt), ("staged", sh, st)):
        print(f"  {name:<12} {h.sum():>8} {t.sum()/3600:>8.2f} {t.mean():>8.0f} "
              f"{3600*h.sum()/t.sum():>12.2f}")
    print(f"  {'delta':<12} {sh.sum()-rh.sum():>+8} {(st.sum()-rt.sum())/3600:>+8.2f} "
          f"{st.mean()-rt.mean():>+8.0f} "
          f"{100*((sh.sum()/st.sum())/(rh.sum()/rt.sum())-1):>+11.0f}%")

    # ---------------------------------------------------- 2. screening confusion
    promoted = np.array([bool((S[k].get("screen_decision") or {}).get("promoted", True))
                         for k in keys])
    print(f"\n2. screening, against what the reference actually solved")
    print(f"  {'':<22} {'reference solved':>17} {'reference missed':>17}")
    for label, m in (("promoted", promoted), ("screened out", ~promoted)):
        print(f"  {label:<22} {int((m & rh).sum()):>17} {int((m & ~rh).sum()):>17}")
    lost = int((~promoted & rh).sum())
    print(f"  screened out {int((~promoted).sum())}/{len(keys)} "
          f"({100*(~promoted).mean():.0f}%)")
    print(f"  solvable tasks lost to screening: {lost}/{int(rh.sum())} "
          f"({100*lost/max(1,int(rh.sum())):.0f}% of what the reference solved)")
    if (~promoted).sum():
        spec = 100 * (~promoted & ~rh).sum() / (~promoted).sum()
        print(f"  of the tasks screened out, {spec:.0f}% were ones the reference also missed")

    # ---------------------------------------------------- 3. wall-clock decomposition
    print(f"\n3. where the saving comes from")
    for label, m in (("promoted", promoted), ("screened out", ~promoted)):
        if not m.any():
            continue
        print(f"  {label:<14} n={int(m.sum()):<4} reference {rt[m].sum()/3600:>6.2f}h "
              f"-> staged {st[m].sum()/3600:>6.2f}h  "
              f"({100*(st[m].sum()/rt[m].sum()-1):>+4.0f}%)")

    # paired significance on the two outcomes
    d_t = st - rt
    _, p_t = sps.wilcoxon(d_t)[:2] if len(d_t) > 5 else (0, 1.0)
    up = int((~rh & sh).sum())
    dn = int((rh & ~sh).sum())
    p_h = (sps.binomtest(min(up, dn), up + dn, 0.5).pvalue if up + dn else 1.0)
    print(f"\n  paired wall-clock change  {d_t.mean():>+7.0f}s/task   Wilcoxon p={p_t:.4f}")
    print(f"  solve changes             {up} gained, {dn} lost   exact p={p_h:.4f}")

    print(f"\n4. leaderboard scores: fill in from the competition page once both are scored.")

    print(f"\n--- exploratory (not pre-registered) ---")
    both = rh & sh
    print(f"  solved by both: {int(both.sum())}; by reference only: {int((rh&~sh).sum())}; "
          f"by staged only: {int((sh&~rh).sum())}")
    if (sh & ~rh).any():
        print("  tasks staged solved that reference did not:",
              [k for k, m in zip(keys, sh & ~rh) if m])
        print("  (worth checking: did later decode batches outvote a correct answer"
              " in the reference?)")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"keys": keys, "ref_hit": rh.tolist(), "staged_hit": sh.tolist(),
               "ref_seconds": rt.tolist(), "staged_seconds": st.tolist(),
               "promoted": promoted.tolist()}, open(a.out, "w"))
    print(f"\n  wrote {a.out}")


if __name__ == "__main__":
    main()
