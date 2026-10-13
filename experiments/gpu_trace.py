"""Analyse an instrumented NVARC run.

Answers, in order:

  1. Where does the 12 hours actually go? TTT versus decode, and how much of it
     lands on tasks that never produce a correct candidate.
  2. What is the per-task wall-clock distribution, and therefore what is the
     system's real cap ratio r = cap / (budget / tasks)? The symbolic study says
     the cliff is at r ~ 1; NVARC's nominal r is 1.67, but the cap only binds for
     tasks that reach it, so this has to be measured rather than assumed.
  3. Is the marginal decode batch worth its time? Each batch is logged
     separately, so "stop after k batches" replays exactly.
  4. Can an early-exit rule, using only quantities the pipeline already computes,
     free time from batches that were never going to change the answer?

Nothing here re-runs the GPU. Every number comes from the trace.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import numpy as np
from collections import defaultdict


def load(path):
    recs, workers = [], []
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "rank*.jsonl")))
        for p in files:
            for line in open(p):
                d = json.loads(line)
                (workers if "queue_left_at_exit" in d else recs).append(d)
    else:
        blob = json.load(open(path))
        recs, workers = blob["records"], blob["workers"]
    return recs, workers


def group_index(batches):
    """Decode-group index *per test output*, not the flat record index.

    The solver emits one batch record per (group, test output), so a two-output
    task produces records with i = 0..7 interleaved as
    [g0t0, g0t1, g1t0, g1t1, ...]. Filtering on the flat index therefore does not
    mean "the first k decode groups" - it mixes groups with outputs and silently
    truncates the later outputs of multi-output tasks. 41% of the split is
    multi-output, so this is not a corner case.
    """
    seen = defaultdict(int)
    out = []
    for b in batches:
        ti = b["cands"][0]["test_idx"] if b["cands"] else -1
        out.append((b, seen[ti]))
        seen[ti] += 1
    return out


def select_at(cands, k):
    """NVARC's kgmon selection, restricted to the first k decode groups.

    Group candidates by the grid they propose; score a grid by how many
    candidates voted for it minus their mean augmentation NLL; take the top two.
    This mirrors `score_kgmon` in arc_decoder.py.
    """
    by_test = defaultdict(lambda: defaultdict(list))
    for b, g in group_index(cands):
        if g >= k:
            continue
        for c in b["cands"]:
            by_test[c["test_idx"]][c["hash"]].append(c)
    out = {}
    for ti, groups in by_test.items():
        scored = []
        for h, gs in groups.items():
            inf = len(gs)
            aug = float(np.mean([np.mean(g["aug"]) for g in gs]))
            scored.append((inf - aug, h, gs[0].get("correct")))
        scored.sort(reverse=True)
        out[ti] = scored[:2]
    return out


def credit_at(rec, k):
    """Fraction of this task's test outputs answered correctly using k batches."""
    n = rec.get("n_test") or 1
    sel = select_at(rec["batches"], k)
    ok = sum(1 for ti, top in sel.items() if any(c for _, _, c in top))
    return ok / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--hours", type=float, default=12.0,
                    help="deadline the policy replay should assume")
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    recs, workers = load(a.trace)
    if not recs:
        print("no task records in the trace")
        return
    n = len(recs)

    tot = np.array([r["total_seconds"] for r in recs])
    ttt = np.array([r["ttt"]["seconds"] for r in recs])
    dec = np.array([r["decode_seconds"] for r in recs])
    hit = np.array([bool(r.get("any_correct")) for r in recs])
    cred = np.array([credit_at(r, 4) for r in recs])

    print(f"{a.trace}: {n} tasks traced, {len(workers)} workers")
    for w in workers:
        print(f"  rank {w['rank']}: served {w['tasks_served']}, "
              f"queue left {w['queue_left_at_exit']}, {w['worker_seconds']:.0f}s")

    print(f"\n1. where the time goes")
    print(f"  per-task seconds: mean {tot.mean():.0f} median {np.median(tot):.0f} "
          f"p90 {np.percentile(tot,90):.0f} max {tot.max():.0f}")
    print(f"  TTT    {ttt.mean():.0f}s/task, {100*ttt.sum()/tot.sum():.0f}% of all time")
    print(f"  decode {dec.mean():.0f}s/task, {100*dec.sum()/tot.sum():.0f}% of all time")
    print(f"  tasks with a correct candidate anywhere: {hit.sum()}/{n} "
          f"({100*hit.mean():.1f}%)")
    print(f"  credit at full 4 batches: {cred.sum():.1f}/{n} = {100*cred.mean():.2f}%")
    if (~hit).any():
        print(f"  time spent on tasks that never produced a correct candidate: "
              f"{100*tot[~hit].sum()/tot.sum():.1f}%")

    print(f"\n2. cap ratio")
    budget = a.hours * 3600 * a.gpus
    share = budget / n
    caps = [r.get("batches") and 1200 for r in recs[:1]]
    nominal_cap = float(recs[0].get("task_seconds", 1200) or 1200)
    binding = float((tot >= 0.99 * nominal_cap).mean())
    print(f"  with a {a.hours:.0f} h deadline on {a.gpus} GPUs over {n} tasks, "
          f"the per-task share is {share:.0f}s")
    print(f"  observed mean per-task cost {tot.mean():.0f}s -> the queue "
          f"{'IS' if tot.mean() > share else 'is NOT'} oversubscribed")
    print(f"  fraction of tasks that actually hit the {nominal_cap:.0f}s cap: "
          f"{100*binding:.1f}%")
    print(f"  effective r = cap/share = {nominal_cap/share:.2f}")

    print(f"\n3. marginal value of each decode batch")
    print(f"  {'batches':>8} {'credit':>8} {'mean s/task':>12} {'credit/hour':>12}")
    per_k = {}
    for k in (1, 2, 3, 4):
        c = np.array([credit_at(r, k) for r in recs])
        # time up to and including batch k, plus the fixed TTT cost
        t = np.array([r["ttt"]["seconds"]
                      + sum(b["seconds"] for b, g in group_index(r["batches"]) if g < k)
                      for r in recs])
        per_k[k] = {"credit": float(c.sum()), "seconds": float(t.sum()),
                    "per_task": float(t.mean())}
        print(f"  {k:>8} {c.sum():>8.1f} {t.mean():>12.0f} "
              f"{3600*c.sum()/max(t.sum(),1):>12.2f}")

    # If later batches mostly re-propose grids the earlier batches already found,
    # their compute buys correlated samples. That is the argument for spending
    # slack on a fresh adapter (a decorrelated sample) rather than on more decode
    # from the same one.
    print(f"\n3b. how much of each decode batch is new")
    print(f"  {'batch':>6} {'candidates':>11} {'new grids':>10} {'novelty':>9} "
          f"{'mean s':>8} {'first-correct':>14}")
    for k in range(4):
        n_c = n_new = 0
        secs = []
        first_correct = 0
        for r in recs:
            seen = set()
            gi = group_index(r["batches"])
            for b, g in gi:
                if g < k:
                    seen.update(c["hash"] for c in b["cands"])
            cur = [c for b, g in gi if g == k for c in b["cands"]]
            if not cur:
                continue
            n_c += len(cur)
            fresh = {c["hash"] for c in cur} - seen
            n_new += len(fresh)
            secs += [b["seconds"] for b, g in group_index(r["batches"]) if g == k]
            # a correct grid appearing here for the first time is the only way a
            # later batch can add score
            if any(c.get("correct") and c["hash"] in fresh for c in cur):
                first_correct += 1
        if n_c:
            print(f"  {k:>6} {n_c:>11} {n_new:>10} {n_new/n_c:>9.2f} "
                  f"{np.mean(secs) if secs else 0:>8.0f} {first_correct:>14}")

    # The candidates are already decoded and already re-scored under eight
    # augmentations. Anything the vote fails to pick is accuracy the system paid
    # for and then discarded, so this is a free-gain ceiling rather than a
    # compute question.
    print(f"\n3c. what the SELECTION stage discards")
    act = sum(credit_at(r, 4) for r in recs)
    orc = 0.0
    misranks = []
    for r in recs:
        nt = r.get("n_test") or 1
        by_test = defaultdict(list)
        for b in r["batches"]:
            for c in b["cands"]:
                by_test[c["test_idx"]].append(c)
        ok = sum(1 for ti, cs in by_test.items() if any(c.get("correct") for c in cs))
        orc += ok / nt
        if ok / nt > credit_at(r, 4):          # found it somewhere, then voted it away
            for ti, cs in by_test.items():
                groups = defaultdict(list)
                for c in cs:
                    groups[c["hash"]].append(c)
                scored = sorted(((len(g) - float(np.mean([np.mean(x["aug"]) for x in g])),
                                  any(x.get("correct") for x in g))
                                 for g in groups.values()), reverse=True)
                # Only record a misrank for outputs the vote actually missed. A
                # multi-output task can lose credit on one output while the other
                # was selected correctly, and counting that one as a "miss at
                # rank 1" would make the misses look far closer than they are.
                if any(corr for _, corr in scored[:2]):
                    continue
                for i, (_, corr) in enumerate(scored):
                    if corr:
                        misranks.append((r["key"], i + 1, len(scored)))
                        break
    n = len(recs)
    print(f"  credit as scored (the deployed vote, 2 attempts) : {act:>6.2f} = {100*act/n:.2f}%")
    print(f"  credit if selection always picked a correct one  : {orc:>6.2f} = {100*orc/n:.2f}%")
    print(f"  left on the table by SELECTION alone             : {orc-act:>6.2f} = "
          f"{100*(orc-act)/n:.2f} points, {100*(orc/max(act,1e-9)-1):.0f}% relative, zero extra compute")
    if misranks:
        top3 = sum(1 for _, p, _ in misranks if p <= 3)
        deep = len(misranks) - top3
        print(f"  when the vote misses, the correct grid ranks: "
              f"{', '.join(str(p) + '/' + str(t) for _, p, t in misranks)}")
        print(f"  {top3}/{len(misranks)} sit at rank 3 - one place outside the two attempts the")
        print(f"    competition allows, so a third guess would recover them")
        print(f"  {deep}/{len(misranks)} rank 4th or worse, where the augmentation-consensus")
        print(f"    score genuinely misranks the answer and only a better scorer helps")

    print(f"\n4. early exit after batch 1, using only label-free signals")
    base_c = np.array([credit_at(r, 4) for r in recs])
    base_t = np.array([r["ttt"]["seconds"] + sum(b["seconds"] for b in r["batches"])
                       for r in recs])
    rules = {
        "always continue (reference)": lambda s: True,
        "continue unless no candidates": lambda s: s["n_cand"] > 0,
        "continue unless unanimous": lambda s: s["top_share"] < 0.999,
        "continue unless unanimous or empty":
            lambda s: 0 < s["n_cand"] and s["top_share"] < 0.999,
        "continue only if 2+ distinct answers": lambda s: s["n_distinct"] >= 2,
    }
    for name, rule in rules.items():
        c_tot = 0.0
        t_tot = 0.0
        n_cont = 0
        for r in recs:
            s = r.get("screen_after_1")
            t1 = r["ttt"]["seconds"] + sum(b["seconds"]
                                           for b, g in group_index(r["batches"]) if g < 1)
            if s is None or rule(s):
                c_tot += credit_at(r, 4)
                t_tot += r["ttt"]["seconds"] + sum(b["seconds"] for b in r["batches"])
                n_cont += 1
            else:
                c_tot += credit_at(r, 1)
                t_tot += t1
        print(f"  {name:<38} credit {c_tot:>6.1f}  time {t_tot/3600:>6.2f}h  "
              f"continued {n_cont}/{n}  credit/hour {c_tot/(t_tot/3600):>6.2f}")
    print(f"  (reference: credit {base_c.sum():.1f} in {base_t.sum()/3600:.2f}h "
          f"= {base_c.sum()/(base_t.sum()/3600):.2f} credit/hour)")

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"n": n, "total_seconds": tot.tolist(),
                       "ttt_seconds": ttt.tolist(), "decode_seconds": dec.tolist(),
                       "credit_full": cred.tolist(), "per_k": per_k,
                       "workers": workers}, f, default=float)
        print(f"\n  wrote {a.out}")


if __name__ == "__main__":
    main()
