"""Dry-run the sweep's planner and its trimming logic against hypothetical hardware.

The notebook plans optimistically for an A100 and then trims from measured speed
if the machine turns out slower. That control loop is the part most likely to
misbehave, and it is cheap to exercise here rather than discover it 40 minutes
into a GPU session.
"""
from __future__ import annotations

import sys
import types

import numpy as np

_stub = types.ModuleType("transformers")
_stub.AutoTokenizer = object
sys.modules.setdefault("transformers", _stub)
sys.path.insert(0, "gpu")

from arc_loader import ArcDataset, QwenFormatter          # noqa: E402

TOK_PER_CHAR = 0.9467
TTT_S_PER_TOK_SAMPLE = 0.000809
DECODE_S_PER_GROUP = 53.0
DECODE_MARGIN = 1.5
TRUTH_SCORE_S = 12.0
LOAD_S = 110.0
TTT_SETTINGS = [2, 4, 8, 16, 32]
N_BATCH_GROUPS = 1
POOL_FRACTION = 0.75


def load_lengths():
    fmt = QwenFormatter(tokenizer=None)
    ds = ArcDataset.from_file("data/arc-agi_evaluation_challenges.json")
    return {k: int(TOK_PER_CHAR * len(ds.get(k, fmt)["text"])) for k in ds.keys}


def plan(lengths, hours, speed_guess):
    ordered = sorted(lengths, key=lengths.get)
    pool = ordered[:max(4, int(len(ordered) * POOL_FRACTION))]
    other = DECODE_S_PER_GROUP * N_BATCH_GROUPS * DECODE_MARGIN + TRUTH_SCORE_S
    budget = (hours * 3600 - LOAD_S * len(TTT_SETTINGS)) * speed_guess
    keys = []
    for n in range(2, 61):
        idx = np.linspace(0, len(pool) - 1, n).astype(int)
        cand = [pool[i] for i in idx]
        need = sum(TTT_S_PER_TOK_SAMPLE * lengths[k] * 8 * a + other
                   for a in TTT_SETTINGS for k in cand)
        if need > budget:
            break
        keys = cand
    return keys


def simulate(lengths, keys, hours, real_speed, speed_guess):
    """Walk the settings, applying the notebook's refit-and-trim rule."""
    end = hours * 3600
    now = 0.0
    obs_ttt, obs_other = [], []
    keys = list(keys)
    completed = {}

    def refit():
        ttt_s = TTT_S_PER_TOK_SAMPLE / speed_guess
        if len(obs_ttt) >= 3:
            den = sum(t * s for t, s, _ in obs_ttt)
            if den > 0:
                ttt_s = sum(sec for _, _, sec in obs_ttt) / den
        other = (np.median(obs_other) if len(obs_other) >= 3
                 else (DECODE_S_PER_GROUP * N_BATCH_GROUPS * DECODE_MARGIN
                       + TRUTH_SCORE_S) / speed_guess)
        return ttt_s, float(other)

    for si, aug in enumerate(TTT_SETTINGS):
        remaining = TTT_SETTINGS[si:]
        ttt_s, other = refit()
        left = end - now - LOAD_S * len(remaining)
        while keys:
            need = sum(ttt_s * lengths[k] * 8 * a + other
                       for a in remaining for k in keys)
            if need <= left:
                break
            keys.remove(max(keys, key=lambda k: lengths[k]))
        if not keys:
            break
        now += LOAD_S
        for k in keys:
            true_ttt = TTT_S_PER_TOK_SAMPLE * lengths[k] * 8 * aug / real_speed
            true_other = (DECODE_S_PER_GROUP * N_BATCH_GROUPS + TRUTH_SCORE_S) / real_speed
            now += true_ttt + true_other
            obs_ttt.append((lengths[k], 8 * aug, true_ttt))
            obs_other.append(true_other)
        completed[aug] = len(keys)
        if now > end:
            break
    return now / 3600, completed, len(keys)


def main():
    lengths = load_lengths()
    hours = 3.4
    for guess in (1.0, 2.0):
        keys = plan(lengths, hours, guess)
        print(f"\nSPEED_GUESS={guess}: planner picks {len(keys)} tasks "
              f"({len(keys)*len(TTT_SETTINGS)} runs)")
        print(f"  {'actual hardware':<22} {'elapsed':>9} {'paired tasks':>13}  per-setting counts")
        for name, speed in (("L4 (1.0x)", 1.0), ("A100 slow (1.8x)", 1.8),
                            ("A100 (2.5x)", 2.5), ("A100 fast (3.0x)", 3.0)):
            el, comp, final = simulate(lengths, keys, hours, speed, guess)
            fits = "OK " if el <= hours + 1e-6 else "OVER"
            print(f"  {name:<22} {el:>7.2f} h {final:>13}  {comp}  {fits}")


if __name__ == "__main__":
    main()
