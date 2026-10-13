"""Static checks on a generated notebook, so a broken cell is caught here rather
than three minutes into a GPU session.

Parses every code cell as Python after stripping IPython line magics and their
backslash continuations, and asserts the properties the notebook is supposed to
have.
"""
from __future__ import annotations

import ast
import json
import sys

CONT = chr(92)          # backslash, kept out of the literal to survive tooling


def cell_python(src: str) -> str:
    body = "\n".join(src.split("\n")[1:]) if src.startswith("%%writefile") else src
    out, skip = [], False
    for line in body.split("\n"):
        if skip:
            skip = line.rstrip().endswith(CONT)
            continue
        if line.lstrip().startswith(("%", "!")):
            skip = line.rstrip().endswith(CONT)
            continue
        out.append(line)
    return "\n".join(out)


def main(path, keyed):
    nb = json.load(open(path, encoding="utf-8"))
    ok = True
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"])
        try:
            ast.parse(cell_python(src))
        except SyntaxError as e:
            ok = False
            print(f"  cell[{i}] SYNTAX ERROR line {e.lineno}: {e.msg}")
            for n, l in enumerate(cell_python(src).split("\n")[max(0, e.lineno - 3):e.lineno + 1],
                                  max(1, e.lineno - 2)):
                print(f"      {n:>4}| {l[:100]}")

    full = json.dumps(nb)
    checks = {
        "every cell parses": ok,
        "no kagglehub calls": "kagglehub." not in full and "import kagglehub" not in full,
        "kaggle CLI model download present": "kaggle models instances versions download" in full,
        "competition data download present": "kaggle competitions download" in full,
        "truth-NLL diagnostic enabled": "ARCB_SCORE_TRUTH" in full and "truth_nll" in full,
        "one worker call per setting": full.count("S.worker(") == 1,
        "resumable": "already_done" in full,
        "budget is enforced": "end_time" in full and "BUDGET_HOURS" in full,
        "GPU capability guard": "capability" in full and "bfloat16" in full,
        "A100 requested": nb["metadata"]["colab"]["gpuType"] == "A100",
    }
    # Match a real token, not the literal prefix "KGAT_" that appears in the
    # comments and the interactive prompt.
    import re
    has_token = bool(re.search(r"KGAT_[0-9a-fA-F]{16,}", full))
    checks["credential embedded" if keyed else "no credential present"] = (
        has_token if keyed else not has_token)

    width = max(len(k) for k in checks)
    for k, v in checks.items():
        print(f"  {k:<{width}}  {'ok' if v else 'FAIL'}")
    return all(checks.values())


if __name__ == "__main__":
    good = True
    print("keyed notebook:")
    good &= main("colab/arc_ttt_sweep_colab_KEYED.ipynb", keyed=True)
    print("\nclean notebook (the one that gets open sourced):")
    good &= main("colab/arc_ttt_sweep_colab.ipynb", keyed=False)
    print("\nPASS" if good else "\nFAIL")
    sys.exit(0 if good else 1)
