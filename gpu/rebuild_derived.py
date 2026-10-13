"""Rebuild gpu/arc_solver_traced.py and gpu/starter_traced.py from NVARC's public notebook.

This repository does not redistribute NVARC's code. The two instrumented files are
stored as an edit script (gpu/derived_edits.json): ranges of lines to copy from NVARC's
unchanged arc_solver.py / starter.py, plus the lines this project adds. This script
pulls those upstream files (same notebook as gpu/fetch_upstream.py), checks their
hashes, replays the edits and checks the result against the hash of the exact file
every measurement in runs/ was taken with.

    python gpu/rebuild_derived.py                         # needs the Kaggle CLI
    python gpu/rebuild_derived.py --from-notebook nb.ipynb  # offline
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fetch_upstream  # noqa: E402  (same directory)


def sha(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def upstream_files(nb):
    out = {}
    for src in fetch_upstream.cells(nb):
        first, _, body = src.partition("\n")
        parts = first.split()
        if len(parts) == 2 and parts[0] == "%%writefile":
            out[parts[1]] = body.replace("\r\n", "\n")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from-notebook")
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    edits = json.load(open(os.path.join(HERE, "derived_edits.json"), encoding="ascii"))
    tmp = None
    try:
        if a.from_notebook:
            nb = a.from_notebook
        else:
            if shutil.which("kaggle") is None:
                sys.exit("Kaggle CLI not found: pip install kaggle, or pass --from-notebook")
            tmp = tempfile.mkdtemp(prefix="nvarc_")
            nb = fetch_upstream.pull(tmp)
        files = upstream_files(nb)
        ok = True
        for name, spec in edits["files"].items():
            up = files.get(spec["upstream"])
            if up is None or sha(up) != spec["upstream_sha256"]:
                print(f"UPSTREAM CHANGED or missing: {spec['upstream']}; cannot rebuild {name}")
                ok = False
                continue
            lines = up.splitlines(True)
            text = "".join(
                "".join(lines[op[1]:op[2]]) if op[0] == "copy" else "".join(op[1]) for op in spec["ops"]
            )
            good = sha(text) == spec["sha256"]
            with open(os.path.join(a.out, name), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
            print(f"{'ok     ' if good else 'MISMATCH'} {name}  sha256 {sha(text)[:16]}")
            ok = ok and good
        sys.exit(0 if ok else 1)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
