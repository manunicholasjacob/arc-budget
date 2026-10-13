"""Fetch the two NVARC files this repository does not redistribute.

`gpu/arc_loader.py` and `gpu/arc_decoder.py` are NVARC's code, unchanged. They are
pulled from the public Kaggle notebook they were copied from and checked against
the hashes of the exact versions every measurement here was taken with.

    python gpu/fetch_upstream.py            # needs the Kaggle CLI and ~/.kaggle/kaggle.json
    python gpu/fetch_upstream.py --from-notebook path/to/notebook.ipynb   # offline

After this, `kaggle/build_gpu_notebook.py` and `colab/build_colab_ttt_sweep.py`
can regenerate the GPU notebooks. None of the analysis in `check.py` needs these
files: it runs from the committed traces.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

KERNEL = "kaiserm/nvarc-winning-solution-2025-4xl4s"
# sha256 of the file text with LF line endings, as used for every run in runs/.
PINNED = {
    "arc_loader.py": "d01cd56167e534ae156706ef62ab11662fc7b403964614a7a55131940bde970c",
    "arc_decoder.py": "965cfd910777d9bbec9681c6c15c5e2ea3924569734248046f5e58f16cb28222",
}
HERE = os.path.dirname(os.path.abspath(__file__))


def cells(nb_path):
    nb = json.load(open(nb_path, encoding="utf-8"))
    for c in nb.get("cells", []):
        src = c.get("source", "")
        yield src if isinstance(src, str) else "".join(src)


def extract(nb_path):
    """Return {filename: text} for the %%writefile cells this repo needs."""
    found = {}
    for src in cells(nb_path):
        first, _, body = src.partition("\n")
        parts = first.split()
        if len(parts) == 2 and parts[0] == "%%writefile" and parts[1] in PINNED:
            found[parts[1]] = body.replace("\r\n", "\n")
    return found


def pull(tmp):
    cmd = ["kaggle", "kernels", "pull", KERNEL, "-p", tmp]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    nbs = [f for f in os.listdir(tmp) if f.endswith(".ipynb")]
    if not nbs:
        sys.exit(f"no notebook downloaded from {KERNEL}")
    return os.path.join(tmp, nbs[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from-notebook", help="use a notebook already on disk instead of the Kaggle CLI")
    ap.add_argument("--out", default=HERE, help="where to write the files (default: gpu/)")
    a = ap.parse_args()

    tmp = None
    try:
        if a.from_notebook:
            nb = a.from_notebook
        else:
            if shutil.which("kaggle") is None:
                sys.exit("Kaggle CLI not found: pip install kaggle, or pass --from-notebook")
            tmp = tempfile.mkdtemp(prefix="nvarc_")
            nb = pull(tmp)
        files = extract(nb)
        ok = True
        for name, want in PINNED.items():
            if name not in files:
                print(f"MISSING {name}: no '%%writefile {name}' cell in {nb}")
                ok = False
                continue
            text = files[name]
            got = hashlib.sha256(text.encode("utf-8")).hexdigest()
            with open(os.path.join(a.out, name), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
            if got == want:
                print(f"ok      {name}  sha256 {got[:16]} matches the measured version")
            else:
                print(f"CHANGED {name}  sha256 {got[:16]} != {want[:16]}: the upstream notebook has a "
                      f"newer version; results in runs/ were taken with the pinned one")
                ok = False
        sys.exit(0 if ok else 1)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
