# Third-party notices

This repository measures NVARC, the ARC Prize 2025 winning solution, as people actually run it. The solver core is
therefore not this project's work. No file of NVARC's is redistributed here, changed or unchanged.
`gpu/fetch_upstream.py` downloads NVARC's unchanged files from the public Kaggle notebook they came from and checks
them against the exact versions every measurement was taken with. The two instrumented files are stored as an edit
script (`gpu/derived_edits.json`: line ranges to copy from NVARC's files, plus the lines this project adds), and
`gpu/rebuild_derived.py` rebuilds them from the same notebook and checks the result byte for byte.

| file | origin | in this repository |
|---|---|---|
| `gpu/arc_loader.py` | NVARC inference code, unchanged, as published in the public Kaggle notebook "NVARC winning solution 2025 - 4xL4s" (kaggle.com/code/kaiserm/nvarc-winning-solution-2025-4xl4s). It shares part of its structure with the ARChitects' ARC Prize 2024 `arc_loader.py` (Apache-2.0) | not included; `python gpu/fetch_upstream.py` |
| `gpu/arc_decoder.py` | same source, unchanged | not included; `python gpu/fetch_upstream.py` |
| `gpu/arc_solver_traced.py` | derived from the solver cell of the same notebook. The telemetry, budget controller, staged screening and the batch-index fix are this project's; the training and decoding logic is NVARC's | not included as a file; `python gpu/rebuild_derived.py` |
| `gpu/starter_traced.py` | derived from the same notebook's starter cell; queue ordering and telemetry added | not included as a file; `python gpu/rebuild_derived.py` |
| base model `sorokin/qwen3_4b_grids15_sft139` | Kaggle model by NVARC; the Kaggle model instance lists "Apache 2.0" | not redistributed |
| `sorokin/pip-install-unsloth-flash-patch` | Kaggle notebook used as an environment source | not redistributed |
| ARC-AGI-2 test outputs | ARC Prize Foundation, github.com/arcprize/ARC-AGI-2, Apache License 2.0 (`LICENSES/Apache-2.0.txt`) | included, re-encoded as hexadecimal strings, in the `truth` field of the three `results/profile_*.json` files (172 evaluation outputs in two of them, 1,076 training outputs in the third) |
| ARC-AGI-2 task files (inputs and demonstrations) | same source and licence | not included; download from Kaggle or the repository above |

## Licences, verified 3 November 2026

Checked from the sources themselves rather than inferred from the competition rules, because an
earlier version of this file argued from the ARC Prize open-sourcing requirement, which is a reason
the code is public and not a licence.

- The Kaggle notebook the NVARC files are fetched from,
  `sorokin/arc2-qwen3-unsloth-flash-lora-batch4-queue` by Ivan Sorokin, one of the two NVARC
  authors, **displays Apache License 2.0**. Its metadata lists `competition_sources:
  ['arc-prize-2025']`, so it is the 2025 entry itself.
- `kaiserm/nvarc-winning-solution-2025-4xl4s`, the copy this project's instructions point at,
  **displays no licence of its own**. Comparing code cells against the Sorokin notebook gives a
  99.76% match, 36,200 characters against 36,039, so it is a near-verbatim fork of an Apache-2.0
  notebook rather than an independent work of unknown provenance.
- `sorokin/pip-install-unsloth-flash-patch`, the environment source, **Apache License 2.0**.
- The base model `sorokin/qwen3_4b_grids15_sft139`, **Apache License 2.0**.
- The authors' own GitHub mirror, `github.com/1ytic/NVARC`, **carries no licence file at all**.
  Stated plainly because it cuts against the convenient answer: the permissive licence is on the
  Kaggle artifacts, not on the repository.

None of this changes what is in this repository, which is the point. **No NVARC file is
redistributed here**, unchanged or modified. `gpu/fetch_upstream.py` downloads them from Kaggle at
use time and the derived files are rebuilt from an edit script, so a reader obtains the upstream
code from the upstream publisher under whatever terms that publisher sets.

Upstream sources:

- NVARC: Ivan Sorokin and Jean-Francois Puget, "NVARC solution to ARC-AGI-2 2025", ARC Prize 2025 (first place).
  Code and paper: github.com/1ytic/NVARC; Kaggle notebook linked from arcprize.org/competitions/2025.
- The ARChitects: Daniel Franzen, Jan Disselhoff, David Hartmann, "The LLM ARChitect: Solving ARC-AGI Is A Matter
  of Perspective", ARC Prize 2024. Code: github.com/da-fr/arc-prize-2024, Apache License 2.0
  (NOTICE: "Kaggle ARC Prize 2024 Submission Code, Copyright 2024 Daniel Franzen and Jan Disselhoff").

The derived files keep NVARC's logic so that the measurements describe the real system. If you are an upstream
author and want any of it removed or attributed differently, open an issue and it will be done.
