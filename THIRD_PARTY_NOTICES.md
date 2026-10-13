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
| ARC-AGI-2 data | ARC Prize Foundation; the competition rules list it as Apache 2.0 | not redistributed; download from Kaggle |

Upstream sources:

- NVARC: Ivan Sorokin and Jean-Francois Puget, "NVARC solution to ARC-AGI-2 2025", ARC Prize 2025 (first place).
  Code and paper: github.com/1ytic/NVARC; Kaggle notebook linked from arcprize.org/competitions/2025.
- The ARChitects: Daniel Franzen, Jan Disselhoff, David Hartmann, "The LLM ARChitect: Solving ARC-AGI Is A Matter
  of Perspective", ARC Prize 2024. Code: github.com/da-fr/arc-prize-2024, Apache License 2.0
  (NOTICE: "Kaggle ARC Prize 2024 Submission Code, Copyright 2024 Daniel Franzen and Jan Disselhoff").

The derived files keep NVARC's logic so that the measurements describe the real system. If you are an upstream
author and want any of it removed or attributed differently, open an issue and it will be done.
