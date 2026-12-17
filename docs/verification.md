# Verification

Run all commands from the repository root. The [project home](../README.md) describes installation.

| Command | What it checks |
| --- | --- |
| `python -m unittest discover -s tests` | Grouping, held-out perturbation with fixed training indices, RBF and Fourier identities, Nyström reconstruction, compressed margins, least-squares selection, invalid inputs, binary sizes and decoding |
| `python -m kernellab.verify` | Rebuild budget choices from recorded inner scores, check confusion matrices, file limits and independent predictions on all digit test examples |
| `python reproduce.py --out runs/check` | Run the tests, refit the development and transfer experiments in a new directory, verify them and compare results with the reference bytes after line-ending normalisation |
| `python data/verify_sources.py` | Optional online check against the upstream UCI archives |
| `python presentation/build.py` | Rebuild the offline reader in memory and compare it with the published file. Add `--out preview.html` to write a new copy. |

The optional browser check uses Node.js and Playwright 1.62.1. Make the Playwright package available to Node, then run `node presentation/check.cjs runs/browser` using Edge or specify a Chromium executable in `BROWSER_PATH`. It checks two languages at five screen widths, the controls, exports, digit examples and absence of network requests. A separate full-label verification can use `CHECK_DIGITS` pointing to a local JSON object with 1,797 rows under `x` and Python-predicted 0/1 labels under `pred`. The [print source](../presentation/brief.html) is a fixed narrative snapshot. Use A4, no margins and background graphics for local printing.

## Result tables

* [Outer folds](../results/folds.csv) have 960 rows from three tasks, 20 splits, eight methods and two precisions. A 32-bit evaluation reuses the 64-bit fit. The training margin agreement check precedes casting.
* [Fixed models](../results/models.csv) aggregate the folds. [Selection policies](../results/policy.csv) choose among the candidates separately per training set, then summarise the held-out scores. Neither table includes the later reduction.
* [Map draws](../results/redraws.csv) vary only the random basis given the split and training-selected hyperparameters.
* [Reduced scores](../results/compression.csv) use the saved training-selected RBF parameters. Each method, fold, budget and encoding has one row. Statistics for random centres average five controls per row. In that table, a change counts a sign flip from encoding a fixed reduced score. A disagreement compares the decoded prediction with the exact teacher.
* [Transfer](../results/transfer.csv), [digit errors](../results/digits.csv) and [example bundle](../results/demo.json) cover the separate odd/even experiment. Only the exported binary has the reported 4,056-byte size.
* [Timing](../results/timing.csv) is excluded from deterministic comparisons. It includes the number of calls per block, decoded numerical bytes and microseconds per call. The [protocol](methods.md) defines the scope.
