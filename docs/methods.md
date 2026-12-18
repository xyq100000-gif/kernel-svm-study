# From a training partition to an executable file

## What was fixed

The [decision protocol](design.md) separates three questions. Can the radial model beat the wide binary network at 4 KiB on pen inputs? Which file does development select for each storage budget? What happens when inputs or training decisions change? These have different answers.

The prior optical study had already used its evaluation data. This version treats those 1,797 images as a retrospective comparison. The 3,498-row pen test partition was new to this study. Both ZIP files contain all partitions. The [source builder](../data/verify.py) has a training-only mode. The [learner](../parity/train.py) and [development lock](../results/selection.json) use training members. The [pre-test inventory](../results/pretest.json) records local hashes of the evaluation plan, source and models before evaluating the new partition. It was a local design freeze with no third-party timestamp.

The UNIPEN group tokens restart within each file. The first evaluation exposed that detail. A source check was corrected as documented in [data provenance](../data/README.md). It did not alter the chosen models. The stronger grouping audit, [seed and group checks](seedcheck.md), [joint sign bounds](box.md) and native timing analyses are follow-ups. All public test rows are now accessible. A future claim of independent replication needs new data.

## Training and selection

- Use the supplied integer features divided by the maximum in the format, 16 or 100. Fit separate models for both tasks. Classify odd when the score is strictly positive. Primary training targets are binary. Stratification can use digit identity. The ten-logit challenger has extra supervision.
- Average the two parity recalls to obtain balanced accuracy (BA). Pool the out-of-fold predictions first. The [outer folds](../results/folds.csv) on pen keep ten reconstructed writer groups out at once. Optical folds stratify by digit because group codes are unavailable. Training-only exploration preceded the final runs, so the development estimates include selection.
- [Kernel fits](kernel_design.md) select a Gaussian SVM teacher by an inner search. A smaller student imitates its scores. Compare random and greedy dictionaries with bounded centre optimisation that analytically refits coefficients. Refit after centre quantisation and check the objective on the decoded model. [The training screen](../results/kernel_screen.csv) retains 102 pilot records. A [hard-target alternative](kernel_followup.md) missed 20 optical and 30 pen cases against 18 and 21 for the original 4 KiB students. This comparison spans both targets and training objective. It is not evidence that every form of direct supervision is worse.
- [Neural fits](neural_design.md) compare the same trained network before and after eight-bit encoding, then spend the released space on extra hidden units. A fourth candidate sums evidence for odd and even digits across ten outputs. A [separate augmentation experiment](augmentation.md) holds the update count and width fixed and changes which optical view is seen in training. The four translations were produced from real bitmaps using zero fill. Vertical shifts can remove ink.
- [The fixed rule](../results/selection.json) maximises development BA, breaking ties by size and method. Across budgets, it also finds the smallest file within 0.50 percentage points of the best development BA. Results for the [selected and unselected files](../results/scores.csv) remain available. The reference seed is 221. [Seeds 222–225](../results/replicas.csv) vary neural initialisation and random dictionary selection, with deterministic fits shared.
- The [primary difference](../results/writer_contrast.json) compares paired outcomes on pen examples. Resample 14 whole groups with replacement 10,000 times. Recompute both recalls inside each draw. The bootstrap interval conditions on the fitted files. [An exploratory exact test](seedcheck.md) swaps all outcomes within each group together, under a different assumption. Repeated starts cannot increase the number of writers.

## An optional review rule

Use the lower empirical 10th percentile of absolute development margins for each method and budget. Send ties and smaller magnitudes to review. A score magnitude is model-specific and uncalibrated. [Review counts](../results/review.csv) include the external eight-byte cutoff in `threshold_bytes`. An illustrative extra rule can exceed the original storage allowance. For instance, the 1,020-byte pen RBF reaches 1,028 bytes. A working system would need separate rule storage or a smaller model. No review cost or human correction was observed.

At 4 KiB, the refined pen rule routes 294 examples to review, including 20 errors. One error remains in 3,204 automatic predictions. For optical, the same selection principle sends 349 of 1,797 to review. A 10% development quantile cannot guarantee 10% operational demand.

## Reproduction

The commands below assume a newly activated environment at the repository root. Reference runs used CPython 3.14.3 on Windows x64 with one numerical thread. The Python application never needs a compiler. Package installation and the optional source download require network access. Model fitting and the reader work offline with the dependencies present.

```sh
python -m pip install -r requirements.txt
python reproduce.py
python reproduce.py --full
```

The fast check runs the tests, replays reported classifications, checks the integer witnesses, timing metadata and group calculations, then compares the reader with its rebuilt bytes. Full mode trains into temporary directories, repeats both design screens and additional fits, compares the development artefacts, reruns the evaluation and reconstructs the box and witness tables. It typically takes several minutes on the reference host. Solver and numerical library changes can break exact byte comparisons even with similar metrics. Investigate differences before replacing results.

```sh
python -m pip install -r requirements-intervals.txt
python reproduce.py --full --intervals
```

This adds the [independent high-precision RBF checks](box.md). For optional re-extraction follow the [archive instructions](../data/README.md). For individual stages use new output paths.

```sh
python -m parity fit --out runs/training
python -m parity evaluate --fit runs/training --out runs/test
python -m parity export --id pen-4096-refined-221 --out runs/pen.par3
python -c "import pathlib as p; f=p.Path('data/pen.test.csv'); print(f.read_text().splitlines()[0].rsplit(',',1)[0])" > runs/row.csv
python -m parity predict --model runs/pen.par3 --input runs/row.csv
```

The last example uses a shell with UTF-8 redirection. For other shells write an ASCII CSV with exactly 16 pen coordinates or 64 optical counts, no header or digit label. The first pen prediction is even with score approximately −2.31906. [PAR3](native.md) is a little-endian format. [The model catalogue](../results/portable.json) contains 48 compact files, four teacher controls and 40 additional starts. [Supplementary files](../results/additional.json) contain two alternate fits and five augmented networks. Model IDs identify the task, budget, method and seed.

## Deployment checks

[The C99 evaluator](native.md) uses a caller-owned workspace. The C reference comparisons used Zig cc 0.14.1 on a Windows x64 laptop with an Intel Core Ultra 9 275HX. All 127,080 compact test decisions matched Python. The maximum absolute score discrepancy was below $3\times10^{-12}$. [Unpinned results](../results/timing.csv) and [logical CPU 2](../results/timing_pinned.csv) report three runs each. Other processes and power settings were uncontrolled. Report the median of the three run medians. Each run uses 31 timed batches of 256 inputs with three warm-up batches. These are per-row **batch averages**. Benchmark wall-clock values cannot be reconstructed by a deterministic check.

```sh
python native/check.py --cc zig --self-test
python native/check.py --cc zig --self-test --soft-float
python native/check.py --cc zig --split test
python native/check.py --cc zig --split test --benchmark --out runs/native.csv
```

Use a compatible compiler name in place of `zig` if needed. Add `--cpu 2` only where supported. The [browser check](../presentation/check.cjs) uses Node, Playwright and Edge, with `BROWSER_PATH` as an alternative executable path and `PYTHON` for the active Python interpreter.

```sh
node presentation/check.cjs
```

The reader test exercises both languages and five widths, verifies CSV and model downloads, edits both input types, checks all 807 flips and compares all 127,080 model scores against Python. The application itself has no Node or Playwright dependency. [Build verification](../presentation/build.py) needs only the Python standard library. The PDF is a rendering of [the print edition](../presentation/brief.html).
