# When Do Kernel Methods Win?

This repository studies when nonlinear kernel methods provide meaningful advantages over linear classifiers, and how much of that benefit can be recovered by approximate kernel features.

The central question is:

> **When does an exact RBF kernel meaningfully outperform linear baselines, and how much of that gain can be recovered by cheaper approximate kernel features?**

![Project overview](assets/github_overview.png)

## Project snapshot

- **From scratch:** a linear SVM in PyTorch and a kernel-space large-margin estimator, `KernelExpansionSVMEstimator`.
- **Baselines:** exact RBF SVM (`sklearn.svm.SVC`), logistic regression, and a 1-hidden-layer MLP.
- **Approximation:** Random Fourier Features (RFF) plus a linear SVM.
- **Evaluation:** synthetic nonlinear tasks aggregated over multiple seeds, repeated real-data benchmarks, runtime summaries, and hyperparameter summaries.

## Main findings

### 1. Kernel methods dominate when the boundary is clearly nonlinear

From [`results/tables/synthetic_accuracy_table.md`](results/tables/synthetic_accuracy_table.md), aggregated over **4 random seeds**:

| dataset   | Linear SVM    | Exact RBF SVM   | Kernel Expansion   | RFF + Linear SVM   |
|:----------|:--------------|:----------------|:-------------------|:-------------------|
| Circles   | 0.473 ± 0.036 | 0.996 ± 0.008   | 1.000 ± 0.000      | 1.000 ± 0.000      |
| Moons     | 0.869 ± 0.025 | 0.925 ± 0.033   | 0.931 ± 0.016      | 0.935 ± 0.014      |
| Spiral    | 0.612 ± 0.014 | 1.000 ± 0.000   | 0.998 ± 0.004      | 0.858 ± 0.014      |

On **Circles** and **Spiral**, a linear boundary is plainly inadequate, and both exact and approximate kernel methods recover large accuracy gains.

### 2. On real data, nonlinear gains are real but conditional

From [`results/tables/real_benchmark_accuracy_table.md`](results/tables/real_benchmark_accuracy_table.md), based on **5 outer repeats**:

| dataset       | Logistic      | Linear SVM    | Exact RBF SVM   | Kernel Expansion   | RFF + Linear SVM   | 1-hidden-layer MLP   |
|:--------------|:--------------|:--------------|:----------------|:-------------------|:-------------------|:---------------------|
| Breast Cancer | 0.974 ± 0.014 | 0.970 ± 0.013 | 0.970 ± 0.016   | 0.961 ± 0.019      | 0.968 ± 0.016      | 0.933 ± 0.038        |
| Ionosphere    | 0.876 ± 0.036 | 0.893 ± 0.039 | 0.924 ± 0.027   | 0.910 ± 0.038      | 0.921 ± 0.016      | 0.803 ± 0.030        |

The comparison is intentionally restrained:

- On **Breast Cancer**, nonlinear structure adds little; simple linear baselines already perform as well as anything else.
- On **Ionosphere**, exact and approximate kernel methods both beat the linear baselines.
- The value of kernels is therefore **data-dependent**, not automatic.

### 3. Approximate kernels recover much of the nonlinear gain

From [`results/tables/nonlinearity_gain_summary.md`](results/tables/nonlinearity_gain_summary.md):

- On **Ionosphere**, exact RBF improves over linear SVM by about **+0.031** accuracy.
- On the same dataset, **RFF recovers about +0.028**, which is close to the exact-kernel gain.
- On strongly nonlinear synthetic tasks, the gains are much larger.

Approximation is therefore worth discussing as a **trade-off**, not as a guaranteed win.

### 4. The from-scratch kernel-expansion model is informative, not computationally competitive

From [`results/tables/real_benchmark_runtime_table.md`](results/tables/real_benchmark_runtime_table.md):

- On **Breast Cancer**, `KernelExpansionSVMEstimator` takes about **15.057 ± 0.321 s**, versus **0.003 ± 0.000 s** for the exact RBF SVM baseline.
- On **Ionosphere**, the same qualitative pattern remains.

The from-scratch model is included to make the formulation explicit and inspectable, not to outperform highly optimized library solvers on speed.

## Technical note on formulation

The estimator named `KernelExpansionSVMEstimator` optimizes a kernel-space large-margin objective in expansion form. That is distinct from the exact constrained dual SVM, so the implementation is named to match the optimization problem it actually solves.

This distinction is deliberate. The repository is meant to be technically precise about formulation and naming.

## Repository layout

```text
kernel-svm-study/
├── README.md
├── Makefile
├── requirements.txt
├── data/
├── src/
├── scripts/
├── tests/
├── results/
└── assets/
```

## Quick start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run tests:

```bash
make test
```

Run synthetic experiments:

```bash
make synthetic
```

Run the full pipeline:

```bash
make full ION_MAT=data/ion.mat REPEATS=5 SEED=7
```

If you prefer direct commands:

```bash
python scripts/run_full_pipeline.py --ion-mat-path data/ion.mat --repeats 5 --seed 7
```

## Reproducibility options

The default `make full` path runs everything in one shot. For slower environments, the repo also supports **chunked reruns**:

```bash
python scripts/run_real_one_repeat.py --repeat-index 0 --seed 7 --ion-mat-path data/ion.mat --output-path results/tables/chunk_real_repeat_0.csv
python scripts/aggregate_real_repeats.py
```

Synthetic repeats can be run in a single command:

```bash
python scripts/run_synthetic_repeated.py --seeds 7 11 13 17
```

Or aggregated from per-seed chunk files:

```bash
python scripts/aggregate_synthetic_seeds.py
```

These helper scripts allow the experiments to be rerun more robustly on constrained machines without changing the evaluation definitions.

## Data note

This repository does **not** redistribute `ion.mat`.

To rerun the real-data benchmarks, place a compatible file at:

```text
data/ion.mat
```

The loader expects MATLAB variables named `xTr`, `xTe`, `yTr`, and `yTe`. More detail is in [`data/README.md`](data/README.md).

## Scope

This is **not** a claim of methodological novelty.

It is an empirical methods study designed to compare linear, exact-kernel, and approximate-kernel classifiers under a shared evaluation pipeline, with an emphasis on:

- from-scratch implementation,
- formulation-aware naming,
- controlled baseline comparison,
- repeated evaluation,
- and clear statements about where nonlinear methods help and where they do not.
