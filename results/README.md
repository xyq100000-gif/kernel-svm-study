# Results directory

This folder stores the generated artifacts referenced by the main README.

## Figures

- `figures/spiral_decision_boundaries.png`: side-by-side decision boundaries on the most nonlinear synthetic task.
- `figures/spiral_kernel_expansion_heatmap.png`: validation heatmap for the from-scratch kernel-expansion model.
- `figures/spiral_exact_rbf_heatmap.png`: validation heatmap for the exact RBF SVM baseline.
- `figures/rff_scaling_accuracy_ionosphere.png`: accuracy trend as the Random Fourier Feature dimension grows.
- `figures/rff_scaling_runtime_ionosphere.png`: runtime trend for the RFF scaling experiment.
- `figures/real_benchmark_accuracy.png`: repeated-evaluation mean accuracy on the real datasets.
- `figures/real_benchmark_runtime.png`: repeated-evaluation mean fit time on the real datasets.
- `figures/real_nonlinearity_gain.png`: gain of nonlinear methods over the linear SVM baseline.

## Tables

- `tables/real_benchmark_summary.csv`: main repeated-evaluation summary across real datasets.
- `tables/real_benchmark_raw.csv`: raw per-repeat outputs for the real-data experiments.
- `tables/real_benchmark_accuracy_table.md`: GitHub-friendly accuracy table.
- `tables/real_benchmark_macro_f1_table.md`: GitHub-friendly macro-F1 table.
- `tables/real_benchmark_runtime_table.md`: GitHub-friendly runtime table.
- `tables/synthetic_results.csv`: single-seed synthetic-task results used for the decision-boundary figures.
- `tables/synthetic_repeated_raw.csv`: raw per-seed synthetic results.
- `tables/synthetic_repeated_summary.csv`: aggregated synthetic summary over multiple seeds.
- `tables/synthetic_accuracy_table.md`: compact synthetic accuracy summary (mean ± std when repeated results are available).
- `tables/nonlinearity_gain_summary.md`: accuracy gains of nonlinear methods over the linear SVM baseline.
- `tables/hyperparameter_selection_summary.md`: most frequently selected hyperparameters across repeats.
- `tables/rff_scaling_ionosphere.csv`: exact-vs-approximate kernel scaling experiment on Ionosphere.

Chunked rerun helpers live in `scripts/run_real_one_repeat.py`, `scripts/aggregate_real_repeats.py`, and `scripts/aggregate_synthetic_seeds.py`.
