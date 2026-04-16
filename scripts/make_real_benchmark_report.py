
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


MODEL_ORDER = [
    "logistic_regression",
    "linear_svm",
    "exact_rbf_svm",
    "kernel_expansion",
    "rff_linear_svm",
    "mlp",
]

MODEL_DISPLAY = {
    "logistic_regression": "Logistic",
    "linear_svm": "Linear SVM",
    "exact_rbf_svm": "Exact RBF SVM",
    "kernel_expansion": "Kernel Expansion",
    "rff_linear_svm": "RFF + Linear SVM",
    "mlp": "1-hidden-layer MLP",
}


def format_pm(mean: float, std: float) -> str:
    return f"{mean:.3f} ± {std:.3f}"


def build_markdown_table(summary_df: pd.DataFrame, metric: str) -> str:
    metric_mean = f"{metric}_mean"
    metric_std = f"{metric}_std"
    pivot = summary_df.copy()
    pivot["formatted"] = [format_pm(m, s) for m, s in zip(pivot[metric_mean], pivot[metric_std])]
    table = pivot.pivot(index="dataset", columns="model", values="formatted").reindex(columns=MODEL_ORDER)
    table = table.rename(columns=MODEL_DISPLAY).rename(index=lambda x: x.replace("_", " ").title())
    return table.to_markdown()


def make_pivot_csv(summary_df: pd.DataFrame, metric: str, output_path: Path) -> None:
    metric_mean = f"{metric}_mean"
    metric_std = f"{metric}_std"
    pivot = summary_df.copy()
    pivot["formatted"] = [format_pm(m, s) for m, s in zip(pivot[metric_mean], pivot[metric_std])]
    table = pivot.pivot(index="dataset", columns="model", values="formatted").reindex(columns=MODEL_ORDER)
    table = table.rename(columns=MODEL_DISPLAY).rename(index=lambda x: x.replace("_", " ").title())
    table.to_csv(output_path)


def make_bar_plot(summary_df: pd.DataFrame, metric: str, ylabel: str, output_path: Path, log_scale: bool = False) -> None:
    metric_mean = f"{metric}_mean"
    datasets = list(summary_df["dataset"].unique())
    n_models = len(MODEL_ORDER)
    x = range(len(datasets))
    width = 0.12

    plt.figure(figsize=(11, 5))
    for i, model in enumerate(MODEL_ORDER):
        sub = summary_df[summary_df["model"] == model].set_index("dataset").reindex(datasets)
        positions = [j + (i - (n_models - 1) / 2) * width for j in x]
        plt.bar(positions, sub[metric_mean].to_numpy(), width=width, label=MODEL_DISPLAY[model])

    plt.xticks(list(x), [d.replace("_", " ").title() for d in datasets])
    plt.ylabel(ylabel)
    if log_scale:
        plt.yscale("log")
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main(summary_csv: Path, tables_dir: Path, figures_dir: Path):
    summary_df = pd.read_csv(summary_csv)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    accuracy_md = build_markdown_table(summary_df, "accuracy")
    f1_md = build_markdown_table(summary_df, "macro_f1")
    runtime_md = build_markdown_table(summary_df, "fit_time_sec")

    (tables_dir / "real_benchmark_accuracy_table.md").write_text(accuracy_md)
    (tables_dir / "real_benchmark_macro_f1_table.md").write_text(f1_md)
    (tables_dir / "real_benchmark_runtime_table.md").write_text(runtime_md)

    make_pivot_csv(summary_df, "accuracy", tables_dir / "real_benchmark_accuracy_table.csv")
    make_pivot_csv(summary_df, "macro_f1", tables_dir / "real_benchmark_macro_f1_table.csv")
    make_pivot_csv(summary_df, "fit_time_sec", tables_dir / "real_benchmark_runtime_table.csv")

    make_bar_plot(summary_df, "accuracy", "Mean test accuracy", figures_dir / "real_benchmark_accuracy.png")
    make_bar_plot(summary_df, "fit_time_sec", "Mean fit time (s)", figures_dir / "real_benchmark_runtime.png", log_scale=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--tables-dir", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, required=True)
    args = parser.parse_args()
    main(args.summary_csv, args.tables_dir, args.figures_dir)
