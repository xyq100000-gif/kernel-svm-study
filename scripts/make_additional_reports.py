from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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


def build_synthetic_tables(tables_dir: Path) -> None:
    repeated_summary_csv = tables_dir / "synthetic_repeated_summary.csv"
    if repeated_summary_csv.exists():
        df = pd.read_csv(repeated_summary_csv).copy()
        table = (
            df.assign(display=lambda x: x.apply(lambda r: format_pm(r["accuracy_mean"], r["accuracy_std"]), axis=1))
            .pivot(index="dataset", columns="model", values="display")
        )
    else:
        df = pd.read_csv(tables_dir / "synthetic_results.csv").copy()
        table = df.pivot(index="dataset", columns="model", values="accuracy")
    ordered_cols = [c for c in ["linear_svm", "exact_rbf_svm", "kernel_expansion", "rff_linear_svm"] if c in table.columns]
    table = table.reindex(columns=ordered_cols)
    table = table.rename(columns=MODEL_DISPLAY).rename(index=lambda x: x.replace("_", " ").title())
    table.to_csv(tables_dir / "synthetic_accuracy_table.csv")
    if repeated_summary_csv.exists():
        (tables_dir / "synthetic_accuracy_table.md").write_text(table.to_markdown())
    else:
        (tables_dir / "synthetic_accuracy_table.md").write_text(table.to_markdown(floatfmt=".3f"))


def build_hyperparameter_summary(raw_csv: Path, tables_dir: Path) -> None:
    raw = pd.read_csv(raw_csv)
    param_cols = [c for c in raw.columns if c.startswith("best_")]
    rows = []
    for (dataset, model), group in raw.groupby(["dataset", "model"]):
        sub = group[param_cols].copy()
        for c in param_cols:
            sub[c] = sub[c].fillna("NA").astype(str)
        combo = sub.apply(lambda r: ", ".join(f"{col[5:]}={r[col]}" for col in param_cols if r[col] != "NA"), axis=1)
        mode_value = combo.value_counts().index[0] if not combo.empty else ""
        mode_count = int(combo.value_counts().iloc[0]) if not combo.empty else 0
        rows.append({
            "dataset": dataset,
            "model": model,
            "most_frequent_selection": mode_value if mode_value else "NA",
            "count": mode_count,
            "n_repeats": len(group),
        })
    out = pd.DataFrame(rows).sort_values(["dataset", "model"]).reset_index(drop=True)
    out["model"] = out["model"].map(lambda x: MODEL_DISPLAY.get(x, x))
    out["dataset"] = out["dataset"].map(lambda x: x.replace("_", " ").title())
    out.to_csv(tables_dir / "hyperparameter_selection_summary.csv", index=False)
    (tables_dir / "hyperparameter_selection_summary.md").write_text(out.to_markdown(index=False))


def build_nonlinearity_gain(real_summary_csv: Path, tables_dir: Path, figures_dir: Path) -> None:
    real = pd.read_csv(real_summary_csv)
    repeated_summary_csv = tables_dir / "synthetic_repeated_summary.csv"
    if repeated_summary_csv.exists():
        syn = pd.read_csv(repeated_summary_csv)
        syn_linear = syn[syn["model"] == "linear_svm"][["dataset", "accuracy_mean"]].rename(columns={"accuracy_mean": "linear_accuracy"})
        syn_cmp = syn[syn["model"].isin(["exact_rbf_svm", "kernel_expansion", "rff_linear_svm"])][["dataset", "model", "accuracy_mean"]]
    else:
        syn = pd.read_csv(tables_dir / "synthetic_results.csv")
        syn_linear = syn[syn["model"] == "linear_svm"][["dataset", "accuracy"]].rename(columns={"accuracy": "linear_accuracy"})
        syn_cmp = syn[syn["model"].isin(["exact_rbf_svm", "kernel_expansion", "rff_linear_svm"])][["dataset", "model", "accuracy"]].rename(columns={"accuracy": "accuracy_mean"})

    real_linear = real[real["model"] == "linear_svm"][["dataset", "accuracy_mean"]].rename(columns={"accuracy_mean": "linear_accuracy"})
    real_cmp = real[real["model"].isin(["exact_rbf_svm", "kernel_expansion", "rff_linear_svm"])][["dataset", "model", "accuracy_mean"]]
    real_gain = real_cmp.merge(real_linear, on="dataset", how="left")
    real_gain["accuracy_gain_over_linear"] = real_gain["accuracy_mean"] - real_gain["linear_accuracy"]
    real_gain["split"] = "real"

    syn_gain = syn_cmp.merge(syn_linear, on="dataset", how="left")
    syn_gain["accuracy_gain_over_linear"] = syn_gain["accuracy_mean"] - syn_gain["linear_accuracy"]
    syn_gain["split"] = "synthetic"

    gain = pd.concat([real_gain, syn_gain], ignore_index=True)
    gain["dataset_display"] = gain["dataset"].map(lambda x: x.replace("_", " ").title())
    gain["model_display"] = gain["model"].map(MODEL_DISPLAY)
    gain.to_csv(tables_dir / "nonlinearity_gain_summary.csv", index=False)

    gain_md = gain[["split", "dataset_display", "model_display", "accuracy_gain_over_linear"]].copy()
    gain_md = gain_md.rename(columns={
        "split": "split",
        "dataset_display": "dataset",
        "model_display": "model",
        "accuracy_gain_over_linear": "accuracy gain over linear SVM",
    })
    (tables_dir / "nonlinearity_gain_summary.md").write_text(gain_md.to_markdown(index=False, floatfmt=".3f"))

    real_plot = gain[gain["split"] == "real"].copy()
    datasets = list(dict.fromkeys(real_plot["dataset_display"]))
    models = ["exact_rbf_svm", "kernel_expansion", "rff_linear_svm"]
    x = np.arange(len(datasets))
    width = 0.22
    plt.figure(figsize=(8, 4.5))
    for i, model in enumerate(models):
        sub = real_plot[real_plot["model"] == model].set_index("dataset_display").reindex(datasets)
        plt.bar(x + (i - 1) * width, sub["accuracy_gain_over_linear"].to_numpy(), width=width, label=MODEL_DISPLAY[model])
    plt.axhline(0.0, linewidth=1)
    plt.xticks(x, datasets)
    plt.ylabel("Accuracy gain over linear SVM")
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(figures_dir / "real_nonlinearity_gain.png", dpi=200)
    plt.close()


def main(results_dir: Path) -> None:
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    build_synthetic_tables(tables_dir)
    build_hyperparameter_summary(tables_dir / "real_benchmark_raw.csv", tables_dir)
    build_nonlinearity_gain(tables_dir / "real_benchmark_summary.csv", tables_dir, figures_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    main(args.results_dir)
