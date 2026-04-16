from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from src.baselines import ExactRBFSVMBaseline
from src.datasets import get_synthetic_datasets
from src.kernels import compute_kernel
from src.metrics import classification_metrics
from src.model_selection import grid_search_binary_classifier
from src.models import KernelExpansionSVMEstimator, LinearSVMEstimator, RFFLinearSVMEstimator
from src.utils import set_seed


LINEAR_GRID = {"C": [0.1, 1.0]}
RBF_GRID = {"C": [0.1, 1.0], "gamma": [0.1, 1.0, 5.0]}
RFF_GRID = {"C": [0.1, 1.0], "gamma": [0.1, 1.0], "n_components": [200, 600]}



def make_meshgrid(X: np.ndarray, step: float = 0.05):
    x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0
    xx, yy = np.meshgrid(np.arange(x_min, x_max, step), np.arange(y_min, y_max, step))
    return xx, yy



def plot_decision_panel(ax, estimator, X_train, y_train, X_test, y_test, title: str):
    xx, yy = make_meshgrid(np.vstack([X_train, X_test]))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = estimator.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=[-1, 0, 1], alpha=0.28)
    ax.contour(xx, yy, zz, levels=[0], linewidths=1.5)
    ax.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1], s=18, marker="o", label="train +1")
    ax.scatter(X_train[y_train == -1, 0], X_train[y_train == -1, 1], s=18, marker="o", label="train -1")
    ax.scatter(X_test[y_test == 1, 0], X_test[y_test == 1, 1], s=22, marker="x", label="test +1")
    ax.scatter(X_test[y_test == -1, 0], X_test[y_test == -1, 1], s=22, marker="x", label="test -1")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])



def main(output_dir: Path, seed: int):
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    synthetic = get_synthetic_datasets(random_state=seed)
    records = []

    for dataset_name, (X, y) in synthetic.items():
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.3,
            random_state=seed,
            stratify=y,
        )
        X_subtrain, X_val, y_subtrain, y_val = train_test_split(
            X_train,
            y_train,
            test_size=0.25,
            random_state=seed,
            stratify=y_train,
        )

        scaler_selection = StandardScaler().fit(X_subtrain)
        X_subtrain_s = scaler_selection.transform(X_subtrain)
        X_val_s = scaler_selection.transform(X_val)
        scaler_full = StandardScaler().fit(X_train)
        X_train_s = scaler_full.transform(X_train)
        X_test_s = scaler_full.transform(X_test)

        linear_best, linear_params, _ = grid_search_binary_classifier(
            lambda **params: LinearSVMEstimator(num_steps=10, lbfgs_max_iter=30, **params),
            LINEAR_GRID,
            X_subtrain_s,
            y_subtrain,
            X_val_s,
            y_val,
        )
        kernel_best, kernel_params, kernel_search_df = grid_search_binary_classifier(
            lambda **params: KernelExpansionSVMEstimator(num_steps=3, lbfgs_max_iter=10, kernel="rbf", **params),
            RBF_GRID,
            X_subtrain_s,
            y_subtrain,
            X_val_s,
            y_val,
        )
        exact_best, exact_params, exact_search_df = grid_search_binary_classifier(
            lambda **params: ExactRBFSVMBaseline(**params),
            RBF_GRID,
            X_subtrain_s,
            y_subtrain,
            X_val_s,
            y_val,
        )
        rff_best, rff_params, _ = grid_search_binary_classifier(
            lambda **params: RFFLinearSVMEstimator(random_state=seed, max_iter=3000, **params),
            RFF_GRID,
            X_subtrain_s,
            y_subtrain,
            X_val_s,
            y_val,
        )

        finalists = {
            "linear_svm": LinearSVMEstimator(num_steps=10, lbfgs_max_iter=30, **linear_params),
            "kernel_expansion": KernelExpansionSVMEstimator(num_steps=3, lbfgs_max_iter=10, kernel="rbf", **kernel_params),
            "exact_rbf_svm": ExactRBFSVMBaseline(**exact_params),
            "rff_linear_svm": RFFLinearSVMEstimator(random_state=seed, max_iter=3000, **rff_params),
        }

        trained = {}
        for model_name, estimator in finalists.items():
            tic = time.perf_counter()
            estimator.fit(X_train_s, y_train)
            fit_time = time.perf_counter() - tic
            pred = estimator.predict(X_test_s)
            metrics = classification_metrics(y_test, pred)
            trained[model_name] = estimator
            records.append(
                {
                    "dataset": dataset_name,
                    "model": model_name,
                    "fit_time_sec": fit_time,
                    **metrics,
                }
            )

        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        for ax, (model_name, estimator) in zip(axes.ravel(), trained.items()):
            plot_decision_panel(ax, estimator, X_train_s, y_train, X_test_s, y_test, model_name.replace("_", " ").title())
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles[:4], labels[:4], loc="lower center", ncol=4)
        fig.suptitle(f"Decision boundaries on {dataset_name}")
        fig.tight_layout(rect=[0, 0.05, 1, 0.96])
        fig.savefig(output_dir / f"{dataset_name}_decision_boundaries.png", dpi=180)
        plt.close(fig)

        if dataset_name == "spiral":
            heatmap = kernel_search_df.pivot(index="C", columns="gamma", values="val_accuracy")
            fig, ax = plt.subplots(figsize=(5.5, 4.2))
            im = ax.imshow(heatmap.values, aspect="auto")
            ax.set_xticks(range(len(heatmap.columns)))
            ax.set_xticklabels([f"{v:g}" for v in heatmap.columns])
            ax.set_yticks(range(len(heatmap.index)))
            ax.set_yticklabels([f"{v:g}" for v in heatmap.index])
            ax.set_xlabel("gamma")
            ax.set_ylabel("C")
            ax.set_title("Kernel expansion validation accuracy on spiral")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(output_dir / "spiral_kernel_expansion_heatmap.png", dpi=180)
            plt.close(fig)

            exact_heatmap = exact_search_df.pivot(index="C", columns="gamma", values="val_accuracy")
            fig, ax = plt.subplots(figsize=(5.5, 4.2))
            im = ax.imshow(exact_heatmap.values, aspect="auto")
            ax.set_xticks(range(len(exact_heatmap.columns)))
            ax.set_xticklabels([f"{v:g}" for v in exact_heatmap.columns])
            ax.set_yticks(range(len(exact_heatmap.index)))
            ax.set_yticklabels([f"{v:g}" for v in exact_heatmap.index])
            ax.set_xlabel("gamma")
            ax.set_ylabel("C")
            ax.set_title("Exact RBF SVM validation accuracy on spiral")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(output_dir / "spiral_exact_rbf_heatmap.png", dpi=180)
            plt.close(fig)

    summary_df = pd.DataFrame(records).sort_values(["dataset", "model"]).reset_index(drop=True)
    summary_df.to_csv(output_dir.parent / "tables" / "synthetic_results.csv", index=False)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "figures")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    main(args.output_dir, args.seed)
