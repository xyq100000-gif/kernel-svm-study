from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from src.baselines import ExactRBFSVMBaseline
from src.datasets import get_synthetic_datasets
from src.metrics import classification_metrics, summarize_results
from src.model_selection import grid_search_binary_classifier
from src.models import KernelExpansionSVMEstimator, LinearSVMEstimator, RFFLinearSVMEstimator
from src.utils import set_seed


LINEAR_GRID = {"C": [0.1, 1.0]}
RBF_GRID = {"C": [0.1, 1.0], "gamma": [0.1, 1.0, 5.0]}
RFF_GRID = {"C": [0.1, 1.0], "gamma": [0.1, 1.0], "n_components": [200, 600]}


def evaluate_seed(seed: int):
    set_seed(seed)
    synthetic = get_synthetic_datasets(random_state=seed)
    rows = []

    for dataset_name, (X, y) in synthetic.items():
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=seed, stratify=y
        )
        X_subtrain, X_val, y_subtrain, y_val = train_test_split(
            X_train, y_train, test_size=0.25, random_state=seed, stratify=y_train
        )

        scaler_selection = StandardScaler().fit(X_subtrain)
        X_subtrain_s = scaler_selection.transform(X_subtrain)
        X_val_s = scaler_selection.transform(X_val)
        scaler_full = StandardScaler().fit(X_train)
        X_train_s = scaler_full.transform(X_train)
        X_test_s = scaler_full.transform(X_test)

        search_specs = {
            "linear_svm": (
                lambda **params: LinearSVMEstimator(num_steps=10, lbfgs_max_iter=30, **params),
                LINEAR_GRID,
            ),
            "kernel_expansion": (
                lambda **params: KernelExpansionSVMEstimator(num_steps=3, lbfgs_max_iter=10, kernel="rbf", **params),
                RBF_GRID,
            ),
            "exact_rbf_svm": (
                lambda **params: ExactRBFSVMBaseline(**params),
                RBF_GRID,
            ),
            "rff_linear_svm": (
                lambda **params: RFFLinearSVMEstimator(random_state=seed, max_iter=3000, **params),
                RFF_GRID,
            ),
        }

        for model_name, (factory, grid) in search_specs.items():
            _, best_params, _ = grid_search_binary_classifier(factory, grid, X_subtrain_s, y_subtrain, X_val_s, y_val)
            estimator = factory(**best_params)
            tic = time.perf_counter()
            estimator.fit(X_train_s, y_train)
            fit_time = time.perf_counter() - tic
            pred = estimator.predict(X_test_s)
            metrics = classification_metrics(y_test, pred)
            rows.append(
                {
                    "seed": seed,
                    "dataset": dataset_name,
                    "model": model_name,
                    "fit_time_sec": fit_time,
                    **metrics,
                    **{f"best_{k}": v for k, v in best_params.items()},
                }
            )

    return rows


def main(output_dir: Path, seeds: list[int]):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        rows.extend(evaluate_seed(seed))
    raw_df = pd.DataFrame(rows).sort_values(["dataset", "model", "seed"]).reset_index(drop=True)
    summary_df = summarize_results(raw_df, ["dataset", "model"], ["accuracy", "macro_f1", "fit_time_sec"])
    raw_df.to_csv(output_dir / "synthetic_repeated_raw.csv", index=False)
    summary_df.to_csv(output_dir / "synthetic_repeated_summary.csv", index=False)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "tables")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 13])
    args = parser.parse_args()
    main(args.output_dir, args.seeds)
