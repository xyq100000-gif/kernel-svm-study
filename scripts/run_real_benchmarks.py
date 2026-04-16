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

from src.baselines import ExactRBFSVMBaseline, LogisticBaseline, MLPBaseline
from src.datasets import load_real_datasets
from src.metrics import classification_metrics, summarize_results
from src.model_selection import grid_search_binary_classifier
from src.models import KernelExpansionSVMEstimator, LinearSVMEstimator, RFFLinearSVMEstimator
from src.utils import set_seed


LINEAR_GRID = {"C": [0.1, 1.0, 10.0]}
RBF_GRID = {"C": [0.1, 1.0, 10.0], "gamma": [0.01, 0.1]}
RFF_GRID = {"C": [0.1, 1.0], "gamma": [0.01, 0.1], "n_components": [100, 500]}
LOGISTIC_GRID = {"C": [0.1, 1.0, 10.0]}
MLP_GRID = {"hidden_layer_sizes": [(32,), (64,)], "alpha": [1e-4]}



def evaluate_one_dataset(dataset_name, X, y, repeats: int, base_seed: int):
    rows = []
    for repeat in range(repeats):
        seed = base_seed + repeat
        set_seed(seed)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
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

        scaler = StandardScaler().fit(X_subtrain)
        X_subtrain_s = scaler.transform(X_subtrain)
        X_val_s = scaler.transform(X_val)
        scaler_full = StandardScaler().fit(X_train)
        X_train_s = scaler_full.transform(X_train)
        X_test_s = scaler_full.transform(X_test)

        kernel_grid = {"C": [0.1, 1.0], "gamma": [0.01, 0.1]} if X_train.shape[0] <= 350 else {"C": [1.0], "gamma": [0.01, 0.1]}

        search_specs = {
            "logistic_regression": (
                lambda **params: LogisticBaseline(random_state=seed, **params),
                LOGISTIC_GRID,
            ),
            "linear_svm": (
                lambda **params: LinearSVMEstimator(num_steps=10, lbfgs_max_iter=30, **params),
                LINEAR_GRID,
            ),
            "exact_rbf_svm": (
                lambda **params: ExactRBFSVMBaseline(**params),
                RBF_GRID,
            ),
            "kernel_expansion": (
                lambda **params: KernelExpansionSVMEstimator(num_steps=2, lbfgs_max_iter=8, kernel="rbf", **params),
                kernel_grid,
            ),
            "rff_linear_svm": (
                lambda **params: RFFLinearSVMEstimator(random_state=seed, max_iter=3000, **params),
                RFF_GRID,
            ),
            "mlp": (
                lambda **params: MLPBaseline(random_state=seed, **params),
                MLP_GRID,
            ),
        }

        for model_name, (factory, grid) in search_specs.items():
            _, best_params, search_df = grid_search_binary_classifier(
                factory,
                grid,
                X_subtrain_s,
                y_subtrain,
                X_val_s,
                y_val,
            )
            estimator = factory(**best_params)
            tic = time.perf_counter()
            estimator.fit(X_train_s, y_train)
            fit_time = time.perf_counter() - tic
            pred = estimator.predict(X_test_s)
            metrics = classification_metrics(y_test, pred)
            rows.append(
                {
                    "dataset": dataset_name,
                    "repeat": repeat,
                    "model": model_name,
                    "fit_time_sec": fit_time,
                    **metrics,
                    **{f"best_{k}": v for k, v in best_params.items()},
                }
            )
    return rows



def main(output_dir: Path, ion_mat_path: Path, repeats: int, seed: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    if not ion_mat_path.exists():
        raise FileNotFoundError(
            f"Could not find ion.mat at {ion_mat_path}. Place the file under data/ion.mat or pass --ion-mat-path."
        )
    datasets = load_real_datasets(ion_mat_path)
    all_rows = []
    for dataset_name, (X, y) in datasets.items():
        all_rows.extend(evaluate_one_dataset(dataset_name, X, y, repeats=repeats, base_seed=seed))

    results_df = pd.DataFrame(all_rows).sort_values(["dataset", "model", "repeat"]).reset_index(drop=True)
    summary_df = summarize_results(results_df, ["dataset", "model"], ["accuracy", "macro_f1", "fit_time_sec"])
    results_df.to_csv(output_dir / "real_benchmark_raw.csv", index=False)
    summary_df.to_csv(output_dir / "real_benchmark_summary.csv", index=False)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "tables")
    parser.add_argument("--ion-mat-path", type=Path, default=REPO_ROOT / "data" / "ion.mat")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    main(args.output_dir, args.ion_mat_path, args.repeats, args.seed)
