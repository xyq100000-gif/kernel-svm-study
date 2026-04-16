from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from src.baselines import ExactRBFSVMBaseline
from src.datasets import load_ionosphere_mat
from src.metrics import classification_metrics
from src.models import RFFLinearSVMEstimator
from src.utils import set_seed



def main(output_dir: Path, ion_mat_path: Path, seed: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    if not ion_mat_path.exists():
        raise FileNotFoundError(
            f"Could not find ion.mat at {ion_mat_path}. Place the file under data/ion.mat or pass --ion-mat-path."
        )

    X, y = load_ionosphere_mat(ion_mat_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=seed,
        stratify=y,
    )
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    exact = ExactRBFSVMBaseline(C=10.0, gamma=0.1)
    tic = time.perf_counter()
    exact.fit(X_train_s, y_train)
    exact_time = time.perf_counter() - tic
    exact_metrics = classification_metrics(y_test, exact.predict(X_test_s))

    rows = [
        {
            "model": "exact_rbf_svm",
            "n_components": -1,
            "fit_time_sec": exact_time,
            **exact_metrics,
        }
    ]

    for n_components in [50, 100, 200, 400, 800, 1600]:
        estimator = RFFLinearSVMEstimator(
            n_components=n_components,
            gamma=0.1,
            C=10.0,
            random_state=seed,
            max_iter=3000,
        )
        tic = time.perf_counter()
        estimator.fit(X_train_s, y_train)
        fit_time = time.perf_counter() - tic
        pred = estimator.predict(X_test_s)
        rows.append(
            {
                "model": "rff_linear_svm",
                "n_components": n_components,
                "fit_time_sec": fit_time,
                **classification_metrics(y_test, pred),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(output_dir.parent / "tables" / "rff_scaling_ionosphere.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    rff_df = df[df["model"] == "rff_linear_svm"]
    ax.plot(rff_df["n_components"], rff_df["accuracy"], marker="o", label="RFF + linear SVM")
    ax.axhline(exact_metrics["accuracy"], linestyle="--", label="Exact RBF SVM")
    ax.set_xlabel("Number of random Fourier features")
    ax.set_ylabel("Test accuracy")
    ax.set_title("RFF approximation quality on Ionosphere")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "rff_scaling_accuracy_ionosphere.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(rff_df["n_components"], rff_df["fit_time_sec"], marker="o", label="RFF + linear SVM")
    ax.axhline(exact_time, linestyle="--", label="Exact RBF SVM")
    ax.set_xlabel("Number of random Fourier features")
    ax.set_ylabel("Fit time (seconds)")
    ax.set_title("RFF runtime scaling on Ionosphere")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "rff_scaling_runtime_ionosphere.png", dpi=180)
    plt.close(fig)

    print(df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "figures")
    parser.add_argument("--ion-mat-path", type=Path, default=REPO_ROOT / "data" / "ion.mat")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    main(args.output_dir, args.ion_mat_path, args.seed)
