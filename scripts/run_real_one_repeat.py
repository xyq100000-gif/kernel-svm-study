from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from scripts.run_real_benchmarks import evaluate_one_dataset
from src.datasets import load_real_datasets


def main(output_path: Path, ion_mat_path: Path, repeat_index: int, seed: int, dataset: str | None):
    if not ion_mat_path.exists():
        raise FileNotFoundError(
            f"Could not find ion.mat at {ion_mat_path}. Place the file under data/ion.mat or pass --ion-mat-path."
        )
    datasets = load_real_datasets(ion_mat_path)
    rows = []
    selected = datasets.items() if dataset is None else [(dataset, datasets[dataset])]
    for dataset_name, (X, y) in selected:
        rows.extend(evaluate_one_dataset(dataset_name, X, y, repeats=1, base_seed=seed + repeat_index))
    df = pd.DataFrame(rows).copy()
    # evaluate_one_dataset uses repeat numbers starting at 0; restore the requested global repeat index.
    df["repeat"] = repeat_index
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--ion-mat-path", type=Path, default=REPO_ROOT / "data" / "ion.mat")
    parser.add_argument("--repeat-index", type=int, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dataset", type=str, default=None, choices=["breast_cancer", "ionosphere"])
    args = parser.parse_args()
    main(args.output_path, args.ion_mat_path, args.repeat_index, args.seed, args.dataset)
