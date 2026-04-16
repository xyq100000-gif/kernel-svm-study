
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from scripts.run_synthetic import main as run_synthetic_main
from scripts.run_real_benchmarks import main as run_real_main
from scripts.run_rff_scaling import main as run_rff_main
from scripts.make_real_benchmark_report import main as make_real_report_main
from scripts.make_additional_reports import main as make_additional_reports_main


def main(ion_mat_path: Path, repeats: int, seed: int) -> None:
    figures_dir = REPO_ROOT / "results" / "figures"
    tables_dir = REPO_ROOT / "results" / "tables"

    run_synthetic_main(figures_dir, seed)
    run_real_main(tables_dir, ion_mat_path, repeats, seed)
    run_rff_main(figures_dir, ion_mat_path, seed)
    make_real_report_main(tables_dir / "real_benchmark_summary.csv", tables_dir, figures_dir)
    make_additional_reports_main(REPO_ROOT / "results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ion-mat-path", type=Path, default=REPO_ROOT / "data" / "ion.mat")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    main(args.ion_mat_path, args.repeats, args.seed)
