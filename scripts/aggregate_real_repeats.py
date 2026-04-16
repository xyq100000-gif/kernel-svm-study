from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from src.metrics import summarize_results
from scripts.make_real_benchmark_report import main as make_report


def main(input_glob: str, tables_dir: Path, figures_dir: Path) -> None:
    files = sorted(tables_dir.glob(input_glob))
    if not files:
        raise FileNotFoundError(f"No files matched {input_glob} under {tables_dir}.")
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw = raw.sort_values(["dataset", "model", "repeat"]).reset_index(drop=True)
    summary = summarize_results(raw, ["dataset", "model"], ["accuracy", "macro_f1", "fit_time_sec"])
    raw.to_csv(tables_dir / "real_benchmark_raw.csv", index=False)
    summary.to_csv(tables_dir / "real_benchmark_summary.csv", index=False)
    make_report(tables_dir / "real_benchmark_summary.csv", tables_dir, figures_dir)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-glob", type=str, default="chunk_real_repeat_*.csv")
    parser.add_argument("--tables-dir", type=Path, default=REPO_ROOT / "results" / "tables")
    parser.add_argument("--figures-dir", type=Path, default=REPO_ROOT / "results" / "figures")
    args = parser.parse_args()
    main(args.input_glob, args.tables_dir, args.figures_dir)
