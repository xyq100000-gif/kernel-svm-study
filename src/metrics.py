from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .utils import ensure_pm1


def classification_metrics(y_true, y_pred) -> dict[str, float]:
    y_true_pm1 = ensure_pm1(y_true)
    y_pred_pm1 = ensure_pm1(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true_pm1, y_pred_pm1)),
        "macro_f1": float(f1_score(y_true_pm1, y_pred_pm1, average="macro")),
    }


def summarize_results(df, group_cols: list[str], metric_cols: list[str]):
    summary = df.groupby(group_cols)[metric_cols].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(col).strip("_") for col in summary.columns.to_flat_index()]
    return summary.sort_values(group_cols).reset_index(drop=True)
