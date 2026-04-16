from __future__ import annotations

from itertools import product
from typing import Callable, Iterable

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def iter_param_grid(param_grid: dict[str, Iterable]):
    keys = list(param_grid.keys())
    values = [list(param_grid[key]) for key in keys]
    for combo in product(*values):
        yield dict(zip(keys, combo))


def grid_search_binary_classifier(
    estimator_factory: Callable[..., object],
    param_grid: dict[str, Iterable],
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    scorer: str = "accuracy",
):
    if scorer not in {"accuracy", "macro_f1"}:
        raise ValueError("scorer must be 'accuracy' or 'macro_f1'.")

    best_estimator = None
    best_params = None
    best_score = float("-inf")
    rows: list[dict] = []

    for params in iter_param_grid(param_grid):
        estimator = estimator_factory(**params)
        estimator.fit(X_train, y_train)
        val_pred = estimator.predict(X_val)
        accuracy = float(accuracy_score(y_val, val_pred))
        macro_f1 = float(f1_score(y_val, val_pred, average="macro"))
        score = accuracy if scorer == "accuracy" else macro_f1
        row = dict(params)
        row.update({"val_accuracy": accuracy, "val_macro_f1": macro_f1})
        rows.append(row)
        if score > best_score:
            best_score = score
            best_estimator = estimator
            best_params = params

    return best_estimator, best_params, pd.DataFrame(rows)
