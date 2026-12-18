"""Fixed post-development investigations. These cannot revise the primary choices."""

import json
import numpy as np
from . import legacy
from .codec import score, require
from .data import load, images, shifts
from .evaluate import locked, agreement, RESULTS
from .metrics import metrics, unpack, save
from .train import TASKS, SEEDS


def keyed(items):
    store = {}
    for r in items:
        if r["budget"] in (4096, 0):
            k = (r["dataset"], r["method"], r["seed"])
            require(k not in store, "Non-unique model key")
            store[k] = unpack(r)
    return store


def followups(output, directory=RESULTS):
    primary, _, _ = locked(directory)
    extra = json.loads((RESULTS / "additional.json").read_text(encoding="utf8"))
    files = keyed(primary + extra)
    challenges, augmented, old = [], [], []
    for name in TASKS:
        t = load(name, "test")

        def scores(method, seed=221):
            return score(files[name, method, seed], t.raw)

        ref = scores("refined")
        full = scores("teacher32")
        hard = scores("hard")
        for m, s in (("refined", ref), ("hard", hard)):
            challenges.append(
                dict(
                    dataset=name,
                    method=m,
                    bytes=len(files[name, m, 221]),
                    **metrics(t.digits, s),
                    teacher_disagreements=int(((s > 0) != (full > 0)).sum()),
                    teacher32_rmse=float(np.sqrt(np.mean((s - full) ** 2))),
                    **agreement(t.y, s > 0, ref > 0)
                )
            )
        if name == "pen":
            continue
        baseline = legacy.score(t.raw)
        z = metrics(t.digits, baseline)
        require(
            (z["tn"], z["fp"], z["fn"], z["tp"]) == (854, 37, 38, 868),
            "Historical reproduction",
        )
        for method in ("legacy", "greedy", "refined", "mlp8", "digit8"):
            margin = baseline if method == "legacy" else scores(method)
            old.append(
                dict(
                    method=method,
                    bytes=4056 if method == "legacy" else len(files[name, method, 221]),
                    **metrics(t.digits, margin),
                    **agreement(t.y, margin > 0, baseline > 0)
                )
            )

        shifted = dict(shifts(images("test")))
        for seed in SEEDS:
            for method in ("mlp8", "augmented"):
                f = files[name, method, seed]
                margin = score(f, t.raw)
                correct = (margin > 0) == t.y
                flags = {key: (score(f, x) > 0) == t.y for key, x in shifted.items()}
                passes = correct & np.logical_and.reduce(list(flags.values()))
                augmented.append(
                    dict(
                        seed=seed,
                        method=method,
                        bytes=len(f),
                        **metrics(t.digits, margin),
                        **{k: int(v.sum()) for k, v in flags.items()},
                        all_five=int(passes.sum()),
                        all_five_rate=float(passes.mean()),
                        newly_broken=int((correct & ~passes).sum())
                    )
                )
    save(output / "alternate_loss.csv", challenges)
    save(output / "augmentation_test.csv", augmented)
    save(output / "legacy.csv", old)
