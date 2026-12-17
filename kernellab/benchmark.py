"""Time only the portable batch scorer, with warmed-up, interleaved repeats."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from .codec import pack, unpack
from .data import TASKS, load
from .reduction import reduced_scores
from .study import inner, outer, save


def measure(models, test, rounds=21):
    rng = np.random.default_rng(998)
    cases = [(name, score.cast(fmt), batch) for name, score in models.items()
             for fmt in ((np.float32,) if name == "packed4" else (np.float64, np.float32))
             for batch in (1, 64)]
    times = [[] for _ in cases]
    for _, model, n in cases:
        for _ in range(4):
            model.margin(test[:n])
    for _ in range(rounds):
        for i in rng.permutation(len(cases)):
            name, model, n = cases[i]
            data = test[:n]
            loops = 64 if n == 1 else 12
            start = perf_counter_ns()
            for _ in range(loops):
                model.margin(data)
            times[i].append((perf_counter_ns() - start) / (1000 * loops))
    for (name, model, n), t in zip(cases, times):
        yield dict(name=name, bits=model.coef.dtype.itemsize * 8, batch=n,
                   bytes=model.nbytes, blocks=rounds, calls_per_block=64 if n == 1 else 12,
                   p10_us=float(np.quantile(t, .1)), median_us=float(np.median(t)),
                   p90_us=float(np.quantile(t, .9)))


def run(path):
    rows = []
    for task in TASKS:
        x, y = load(task)
        rep, fold, tr, te = next(outer(x, y))
        models = {f.name: f.score for f in inner(x[tr], y[tr], rep, fold)}
        # Convert this same 64-bit reduced model to 32 bits for a like-for-like timing.
        models["greedy4"] = next(reduced_scores(x[tr], models["rbf"], [4], "greedy"))[2]
        small = next(reduced_scores(x[tr], models["rbf"], [4], "greedy", formats=("q8",)))[2]
        models["packed4"] = unpack(pack(small, "q8"))
        rows.extend(dict(task=task, **line) for line in measure(models, x[te]))
    save(path, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    with threadpool_limits(1):
        run(parser.parse_args().output)

