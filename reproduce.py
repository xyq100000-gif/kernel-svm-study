"""Offline checks. Use --full to rebuild all fitted parameters and comparisons."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def run(*args):
    print("Running", *args, flush=True)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(
        {
            v: "1"
            for v in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "PYTHONUTF8",
                "PYTHONDONTWRITEBYTECODE",
            )
        }
    )
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, env=env, check=True)


def match(folder, names):
    actual = {f.name for f in folder.iterdir()}
    if actual != set(names):
        raise ValueError("Unexpected table names " + str(actual ^ set(names)))
    for name in sorted(names):

        def sha(path):
            return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

        if sha(RESULTS / name) != sha(folder / name):
            raise ValueError("Reconstruction differs from the archived " + name)
    print("Matched", len(names), "artifacts.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--intervals",
        action="store_true",
        help="Audit the real RBF functions using python-flint",
    )
    args = parser.parse_args()
    run("-m", "unittest", "discover", "-s", "tests")
    run("scripts/verify.py")
    run("scripts/verify_witnesses.py")
    run("scripts/seedcheck.py")
    run("presentation/build.py")
    if args.intervals:
        run("scripts/enclosure_checks.py")
        run("scripts/enclose.py")
    if not args.full:
        print("Saved outputs passed. Use --full for the full study.")
        return
    with TemporaryDirectory(prefix="parity-") as work:
        fit = Path(work) / "fit"
        evaluation = Path(work) / "evaluation"
        boxes = Path(work) / "box"
        run("-m", "parity", "fit", "--out", fit)
        match(
            fit,
            ["folds.csv", "development.csv", "teachers.csv", "selection.json", "portable.json"],
        )
        run("scripts/kernel_screen.py")
        run("scripts/kernel_followup.py")
        run("scripts/neural_checks.py", "--verify", "results")
        run("scripts/augment.py")
        run("-m", "parity", "evaluate", "--fit", fit, "--out", evaluation)
        expect = "alternate_loss augmentation_test legacy matching pairs replicas review scores stability subgroups translations"
        match(evaluation, [k + ".csv" for k in expect.split()] + ["writer_contrast.json"])
        run("-m", "parity.box", "--out", boxes)
        match(boxes, ["box.csv", "witnesses.csv"])
    print("Offline refits, decoded model comparison and robustness experiments passed.")


if __name__ == "__main__":
    main()
