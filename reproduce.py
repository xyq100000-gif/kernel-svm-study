"""Execute the complete study in a fresh directory and compare the reference outputs."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from threadpoolctl import threadpool_limits

from kernellab import benchmark, compression, study, transfer
from kernellab.data import ROOT
from kernellab.verify import verify


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / str(time.time_ns()))
    ap.add_argument("--timing", action="store_true", help="Record a fresh, machine-specific profile")
    args = ap.parse_args()
    dest = args.out.absolute()
    if dest.exists():
        ap.error("Use a new output directory")
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=ROOT, check=True)
    with threadpool_limits(1):
        study.run(dest)
        compression.run(dest, dest)
        transfer.run(dest)
        verify(dest)
        if args.timing:
            benchmark.run(dest / "timing.csv")
    files = [f for f in (ROOT / "results").iterdir() if f.name != "timing.csv" and f.is_file()]
    diff = [p.name for p in files if (dest / p.name).read_bytes().replace(b"\r\n", b"\n") !=
            p.read_bytes().replace(b"\r\n", b"\n")]
    if diff:
        raise SystemExit(f"Checks passed but reference files differ. Inspect {diff} under {dest}.")
    print(f"Matched {len(files)} deterministic outputs. Results in {dest}.")


if __name__ == "__main__":
    main()
