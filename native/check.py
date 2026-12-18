"""Build the C99 evaluator and verify every requested score. See docs/native.md."""

import argparse
import base64
import csv
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

if __package__:
    from . import reference, selftest
else:
    import reference
    import selftest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SHAPES = {"optical": (64, 16), "pen": (16, 100)}
FLAGS = (
    "-std=c99 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wpedantic -Werror "
    "-Wshadow -Wconversion -Wsign-conversion -Wcast-align -Wformat=2 -Wundef "
    "-Wstrict-prototypes -Wmissing-prototypes"
).split()


class View(ct.Structure):
    _fields_ = [("bytes", ct.c_void_p), ("length", ct.c_size_t)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compiler(cc):
    candidate = Path(cc)
    if candidate.is_file():
        candidate = candidate.resolve()
    argv = [str(candidate)]
    if candidate.stem.lower() == "zig":
        argv.append("cc")
    return argv


def build(args, directory):
    suffix = ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
    dst = directory / ("parity" + suffix)
    flags = ["-dynamiclib" if sys.platform == "darwin" else "-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    if args.soft_float:
        flags.append("-DPAR_SOFT_FLOAT")
    cmd = [
        *compiler(args.cc),
        *FLAGS,
        *flags,
        str(HERE / "parity.c"),
        str(HERE / "harness.c"),
        "-o",
        str(dst),
        "-lm",
    ]
    subprocess.run(cmd, cwd=directory, check=True)
    return dst


def connect(path):
    dll = ct.CDLL(str(path.resolve()))
    for size in (dll.bench_view_size, dll.bench_work_size):
        size.argtypes = []
        size.restype = ct.c_size_t
    require(dll.bench_view_size() == ct.sizeof(View), "Unexpected descriptor ABI")
    dll.bench_load.argtypes = [ct.POINTER(View), ct.c_void_p, ct.c_size_t]
    dll.bench_load.restype = ct.c_int
    dll.bench_validate.argtypes = [ct.POINTER(View), ct.c_size_t]
    dll.bench_validate.restype = ct.c_int
    dll.bench_run.argtypes = [
        ct.POINTER(View),
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(ct.c_double),
        ct.c_int,
    ]
    dll.bench_run.restype = ct.c_int
    return dll


def features(dataset, split):
    width, maximum = SHAPES[dataset]
    raw = bytearray()
    with (ROOT / f"data/{dataset}.{split}.csv").open(encoding="utf8", newline="") as f:
        for row in csv.reader(f):
            require(len(row) == width + 1, "Unexpected feature count")
            x = bytes(map(int, row[:-1]))
            require(max(x) <= maximum, "Input exceeds feature range")
            raw.extend(x)
    require(raw, "Empty feature matrix")
    return bytes(raw)


def expected(blob, raw, width, mode):
    if mode == "scalar":
        score = reference.predictor(blob)
        return [score(raw[i : i + width]) for i in range(0, len(raw), width)]
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from parity.codec import score

    x = np.frombuffer(raw, dtype=np.uint8).reshape(-1, width)
    return score(blob, x).tolist()


def benchmark(dll, view, raw, width, expected_scores, args):
    """One host call per batch. Rotate the first timed operation each round."""
    n = len(raw) // width
    count = min(n, args.batch)
    sample = [j * n // count for j in range(count)]
    data = b"".join(raw[j * width : (j + 1) * width] for j in sample)
    output = (ct.c_double * count)()
    score_args = (view, data, count, width, output)
    calls = [
        (dll.bench_run, (*score_args, 0)),
        (dll.bench_run, (*score_args, 1)),
        (dll.bench_validate, (view, count)),
    ]
    durations = [[], [], []]
    for run in range(3 + args.samples):
        for offset in range(3):
            mode = (run + offset) % 3
            call, inputs = calls[mode]
            begin = time.perf_counter_ns()
            code = call(*inputs)
            elapsed = time.perf_counter_ns() - begin
            require(code == 0, "Timed inference failed")
            if run >= 3:
                durations[mode].append(elapsed / count)
            if mode != 2:
                require(
                    all(output[j] == expected_scores[i] for j, i in enumerate(sample)),
                    "Repeated native score changed",
                )
    report = dict(batch_rows=count, timed_batches=args.samples)
    for mode, times in zip(("ready", "reload", "validate"), durations):
        ordered = sorted(times)
        for percent in (50, 95):
            value = ordered[math.ceil(percent * len(ordered) / 100) - 1]
            report[f"{mode}_ns_p{percent}"] = round(value, 2)
    return report


def inspect_model(dll, entry, raw, args):
    ident = entry["id"]
    blob = base64.b64decode(entry["base64"], validate=True)
    require(
        len(blob) == entry["bytes"] and hashlib.sha256(blob).hexdigest() == entry["sha256"],
        f"Byte integrity failure in {ident}",
    )
    # The leading byte deliberately forces an unaligned model address.
    buffer = ct.create_string_buffer(b"\x00" + blob)
    view = View()
    require(
        dll.bench_load(view, ct.byref(buffer, 1), len(blob)) == 0, f"Rejected model {ident}"
    )
    layout = reference.accounting(blob)
    width = layout["d"]
    require(
        (width, layout["maximum"]) == SHAPES[entry["dataset"]], "Model and dataset disagree"
    )
    n = len(raw) // width
    actual = (ct.c_double * n)()
    require(dll.bench_run(view, raw, n, width, actual, 0) == 0, "Native inference failed")
    oracle = expected(blob, raw, width, args.reference)
    require(len(oracle) == n, "Reference length mismatch")
    worst = 0.0
    flips = 0
    failures = 0
    for x, y in zip(actual, oracle):
        require(math.isfinite(x) and math.isfinite(y), "Non-finite score")
        worst = max(worst, abs(x - y))
        flips += int((x > 0) != (y > 0))
        failures += int(not math.isclose(x, y, abs_tol=1e-9, rel_tol=1e-10))
    require(
        flips == failures == 0, f"{ident} had {failures} score errors and {flips} class changes"
    )
    result = {
        k: entry[k] for k in ("id", "dataset", "method", "seed", "budget", "bytes", "sha256")
    }
    result.update(
        layout,
        header_bytes=reference.HEADER.size,
        view_bytes=dll.bench_view_size(),
        work_bytes=dll.bench_work_size(),
        score_bytes=ct.sizeof(ct.c_double),
        split=args.split,
        rows=n,
        reference=args.reference,
        max_abs_error=f"{worst:.12g}",
        score_errors=failures,
        class_changes=flips,
    )
    if args.benchmark:
        result.update(benchmark(dll, view, raw, width, actual, args))
    return result


def pin(cpu):
    """Constrain only the short-lived benchmark process, never other applications."""
    if cpu is None:
        return
    require(0 <= cpu < (os.cpu_count() or 1), "Unknown logical processor")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    elif sys.platform == "win32":
        require(cpu < ct.sizeof(ct.c_size_t) * 8, "Processor groups are not supported")
        lib = ct.WinDLL("kernel32", use_last_error=True)
        proc = lib.GetCurrentProcess
        proc.restype = ct.c_void_p
        call = lib.SetProcessAffinityMask
        call.argtypes = [ct.c_void_p, ct.c_size_t]
        call.restype = ct.c_int
        if not call(proc(), 1 << cpu):
            raise ct.WinError(ct.get_last_error())
    else:
        raise ValueError("CPU pinning is unavailable on this platform. Omit --cpu.")
    print("Benchmark worker pinned to logical processor", cpu)


def verify(args):
    pin(args.cpu)
    dll = connect(args.library)
    selftest.run(dll, View)
    if args.self_test:
        return
    models = json.loads(args.models.read_bytes())["models"]
    names = [e["id"] for e in models]
    require(
        names and len(names) == len(set(names)) and all(k.isascii() and k for k in names),
        "Expected unique ASCII model IDs",
    )
    data = {}
    rows = []
    for entry in models:
        name = entry["dataset"]
        require(name in SHAPES, "Unknown dataset")
        if name not in data:
            data[name] = features(name, args.split)
        rows.append(inspect_model(dll, entry, data[name], args))
    if args.out:
        with args.out.open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    count = sum(row["rows"] for row in rows)
    worst = max(float(row["max_abs_error"]) for row in rows)
    print(
        f"Verified {len(rows)} models and {count:,} {args.split} scores. "
        f"Maximum absolute error {worst:.3g}. No class changes."
    )
    print(
        f"Descriptor {dll.bench_view_size()} bytes. Explicit workspace {dll.bench_work_size()} bytes."
    )
    if args.benchmark and not args.out:
        for row in rows:
            print(
                f"{row['id']} ready p50/p95 {row['ready_ns_p50']}/{row['ready_ns_p95']} ns, "
                f"reload p50/p95 {row['reload_ns_p50']}/{row['reload_ns_p95']} ns, "
                f"validate p50/p95 {row['validate_ns_p50']}/{row['validate_ns_p95']} ns"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default="cc", help="C compiler executable, including zig")
    parser.add_argument("--models", type=Path, default=ROOT / "results/portable.json")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--reference", choices=("project", "scalar"), default="project")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic cases only")
    parser.add_argument(
        "--soft-float", action="store_true", help="Force arithmetic decoding of binary32"
    )
    parser.add_argument("--out", type=Path, help="New CSV for all models")
    parser.add_argument(
        "--cpu",
        type=int,
        help="Optionally pin the measurement worker to this logical processor",
    )
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--library", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.samples < 1 or args.batch < 1:
        parser.error("Positive benchmark sizes required")
    if args.out and args.out.exists():
        parser.error("Choose a new output path")
    if args.library:
        verify(args)
        return
    # A separate process releases the shared library before cleanup on Windows.
    with tempfile.TemporaryDirectory(prefix="par3-") as tmp:
        path = build(args, Path(tmp))
        argv = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            *sys.argv[1:],
            "--library",
            str(path),
        ]
        raise SystemExit(subprocess.run(argv).returncode)


if __name__ == "__main__":
    main()
