# Inference from the stored bytes

[parity.c](../native/parity.c) and [parity.h](../native/parity.h) implement single-row scoring in C99. They borrow the little-endian PAR3 bytes, validate the representation and read parameters in place. The implementation uses the C standard and math libraries. It needs eight-bit bytes, exact-width 8- and 32-bit unsigned types and at least binary64 precision for `double`. It performs no heap allocation or file operations.

## Use the C API

From the repository root, extract the model you intend to deploy by its manifest ID.

```sh
python -m parity export --id pen-4096-refined-221 --out runs/model.par3
```

An application can also read the [portable manifest](../results/portable.json) using the Python standard library. The JSON wrapper and Base64 text are only transport formats.

```python
import base64, hashlib, json
from pathlib import Path

entries = json.loads(Path("results/portable.json").read_bytes())["models"]
entry = next(e for e in entries if e["id"] == "pen-4096-refined-221")
blob = base64.b64decode(entry["base64"], validate=True)
if len(blob) != entry["bytes"] or hashlib.sha256(blob).hexdigest() != entry["sha256"]:
    raise ValueError("Model integrity check failed")
with Path("model.par3").open("xb") as file:
    file.write(blob)
```

Compile the core alongside the application. To check the translation unit alone, run

```sh
cc -std=c99 -O2 -ffp-contract=off -c native/parity.c
```

Add `-lm` at link time where required. Keep floating-point contraction and fast math disabled for comparison with the reference build. The caller supplies a buffer containing the decoded model bytes and its true accessible length. On a device with a strict deployment limit, compare the length with that limit before loading. The format itself permits larger controls up to 4,096 hidden units or centres.

```c
#include "parity.h"

par_status classify(const void *bytes, size_t length, const uint8_t *features,
                    size_t width, int *odd)
{
    par_model view;
    par_work scratch;
    double score;
    par_status status;
    if (!odd) return PAR_ARGUMENT;
    status = par_load(&view, bytes, length);
    if (status != PAR_OK) return status;
    status = par_score(&view, features, width, &scratch, &score);
    if (status == PAR_OK) *odd = score > 0.0;
    return status;
}
```

For repeated predictions, load once and keep the view. The bytes must stay alive and immutable for the lifetime of the view. Each concurrent call needs its own workspace, input row and output. A failed load clears the supplied view. A failed score leaves its output value unchanged. Check status before consuming any result.

The loader rejects bad dimensions, missing or trailing bytes, invalid scales and centres, signed weight −128, non-finite parameters and parameter magnitudes above one million. It allows positive RBF gamma up to 10,000. The two dense families require zero gamma. A syntactically valid changed model can still produce a different decision. The host checker verifies the byte count and SHA-256 against the manifest before scoring. Verify the manifest's provenance separately when distributing a model.

## Counting storage and memory

Every model starts with 16 bytes. In little-endian Python `struct` notation the header is `<4sBBBBHHf`. Fields in order are magic `PAR3`, family, precision in bits, input width, input maximum, hidden width or centre count, output count and gamma. Optical rows have 64 unsigned features in 0–16 and pen rows have 16 in 0–100. Supply the original row without a label. The evaluator divides each value by its header maximum.

Let `d` be the input width, `h` the hidden width or centre count and `o` the output count. The following sizes include the header. All stored matrices are row-major.

| Family | Total model bytes |
| --- | --- |
| Linear, binary32 | `16 + 4(d + 1)` |
| ReLU, binary32 | `16 + 4[h(d + 1) + o(h + 1)]` |
| ReLU, signed 8-bit | `16 + hd + oh + 8(h + o)` |
| RBF, binary32 centres | `16 + 4(hd + h + 1)` |
| RBF, byte centres | `16 + hd + 4(h + 1)` |

Each dense layer stores its weights first, then one positive binary32 scale per output for the eight-bit form, then binary32 biases. With byte weights, multiply each signed weight by the floating-point input and scale the accumulated sum before adding the bias. The output accumulators consume each ReLU activation immediately. With ten outputs the score is the odd group's stable log-sum-exp minus the even group's. A single output gives the score directly.

The RBF payload stores centres, binary32 coefficients and a binary32 bias. Byte centres are divided by 255. Squared distances are accumulated coordinate by coordinate. Scores above zero predict odd, with ties assigned to even.

The parameter budget covers the model bytes. Other storage needs to be budgeted on the target. On the Windows x64 build the borrowed view occupies 16 bytes, the caller-owned workspace occupies 80 bytes for ten doubles, the raw row takes `d` bytes and the returned score takes 8 bytes. These four objects total 168 bytes for optical and 120 for pen. Neither hidden activations nor centres require a separate vector. Compiler stack frames, math-library internals, code, alignment and application buffers add to this figure. Measure peak stack and timing on the intended hardware.

## Verify on a host

The [checker](../native/check.py) accepts a GCC-compatible compiler executable via `--cc`. Use `--cc zig` to run Zig's C compiler. It compiles a temporary shared library with high warnings treated as errors. The [adapter](../native/harness.c) and Python scripts are host-side verification tools and can be omitted from a deployment.

```sh
python native/check.py --self-test
python native/check.py --self-test --soft-float
python native/check.py --split train --benchmark --out native-train.csv
```

The synthetic checks cover both input widths, all 14 format combinations, large logits, a width-4,096 tie, unaligned reads, malformed models and invalid feature rows. `--soft-float` forces arithmetic unpacking of binary32 words. The normal build can copy a word into a compatible native float without assuming aligned input.

By default the checker reads the [portable manifest](../results/portable.json) and compares every native score on the selected split with [the project decoder](../parity/codec.py) using NumPy. The last column is ignored. Use `--models PATH` for a different compatible manifest or `--reference scalar` for a slower [standard-library calculation](../native/reference.py). The latter requires only Python and the compiler. The `test` split is an explicit option for a separately released evaluation. An output CSV must have a new path.

All scores must be finite. The comparison allows an absolute error of `1e-9` or a relative error of `1e-10`, whichever permits more error. Every threshold decision must match, even inside that tolerance. Deployments can be sensitive to tiny differences near zero because loop order and distance arithmetic differ between the implementations. The check establishes agreement on the rows supplied.

## Timing protocol

With `--benchmark`, the default sample contains up to 256 evenly spaced rows in file order. After three warm-up rounds, take 31 rounds and rotate the order of three operations.

| CSV prefix | Work included in each operation |
| --- | --- |
| `ready` | Score a raw row with a previously checked model, including input checks and normalisation. |
| `reload` | Validate the entire in-memory model and score one row, repeating both steps for every row. |
| `validate` | Validate the entire in-memory model and build its view, without scoring. |

Each timing spans one call through `ctypes` to a C loop using `perf_counter_ns`. Divide elapsed time by the number of operations. Columns ending in `ns_p50` and `ns_p95` give the nearest-rank median and 95th percentile of these **batch averages** in nanoseconds. They describe repeated throughput on this host. A single request's tail latency, flash reads, process startup, cold hardware caches and network overhead are outside the measurement. Compilation, JSON conversion, Python reference scores and result validation are excluded. Record the compiler, host architecture, load and power settings for comparisons. Use `--batch` and `--samples` to vary the protocol explicitly.
