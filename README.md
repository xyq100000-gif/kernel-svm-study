# What fits in 4 KiB?

**A kernel SVM, a small neural network and the cost of getting an answer wrong.** Predict odd versus even from real handwriting. Compare the actual parameter files, run them in C and the browser, then ask which correct decisions survive a change to the input.

[Five-page case study](reports/Case_Study.pdf) · [Download the offline lab](https://github.com/xyq100000-gif/kernel-svm-study/raw/refs/heads/main/index.html) · [Protocol](docs/design.md) · [Reproduction](docs/methods.md) · [Previous release](https://github.com/xyq100000-gif/kernel-svm-study/tree/archive-v2-kernel-lab)

Save `index.html` and open it locally. Drag a pen point, edit a scanned digit, find a disagreement, or save a parameter file. The English and Chinese views use the same bytes. No server, account or upload is required.

![Two models score an editable pen trace in the offline viewer](reports/dashboard.png)

## A smaller file is worth testing

The primary comparison used 3,498 pen traces from the official evaluation split, with 14 inferred writing groups. Both files fit 4 KiB. At seed 221 the refined radial model missed **21** and the wide binary network missed **35**. The difference in balanced accuracy was **+0.402 percentage points**. The radial model also took about 2.84 times as long to score a row in one pinned desktop benchmark.

| Pen model | Why it is here | Bytes | Test BA | Errors |
| --- | --- | ---: | ---: | ---: |
| Refined RBF | Primary comparison | 4,060 | 99.40% | 21 |
| Wide binary MLP | Primary comparison | 4,074 | 99.00% | 35 |
| Repacked binary MLP | Development choice at 4 KiB | 1,424 | 98.88% | 39 |
| Ten-output MLP | Smallest near-best development choice | 1,014 | 99.03% | 34 |
| Refined RBF | Development choice at 1 KiB | 1,020 | 99.20% | 28 |

BA averages odd and even recall. The ten-output file learned from digit identities. The near-best rule admits files within 0.50 percentage points of the best training-fold BA. [All 48 compact files and four controls](results/scores.csv) · [Development choices](results/selection.json)

**What did the optimisation buy?** At 4 KiB all 202 quantised pen centres fit, and random, greedy and refined students agree on every evaluation label. At 1 KiB only 50 centres fit. The greedy model misses 102 digits. Optimising centre positions and solving again for the coefficients cuts this to 28 at the same size. See the [derivation](docs/kernel_design.md) and a [training objective that failed to improve the result](docs/kernel_followup.md).

**How reliable is the 4 KiB gap?** Two groups contribute 11 of the 14 net gains. The paired 95% writer bootstrap interval is +0.027 to +0.893 points for the primary fit. The other four neural starts give intervals that span zero. An exploratory exact swap of methods by group yields a two-sided p of 0.141 for the primary fit. The [sensitivity analysis](docs/seedcheck.md) explains why those checks differ. New writers and measurements on the intended hardware are necessary before choosing a deployment.

## The ranking flips when inputs change

The optical dataset is a separate, retrospective benchmark of 1,797 images. The former 4,056-byte file made 75 mistakes. The new 4,032-byte refined file fixes 63 and makes six new ones. Both the preprocessing and training procedure changed. [Paired audit](results/legacy.csv)

In a post-evaluation stress test, let each of the 64 ink counts vary independently by up to one, clipped to 0–16. Some changes may never occur in a scanner.

| Optical model at 4 KiB | Correct on the original | Correct throughout the box | Originally correct with a known flip |
| --- | ---: | ---: | ---: |
| Greedy RBF | 1,759 | **1,568** | 191 |
| Refined RBF | **1,779** | 1,456 | 323 |
| Wide binary MLP | 1,768 | 1,555 | 213 |

The first screen settled zero refined cases. Sharing input displacements across Gaussian terms made much tighter bounds possible. Separate interval and integer checks now account for every image in all three files. All 807 observed changes of prediction, including flips of originally wrong decisions, have integer examples. The guarantees concern the real-valued functions of the stored weights. [Argument and replay](docs/box.md) · [All witnesses](results/witnesses.csv)

A second test moves the original 32 × 32 bitmap by one pixel. With the network size and update count fixed, training on shifted views raises the five-start mean success rate on **all five views** from 94.11% to 96.29%. At the primary start clean errors rise from 29 to 33. [Training comparison](docs/augmentation.md) · [Test results by start](results/augmentation_test.csv)

## Reproduce and deploy

From a new Python environment in the project root, run

```sh
python -m pip install -r requirements.txt
python reproduce.py
python -m parity export --id pen-4096-refined-221 --out runs/pen.par3
```

For full training, the box search and independent RBF enclosures, run

```sh
python -m pip install -r requirements-intervals.txt
python reproduce.py --full --intervals
```

The [detailed commands](docs/methods.md) cover scoring an input CSV, the [C99 implementation](docs/native.md), browser checks and timing. Each native and browser reader matched all 127,080 Python classifications on the official test inputs. The 4 KiB ceiling covers the parameter file. Budget separately for code, workspace and any [review cutoff](results/review.csv). The measured C implementation uses floating-point arithmetic.

## Provenance

- E. Alpaydin and F. Alimoglu (1996), [Pen-Based Recognition of Handwritten Digits](https://doi.org/10.24432/C5MG6K).
- E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49).

Both are UCI datasets under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [The data guide](data/README.md) documents transformations, grouping assumptions and source verification. Each modality has its own fitted parameters. The additional stresses transform real observations and do not add independent samples.

This is an AI-assisted research and engineering project. The protocol, executable experiments, unsuccessful comparisons, tests and limitations are included for independent review. The [original study](https://github.com/xyq100000-gif/kernel-svm-study/tree/archive-v1-kernel-study) and [earlier compression experiment](https://github.com/xyq100000-gif/kernel-svm-study/tree/archive-v2-kernel-lab) are retained separately.
