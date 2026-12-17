# Kernel Lab

**Can a support vector machine recognise odd and even digits with just 4 KiB for its parameters?**

A 4,056-byte RBF model reached **95.83% balanced accuracy** on 1,797 images from writers outside the training set. The full model reached 98.22% in 255,328 bytes. The compact file saves 98.41% of parameter storage and misclassifies 43 more images. It still outperforms a linear SVM on this split by 4.89 percentage points.

[Read the four-page case study](reports/Case_Study.pdf) · [Download the bilingual experiment](https://github.com/xyq100000-gif/kernel-svm-study/raw/refs/heads/main/index.html) · [Methods](docs/methods.md) · [Sources and licences](data/README.md)

Open the downloaded `index.html` in any modern browser. Try an image the model misread, toggle a pixel and export the actual score. Switch to **中文** for Chinese. Everything runs offline.

![Editable digit, error analysis and storage comparison](reports/dashboard.png)

## What changed the result?

Start with the tuned RBF model. Select support vectors by how much they reduce squared error against its training margins, refit their coefficients and pack the parameters into a fixed binary layout. The 4 KiB cap changes how many centres fit.

| Encoding | Centres | File bytes | Balanced accuracy | Uniform selection, five-draw mean |
| --- | ---: | ---: | ---: | ---: |
| Float64 | 5 | 3,648 | 81.31% | 64.95% |
| Float32 | 13 | 3,908 | 90.48% | 76.09% |
| Int8 centres with float32 scales | 49 | 4,056 | **95.83%** | 88.33% |
| Float32 with the same 49 centres, over budget | 49 | 13,268 | 95.88% |  |

At the same 49 centres, encoding changed one test label. At the same storage budget it made room for 36 additional centres compared with float32. The model still mistook 29 of 174 eights for odd digits. Read the [transfer design](docs/transfer_protocol.md), [all 21 transfer results](results/transfer.csv) and [paired test errors](results/digits.csv).

## Where compression is less useful

The initial benchmark compared eight classifiers using a common C-SVC solver, four repetitions of five grouped outer folds and three inner folds. Duplicate feature vectors stay together. The figures below are mean outer balanced accuracy. These development results motivated a separate writer-held-out check on digits.

| Dataset | Linear SVM | Exact RBF | Fourier 128 | Nyström 64 | Greedy Int8, 4 KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ionosphere | 84.51% | 93.70% | 91.28% | 93.48% | 93.62% |
| Banknote | 98.79% | 100.00% | 100.00% | 100.00% | 100.00% |
| WDBC | **97.00%** | 96.78% | 96.37% | 96.67% | 96.78% |

On WDBC, the linear array uses 728 bytes. On Banknote the full RBF already fits under 4 KiB in every split. On radar, a 1 KiB cap on float64 centres reduces balanced accuracy to 73.97%, below the linear baseline. The [timings](results/timing.csv) also show why a smaller file need not mean faster inference. The scorer expands Int8 centres in memory.

## Run it

Use Python 3.14 in a new environment. The pinned Windows run used CPython 3.14.3. After installation, the study runs offline.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

On macOS or Linux use `python3.14` and `.venv/bin/python`. The command runs tests, refits all benchmarks, checks 162 model-selection policies and compares eight deterministic outputs with the reference files. Different numerical libraries may change low-order bits, near ties or solver outputs. The command reports differences and retains the new files under `runs/`. Use `--timing` for a fresh, hardware-dependent benchmark.

For a quick start with an active environment, run

```sh
python -m kernellab.verify
python -m kernellab.infer --export parity.krb
python presentation/build.py
```

The second command writes the compact 4,056-byte model and scores ten public example images. To score a headerless CSV of 64 pixel counts per row, use `python -m kernellab.infer --model parity.krb --input pixels.csv`. The 8 by 8 images use integer intensities from 0 to 16. The score sign predicts parity. Its magnitude is uncalibrated. The JSON example bundle, runner and working memory are outside the file budget.

[Verification and files](docs/verification.md) · [Original model comparison](https://github.com/xyq100000-gif/kernel-svm-study/tree/archive-v1-kernel-study) · [Original commit](https://github.com/xyq100000-gif/kernel-svm-study/commit/4d4da0bdc24bc3da7559c6dfcdbe2b73b7a83c89)

This follow-up uses public inputs, new splits and balanced accuracy. It extends the archived study without requiring the original MATLAB file. Methods and implementation were developed with AI assistance. The benchmarks establish neither a deployment result nor a clinical use.
