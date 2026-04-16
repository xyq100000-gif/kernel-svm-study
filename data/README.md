# Data placeholder

This repository does not redistribute `ion.mat`.

To reproduce the real-data benchmarks, place a compatible MATLAB file in this directory:

```text
data/ion.mat
```

The loader expects the variables `xTr`, `xTe`, `yTr`, and `yTe`.

Alternatively, pass the path explicitly:

```bash
python scripts/run_real_benchmarks.py --ion-mat-path /path/to/ion.mat
python scripts/run_rff_scaling.py --ion-mat-path /path/to/ion.mat
```
