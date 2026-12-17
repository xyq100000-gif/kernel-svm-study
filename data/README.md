# Data and reuse

All four source datasets are credited below under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The transformations, fitted scores, analysis and errors here are the responsibility of this study. No endorsement is implied.

| Data and attribution | Use and changes |
| --- | --- |
| Sigillito, V., Wing, S., Hutton, L. & Baker, K. (1989). [Ionosphere](https://doi.org/10.24432/C5W01B). UCI Machine Learning Repository. | The [archive](https://archive.ics.uci.edu/static/public/52/ionosphere.zip) member `ionosphere.data` is stored as `ionosphere.csv`. The positive label is g. All 351 rows and 34 features remain. |
| Lohweg, V. (2012). [Banknote Authentication](https://doi.org/10.24432/C55P57). UCI Machine Learning Repository. | The [archive](https://archive.ics.uci.edu/static/public/267/banknote+authentication.zip) member `data_banknote_authentication.txt` is stored as `banknote.csv` with LF line endings and a final newline. The positive label is 1. All 1,372 rows and four features remain. |
| Wolberg, W., Mangasarian, O., Street, N. & Street, W. (1993). [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B). UCI Machine Learning Repository. | [scikit-learn copy](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html), 569 observations and 30 measurements. Use the library target, with label 1 as positive. Only benchmark summaries are presented. This is a classification comparison with no clinical interpretation. |
| Alpaydin, E. & Kaynak, C. (1998). [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). UCI Machine Learning Repository. | From the [archive](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip), encode each row of `optdigits.tra` in `digits.train` as 65 single base-17 digits. Symbols 0 to G stand for 0 to 16. Decode the first 64 into row-major pixel counts and the last into a digit. Training uses parity. The 1,797 test rows use the identical [scikit-learn copy](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). |

The digit demonstration embeds quantised centres derived from the public training file. Its examples are the first test image and the first test mistake per digit. The file, preview and case study reproduce or transform only these public digit examples. The exported binary contains numerical parameters, including approximate versions of 49 standardised training vectors. Do not treat an SVM or a centre file as an anonymisation procedure.

The archived course-specific MATLAB input is unnecessary. Public Ionosphere row order and grouping determine the new splits. The first two tables have no header. Neither the scikit-learn diagnostic cases nor a fitted model on them is bundled.

## Verification

The default study is offline. With network access, run `python data/verify_sources.py` from the project root to fetch three UCI archives in memory and compare the stored transformations, plus the complete digit test file, to the source rows. It writes nothing. The study checks canonical hashes for the three included inputs even when offline.
