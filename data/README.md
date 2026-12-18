# Two public handwriting datasets

Both datasets come from the UCI Machine Learning Repository under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribution applies to the source observations throughout the tables, models and embedded examples. Data files here are reformatted and supplemented as described below. There is no affiliation with the collectors.

| Source | Official training split | Official test split | Input |
| --- | ---: | ---: | --- |
| E. Alpaydin & F. Alimoglu (1996), [Pen-Based Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits), [DOI](https://doi.org/10.24432/C5MG6K) | 7,494 | 3,498 | Eight pairs of pen coordinates, 0–100 |
| E. Alpaydin & C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), [DOI](https://doi.org/10.24432/C50P49) | 3,823 | 1,797 | 64 ink counts, 0–16 |

## File guide

- `*.train.csv` and `*.test.csv` are headerless. The **last** integer is the original digit. Drop it for inference. The target is its remainder modulo two. Spacing and line endings were normalised and row order preserved. Within each task no test input vector occurs in training.
- `optical.*.hex` stores one 32 × 32 bitmap per row in scan order, most significant bit first. The `tra`, `cv` and `wdep` source sections form the training set in that order. The `windep` section forms the evaluation set. Recounting the ink in every 4 × 4 block reproduces every stored count and digit. Bitmaps support a shift experiment that would be ambiguous on the 8 × 8 counts.
- `pen.*.strokes` counts PEN_DOWN events in aligned UNIPEN segments. The eight pairs in the input CSV do not indicate where the pen was lifted. Lines in the viewer connect sample positions in order.
- `pen.*.groups` contains a zero-based group per observation, reindexed in order of appearance in each partition. These are **inferred** writing groups used for splitting, uncertainty and error inspection. Neither groups nor strokes enter a score. No demographic profiles or original identifying headers are included.
- `legacy.b64` is the KRB1 byte payload from the earlier public [optical demonstration](https://github.com/xyq100000-gif/kernel-svm-study/blob/archive-v2-kernel-lab/results/demo.json). It is included for paired comparison, outside the training pool. The archived [parameters](checksums.json) and inputs are hashed.

## Checking the interpretation of a group

UCI describes separate training and evaluation writers, 30 and 14 for pen data. The matching trajectory segments contain a digit, a repeated token and an ordinal in their comment. For the two partitions the token counts are 30 and 14. Each group has 247–250 samples. Its ordinals form the set from 1 to its size, with shuffled row order. The tokens restart at one in each partition. The first run across the evaluation archive exposed this reuse, so the source audit dropped a cross-file token-disjointness assertion. Treating the same number in two files as the same writer would contradict the archive structure. The grouping rule within files, trained parameters, folds and score definitions stayed fixed.

The label sequences agree throughout. No raw coordinate sequence repeats between the two files. For an additional alignment check, interpolate each original trace to eight positions equally spaced along the path, then rescale each coordinate axis to 0–100. The median per-row mean absolute deviations from the supplied vectors are 0.286 and 0.305 units for training and test. This approximate operation does not replace the official inputs. After evaluation, an extra within-digit minimum-total-absolute-distance assignment recovered the source order for all 10,992 pen samples. Closest-neighbour matching alone chose a different row five times in the test split. These checks support alignment. The [source description](https://doi.org/10.24432/C5MG6K) supplies the evidence for separation by writer.

## Rebuild the public inputs

No download is needed to run the study. To verify byte-level derivation from the two UCI archives, from the repository root in a clean environment run

```sh
python -m pip install -r requirements.txt -r requirements-sources.txt
python data/verify.py --cache ../digit-sources --download
```

Keep the cache outside the repository. The [builder](verify.py) verifies SHA-256 of each archive before reading it. Remove `--download` to require a local cache. Add `--training-only` to restrict processing to training members. The optional `--out` argument writes to a new directory instead of checking the ten derived files in place. A checksum or reconstruction failure requires inspection before updating any input.
