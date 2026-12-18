# Can one random shift per epoch help a fixed-size classifier?

On the optical training folds, **96.08%** of sources passed all five views with the original binary network. Sampling one view per epoch raised that figure to **97.81%**. Both models use 4,039 encoded bytes and the same number of optimiser updates.

This is an exploratory follow-up to the main development study. We fixed the sampling rule before fitting the augmented models. The original methods and selections remain unchanged.

## What counted as a success?

A source passes only when its original image and all four one-pixel translations receive the correct parity prediction. A single mistake fails the source. We also report accuracy on unchanged images. Each prediction uses one view, with no averaging at inference.

The [development table](../results/augmentation.csv) pools held-out predictions across the same three digit-stratified folds. Each run covers 3,823 training sources. The entries below average seeds 221 through 225 equally.

| Measure | Original training | Random view |
|---|---|---|
| Original accuracy | 99.01% | 99.25% |
| All five correct | 96.08% | 97.81% |
| Original correct, at least one shift wrong | 112.0 | 55.0 |
| Worst digit on originals | 97.00% | 97.95% |
| Worst digit across all five | 91.00% | 94.47% |

The [paired counts](../results/augmentation_pairs.csv) show gains and reversals. At seed 221, 68 sources newly passed all five views while five previously passing sources failed. The net gain was 63. Across the five seeds, the all-five change ranged from +1.41 to +1.96 percentage points. Original accuracy rose by 0.18 to 0.31 points. The runs reuse the same source images.

## Why direction matters

| One-pixel shift | Sources losing ink at the edge | Mean errors before | Mean errors after |
|---|---|---|---|
| Left | 0 | 61.4 | 34.6 |
| Right | 24 | 65.6 | 41.0 |
| Up | 3,647 | 64.0 | 42.2 |
| Down | 3,668 | 70.2 | 34.8 |

We move pixels in the original 32 × 32 binary image, fill the exposed edge with zeros and discard pixels that cross the opposite edge. Each 4 × 4 block is then summed to recover the 64 inputs. A vertical move clips ink from most sources. Its score therefore reflects both position and partial cropping. This experiment covers those four perturbations only. It gives no guarantee for new writers, rotations or arbitrary image damage.

## What stayed fixed?

The training split is by original source row, with all sibling views on the same side. The script verifies that the original counts match the published features, checks every translation against independently padded slices and finds 19,115 distinct feature vectors across the five views.

The [binary network](neural_design.md) keeps its 55 hidden units, original-image initialisation, mini-batch order, loss, regularisation and Adam schedule. Each arm takes 2,200 steps per fold and 3,300 for a full training fit. The single-view control must reproduce the frozen optimiser's encoded bytes in all 15 fold and seed combinations.

The only training change is an independent view generator, `default_rng([seed, 39217])`. At each epoch it draws a uniform integer from 0 to 4 for every source before batching. The five choices in order are original, left, right, up and down. Each source still contributes one training example per epoch. Original labels are retained.

## Replay

From the repository root, run

```sh
python -B scripts/augment.py
```

The default compares both development tables and the five full-training records tagged `augmented` in [additional.json](../results/additional.json). Use `--out new_augmentation` to write separate copies of the tables and an `augmented_models.json` list in a fresh directory. The command reads only optical training inputs.
