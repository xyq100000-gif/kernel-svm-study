# Where does the extra accuracy come from?

A smaller number format frees space for more hidden units. We separate changing the representation of a fitted network from training a wider one under the same byte limit. All results on this page use the official **training** partitions.

## Four encodings from three fits

| Model | Training target | Stored weights | Hidden width |
|---|---|---|---|
| `mlp32` | Odd versus even | float32 | Largest binary width for float32 |
| `mlp8same` | Exact copy of the preceding fit | int8 | Same as `mlp32` |
| `mlp8` | Odd versus even | int8 | Largest binary width for int8 |
| `digit8` | Ten digit identities | int8 | Largest ten-output width for int8 |

The first pair isolates encoding. Comparing the two binary int8 rows measures the combined effect of a larger network and refitting it. The wider model uses the same seed, optimiser, labels and schedule. Its differently shaped weight matrices produce a different initialisation. The last comparison changes both the supervision and the width affordable after paying for ten outputs.

All networks have one ReLU layer. Binary models produce an odd logit. The digit model sums the probability mass on 1, 3, 5, 7 and 9. Its odd log odds equal log-sum-exp of the five odd logits minus log-sum-exp of the five even logits. The most probable single digit need not have the most probable parity.

### What fits

Each cell reports hidden units / encoded bytes, including a 16-byte header. An input-to-output layer with m inputs and n outputs takes 4n(m + 1) bytes in float32 or n(m + 8) in int8. The latter charges four bytes per scale and four per bias for each output. The codec rounds each weight divided by its output row's largest absolute weight over 127, using ties to even. It stores the scale as float32. A scale below the smallest normal float32 uses scale one and an all-zero weight row. The bias is preserved.

| Input | Limit | mlp32 | mlp8same | mlp8 | digit8 |
|---|---|---|---|---|---|
| Optical | 1 KiB | 3 / 812 | 3 / 243 | 13 / 973 | 11 / 998 |
| Optical | 2 KiB | 7 / 1,868 | 7 / 535 | 27 / 1,995 | 23 / 1,982 |
| Optical | 4 KiB | 15 / 3,980 | 15 / 1,119 | 55 / 4,039 | 48 / 4,032 |
| Pen | 1 KiB | 13 / 956 | 13 / 349 | 40 / 1,024 | 27 / 1,014 |
| Pen | 2 KiB | 28 / 2,036 | 28 / 724 | 80 / 2,024 | 57 / 2,034 |
| Pen | 4 KiB | 56 / 4,052 | 56 / 1,424 | 162 / 4,074 | 117 / 4,074 |

Only the encoded parameters count towards the limit. The reference decoder expands them to float64. Execution time, activation memory and integer hardware performance require separate measurements.

## How the training choices were made

The first development fold guided exploration. Optical uses three shuffled folds stratified by digit, with seed 3071. Its split offers no writer separation guarantee. Pen assigns each reconstructed writer group to the fold given by its identifier modulo three. Each fold holds ten groups. An early row-shuffled pen check was discarded.

The [regularisation screen](../results/neural_screen.csv) replays three penalties on fold zero with seed 221 at 1 and 4 KiB. Each line below averages the 12 combinations of two datasets, two budgets and three distinct fits equally. The matched-width copy has its own recorded metrics but receives no second vote.

| L2 coefficient | Accuracy | Mean worst-digit accuracy | Log loss | Brier score |
|---|---|---|---|---|
| 0.00002 | 98.02% | 92.93% | 0.06305 | 0.01567 |
| 0.00006 | 98.17% | 93.77% | 0.05443 | 0.01434 |
| 0.00020 | 98.25% | 94.44% | 0.05043 | 0.01371 |

We chose 0.00020 across models and panels. It gave the lowest mean log loss in this screen. The wide binary model alone had slightly higher mean accuracy at 0.00006. Other exploratory trials included hidden dropout, a second training head discarded before deployment, joint digit and parity loss, and combining two narrower binary networks. Improvements varied by panel or budget. The four retained encodings keep the comparison interpretable.

### Reproduction details

- Divide raw features by 16 for optical and 100 for pen. Apply no further input transformation.
- Draw normal weights with variance two divided by layer fan-in. For each hidden bias, initialise to 0.7 times the training standard deviation of that unit's weighted input minus its training mean. Set output biases to zero. These are trainable parameters.
- Minimise mini-batch mean cross-entropy plus half the L2 coefficient times the sum of squared weights. Biases have no penalty. Use float64 throughout training.
- Use Adam with moment factors 0.9 and 0.999. Apply bias correction to the learning rate and add 1e−8 to the root of the uncorrected second moment. Train 110 epochs in batches of 128, including the final short batch. For epoch e starting at zero, the rate is 0.01 × (0.03 + 0.97 × cos²(πe / 220)).
- Reset the initialisation generator to the stated seed for each fit. Reshuffle with a separate generator seeded five higher. Quantise after training. No temperature or post-hoc bias adjustment is fitted.

## What repeated development runs show

The [three-fold records](../results/neural_folds.csv) pool held-out predictions across folds within each seed, panel, budget and model. We fixed the recipe before checking the other folds. These are development comparisons. Seeds 221–225 reuse observations, so the 30 paired settings are descriptive and cannot serve as independent replications.

At identical weights the largest absolute accuracy change was **0.0523 percentage points**. Encoding alone improved accuracy in 11 settings, tied in seven and reduced it in 12. Training a wider binary int8 model raised accuracy in **29 of 30** settings and reduced log loss in all 30. Worst-digit accuracy improved in 21, tied in two and fell in seven. For pen at 4 KiB and seed 221, the wider fit made six more mistakes out of 7,494 while reducing log loss from 0.07134 to 0.06629.

For optical at 1 KiB, the five-seed accuracy range was 93.70–96.49% for the three-unit float32 fit and 98.46–98.88% for the eleven-unit digit fit. The latter's mean worst-digit accuracy was 96.47%, compared with 94.32% for the thirteen-unit binary int8 fit.

Worst-digit accuracy is the minimum parity accuracy over the ten actual digits, calculated separately for each run. Log loss uses the decoded log odds. The Brier score is mean squared error of the odd probability. The diagnostic `ece10` uses ten equal-width bins of predicted odd probability and weights each absolute calibration gap by bin frequency. It improved in 19 of the 30 widening comparisons. Bin choice matters, especially among sparse mid-range predictions.

From the repository root, run

```sh
python -B scripts/neural_checks.py --verify results
python -B -m unittest discover -s tests -p test_neural.py
```

Add `--screen-only` for the shorter penalty screen. Use `--output new_tables` in place of `--verify results` to generate copies without replacing existing files. Verification compares the CSV bytes after normalising line endings. Floating-point differences across numerical libraries can change fitted weights and the resulting tables.
