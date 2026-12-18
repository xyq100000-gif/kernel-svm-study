# Does the pen comparison depend on the neural fit?

At 4 KiB the refined radial model scored higher than the wide binary network at all five starts. **Only the primary start had a 95% writer bootstrap interval wholly above zero.** These comparisons reuse the same 3,498 digits from 14 inferred writer groups. They describe sensitivity to the fitted files.

The [protocol](design.md) named the wide network (`mlp8`, 4,074 bytes) at seed 221 as the primary comparator. The [development rule](../results/selection.json) selected a different file at that limit (`mlp8same`, 1,424 bytes, seed 221). The [full table](../results/seedcheck.csv) retains both comparisons for seeds 221–225. The deterministic radial fit stays fixed at 4,060 bytes throughout.

| Wide network seed | Radial minus neural BA in percentage points | 95% writer interval | Two-sided sign-flip p |
|---|---|---|---|
| 221 | +0.402 | +0.027 to +0.893 | 0.141 |
| 222 | +0.373 | −0.029 to +0.864 | 0.188 |
| 223 | +0.373 | −0.029 to +0.864 | 0.188 |
| 224 | +0.257 | −0.030 to +0.575 | 0.188 |
| 225 | +0.286 | −0.089 to +0.718 | 0.266 |

At the primary start, the radial model made 21 errors and the network made 35. It alone was correct on 20 digits and the network alone on six. The two largest group contributions were **seven and four net correct decisions**, out of a net gain of 14. These groups were identified after observing the outcomes. Across all 91 ways of removing two groups, the remaining balanced accuracy (BA) difference ranged from +0.099 to +0.536 points. Within-group BA favoured the radial model in five groups, tied in seven and favoured the network in two.

## What the two checks assume

- **Paired bootstrap.** Resample 14 entire groups with replacement 10,000 times using seed 41207. Recompute both parity recalls from the pooled counts in each draw. Report the 2.5th and 97.5th percentiles of the BA difference. The interval treats the observed groups as draws from a population of similar groups and conditions on two fitted files. Fourteen groups give limited information about the tails.
- **Exact sign flip.** Assume the two methods' paired outcomes are exchangeable within each group under the null, with independent swaps across groups. Swap both methods together for every record of a chosen group. Count absolute BA gaps at least as large as observed over every possible swap pattern. For the primary fit, 2,304 of 16,384 qualify, giving p = 0.140625. The script uses integer numerators to count exact ties.

The percentile interval describes repeated draws of the observed groups. The sign flip asks how extreme the observed gap is under a particular symmetry assumption. The two calculations need not agree. The sign flips, group concentration and extensions across seeds are exploratory, with no adjustment for multiple comparisons. No seed was reselected. The data support a small observed lead with uncertainty about its size in other populations.

## Reproduce

Run `python -B scripts/seedcheck.py` from the repository root to check the table against saved model files. Use `--out new_seedcheck.csv` to write a fresh copy. The column `seed` identifies the neural fit. The difference and interval columns are BA fractions. Multiply by 100 for percentage points. Group contributions count net correct decisions. No group identifier is exported.
