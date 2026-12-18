# Does fitting class labels help the compressed model?

This secondary check followed the first [kernel screen](../results/kernel_screen.csv). At 4 KiB on pen development fold zero, the hard-label candidate made 36 errors and the refined student made 41. We fixed that one alternative before calculating its scores on folds one and two. The three matched students, main comparison and byte limits stayed as specified in the [kernel design](kernel_design.md). The later check uses only the original training partitions. Other model scores on the same folds had already been inspected, so this is an exploratory diagnostic.

## One frozen change of objective

Use `pilot100` with greedy initialisation, `joint` loss, hard share 1 and at most 100 solver iterations. The start, number of centres, input scale, teacher fit, radial width and stored precision match the refined student. The centre order still uses teacher margins. The empirical target now uses the true binary label with magnitude equal to the mean absolute teacher score on the training rows. If $y_i$ is the parity bit and $t_i$ is the teacher margin, define

$$
u_i=(2y_i-1)\frac{1}{n}\sum_\ell |t_\ell|.
$$

With $A=K_{XZ}$, student centres $Z$, teacher support vectors $V$ and signed teacher coefficients $\alpha$, minimise

$$
\tfrac12\|Aw+b\mathbf1-u\|^2
+\tfrac12\|f_Z-f_V\|_{\mathcal H}^2
+\tfrac{10^{-6}}2\|w\|^2.
$$

The middle term measures distance between the two kernel expansions in their common reproducing kernel Hilbert space. It excludes both intercepts. For fixed centres, centre each column of $A$ and the target $u$ over training rows. The coefficient solve is

$$
(A_c^\top A_c+K_{ZZ}+10^{-6}I)w=A_c^\top u_c+K_{ZV}\alpha,
\qquad b=\bar u-\bar A w.
$$

The [implementation](../scripts/kernel_followup.py) reuses the screen's bounded centre optimiser and repeats this solve after quantisation. It keeps the pilot candidate without the main student’s training-loss acceptance guard. This contrast changes the label target and adds teacher regularisation together. It cannot identify the separate contribution of either choice.

## What happened away from fold zero?

The table pools decoded predictions from the two other validation folds. Balanced accuracy is the mean of the two parity recalls. The difference is hard minus refined, in percentage points, calculated before rounding. The RMSE columns use the corresponding uncompressed teacher score. The [full table](../results/kernel_followup.csv) reports all folds, both pooled comparisons and discordant decision counts.

| Input | Bytes | Errors refined | Errors hard | Difference in points | Score RMSE refined | Score RMSE hard |
| --- | --- | --- | --- | --- | --- | --- |
| Optical | 1,024 | 17 | 17 | −0.001 | 0.1436 | 0.2799 |
| Optical | 2,048 | 18 | 20 | −0.078 | 0.0971 | 0.2658 |
| Optical | 4,096 | 17 | 13 | +0.157 | 0.0604 | 0.2657 |
| Pen | 1,024 | 89 | 95 | −0.124 | 0.0887 | 0.6753 |
| Pen | 2,048 | 83 | 93 | −0.203 | 0.0218 | 0.6853 |
| Pen | 4,096 | 83 | 90 | −0.143 | 0.0039 | 0.6884 |

On the 4,996 remaining pen rows at 4 KiB, only the hard-label model was correct on 15 cases and only refined was correct on 22. The apparent gain in fold zero reversed. The hard-label model disagreed with its teacher 37 times, compared with zero disagreements for refined. Across all pen folds the two students made 126 and 124 errors respectively. The directions differ across writers' folds, and overlapping training sets prevent treating these as independent repetitions.

On 2,548 remaining optical rows the 4 KiB hard-label model recovered six cases and lost two. Across all optical folds it made 19 errors versus 27 for refined, even though its teacher score RMSE rose from 0.0914 to 0.2297. Classification and score preservation can move in opposite directions. A policy that routes small margins for review would need its own threshold check.

## Reproduction

From the project root run `python scripts/kernel_followup.py` to verify the paired training table and print hashes of both full-training model files. Add `--out ../kernel-diagnostic` to write the CSV and both binaries into a new directory. The fitting API is `fit_hard(x, digits, teacher, budget, seed=221)`. The function returns the centre matrix, coefficients, intercept and radial width expected by `codec.radial`. Use the original scaled training rows in order. The fixed greedy start has no random draws. No optional threshold is included in the payload.

| Full training fit | Bytes | SHA-256 |
| --- | --- | --- |
| Optical | 4,032 | `4e99d7b139197c5a4f4c28fa0041fec7fec4ff410c50bd6ce1227342786d050a` |
| Pen | 4,060 | `3eb2a445537ecc4b179e14e63692789207571564f686947f35a47a12286def5b` |
