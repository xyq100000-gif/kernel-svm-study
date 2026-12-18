# Compressing an RBF decision function

A compact radial model can approximate a teacher closely and still make a few extra mistakes. This study reports both teacher fidelity and parity classification. The main comparison changes how the student chooses centres. A separate exploration changes the training objective.

## Common teacher

Divide the optical inputs by 16 and the pen inputs by 100. Both conventions are fixed by the file format. There is no learned feature transform. The binary target is one for odd digits. A positive score predicts odd. Each [teacher](../parity/kernels.py) is a C-SVC with a Gaussian kernel, fitted with solver tolerance $10^{-4}$. Its signed support coefficients already include the class signs.

$$
t(x)=b_T+\sum_{j=1}^{s}\alpha_j k(x,v_j),
\qquad k(x,z)=\exp(-\gamma\|x-z\|^2).
$$

For each supplied training partition, run a fresh inner three-fold selection over $C$ in 2, 10 and 50 and a width multiplier $a$ in 0.5, 1 and 2. In each inner fit use $\gamma=a/\sum_j\operatorname{Var}(X_j)$ with population variances from that inner training fold alone. Round the scale to float32 before fitting so the teacher and students can use identical scales. Choose the largest total number of correct parity predictions across the inner validation rows. Ties favour smaller $C$, then smaller $a$. Recompute the variance trace on the supplied training partition and refit. This criterion weights rows equally. The primary external comparison uses balanced accuracy.

The optical inner folds stratify on original digit identity with shuffle seed 221. Pen inner folds use `GroupKFold(3)` on the available training groups. The outer optical development split uses shuffled three-fold digit stratification with seed 3071. The outer pen split uses the remainder of the training writer group number modulo three. A preliminary pen teacher check used row stratification before writer grouping was available. It contributed no student comparisons. All recorded pen comparisons use the grouped design. See the [study design](design.md) for the scope of each comparison.

## What fits

A file holds a 16-byte header including the input divisor and $\gamma$, a four-byte intercept, one byte per centre coordinate and four bytes per coefficient. The [decoder](../parity/codec.py) reconstructs coordinates by dividing the stored integers by 255. Scores use float64 arithmetic on the decoded values. Compression concerns the parameters required for one decision. Training matrices, executable code and optional review thresholds have separate costs.

| Input | Width | 1,024-byte slots | 2,048-byte slots | 4,096-byte slots |
| --- | --- | --- | --- | --- |
| Optical | 64 | 14 | 29 | 59 |
| Pen | 16 | 50 | 101 | 203 |

Each method uses $h=\min(s,\lfloor(B-20)/(d+4)\rfloor)$ centres at budget $B$ and dimension $d$. The full training fits produce 759 optical and 202 pen support vectors. The complete 8-bit centre representations need 51,632 and 4,060 bytes. Thus every pen support vector fits at 4 KiB. This does not imply exact teacher scores. Direct quantisation on the pen training rows changes two decisions before coefficient refitting.

For a direct 8-bit copy, `direct_teacher` takes every original support vector, rounds its coordinates to the nearest multiple of $1/255$ with ties to even, and rounds the original weights and intercept to float32. For a full float32 representation, pack the original support vectors directly. Both are distinct from fitting coefficients again.

## Matched students

Define $A_{ij}=k(x_i,z_j)$ and let $t$ be the teacher scores on the same training rows. The three students share a small ridge penalty $\lambda=10^{-6}$ and the same objective.

$$
J(Z,w,b)=\tfrac12\|Aw+b\mathbf 1-t\|^2+\tfrac{\lambda}{2}\|w\|^2.
$$

This is a sum over rows. The intercept is unpenalised. Quantise the teacher support dictionary before selecting any columns.

1. **Uniform.** Take the first $h$ entries of a seeded random permutation of the dictionary. The comparison across budgets uses nested prefixes.
2. **Greedy.** Centre all feature columns and the target, then select one kernel column at a time by orthogonal least squares. For residual target $r$ and residualised candidate $u$, the drop in unpenalised residual sum of squares is $(r^\top u)^2/(u^\top u)$. The implementation updates these quantities from the Gram matrix. Ties use the first remaining index. A near-zero norm or gain terminates useful selection. If needed, fill unused slots in support order. After selection use the common penalised coefficient fit.
3. **Refined.** Start from those same greedy centres. Allow each coordinate to move in $[0,1]$. Refit all coefficients analytically at each proposed location. Quantise the resulting centres and solve for the coefficients again. Keep the refined file only if its encoded training objective improves on greedy.

When all supports fit, uniform and greedy both use the entire dictionary in original order, so their files are identical. The random seed affects only sampling. The teacher selection, greedy search and refinement have fixed starts for the specified training rows.

## Eliminating the coefficients

Let $A_c$ and $t_c$ denote column-centred features and scores. Write $q=A_c^\top t_c$. At fixed centres solve

$$
(A_c^\top A_c+\lambda I)w=q,\qquad b=\bar t-\bar A w.
$$

The minimum of $J$ is $(t_c^\top t_c-q^\top w)/2$. The first term is constant in $Z$. Because the partial derivatives with respect to $w$ and $b$ vanish at this solution, the gradient of the profiled objective follows from differentiating each kernel at fixed coefficients. For $e=Aw+b\mathbf 1-t$,

$$
\nabla_{z_j}J=2\gamma w_j\sum_i e_i A_{ij}(x_i-z_j).
$$

L-BFGS-B uses this gradient with at most 100 iterations, eight stored corrections, gradient tolerance $10^{-6}$ and relative objective tolerance $10^{-11}$. The optimisation is local. The encoded acceptance check makes no guarantee about validation error. The [synthetic tests](../tests/test_kernels.py) compare the gradient to central finite differences, the ridge solution to augmented least squares and the greedy order to explicit trial refits.

## Development screen

The [screening script](../scripts/kernel_screen.py) reproduces [102 rows](../results/kernel_screen.csv) on development fold zero. These are repeated exploratory comparisons, including repeated baselines. They use the same first fold that contributes to the development summaries. Neither the screen nor those summaries provide an independent estimate of transfer.

* `pilot50` compares nine settings per input at 1 and 4 KiB. The starting centres come from uniform sampling, greedy selection or separate clustering within each of ten digits. It allows 50 optimisation steps. At full coverage this first pilot retained the sampling and selection order.
* `pilot100` compares 11 settings per input at all three budgets. It adds clustering by parity, an intermediate penalty and hard-label targets. It allows 100 steps and uses canonical support order when all vectors fit. Both pilots report the fitted candidate before the final method's acceptance guard.

For clustered starting points allocate one centre per class. Assign remaining centres to the class maximising its training count divided by its current allocation plus one. Each class uses one k-means run seeded at 221 plus its class number. The `digit` initialisation uses extra supervision. It stays outside the matched comparison.

The `fixed` setting fits only the coefficients. The `empirical` setting minimises $J$. Two other settings add $\eta R/2$ to $J$, with $\eta=0.1$ for `weak` and $\eta=1$ for `joint`. The squared distance between the two kernel expansions, excluding intercepts, is

$$
R=w^\top K_{ZZ}w-2 w^\top K_{ZV}\alpha+\alpha^\top K_{VV}\alpha.
$$

These Gram matrices evaluate the same Gaussian kernel at student centres $Z$ and teacher supports $V$. The `hilbert` setting minimises $R/2$ plus the coefficient ridge alone and matches the mean score through the intercept afterwards. If `hard_share` is $p$, the empirical target becomes $(1-p)t_i+p(2y_i-1)\operatorname{mean}(|t|)$ for binary label $y_i$. The RKHS term still uses the original teacher. The final matched comparison uses $p=0$ and the original empirical objective throughout. The other settings change the information or objective and answer different questions.

## Reading the evidence

The following counts pool the three training-only outer folds at seed 221. The error counts use raw parity decisions. Disagreements compare the refined student with its own fold's uncompressed teacher. RMSE uses the signed teacher scores.

| Input | Bytes allowed | Uniform errors | Greedy errors | Refined errors | Refined disagreements | Refined score RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| Optical | 1,024 | 759 | 221 | 25 | 12 | 0.163 |
| Optical | 2,048 | 395 | 113 | 27 | 12 | 0.124 |
| Optical | 4,096 | 156 | 49 | 27 | 10 | 0.091 |
| Pen | 1,024 | 418 | 180 | 132 | 16 | 0.085 |
| Pen | 2,048 | 172 | 131 | 123 | 3 | 0.019 |
| Pen | 4,096 | 122 | 122 | 124 | 0 | 0.004 |

On 3,823 optical development rows, allowing more centres brings the scores closer to the teacher while leaving two more errors than the smallest refined file. On 7,494 pen rows the 4 KiB refined model exactly matches the teacher's decisions and makes two more errors than greedy. These small differences illustrate why a distillation loss and a classification score must both be reported.

To check the algebra run `python -m unittest discover -s tests -p test_kernels.py`. To reproduce the exploratory table run `python scripts/kernel_screen.py`. Both commands use the project root. The screen reads only the two training matrices and the pen training-group file.
