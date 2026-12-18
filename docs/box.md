# Which correct decisions survive a joint change?

This is a **post-evaluation** investigation of three optical files at the 4 KiB limit, seed 221. No new parameters were fitted. The [initial check](stability.md) returned zero stable images for the refined radial model. Separate ranges for each basis function lost the fact that every basis sees the same input. A zero lower count says little about the underlying classifier.

## The question

For each image allow all 64 counts to vary together in the clipped ranges $[\max(0,x_j-1),\min(16,x_j+1)]$. A stable prediction has the same sign over this whole continuous box. Each flip here has a concrete, integer-valued example. The analysis concerns the real functions defined by the stored coefficients. It does not assume a particular rounding sequence on a device.

| Optical model | Correct originals | Stable predictions | Confirmed flips | Stable and correct | Lost from correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy RBF | 1,759 | 1,572 | 225 | 1,568 | 191 |
| Refined RBF | 1,779 | 1,456 | 341 | 1,456 | 323 |
| Wide binary MLP | 1,768 | 1,556 | 241 | 1,555 | 213 |

The checks below cover all 5,391 image–model pairs. Four greedy and one neural decision are stably wrong. The ranking of the refined and greedy models **reverses**. Refinement recovers 20 clean hits at the cost of 112 fewer robust hits. The neural model trails the refined RBF by 11 hits on clean images and leads by 99 across the box. A single-coordinate, one-count check breaks only four of the refined model's correct decisions. It addresses a much smaller set of possible changes.

## A replayable failure

The [search](../parity/box.py) iterates corners suggested by the signed gradient, starting from the original and both opposite endpoints, then checks discrete endpoint replacements in forward and reverse coordinate order. Failure to find a flip conveys no guarantee. The [witness table](../results/witnesses.csv) uses zero-based row indices. Its last field has 64 characters in row-major order. Symbols `0` to `9` and `A` to `G` encode counts 0 to 16. Every example can be scored in the browser. The input-changes page displays the subset that broke correct decisions.

An [independent integer calculation](witness_check.md) checks all original decisions and the 807 integer examples. Even without any positive RBF certificates, 1,779 − 323 = 1,456 is an upper bound on the number of robustly correct refined predictions. The ReLU lower bound of 1,555 establishes the 99-image advantage independently of the positive RBF check.

## Proving the remaining signs

The [stage counts](../results/box.csv) distinguish increasingly strong screens on the same decoded files.

1. `initial` uses the planned bounds. `joint` adds a quadratic bound over the shared input, trying both zero and weighted shifts for RBF. `split` bisects a coordinate chosen by width and local gradient. Both closed children must pass. The first pass defers after 16 levels or over 64 open subregions per image. Nonfinite results cannot count as a pass.
2. `stable` uses a separate check from the original boxes. The [ReLU argument](relu_branch.md) combines lower affine functions, branches on ambiguous activation states and checks accepted nodes with integer arithmetic. A solver suggests slopes. It cannot certify a case by status alone.
3. The [radial argument](radial_branch.md) multiplies the signed score by a positive factor, exploits the common displacement of the Gaussian terms and fixes coordinates only when an oriented partial derivative has one sign throughout the region. A new multiplier may be chosen on each face because only a sign needs to be preserved. The ordinary implementation uses floating-point guards.
4. The independent [Arb replay](../scripts/enclose.py) removes reliance on the floating-point screen for the two RBF counts. It reads centres as integers divided by 255, converts the binary32 coefficients to exact ratios and uses 96-bit ball arithmetic. It encloses every integer flip separately and restarts from the original box for every other image. It fails if a required sign remains undecided, if search runs out of nodes or if the table differs. Intermediate node counts can vary.

### How the independent replay checks the quadratic

The Taylor coefficient $\beta(t)=\int_0^1 (1-u)e^{ut}\,du$ is increasing. The replay evaluates it using the confluent hypergeometric function $\,_1F_1(1,3,t)/2$. A term with an interval coefficient can take its lower endpoint since the exponential is positive. For a positive coefficient use the lower end of the exponent range to bound $\beta$, and for a negative coefficient use the upper end. The bias exponential and derivative corrections follow the [quadratic inequalities](radial_branch.md). A cheap test tries the worst absolute linear displacement with the negative remainder bounded over the whole region before building the matrix.

Suppose the resulting lower function is $c+v^\top z+z^\top Qz$ on $[-1,1]^d$. Let $R$ be **any** real matrix of the right shape and $u$ any vector. Write $E=Q-RR^\top$. Completing the square gives

$$
 \lVert R^\top z\rVert^2 \ge 2u^\top R^\top z-\lVert u\rVert^2.
$$

For the symmetric residual use $2|z_i z_j|\le z_i^2+z_j^2$ and $z_i^2\le1$. A lower bound is therefore

$$
 c-\lVert u\rVert^2-\lVert v+2Ru\rVert_1+
 \sum_i \min\left(0,E_{ii}-\sum_{j\ne i}|E_{ij}|\right).
$$

The numerical eigensolver, Cholesky factorisation and projected search propose $R$ and $u$. The replay recomputes the residual and the complete inequality with enclosures. A poor proposal only makes the bound weaker. [Tests](../scripts/enclosure_checks.py) inject an incorrect factor and challenge the bound on 400 small quadratics, a real sign change and a constant box. The [Arb library](https://flintlib.org/doc/arb.html) and its [Python bindings](https://python-flint.readthedocs.io/) are part of the trusted arithmetic.

## Run the checks

```sh
python -I -S -B scripts/verify_witnesses.py
python -m pip install -r requirements.txt -r requirements-intervals.txt
python reproduce.py --intervals
python -m parity.box --out runs/boxes
```

The second command installs the optional interval dependency. The third checks the published files and the RBF enclosures. The fourth reruns the search, ReLU proof and floating-point RBF screens in a fresh folder. Combine `--full --intervals` on the reproduction command to do all of that plus refitting.

**Scope.** Different bins may all change at once. Even when an integer version is feasible as a bitmap, the edit need not represent normal handwriting or scanner noise. Translations of the raw bitmaps are a separate stress experiment with edge clipping. These results give neither a rate of naturally occurring errors nor a guarantee for an unseen writer.
