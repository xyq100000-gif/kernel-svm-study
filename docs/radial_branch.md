# Screening Gaussian models by monotonicity

This post-evaluation check asks whether the **original prediction sign** holds throughout the continuous, clipped one-count neighbourhood of an optical digit. It rechecks the model directly from its decoded coefficients. It needs neither an earlier stability bound nor the true digit. A lower bound on a partial derivative can reduce the problem to a face of the box.

## A positive multiplier preserves signs

Write the Gaussian score as $f(x)=b_0+\sum_i w_i\exp(-\gamma\lVert x-c_i\rVert^2)$, with $\gamma>0$. Let $s$ be the original decision sign, $+1$ for an odd prediction and $-1$ for even. Clip each count to its allowed range after adding or subtracting one, then divide both endpoints by the model maximum. The implementation casts counts to float64 before subtraction to avoid unsigned wraparound.

Let $m$ be the midpoint of the current normalised box, with $d$ active coordinates of positive half-widths $r$. Write the active offsets as $\delta=r\odot z$ for $z\in[-1,1]^d$. The remaining offsets are zero. Retain every coordinate when computing the distance to $m$. Restrict directions $h_i$ to the active coordinates. Define

$$
k_i=s w_i\exp(-\gamma\lVert c_i-m\rVert^2),\qquad
b=s b_0,\qquad h_i=2\gamma(c_i-m)_{\rm active}.
$$

For any shift $p$ fixed on this box, put $g_i=h_i-p$ and $q=\gamma\lVert\delta\rVert^2-p^\top\delta$. Expanding each squared distance gives

$$
F(\delta)=s f(m+\delta)\exp(q)=\sum_i k_i\exp(g_i^\top\delta)+b\exp(q).
$$

The multiplier is strictly positive. The code chooses $p=\sum_i |k_i|h_i/(\sum_i |k_i|+|b|+10^{-30})$ to reduce exponent ranges. A new box may use a new shift. Only the sign conclusion carries across boxes. The numerical size of the scaled margin changes.

## Lower quadratics for signed terms

The exponential remainder has the exact representation

$$
\exp(t)=1+t+\beta(t)t^2,\qquad
\beta(t)=\int_0^1 (1-v)\exp(vt)\,dv=\tfrac12\,{}_1F_1(1;3;t).
$$

The integral is positive and increasing in $t$. For $t_i=g_i^\top\delta$ define $R_i=\sum_j|g_{ij}|r_j$. Since $|t_i|\le R_i$, any signed coefficient $u_i$ satisfies

$$
u_i\exp(t_i)\ge u_i\left[1+t_i+\beta(-\operatorname{sign}(u_i)R_i)t_i^2\right].
$$

The intercept term has a quadratic exponent. Write $A=\gamma\lVert\delta\rVert^2$, $P=p^\top\delta$, $T=\gamma\lVert r\rVert^2$, $S=\sum_j|p_j|r_j$ and $M=T+S$. Then $0\le A\le T$, $|P|\le S$ and $|q|=|A-P|\le M$. For any coefficient $B$,

$$
B\exp(q)\ge B(1+q)+\min(B,0)\,\beta(M)\,q^2.
$$

Only a negative coefficient requires an upper bound on $q^2$. Weighted Cauchy and $A\le T$ give

$$
q^2\le M\left(A^2/T+P^2/S\right)\le M\left(A+P^2/S\right).
$$

Omit the fraction whose denominator vanishes, since its numerator also vanishes. The derivative calculation keeps $A$ in this final expression. For the score calculation the code relaxes this residual further by replacing $A$ with $T$. The multiplying coefficient is nonpositive, so the inequality still gives a lower bound. This avoids adding negative curvature on the widest axes before the spectral bound. The original term $B(1+q)$ stays unchanged.

## Eliminating an axis

Choose an orientation $e_j$ of $+1$ or $-1$ from the midpoint derivative. The derivative is with respect to a **normalised offset** $\delta_j$. Differentiating the scaled score gives

$$
e_j\frac{\partial F}{\partial\delta_j}
=\sum_i e_j k_i g_{ij}\exp(g_i^\top\delta)
-e_j b p_j\exp(q)+2\gamma e_j b\delta_j\exp(q).
$$

Apply the preceding envelopes again with $u_i=e_j k_i g_{ij}$ and $B=-e_j b p_j$, selecting the safe endpoint of each exponent interval afresh. For the last term use

$$
2\gamma e_j b\delta_j\exp(q)
\ge 2\gamma e_j b\delta_j-2\gamma |b|r_j\left(\exp(M)-1\right).
$$

This follows from $|\exp(q)-1|\le\exp(M)-1$ and $|\delta_j|\le r_j$.

If the lower bound on the oriented derivative is strictly positive over the **entire** box, the minimum of $F$ lies on the lower face for $e_j=+1$ and the upper face for $e_j=-1$. All such coordinates can be fixed together because each inequality holds throughout the same box. Positivity on the reduced face then suffices on the original box. The algorithm recomputes its multiplier on that face. A single remaining point is evaluated directly.

If no direction is established and the score bound is insufficient, the algorithm attempts to bisect along the axis with the largest midpoint score sensitivity times its half-width. Both closed halves must pass. A midpoint with insufficient signed score, a failed numerical check or an exhausted node budget leaves the row unresolved.

## Bounding the common quadratic

Each envelope is a quadratic $c+v^\top z+z^\top Qz$ on the unit box with symmetric $Q$. The code takes the larger of two lower bounds.

1. Set $D_i=Q_{ii}-\sum_{j\ne i}|Q_{ij}|$. The matrix $Q-\operatorname{diag}(D)$ is symmetric, diagonally dominant and positive semidefinite. Minimise each $D_i z_i^2+v_i z_i$ on $[-1,1]$ independently.
2. Choose $\lambda\le\min(0,\lambda_{\min}(Q))$ and write $H=Q-\lambda I$. Then $\lambda\lVert z\rVert^2\ge\lambda d$ and $H$ is positive semidefinite. A tangent at any $t$ gives the lower bound

$$
c+\lambda d-t^\top Ht-\lVert v+2Ht\rVert_1 .
$$

Eight projected gradient steps suggest a point $t$. The inequality needs no convergence. The implementation shifts the computed smallest eigenvalue down by a safety allowance before clipping it at zero and checks the resulting matrix by Cholesky factorisation.

## Calling the checker

Pass a decoded binary Gaussian model, an integer count matrix of shape `(n, d)` and original prediction signs of shape `(n,)`. The example rechecks every row without a recorded integer change.

```python
import numpy as np
from parity.radial_branch import radial_check

signs = np.where(model.scores(raw) > 0, 1, -1)
idx = np.flatnonzero(~changed)
passed, nodes = radial_check(model, raw[idx], signs[idx], return_nodes=True)
```

The default limit is 128 visited boxes per row. Face reductions within a box do not count as new nodes. The numerical screen stays within the scale of the fitted tasks. It defers the entire batch if $\gamma$ times the full input dimension exceeds 64 or $\sum_i |w_i|+|b_0|$ exceeds 1,024. Extreme exponents can lose midpoint terms before rescaling. A `False` result is inconclusive. Claiming a changed decision requires a separate replayable example. A stable sign can still be the wrong prediction.

[The implementation](../parity/radial_branch.py) compares scaled score and derivative bounds to a positive guard of $10^{-7}$. This is a numerical screen using float64, with no directed rounding or verified error bounds on exponentials or eigensolvers. The guard applies to the scaled quantities. It does not imply a fixed lower margin in the original score or certify every hardware implementation. [The tests](../tests/test_radial_branch.py) compare both envelopes with direct scores and derivatives, exercise unsigned clipping and face elimination, and check a continuous sign change between integer inputs.
