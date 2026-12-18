# An independent lower bound for the binary ReLU model

This post-evaluation check revisits the continuous one-count neighbourhood of the optical parity model. It uses the decoded model, a raw feature vector and the **original prediction sign**. It never needs the true digit. A direct integer example can establish a changed decision. Failure to find one leaves a question about every other point in the box.

## A box in common coordinates

For each pixel count, let $L$ and $H$ be its lower and upper endpoints after a one-unit edit is clipped to the valid count range. With normalisation maximum $M$, write the input as

$$
x(z) = \frac{L+H+(H-L)\odot z}{2M},\qquad z\in[-1,1]^d.
$$

This represents every real point in the clipped box, including its boundary. Let $a_i(z)=m_i+A_i z$ be hidden preactivation $i$. Its exact range is $[l_i,u_i]=[m_i-\lVert A_i\rVert_1,m_i+\lVert A_i\rVert_1]$. Multiply the output bias and output weights by the chosen sign, giving $c$ and $v_i$. The goal is a strictly positive lower bound on

$$
F(z) = c + \sum_i v_i\max(0,a_i(z)).
$$

When $v_i\ge 0$, every slope $p_i\in[0,v_i]$ gives the lower line $p_i a_i$. For $v_i<0$, the signed contribution equals $\min(0,v_i a_i)$. Choose $v_i\le p_i\le 0$ and add an intercept

$$
e_i = \min\{-p_i l_i,(v_i-p_i)u_i\}.
$$

Indeed, the difference between the contribution and $p_i a_i$ is the minimum of two lines with slopes $-p_i$ and $v_i-p_i$. Their respective minima occur at $l_i$ and $u_i$. This remains valid when the entire range is on one side of zero.

Summing the lines **before** minimising over their common input gives the lower bound

$$
B = c + \sum_i p_i m_i + \sum_i e_i -
\left\lVert\sum_i p_i A_i\right\rVert_1.
$$

Only unsplit negative terms need a nonzero intercept. Minimising the resulting affine function uses the exact minimum over the unit box.

## Choosing slopes and covering branches

The first pass uses the sign of the preactivation interval and a chord on each uncertain negative term. If the check fails, a small linear program searches for useful slopes for uncertain positive terms. It keeps their convex hinges with auxiliary variables constrained to be at least zero and at least the preactivation. The remaining terms use affine lower estimates. Inequality multipliers propose positive-term slopes. The verifier clips these slopes to the legal interval and recomputes $B$.

A negative hinge can be replaced by two children, one with its term fixed to zero and the other with its term fixed to $v_i a_i$. The parent function is the pointwise minimum of the two child functions, so **both children must pass on the entire box**. No additional constraint identifying an activation region is required. The implementation prioritises the largest estimated gap at the candidate from the linear program. This choice affects search cost. It cannot certify a node by itself.

## Integer verification of each accepted node

The decoded PAR3 weights and biases are dyadic. The implementation finds a common power-of-two denominator $U$ that represents all of them exactly and gives room for rounding the proposed slopes. It reconstructs the preactivation centre and basis with denominator $2MU$. Proposed slopes are rounded to multiples of $1/U$ and clipped again using integer endpoints. For each branch already fixed, the exact assigned line replaces the suggestion. All intercepts, the combined affine minimum and the positive guard comparison use arbitrary-precision Python integers with the common score denominator $2MU^2$.

The solver's objective value and termination tolerance never certify a node. A numerical heuristic may stop an unsuccessful search early. A failed optimisation, an unfinished branch or exhaustion of the node limit returns an unresolved result. The integer check applies to the real-valued function with these decoded coefficients. It does not verify every floating-point operation in a particular C, BLAS or hardware implementation. Stability of a prediction also says nothing about whether the original decision was correct or whether a human would interpret an edited image the same way.

## Calling the checker

Pass an integer feature matrix of shape `(n, d)` and an array of signs of shape `(n,)`. Select rows without previously found witnesses for an independent recheck, including rows screened stable by earlier bounds.

```python
import numpy as np
from parity.relu_branch import relu_check

signs = np.where(model.scores(raw) > 0, 1, -1)
idx = np.flatnonzero(~changed)
verified, nodes = relu_check(model, raw[idx], signs[idx], return_nodes=True)
```

The default limit is 2,048 nodes per row. A `False` result leaves the row unresolved. A separate witness is required to claim a flip. [The implementation](../parity/relu_branch.py) is restricted to binary, one-hidden-layer ReLU networks. [The tests](../tests/test_relu_branch.py) check both branch children, a continuous dip between integer inputs, clipping, solver failures and exact two-dimensional minima obtained by enumerating all cell vertices with rational arithmetic.
