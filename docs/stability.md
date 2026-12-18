# What could change a decision?

These diagnostics target all eight 4 KiB candidates at the primary seed. A clean digit is always the reference. The procedure was fixed after looking at development records. It is separate from model selection.

## Two different questions

1. **Find a witness.** Change one input coordinate by one through four raw integer units, clipped at the data limits. Try every coordinate and both directions. A witness is a change of the predicted class. The original prediction might itself be wrong. Also count originally correct cases that change. A count in the four-unit column includes one-unit cases. Exhaustion certifies only that there was no witness inside this particular finite set.
2. **Bound a neighbourhood.** Allow *every* coordinate to move at once by any real amount up to one raw unit, including non-integers. Clip to the input range. The procedure below bounds the whole score. Report stable cases and stable **correct** cases separately. Unresolved cases need not admit a flip. These are analytic enclosures evaluated numerically in float64 with a 1e−8 guard, without directed rounding. They are an engineering screen, not a proof about every floating-point implementation.

A pen unit is a point on a 0–100 coordinate scale. An optical unit is a single ink count in a 4 by 4 region. A joint coordinate box may contain shapes that no writer would produce. The two scales cannot be compared physically.

## How the bounds work

Use the clipped, rescaled box with midpoint x and half-widths r. For a linear function w·x + b the radius is the sum of |w_j| r_j.

For a ReLU with preactivation interval [l, u], use its exact affine behaviour when the interval is on one side of zero. When l < 0 < u, the chord through (l, 0) and (u, u) lies above the ReLU. Either zero or the identity is a lower line. Choose the identity when l + u ≥ 0. Form a linear bound on each output by selecting the appropriate side according to its outgoing weight sign. Bound that linear form over the original box. Intersect with direct interval propagation. For ten logits, use that log-sum-exp is increasing in each component. Bound the odd and even sides separately, then subtract opposite endpoints.

For a radial centre c let t = ||x + δ − c||² with |δ_j| ≤ r_j. Compute its minimum and maximum distance over the box. The exponential exp(−γt) is decreasing and convex. Its tangent at the midpoint distance is a lower affine function of t. Its chord through the two endpoints is an upper one. Reverse the roles for negative coefficients. Summing these signed functions gives a constant plus a **shared** separable quadratic in δ. Each coordinate reaches its extrema at an endpoint or at the clipped stationary point. Intersect these bounds with the direct per-centre interval. Preserving the common perturbation can reduce the slack from treating all centres independently.

Tests enumerate integer cases on four coordinates and sample additional box interiors and corners. Any observed one-step axis flip on an input screened stable fails the study.

## Moving the original image

Apply a one-pixel left, right, up or down translation at 32 by 32 resolution, fill with zeros and recompute every 4 by 4 ink count. A sample passes the five-view test only if it is correct at the original position and in all four moves. This test includes changes to multiple bins and may remove ink at a border. It differs from a one-bin edit and from the simultaneous one-unit box.

A separate training-only intervention compares the full-width binary network against a model seeing one random view per original image per epoch. No extra inference views or file bytes are allowed. Keep the main scores unchanged. Test paired initialisations on clean and shifted views. The original test labels had already been examined in an earlier version of this project.

## Additional counterexample

A second radial objective is recorded in [the follow-up plan](kernel_followup_plan.md). It was promising on development fold zero. Compare actual classification with teacher imitation for both input types at 4 KiB regardless of the direction of the result. This challenger cannot replace a primary choice.

The [former 4,056-byte optical model](https://github.com/xyq100000-gif/kernel-svm-study/tree/archive-v2-kernel-lab) also runs on the same 1,797 images. Its preprocessing and teacher differ. Interpret the before/after comparison as a change of the complete pipeline.
