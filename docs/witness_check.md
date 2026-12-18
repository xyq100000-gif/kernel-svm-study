# Checking the changed decisions with integers

The [witness checker](../scripts/verify_witnesses.py) independently decodes the three 4 KiB optical files. It checks the original class of every input and every supplied example of a changed decision. It uses the Python standard library. Run `python -I -S -B scripts/verify_witnesses.py` from the project root.

For a raw count vector $x$ and a byte centre $c$, the squared distance is $N/(16\cdot255)^2$, where

$$
N=\sum_j(255x_j-16c_j)^2.
$$

Take $t=\gamma N/(16\cdot255)^2$. The two optical radial scales are at most one. Every coordinate difference has magnitude at most one, so $0\leq t\leq64$. With $r=t/64$, the degree-15 and degree-16 Taylor sums for $\exp(-r)$ enclose its value because the terms of the alternating series decrease in magnitude. The checker evaluates both sums as rational numbers, rounds the lower endpoint down and the upper endpoint up on a grid of spacing $2^{-80}$, and squares the resulting nonnegative interval six times. Each square again rounds outwards. This encloses $\exp(-t)$.

Binary32 coefficients are dyadic rationals. The checker uses their exact integer numerators after conversion to a common power-of-two denominator. A negative coefficient reverses the endpoints of its kernel interval. Both endpoints of the accumulated score must lie strictly on the same side of zero. For the binary ReLU network the inputs, stored integer weights, dyadic scales and biases permit direct integer evaluation with a common denominator. The final sign comparison for either family uses integers only.

Each supplied example must change the original decision while keeping all coordinates in range and within one count of the original. Repeated row indices, edit counts that fail to match the example and label discrepancies raise errors. A successful check supplies an upper bound on the number of robustly correct inputs by subtracting verified failures on originally correct inputs from the original correct count. The checker makes no stability claim for rows without a supplied example. Proving stability requires the separate continuous-box work.
