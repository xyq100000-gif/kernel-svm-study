# Training challenge fixed before fitting augmented models

This is an exploratory follow-up to the optical development comparison. No official evaluation records enter this work. Keep all existing methods unchanged.

## Intervention

Use the existing binary 4 KiB int8 network with 55 hidden ReLU units and the same single-logit objective, L2 penalty, Adam updates, 128-row batches, 110 epochs and seeds 221 to 225. For each fold and seed initialise on the original unshifted training rows only. Keep the same row permutation and number of optimisation steps in both arms.

Construct five views from each 32 × 32 training bitmap. Use the original, one pixel left, one right, one up and one down in that order. Translate with zero fill and crop at boundaries before aggregating 4 × 4 pixels into each of the 64 block counts. Divide by 16. At each epoch draw one uniform integer from zero through four independently per original row, using a fresh generator initialised with [seed, 39217]. Use that selected view once in the usual shuffled position. Keep the digit label, even when edge ink is lost. There is no tuning of view probabilities or training time.

## Checks and readout

Use only the three original digit-stratified optical training folds with split seed 3071. Split source rows before constructing their views. Compare decoded models on held-out original images and on each single translation separately. Predictions use odd logit greater than zero. Score one success for an all-five hit only if the same source and all four of its translations are correct. Report clean errors, directional errors, all-five accuracy and the number of initially correct sources broken by at least one shift. Record paired gains and losses in both clean and all-five hits, worst-digit accuracy and directional changes. No averaging across views at inference.

Report each seed and the equal-seed average. Improvement in all-five accuracy is the primary diagnostic. Show every clean cost or gain separately. These use repeated observations, not independent replications. No selection between seeds or retrospective revision of the baseline. Verify exact baseline model bytes through the frozen training code and ensure all coded networks fit the same header-inclusive limit.

Finally retrain the augmented method on all official optical training rows at each fixed seed. Store all five packed models for a separate evaluation by the main study. Limit claims to the four specified one-pixel translations. This task does not measure writer disjointness or robustness to arbitrary distortions.
