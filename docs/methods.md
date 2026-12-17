# Selection, reduction and validation

## Why the estimand changed

The [original study](https://github.com/xyq100000-gif/kernel-svm-study/tree/archive-v1-kernel-study) compared training algorithms on nonlinear illustrations and two real benchmarks. The archived headline on Ionosphere was 92.39% accuracy for RBF SVC and 92.11% for a random Fourier map with a linear SVM over five holdouts. Different solvers, a single tuning split per repeat and one random basis per fit complicate an attribution to approximation alone.

This follow-up asks how much predictive performance survives a **storage** limit. The first three datasets are development evidence, including the budget choices. The [digit transfer plan](transfer_protocol.md) was recorded after inspecting them and before scoring the new parity task. It is an internal evaluation design. The archived and new scores use different metrics, splits and inputs. Their difference cannot measure an improvement.

## Comparable classifiers

All estimators solve binary C-SVC through the same LIBSVM backend on a precomputed Gram matrix, using an intercept and tolerance 0.0001. Features are centred and scaled from the training rows of each fit. A constant column gets scale one. For a standardised vector z, the kernels or feature maps are

| Candidate | Computation | Information needed at prediction |
| --- | --- | --- |
| Linear | Inner product | One coefficient vector and intercept |
| Exact RBF | exp(−γ ‖z − s‖²) | Support vectors, dual weights, γ and intercept |
| RFF, D = 32, 128, 512 | Draw D/2 independent Gaussian frequencies with covariance 2γI. Concatenate cosine and sine and divide by √(D/2). | Frequencies and primal weights, plus intercept |
| Nyström, m = 16, 64, 128 | Uniform landmarks L without replacement. With K(L,L) = UΛUᵀ, project as K(z,L)UΛ⁻¹ᐟ². Retain eigenvalues above 10⁻¹⁰ of the maximum. | Multiply the primal weights by UΛ⁻¹ᐟ² once. Keep only landmarks, the resulting weights, γ and intercept. |

All numerical sizes include means and scales. Within a fit, smaller random feature maps use prefixes of the larger draws. A Nyström landmark is a training row. None is selected from validation data. This common-solver design materialises training Gram matrices even for approximations. It isolates the representation and score storage. It gives no evidence about scalable training.

References include [Rahimi and Recht, 2007](https://papers.nips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html) for random features, [Williams and Seeger, 2000](https://proceedings.neurips.cc/paper/2000/hash/19de10adbaa1b2ee13f77f679fa1483a-Abstract.html) for Nyström approximation and [orthogonal least squares for RBF networks](https://doi.org/10.1109/72.478404) for related selection methods. The implementation combines standard techniques.

## Train first, score later

1. Ionosphere, Banknote and WDBC use four repetitions of stratified five-fold splits with seeds 801 to 804. Equal feature vectors always stay together, including in the inner splits. There are respectively 350, 1,348 and 569 unique vectors. Duplicates retain their frequency weight within a fold. Unknown dependence between distinct records can still matter.
2. On each outer training set take three inner folds. Index outer splits by s = 5 × repeat + fold, starting at zero. Split seed is 4071 + s. Map seeds are 73000 + 10s for refitting and that value plus 1, 2, 3 for the inner folds.
3. For each candidate maximise mean inner balanced accuracy over C in {0.1, 1, 10} and γ in {0.25, 1, 4}/d for nonlinear fits with d input columns. Compare unrounded floating-point scores. Only an exact floating-point tie keeps the first multiplier and then the first C. On WDBC repeat 0, fold 0, Nyström 128 at multiplier 1, the rational averages for C = 1 and C = 10 coincide. Their stored floating-point scores differ by about 10⁻¹⁶ and the code selects 10. This example makes solver and rounding sensitivity concrete. The linear fit has only the C grid. Refit all eight chosen candidates before looking at outer scores.
4. Balanced accuracy is the average of sensitivity and specificity, each computed within the scoring fold. The reported mean weights folds equally. Accuracy and all four confusion counts are also available. Repeated folds overlap. Ranges indicate split variability, with no independent-sample confidence claim.
5. For a storage policy, filter the eight training fits by numeric array bytes. Among those within 0, 1 or 2 percentage points of the best feasible inner score, prefer the smallest, then higher score, then name. Hyperparameter scores use float64 for both precision policies. At 32 bits, cast arrays and inputs before outer evaluation. The policy comparison tests fixed rules. Selecting a budget from the outer results would be exploratory.

There are 162 combinations of task, precision, budget and slack. A byte count at this stage excludes file headers, method tags and runtime objects. Only the later RBF reduction experiment measures complete binary files.

### Map uncertainty

On the five first-repeat radar splits, fix C and γ from each selected training fit. Generate 12 fresh random bases for each of the six approximation sizes and refit. For a given size, calculate max minus min balanced accuracy across those 12 draws and average that range over the five splits. RFF 128 has a mean range of 8.43 percentage points, versus 4.19 points for Nyström 64. Their stored numeric arrays are 18,984 and 18,480 bytes. This comparison conditions on the selected parameters and excludes tuning variation.

## A second pass under a hard file limit

The first model grid left only a linear float64 score feasible on Ionosphere at 4 KiB. The follow-up starts with each split's exact training RBF model and uses its saved training-selected C and γ. A teacher is this fitted SVM. A reduced model approximates its continuous training margins using a subset of teacher centres.

Let each column of A contain the RBF of all training rows against one teacher support vector. Remove column means and centre the margin vector y. After projecting out the selected span, each remaining column r gives a potential least-squares improvement (rᵀy)²/(rᵀr). Choose the largest, remove its direction and repeat. Stop if residual squared norm or improvement is negligible. Refit the selected coefficients by least squares and restore the intercept from the means. The control chooses uniformly without replacement and uses the same least-squares fit. Its reported scores average five draws per fold. If everything fits, keep the original teacher instead.

The file cap is 1, 2, 4, 8 or 16 KiB, with 1 KiB = 1,024 bytes. Every stored file is decoded before scoring. For a fixed format, take the longest prefix that fits. The selection approximates squared margins without targeting balanced accuracy directly. Encoding is applied after fitting and uses no held-out examples.

### KRB1 binary layout

Little endian throughout. A fixed 8-byte header stores four magic bytes, a one-byte format index, a one-byte input dimension and a two-byte centre count. The array order is means, scales, bias, γ, coefficients and centre data. Read [the codec](../kernellab/codec.py) for length and shape validation.

| Format | Bytes for d features and m centres |
| --- | --- |
| F64 | 8 + 8(2d + 2) + 8m(d + 1) |
| F32 | 8 + 4(2d + 2) + 4m(d + 1) |
| Q8 | 8 + 4(2d + 2) + m(d + 8) |

Q8 stores an int8 coordinate matrix and one float32 scale per centre, plus float32 coefficients and other parameters. Use each centre's largest absolute coordinate divided by 127 with a positive floor, then round and clip to ±127. The decoder expands the centres to float32. The browser accumulates distances in JavaScript numbers. All 1,797 labels were compared with Python. The model file excludes Python, browser code, working memory and the data needed for an application.

## Testing and interpretation

The digit task uses its original writer separation. Digit parity is derived from the original digit label. The comparison file at matched capacity in centre count uses the same 49 selected vectors and weights as Q8, stored in float32. Its 13,268 bytes exceed the cap. Only one test label changes with coordinate quantisation. The measured gap to the full RBF fits the pattern of basis reduction dominating coordinate precision on this test. A different task may behave differently.

The 95.83% result is a single held-out score across 13 new writers. Images within a writer may be correlated. Exact overlap checks cover feature vectors only. The demonstration deliberately includes mistakes, so its examples do not estimate error rates. No data here support claims of production deployment, real-world savings or clinical performance.

Timing uses one fixed model per dataset, outer repeat 0 and fold 0 on a Windows CPU, Intel Core Ultra 9 275HX. Native thread pools are limited to one thread. After four warm-up calls, randomise the order of configurations within each of 21 blocks. Each block averages 64 calls for a single row and 12 calls for a batch of 64 rows. The table gives the median, 10th and 90th percentiles of block means in microseconds per call, including standardisation and input checks. File loading, training and decoding are excluded. In the timing file, *greedy4* uses the float64-selected basis and its cast, while *packed4* is the decoded 4 KiB Q8 model. Its bytes column counts decoded numeric arrays. Timing varies with hardware, scheduling, batch size and numerical libraries.
