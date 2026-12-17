# Transfer check on a new task

This is an internal, pre-evaluation design note. It is not an external preregistration.

The three development tasks suggested a question after the initial results were inspected. Can a model that stores only a small subset of support vectors keep most of the predictive gain from an RBF kernel? All results on those three tasks, including reductions, are descriptive.

The transfer test uses UCI Optical Recognition of Handwritten Digits. It keeps the supplied training and test files separate so their writers do not overlap. Predict odd versus even. Use all 64 features and all rows. Hold the entire test file out of preprocessing, teacher selection, centre choice, coefficient estimation and quantisation. Report any exact feature overlap. No filtering based on test outcomes.

* Tune a linear and an RBF C-SVC by the same inner procedure as in the main analysis with three training folds, split seed 5391 and map seed 90100.
* Use one cap of 4 KiB (4,096 bytes) per reduced binary file including its 8-byte header. Use a greedy least-squares approximation to the RBF training margins and a uniform centre control with five seeds 221 through 225. Refit the intercept and weights by least squares in both methods.
* Compare float64, float32 and signed int8 centre coordinates with one float32 scale per centre and float32 for other numbers. For the primary compact comparison, use greedy int8 centres. Include float32 at that same centre count without the cap to isolate representation error from the benefit of extra centres.
* Score balanced accuracy, ordinary accuracy and agreement with the exact RBF labels. Primary quantities are the change in balanced accuracy against linear and against exact RBF. Share every result, including a loss. Fit no additional classifiers in response to the held-out scores.

This tests one new binary target on unseen writers. It does not estimate variation over populations of writers or constitute an external replication. The other three tasks are separate from this transfer check.
