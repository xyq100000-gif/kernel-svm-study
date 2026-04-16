| dataset       | model              | most_frequent_selection                |   count |   n_repeats |
|:--------------|:-------------------|:---------------------------------------|--------:|------------:|
| Breast Cancer | Exact RBF SVM      | C=10.0, gamma=0.01                     |       4 |           5 |
| Breast Cancer | Kernel Expansion   | C=1.0, gamma=0.01                      |       5 |           5 |
| Breast Cancer | Linear SVM         | C=0.1                                  |       5 |           5 |
| Breast Cancer | Logistic           | C=1.0                                  |       3 |           5 |
| Breast Cancer | 1-hidden-layer MLP | hidden_layer_sizes=(64,), alpha=0.0001 |       3 |           5 |
| Breast Cancer | RFF + Linear SVM   | C=1.0, gamma=0.01, n_components=500.0  |       3 |           5 |
| Ionosphere    | Exact RBF SVM      | C=10.0, gamma=0.01                     |       4 |           5 |
| Ionosphere    | Kernel Expansion   | C=0.1, gamma=0.01                      |       3 |           5 |
| Ionosphere    | Linear SVM         | C=0.1                                  |       3 |           5 |
| Ionosphere    | Logistic           | C=10.0                                 |       2 |           5 |
| Ionosphere    | 1-hidden-layer MLP | hidden_layer_sizes=(64,), alpha=0.0001 |       4 |           5 |
| Ionosphere    | RFF + Linear SVM   | C=1.0, gamma=0.01, n_components=100.0  |       2 |           5 |