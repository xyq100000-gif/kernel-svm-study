| split     | dataset       | model            |   accuracy gain over linear SVM |
|:----------|:--------------|:-----------------|--------------------------------:|
| real      | Breast Cancer | Exact RBF SVM    |                           0.000 |
| real      | Breast Cancer | Kernel Expansion |                          -0.009 |
| real      | Breast Cancer | RFF + Linear SVM |                          -0.002 |
| real      | Ionosphere    | Exact RBF SVM    |                           0.031 |
| real      | Ionosphere    | Kernel Expansion |                           0.017 |
| real      | Ionosphere    | RFF + Linear SVM |                           0.028 |
| synthetic | Circles       | Exact RBF SVM    |                           0.523 |
| synthetic | Circles       | Kernel Expansion |                           0.527 |
| synthetic | Circles       | RFF + Linear SVM |                           0.527 |
| synthetic | Moons         | Exact RBF SVM    |                           0.056 |
| synthetic | Moons         | Kernel Expansion |                           0.062 |
| synthetic | Moons         | RFF + Linear SVM |                           0.067 |
| synthetic | Spiral        | Exact RBF SVM    |                           0.388 |
| synthetic | Spiral        | Kernel Expansion |                           0.385 |
| synthetic | Spiral        | RFF + Linear SVM |                           0.246 |