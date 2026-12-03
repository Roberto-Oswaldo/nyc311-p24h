## Cortes temporales

| Corte | Train desde | Train hasta | N train | % P_24h=1 train | Eval desde | Eval hasta | N eval | % P_24h=1 eval | Margen (h) |
|---|---|---|---|---|---|---|---|---|---|
| Corte 1 | 2025-01-01 | 2025-01-07 | 8794 | 61.900 | 2025-01-09 | 2025-01-12 | 5113 | 64.200 | 24.000 |
| Corte 2 | 2025-01-01 | 2025-01-11 | 14056 | 60.600 | 2025-01-13 | 2025-01-16 | 4243 | 55.100 | 24.000 |
| Corte 3 | 2025-01-01 | 2025-01-15 | 18440 | 60.800 | 2025-01-17 | 2025-01-20 | 3362 | 53.800 | 24.000 |
| Corte 4 | 2025-01-01 | 2025-01-19 | 21889 | 59.800 | 2025-01-21 | 2025-01-24 | 4961 | 43.900 | 24.100 |
| Prueba final | 2025-01-01 | 2025-01-23 | 26573 | 56.400 | 2025-01-25 | 2025-01-31 | 6141 | 57.100 | 24.000 |

## Metricas por corte (mejor configuracion de cada modelo; principal: roc_auc)

| model | config | fold | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|---|---|
| Bosque aleatorio | max_depth=None, min_samples_leaf=5, n_estimators=100 | Corte 1 | 0.910 | 0.958 | 0.900 | 0.928 | 0.962 |
| Bosque aleatorio | max_depth=None, min_samples_leaf=5, n_estimators=100 | Corte 2 | 0.858 | 0.943 | 0.791 | 0.860 | 0.935 |
| Bosque aleatorio | max_depth=None, min_samples_leaf=5, n_estimators=100 | Corte 3 | 0.888 | 0.950 | 0.836 | 0.889 | 0.941 |
| Bosque aleatorio | max_depth=None, min_samples_leaf=5, n_estimators=100 | Corte 4 | 0.878 | 0.948 | 0.765 | 0.847 | 0.922 |
| KNN | n_neighbors=50, weights=uniform | Corte 1 | 0.866 | 0.939 | 0.847 | 0.890 | 0.912 |
| KNN | n_neighbors=50, weights=uniform | Corte 2 | 0.852 | 0.931 | 0.790 | 0.854 | 0.926 |
| KNN | n_neighbors=50, weights=uniform | Corte 3 | 0.868 | 0.905 | 0.844 | 0.873 | 0.935 |
| KNN | n_neighbors=50, weights=uniform | Corte 4 | 0.862 | 0.907 | 0.763 | 0.829 | 0.913 |
| Referencia (clase mayoritaria) | - | Corte 1 | 0.642 | 0.642 | 1.000 | 0.782 | 0.500 |
| Referencia (clase mayoritaria) | - | Corte 2 | 0.551 | 0.551 | 1.000 | 0.711 | 0.500 |
| Referencia (clase mayoritaria) | - | Corte 3 | 0.538 | 0.538 | 1.000 | 0.700 | 0.500 |
| Referencia (clase mayoritaria) | - | Corte 4 | 0.439 | 0.439 | 1.000 | 0.610 | 0.500 |
| Regresion logistica | C=10, class_weight=None | Corte 1 | 0.917 | 0.953 | 0.916 | 0.934 | 0.959 |
| Regresion logistica | C=10, class_weight=None | Corte 2 | 0.862 | 0.938 | 0.803 | 0.866 | 0.925 |
| Regresion logistica | C=10, class_weight=None | Corte 3 | 0.886 | 0.925 | 0.857 | 0.890 | 0.944 |
| Regresion logistica | C=10, class_weight=None | Corte 4 | 0.879 | 0.952 | 0.763 | 0.847 | 0.913 |
| SVM (RBF) | C=0.5 | Corte 1 | 0.886 | 0.962 | 0.857 | 0.906 | 0.943 |
| SVM (RBF) | C=0.5 | Corte 2 | 0.872 | 0.939 | 0.820 | 0.876 | 0.923 |
| SVM (RBF) | C=0.5 | Corte 3 | 0.890 | 0.936 | 0.854 | 0.893 | 0.929 |
| SVM (RBF) | C=0.5 | Corte 4 | 0.884 | 0.953 | 0.775 | 0.855 | 0.914 |

## Resumen (promedio y desviacion entre cortes)

| model | config | accuracy_mean | precision_mean | recall_mean | f1_mean | roc_auc_mean | accuracy_std | precision_std | recall_std | f1_std | roc_auc_std |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Bosque aleatorio | max_depth=None, min_samples_leaf=5, n_estimators=100 | 0.884 | 0.950 | 0.823 | 0.881 | 0.940 | 0.022 | 0.006 | 0.059 | 0.036 | 0.017 |
| Regresion logistica | C=10, class_weight=None | 0.886 | 0.942 | 0.835 | 0.884 | 0.935 | 0.023 | 0.013 | 0.066 | 0.038 | 0.020 |
| SVM (RBF) | C=0.5 | 0.883 | 0.947 | 0.826 | 0.882 | 0.927 | 0.008 | 0.012 | 0.038 | 0.022 | 0.012 |
| KNN | n_neighbors=50, weights=uniform | 0.862 | 0.920 | 0.811 | 0.862 | 0.921 | 0.007 | 0.017 | 0.041 | 0.026 | 0.011 |
| Referencia (clase mayoritaria) | - | 0.543 | 0.543 | 1.000 | 0.701 | 0.500 | 0.083 | 0.083 | 0.000 | 0.071 | 0.000 |

## Resultado final (bloque de prueba)

| Modelo | Config | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|---|
| Bosque aleatorio | max_depth=None, min_samples_leaf=5, n_estimators=100 | 0.862 | 0.942 | 0.808 | 0.870 | 0.932 |
| Referencia (clase mayoritaria) | - | 0.571 | 0.571 | 1.000 | 0.727 | 0.500 |

## Matriz de confusion

|  | Predicho 0 (>= 24 h) | Predicho 1 (< 24 h) |
|---|---|---|
| Real 0 (>= 24 h) | 2460 | 173 |
| Real 1 (< 24 h) | 674 | 2834 |