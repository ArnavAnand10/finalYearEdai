# Metrics for the report

Alert rate: about 2.0 alerts per month on real 2019 for every model (label-free threshold).

## Real 2019, point level
```
                                    TP    FP     TN     FN  accuracy  majority_class_accuracy  precision  recall  specificity    FPR    FNR     F1  balanced_accuracy    MCC  ROC_AUC  PR_AUC  PR_AUC_chance
model                                                                                                                                                                                                       
XGBoost regressor + local (MAIN)  2146   152  32299  14270     0.705                    0.664      0.934   0.131        0.995  0.005  0.869  0.229              0.563  0.281    0.575   0.515          0.336
XGBoost regressor (old features)  1850   113  32338  14566     0.700                    0.664      0.942   0.113        0.997  0.003  0.887  0.201              0.555  0.263    0.564   0.502          0.336
Ridge + local                     1908   334  32117  14508     0.696                    0.664      0.851   0.116        0.990  0.010  0.884  0.205              0.553  0.239    0.574   0.508          0.336
XGBoost classifier                1375   207  32244  15041     0.688                    0.664      0.869   0.084        0.994  0.006  0.916  0.153              0.539  0.206    0.576   0.504          0.336
Isolation Forest                   452   186  32265  15964     0.670                    0.664      0.708   0.028        0.994  0.006  0.972  0.053              0.511  0.091    0.568   0.442          0.336
night-flow rule                   2749  2239  30212  13667     0.675                    0.664      0.551   0.167        0.931  0.069  0.833  0.257              0.549  0.154    0.600   0.476          0.336
z-score rule                       245   152  32299  16171     0.666                    0.664      0.617   0.015        0.995  0.005  0.985  0.029              0.505  0.054    0.540   0.383          0.336
```

## Real 2019, event level
```
                                  alerts  TP_leaks_found  FN_leaks_missed  matched_alerts  unmatched_alerts  unmatched_per_month  event_precision  event_recall  event_F1  ttd_median_h  ttd_min_h  ttd_max_h
model                                                                                                                                                                                                        
XGBoost regressor + local (MAIN)      24               9               10              12                12                 0.99             0.50          0.47      0.49         31.17      12.67      64.92
XGBoost regressor (old features)      24               8               11              11                13                 1.07             0.46          0.42      0.44         26.04      15.67      70.33
Ridge + local                         24               9               10              10                14                 1.15             0.42          0.47      0.44         36.50      14.17      69.50
XGBoost classifier                    21               8               11              10                11                 0.91             0.48          0.42      0.45         38.00      13.75      66.92
Isolation Forest                      24               6               13               8                16                 1.32             0.33          0.32      0.32         37.25      15.00      52.67
night-flow rule                       24               7               12               7                17                 1.40             0.29          0.37      0.33         43.75      34.00      59.42
z-score rule                          23               4               15               5                18                 1.48             0.22          0.21      0.21         44.83      24.00      63.08
```