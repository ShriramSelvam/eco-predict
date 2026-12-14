# Supplement: simulator-constant robustness (dataset 42, one model seed; test MAE)

| Setting | LSTM-Attention | Plain LSTM | Mean-pool | GRU | HistGB, peak features |
|---|---|---|---|---|---|
| Default | 0.0381 | 0.0400 | 0.0444 | 0.0405 | 0.0357 |
| Noise sigma = 0.09 | 0.0714 | 0.0743 | 0.0755 | 0.0737 | 0.0696 |
| No recency tilt (w = 1) | 0.0379 | 0.0415 | 0.0428 | 0.0406 | 0.0356 |
| Strong tilt (w = 0.5 + 0.5 t*/23) | 0.0433 | 0.0458 | 0.0507 | 0.0424 | 0.0353 |
| Milder location skew, Beta(2, 2) | 0.0416 | 0.0477 | 0.0525 | 0.0446 | 0.0365 |
| Mean-driven label (negative control) | 0.0328 | 0.0332 | 0.0330 | 0.0326 | 0.0357 |

Other simulation results not in the paper body: Random Forest (last+mean) 0.0482, Gradient Boosting (last+mean) 0.0473,
HistGB flattened window 0.0490, Ridge flattened window 0.0507 (mean over five datasets). Permutation importance (dataset 42, five repeats):
crowd +0.138, weather +0.020 (monsoon flag +0.015), temporal +0.014, calendar +0.0005, commodity -0.0002.
Real data, not in the paper body: weekday-hour mean 0.0533 MAE (182 people/h), Ridge 0.0930 (317 people/h).
