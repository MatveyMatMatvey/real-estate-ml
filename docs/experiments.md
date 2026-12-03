# Model Experiments

## Class imbalance

The following approaches were evaluated:

- Baseline without resampling
- SMOTE with different sampling ratios
- Random oversampling
- Class weights
- Automatic class balancing

The experiments were evaluated using Average Precision on a temporal validation set.

The baseline model without resampling achieved the highest validation Average Precision.

Based on these results, resampling and class weighting were not used in the final model configuration.

![Class imbalance experiments](../reports/figures/class_imbalance_experiments.png)

Note: The original experiment code was not retained. The chart is preserved from the research stage.


## Historical price reconstruction

Initially, the minimum property price was calculated using the entire available price history. This approach introduced potential data leakage and resulted in only 15.7% price coverage.

The feature was replaced with the latest available historical price before the forecast date using `pd.merge_asof()`.

Price coverage after the changes:

- Historical property snapshots: 88.6%
- Current property portfolio: 92.2%

The total price feature was excluded from the new property model because same-day price availability could not be verified.

## Final test results

| Model | ROC-AUC | Average Precision | Brier Score (Platt) |
|---|---:|---:|---:|
| A90 | 0.652 | 0.221 | 0.087 |
| B30 | 0.782 | 0.428 | 0.131 |
| B60 | 0.757 | 0.580 | 0.201 |
| B90 | 0.733 | 0.667 | 0.229 |
| C60 | 0.810 | 0.811 | 0.186 |

## Known limitations

- Incomplete historical CRM attribute availability.
- Systematic overestimation of aggregate sales forecasts.
- Limited availability of historical agent assignments.
- Confidential source data limits external reproducibility.
- Changes in source data between model versions prevent direct attribution of performance improvements.