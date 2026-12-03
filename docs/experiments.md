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