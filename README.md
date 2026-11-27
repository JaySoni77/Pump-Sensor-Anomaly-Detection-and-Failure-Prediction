# Pump Sensor Anomaly Detection and Failure Prediction

**Python, pandas, NumPy, scikit-learn, Matplotlib**

Can minute-level sensor data from an industrial pump warn us about a failure hours before it happens, and how much do false alarms cost us? This project builds a leakage-safe pipeline on real pump data, compares a statistical baseline with tree-based models under time-ordered validation, and examines false alarms and missed failures in detail.

**Short answer:** a simple drift-aware statistical score gives modest but consistent early warning for some failures at roughly one false alarm per week. Gradient-boosted trees do not improve on it. Two of the seven failures show no visible precursor in this data.

## Problem statement

Unplanned pump failures cause costly downtime, but failures are rare and the sensor signals are noisy, incomplete, and drift over time.

Given minute-level readings from 52 sensors on one pump, build a pipeline that:

1. **Detects anomalies**, flagging abnormal pump behaviour.
2. **Warns of failures**, raising an alarm in the 24 hours before a BROKEN event.

Accuracy is not used as a metric: always predicting NORMAL would score 99.99%. Instead the project reports ROC-AUC, false-alarm episodes per week, and lead time (hours between the first alarm and the failure).

## Data

[Kaggle "Pump Sensor Data"](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data): 220,320 rows at 1-minute resolution (Apr 1 to Aug 31, 2018), 52 anonymised sensors, and a `machine_status` label (NORMAL 205,836 / RECOVERING 14,477 / BROKEN 7). There are **7 failures**, each followed by a recovery period of 41 minutes to about 6 days.

## Approach

**Cleaning and alignment**
- Timestamps verified: one row per minute, no duplicates, no gaps.
- Dropped `sensor_15` (100% missing), `sensor_50` (offline for about 53 days from early July) and `sensor_51` (offline for about 10.7 days, covering the 24 hours before the Jun 28 failure).
- Short gaps forward-filled (limit 30 minutes, causal only; never back-filled). Remaining missingness on usable rows is at most 0.1% per sensor.
- Cleaning is a single repeatable function, `clean()`.

**Labels**
- A row is positive if a BROKEN event occurs within the next 24 hours (10,080 positives out of 194,309 usable rows).
- BROKEN and RECOVERING rows, plus the 24 hours after each recovery (rolling windows would still contain recovery data), are excluded from training and evaluation.

**Features (all trailing, no future data)**
- Level-based: raw values, rolling mean/std (1h, 6h), deviation from the 24h baseline, 1h change (294 features).
- Drift-resistant: the last 1h/6h mean compared with the sensor's own trailing 7-day mean and std, as absolute z-scores and a variance ratio (147 features). Recovery periods never enter a baseline.

**Models**
- Global robust z-score (median/MAD fitted on training normals).
- Local z-score (7-day trailing baseline): the mean of the 3 largest |z| across sensors, smoothed with a 60-minute median.
- Histogram gradient boosting on level-based features (all features, without `sensor_04`, without raw levels) and on the drift-resistant features.

**Validation**
- Five forward-chaining folds: train on everything before a cut point, test on the next failure (failures 3 to 7). Never random shuffling.
- Tree-model thresholds come from an inner time-ordered validation split. Baseline thresholds come from training normals. No threshold is fitted on test data.
- Because the sweep below is computed on test folds, it is reported as a trade-off curve and not as a tuned result.

## Results

**Ranking quality (ROC-AUC per test failure)**

| Test failure | Global z-score | Boosting, level features | Local z-score | Boosting, local features |
|---|---|---|---|---|
| 2018-05-19 | 0.32 | 0.22 | 0.54 | 0.65 |
| 2018-05-25 | 0.29 | 0.48 | 0.84 | 0.84 |
| 2018-06-28 | 0.99 | 0.00 | 0.79 | 0.22 |
| 2018-07-08 | 0.43 | 0.46 | 0.40 | 0.48 |
| 2018-07-25 | 0.62 | 0.56 | 0.35 | 0.67 |
| **Mean** | 0.53 | 0.34 | **0.58** | 0.57 |

- Boosting on level features scored *below* chance (mean AUC 0.34; the no-`sensor_04` and no-raw variants gave 0.31 and 0.34). On Jun 28 it was almost perfectly inverted (AUC 0.003) because trees cannot extrapolate: a sensor moving to a value never seen in training looked *more* normal. The model had memorised operating regimes (training AUC 1.0) instead of learning precursors.
- Switching to drift-resistant, magnitude-only features moved the same model from 0.34 to 0.57. **Handling drift mattered more than model choice.**
- The local z-score and boosting on local features are statistically tied (5 events).

**Alarm trade-off, local z-score**

A "detection" counts only if the first alarm comes at least 2 hours before the failure. "Expected by chance" is the number of detections expected from alarms firing at random at the same threshold, estimated on the normal part of each test fold.

| Alarm threshold | False-alarm episodes/week | Failures warned ≥2h ahead (of 5) | Expected by chance |
|---|---|---|---|
| strict | 0.37 | 1 | 0.28 |
| about 1 per week | 1.29 | 2 | 0.89 |
| moderate | 2.21 | 3 | 1.73 |
| loose | 5.43 | 5 | 4.51 |

The local z-score is above chance at every threshold, but only modestly (about 1.7× to 2.2× at the useful settings), and with 5 events this is weak evidence. Boosting on local features was indistinguishable from chance at most thresholds. At the roughly-1-per-week setting, the two detections are Jun 28 (5.0h lead) and Jul 8 (16.5h lead); the Jul 8 "detection" is a 51-minute blip on a fold where the AUC was 0.40, so it is probably luck.

![Detection vs false alarms](tradeoff.png)

## Error analysis (local z-score, about 1 false alarm per week)

- **False alarms are mostly operating-mode changes, not faults.** Across 23 false-alarm episodes, the sensors behind them were dominated by channels 19 to 35, which [IBM's data dictionary](https://ibm.github.io/maximo-labs/apm_8.8/data_dictionary) labels as impeller speed and flow (an unverified third-party mapping). A 7-day baseline cannot tell an operator changing the pump speed from a developing fault.
- **No clustering after recoveries.** I expected the pump to be unsettled for a week after a repair; false alarms were spread about evenly over time.
- **Some "false alarms" may be early warnings.** Before the Jun 28 failure there were alarm episodes 1.7, 2.9 and 4.2 days ahead, outside the 24-hour label window, so a 24-hour horizon counts them as false. The labelling choice affects the results.
- **Misses.** May 19 was a near miss (window peak 4.57 vs threshold 4.85). May 25 and Jul 25 were far misses (3.07 vs 5.01 and 2.61 vs 4.75). On May 25 the score ranked the warning window well (AUC 0.84) but a threshold set from a noisier training period was too high for a quiet test period, which points to adaptive thresholds.
- **Heterogeneous failures.** The sensors most abnormal at the peak differ for every failure, which is why a pooled model struggles.

## Limitations

- One pump, 7 failures, anonymised sensors. Folds are single events, so per-fold scores are noisy and results may not transfer to other pumps.
- Failures 3 and 4, and 5 and 6, occur days apart and may share a cause, so some folds are easier than they look.
- The chance estimate is approximate (it assumes alarms in normal time resemble alarms in a random pre-failure window).


## Possible next steps

- Normalise other sensors by operating condition (speed and flow) to remove mode-change false alarms.
- Adaptive alarm thresholds based on recent normal behaviour.
- Longer horizons (48 to 72 hours), given the alarms seen days before Jun 28.
- hyperparameter tuning.

## Reproducing

Download `sensor.csv` from the Kaggle link above and run `pump_anomaly_detection.ipynb` top to bottom. Seeds are fixed (`random_state=0`).
