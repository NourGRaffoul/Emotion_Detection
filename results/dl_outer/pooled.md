## P4 (frozen encoders + cross-modal fusion head), outer 5-fold actor CV, 91 actors, 7441 clips

| method | uar | uar_fold_std | worst_age_band_acc | worst_condition_acc | ece_fold_mean | nll_fold_mean | far | miss | auroc |
|---|---|---|---|---|---|---|---|---|---|
| DL | 0.6588 | 0.0070 | 0.6037 | 0.5053 | 0.0374 | 0.9388 | 0.1116 | 0.3513 | 0.8784 |
| DL (r > 0) | 0.6588 | 0.0070 | 0.6037 | 0.5053 | 0.0374 | 0.9388 | 0.2257 | 0.1800 | 0.8763 |
| DL uncalibrated | 0.6588 | 0.0070 | 0.6037 | 0.5053 | 0.1645 | 1.1717 | 0.2133 | 0.1975 | 0.8708 |

### Accuracy per age_band

| method | 40-49 | <40 | >=50 |
|---|---|---|---|
| DL | 0.6616 | 0.6727 | 0.6037 |
| DL (r > 0) | 0.6616 | 0.6727 | 0.6037 |
| DL uncalibrated | 0.6616 | 0.6727 | 0.6037 |

### Accuracy per condition

| method | audio_missing | audio_noisy | clean | video_degraded | video_missing |
|---|---|---|---|---|---|
| DL | 0.5053 | 0.5887 | 0.7322 | 0.6551 | 0.6546 |
| DL (r > 0) | 0.5053 | 0.5887 | 0.7322 | 0.6551 | 0.6546 |
| DL uncalibrated | 0.5053 | 0.5887 | 0.7322 | 0.6551 | 0.6546 |
