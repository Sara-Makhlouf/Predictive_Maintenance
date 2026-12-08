# TabNet Neural Network – Predictive Maintenance Report

**Report generated:** 2026-12-08 14:21:13

---

## 1. Project Overview

This project uses TabNet for binary classification
to predict machine failures based on operational sensor data.

- **0:** No machine failure
- **1:** Machine failure

## 2. Dataset Information

| Description | Value |
|---|---:|
| Training samples | 7000 |
| Validation samples | 1500 |
| Test samples | 1500 |
| Input features after preprocessing | 8 |

### Selected Features

- Type
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]

## 3. Preprocessing

- One-Hot Encoding for categorical features.
- Standard Scaling for numerical features.
- Stratified Training, Validation, and Test split.
- Preprocessing pipeline fitted on training data only.

## 4. Model Architecture

| Parameter | Value |
|---|---|
| Model | TabNetClassifier |
| n_d | 16 |
| n_a | 16 |
| n_steps | 3 |
| Input dimension | 8 |
| Output dimension | 2 |
| Gamma | 1.5 |
| Seed | 42 |

## 5. Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Maximum epochs | 100 |
| Completed epochs | 26 |
| Early stopping patience | 10 |
| Batch size | 256 |
| Virtual batch size | 128 |
| Evaluation metric | AUC |

## 6. Training History

| Epoch | loss | lr | val_0_auc |
|---|---|---|---|

| 1 | 0.223976 | 0.020000 | 0.741593 |
| 2 | 0.123485 | 0.020000 | 0.790836 |
| 3 | 0.110901 | 0.020000 | 0.804679 |
| 4 | 0.107288 | 0.020000 | 0.829930 |
| 5 | 0.105331 | 0.020000 | 0.857522 |
| 6 | 0.103761 | 0.020000 | 0.891108 |
| 7 | 0.100729 | 0.020000 | 0.915141 |
| 8 | 0.091450 | 0.020000 | 0.918172 |
| 9 | 0.088691 | 0.020000 | 0.947090 |
| 10 | 0.093666 | 0.020000 | 0.901000 |
| 11 | 0.084090 | 0.020000 | 0.909755 |
| 12 | 0.078115 | 0.020000 | 0.919566 |
| 13 | 0.077775 | 0.020000 | 0.925182 |
| 14 | 0.074591 | 0.020000 | 0.951853 |
| 15 | 0.071416 | 0.020000 | 0.953443 |
| 16 | 0.071360 | 0.020000 | 0.954492 |
| 17 | 0.069554 | 0.020000 | 0.952733 |
| 18 | 0.074042 | 0.020000 | 0.933375 |
| 19 | 0.077405 | 0.020000 | 0.953585 |
| 20 | 0.073744 | 0.020000 | 0.933260 |
| 21 | 0.085130 | 0.020000 | 0.941204 |
| 22 | 0.076772 | 0.020000 | 0.902576 |
| 23 | 0.071857 | 0.020000 | 0.952367 |
| 24 | 0.074008 | 0.020000 | 0.946007 |
| 25 | 0.073787 | 0.020000 | 0.943301 |
| 26 | 0.075087 | 0.020000 | 0.944844 |

## 7. Validation Evaluation - Default Threshold

- Classification threshold: 0.5

### Confusion Matrix

| | Predicted: No Failure | Predicted: Failure |
|---|---:|---:|
| Actual: No Failure | 1447 | 2 |
| Actual: Failure | 38 | 13 |

### Evaluation Metrics

| Metric | Score |
|---|---:|
| Accuracy | 0.9733 |
| Precision | 0.8667 |
| Recall | 0.2549 |
| F1-Score | 0.3939 |
| Specificity | 0.9986 |
| Average Precision | 0.7208 |
| ROC-AUC | 0.9545 |

## 8. Threshold Optimization

The classification threshold was optimized using the validation dataset.
The selected threshold maximizes the F1-score.

- Default threshold: 0.50
- Optimized threshold: 0.17

### Optimized Confusion Matrix

| | Predicted: No Failure | Predicted: Failure |
|---|---:|---:|
| Actual: No Failure | 1435 | 14 |
| Actual: Failure | 15 | 36 |

### Optimized Evaluation Metrics

| Metric | Score |
|---|---:|
| Accuracy | 0.9807 |
| Precision | 0.7200 |
| Recall | 0.7059 |
| F1-Score | 0.7129 |
| Specificity | 0.9903 |
| Average Precision | 0.7208 |
| ROC-AUC | 0.9545 |

## 9. Conclusion

TabNet was trained and evaluated using the validation dataset.

Threshold optimization was performed to improve the balance
between precision and recall using the F1-score.

The test dataset was not used during training, validation evaluation,
or threshold optimization. It will be used for final model evaluation
after all model selection decisions are completed.

---

**Project:** Predictive Maintenance  
**Model:** TabNet  
**Evaluation stage:** Validation
