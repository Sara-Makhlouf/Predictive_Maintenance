# MLP Neural Network – Predictive Maintenance Report

**Report generated:** 2026-12-08 13:30:15

---

## 1. Project Overview

This project uses a Multi-Layer Perceptron (MLP) neural network
to predict machine failures based on operational sensor data.

The task is a binary classification problem:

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

The following preprocessing techniques were applied:

- One-Hot Encoding for categorical features.
- Standard Scaling for numerical features.
- Data splitting into Training, Validation, and Test sets.
- The preprocessing pipeline was fitted on training data only.

## 4. Model Architecture

| Parameter | Value |
|---|---|
| Model | Multi-Layer Perceptron (MLP) |
| Input layer | 8 neurons |
| First hidden layer | 64 neurons |
| Second hidden layer | 32 neurons |
| Output layer | 1 neuron |
| Activation function | ReLU |
| Regularization | Dropout |
| Dropout rate | 0.2 |

## 5. Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss function | BCEWithLogitsLoss |
| Learning rate | 0.001 |
| Maximum epochs | 100 |
| Completed epochs | 72 |
| Early stopping patience | 10 |
| Batch size | 64 |
| Classification threshold | 0.5 |

Class imbalance was handled using the positive class weight
in `BCEWithLogitsLoss`.

## 6. Training Results

| Metric | Value |
|---|---:|
| Final training loss | 0.279343 |
| Final validation loss | 0.366013 |
| Best training loss | 0.275253 |
| Best validation loss | 0.354121 |

### Loss History

| Epoch | Training Loss | Validation Loss |
|---:|---:|---:|
| 1 | 1.170995 | 0.961722 |
| 2 | 0.846832 | 0.823925 |
| 3 | 0.716360 | 0.725607 |
| 4 | 0.659382 | 0.688661 |
| 5 | 0.613154 | 0.641781 |
| 6 | 0.579915 | 0.683303 |
| 7 | 0.570009 | 0.590082 |
| 8 | 0.555278 | 0.632212 |
| 9 | 0.555681 | 0.585445 |
| 10 | 0.506763 | 0.555773 |
| 11 | 0.507939 | 0.565561 |
| 12 | 0.487907 | 0.542166 |
| 13 | 0.496642 | 0.521628 |
| 14 | 0.453084 | 0.527159 |
| 15 | 0.476917 | 0.509983 |
| 16 | 0.456017 | 0.517307 |
| 17 | 0.451052 | 0.487647 |
| 18 | 0.444850 | 0.492676 |
| 19 | 0.440067 | 0.486708 |
| 20 | 0.421585 | 0.474885 |
| 21 | 0.418130 | 0.453790 |
| 22 | 0.432645 | 0.447063 |
| 23 | 0.413512 | 0.462824 |
| 24 | 0.417305 | 0.440387 |
| 25 | 0.409079 | 0.441609 |
| 26 | 0.396820 | 0.428909 |
| 27 | 0.392791 | 0.418997 |
| 28 | 0.396054 | 0.414426 |
| 29 | 0.400410 | 0.420956 |
| 30 | 0.383633 | 0.433447 |
| 31 | 0.375223 | 0.436482 |
| 32 | 0.374169 | 0.403150 |
| 33 | 0.372749 | 0.405370 |
| 34 | 0.373654 | 0.396199 |
| 35 | 0.366723 | 0.390528 |
| 36 | 0.364210 | 0.385287 |
| 37 | 0.342669 | 0.398244 |
| 38 | 0.355664 | 0.385159 |
| 39 | 0.361290 | 0.389255 |
| 40 | 0.364811 | 0.377925 |
| 41 | 0.348119 | 0.373185 |
| 42 | 0.350917 | 0.377381 |
| 43 | 0.352291 | 0.372835 |
| 44 | 0.331071 | 0.368604 |
| 45 | 0.341590 | 0.397432 |
| 46 | 0.343933 | 0.379781 |
| 47 | 0.337212 | 0.378407 |
| 48 | 0.333685 | 0.361251 |
| 49 | 0.327776 | 0.367113 |
| 50 | 0.315060 | 0.450674 |
| 51 | 0.337073 | 0.357033 |
| 52 | 0.319862 | 0.366931 |
| 53 | 0.324398 | 0.362812 |
| 54 | 0.313060 | 0.362662 |
| 55 | 0.321708 | 0.376421 |
| 56 | 0.323502 | 0.360631 |
| 57 | 0.314742 | 0.369736 |
| 58 | 0.311539 | 0.356774 |
| 59 | 0.306593 | 0.357535 |
| 60 | 0.309506 | 0.358559 |
| 61 | 0.289994 | 0.356122 |
| 62 | 0.308280 | 0.354121 |
| 63 | 0.317547 | 0.384213 |
| 64 | 0.287102 | 0.357353 |
| 65 | 0.294810 | 0.379127 |
| 66 | 0.285485 | 0.372817 |
| 67 | 0.278814 | 0.362381 |
| 68 | 0.285422 | 0.368285 |
| 69 | 0.284404 | 0.377902 |
| 70 | 0.285618 | 0.393684 |
| 71 | 0.275253 | 0.386970 |
| 72 | 0.279343 | 0.366013 |

## 7. Validation Evaluation

The following results were obtained on the validation dataset.

### Confusion Matrix

| | Predicted: No Failure | Predicted: Failure |
|---|---:|---:|
| Actual: No Failure | 1343 | 106 |
| Actual: Failure | 3 | 48 |

### Evaluation Metrics

| Metric | Score |
|---|---:|
| Accuracy | 0.9273 |
| Precision | 0.3117 |
| Recall | 0.9412 |
| F1-Score | 0.4683 |
| Specificity | 0.9268 |
| Average Precision | 0.7451 |
| ROC-AUC | 0.9799 |

## 8. Conclusion

The MLP model was trained using weighted binary cross-entropy
to address the class imbalance in the predictive maintenance dataset.

The validation metrics provide an initial assessment of the model.
Final performance will be reported after selecting the classification
threshold and evaluating the model on the independent test dataset.

---

**Project:** Predictive Maintenance  
**Model:** Multi-Layer Perceptron (MLP)  
**Evaluation stage:** Validation
