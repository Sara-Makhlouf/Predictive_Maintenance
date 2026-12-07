# MLP Neural Network – Predictive Maintenance Report

**Report generated:** 2026-12-07 22:18:06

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
| Completed epochs | 64 |
| Early stopping patience | 10 |
| Batch size | 64 |
| Classification threshold | 0.5 |

Class imbalance was handled using the positive class weight
in `BCEWithLogitsLoss`.

## 6. Training Results

| Metric | Value |
|---|---:|
| Final training loss | 0.300142 |
| Final validation loss | 0.453588 |
| Best training loss | 0.297445 |
| Best validation loss | 0.394573 |

### Loss History

| Epoch | Training Loss | Validation Loss |
|---:|---:|---:|
| 1 | 1.186414 | 1.004690 |
| 2 | 0.822876 | 0.810865 |
| 3 | 0.708979 | 0.753943 |
| 4 | 0.665782 | 0.740748 |
| 5 | 0.621065 | 0.725132 |
| 6 | 0.608591 | 0.723395 |
| 7 | 0.594904 | 0.679860 |
| 8 | 0.580582 | 0.665033 |
| 9 | 0.565624 | 0.621004 |
| 10 | 0.550461 | 0.638125 |
| 11 | 0.529715 | 0.661309 |
| 12 | 0.519487 | 0.643514 |
| 13 | 0.515907 | 0.597868 |
| 14 | 0.502277 | 0.615305 |
| 15 | 0.494287 | 0.621173 |
| 16 | 0.491383 | 0.592067 |
| 17 | 0.489558 | 0.568189 |
| 18 | 0.473515 | 0.598795 |
| 19 | 0.468957 | 0.590733 |
| 20 | 0.467970 | 0.581937 |
| 21 | 0.454048 | 0.552063 |
| 22 | 0.448444 | 0.553039 |
| 23 | 0.442533 | 0.571182 |
| 24 | 0.440000 | 0.533189 |
| 25 | 0.435485 | 0.563797 |
| 26 | 0.436531 | 0.527944 |
| 27 | 0.416868 | 0.595492 |
| 28 | 0.419808 | 0.509729 |
| 29 | 0.407300 | 0.495549 |
| 30 | 0.409953 | 0.504163 |
| 31 | 0.417037 | 0.534431 |
| 32 | 0.398305 | 0.520275 |
| 33 | 0.402680 | 0.500742 |
| 34 | 0.386088 | 0.481791 |
| 35 | 0.387057 | 0.503470 |
| 36 | 0.389567 | 0.460861 |
| 37 | 0.377460 | 0.450120 |
| 38 | 0.375092 | 0.450895 |
| 39 | 0.376105 | 0.452207 |
| 40 | 0.372760 | 0.464100 |
| 41 | 0.364568 | 0.430425 |
| 42 | 0.351638 | 0.436367 |
| 43 | 0.362290 | 0.462931 |
| 44 | 0.342759 | 0.432752 |
| 45 | 0.354950 | 0.420109 |
| 46 | 0.349974 | 0.416967 |
| 47 | 0.335175 | 0.421336 |
| 48 | 0.338593 | 0.449964 |
| 49 | 0.331563 | 0.437928 |
| 50 | 0.328317 | 0.423747 |
| 51 | 0.322627 | 0.405947 |
| 52 | 0.331729 | 0.435381 |
| 53 | 0.328855 | 0.409708 |
| 54 | 0.316084 | 0.394573 |
| 55 | 0.317335 | 0.452313 |
| 56 | 0.308410 | 0.408049 |
| 57 | 0.323801 | 0.430226 |
| 58 | 0.309402 | 0.433074 |
| 59 | 0.297445 | 0.414781 |
| 60 | 0.305919 | 0.438332 |
| 61 | 0.298251 | 0.399606 |
| 62 | 0.300253 | 0.403345 |
| 63 | 0.298213 | 0.437823 |
| 64 | 0.300142 | 0.453588 |

## 7. Validation Evaluation

The following results were obtained on the validation dataset.

### Confusion Matrix

| | Predicted: No Failure | Predicted: Failure |
|---|---:|---:|
| Actual: No Failure | 1336 | 113 |
| Actual: Failure | 6 | 45 |

### Evaluation Metrics

| Metric | Score |
|---|---:|
| Accuracy | 0.9207 |
| Precision | 0.2848 |
| Recall | 0.8824 |
| F1-Score | 0.4306 |
| Specificity | 0.9220 |
| Average Precision | 0.6878 |
| ROC-AUC | 0.9749 |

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
