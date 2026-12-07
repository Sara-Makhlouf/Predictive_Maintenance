
from pathlib import Path
from datetime import datetime


def generate_mlp_report(
    history,
    metrics,
    report_path,
    dataset_info,
    training_info
):
    """
    Generate a professional Markdown report for the MLP model.

    Args:
        history: Training and validation loss history.
        metrics: Model evaluation metrics.
        report_path: Path where the report will be saved.
        dataset_info: Dataset sizes and feature information.
        training_info: Model and training configuration.
    """

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    epochs_completed = len(history["train_loss"])

    best_train_loss = min(history["train_loss"])
    best_val_loss = min(history["val_loss"])

    confusion = metrics["confusion_matrix"]

    report = f"""# MLP Neural Network – Predictive Maintenance Report

**Report generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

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
| Training samples | {dataset_info["train_size"]} |
| Validation samples | {dataset_info["val_size"]} |
| Test samples | {dataset_info["test_size"]} |
| Input features after preprocessing | {dataset_info["input_features"]} |

### Selected Features

{chr(10).join("- " + feature for feature in dataset_info["features"])}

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
| Input layer | {training_info["input_size"]} neurons |
| First hidden layer | {training_info["hidden_size_1"]} neurons |
| Second hidden layer | {training_info["hidden_size_2"]} neurons |
| Output layer | 1 neuron |
| Activation function | ReLU |
| Regularization | Dropout |
| Dropout rate | {training_info["dropout"]} |

## 5. Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | {training_info["optimizer"]} |
| Loss function | {training_info["loss_function"]} |
| Learning rate | {training_info["learning_rate"]} |
| Maximum epochs | {training_info["max_epochs"]} |
| Completed epochs | {epochs_completed} |
| Early stopping patience | {training_info["patience"]} |
| Batch size | {training_info["batch_size"]} |
| Classification threshold | {metrics["threshold"]} |

Class imbalance was handled using the positive class weight
in `BCEWithLogitsLoss`.

## 6. Training Results

| Metric | Value |
|---|---:|
| Final training loss | {history["train_loss"][-1]:.6f} |
| Final validation loss | {history["val_loss"][-1]:.6f} |
| Best training loss | {best_train_loss:.6f} |
| Best validation loss | {best_val_loss:.6f} |

### Loss History

| Epoch | Training Loss | Validation Loss |
|---:|---:|---:|
{chr(10).join(
    f"| {i + 1} | {train_loss:.6f} | {val_loss:.6f} |"
    for i, (train_loss, val_loss)
    in enumerate(zip(history["train_loss"], history["val_loss"]))
)}

## 7. Validation Evaluation

The following results were obtained on the validation dataset.

### Confusion Matrix

| | Predicted: No Failure | Predicted: Failure |
|---|---:|---:|
| Actual: No Failure | {confusion[0][0]} | {confusion[0][1]} |
| Actual: Failure | {confusion[1][0]} | {confusion[1][1]} |

### Evaluation Metrics

| Metric | Score |
|---|---:|
| Accuracy | {metrics["accuracy"]:.4f} |
| Precision | {metrics["precision"]:.4f} |
| Recall | {metrics["recall"]:.4f} |
| F1-Score | {metrics["f1"]:.4f} |
| Specificity | {metrics["specificity"]:.4f} |
| Average Precision | {metrics["average_precision"]:.4f} |
| ROC-AUC | {metrics["roc_auc"]:.4f} |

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
"""

    report_path.write_text(report, encoding="utf-8")

    print(f"\nMLP report saved successfully at:\n{report_path}")
