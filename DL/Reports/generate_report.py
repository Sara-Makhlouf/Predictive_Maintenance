
from pathlib import Path
from datetime import datetime

def generate_mlp_report(
    history,
    metrics,
    report_path,
    dataset_info,
    training_info,
    optimized_metrics=None,
    best_threshold=None
):
    from pathlib import Path

    report_path = Path(report_path)

    with open(report_path, "w", encoding="utf-8") as file:

        file.write("MLP MODEL REPORT\n")
        file.write("=" * 50 + "\n\n")

        file.write("DATASET INFORMATION\n")
        file.write("-" * 50 + "\n")

        for key, value in dataset_info.items():
            file.write(f"{key}: {value}\n")

        file.write("\nTRAINING INFORMATION\n")
        file.write("-" * 50 + "\n")

        for key, value in training_info.items():
            file.write(f"{key}: {value}\n")

        file.write("\nTRAINING HISTORY\n")
        file.write("-" * 50 + "\n")

        for key, values in history.items():

            if isinstance(values, list) and values:
                file.write(
                    f"{key}: {values[-1]}\n"
                )
            else:
                file.write(f"{key}: {values}\n")

        file.write("\nDEFAULT THRESHOLD EVALUATION\n")
        file.write("-" * 50 + "\n")

        for key, value in metrics.items():
            file.write(f"{key}: {value}\n")

        if optimized_metrics is not None:

            file.write("\nOPTIMIZED THRESHOLD EVALUATION\n")
            file.write("-" * 50 + "\n")

            file.write(
                f"Best Threshold: {best_threshold}\n\n"
            )

            for key, value in optimized_metrics.items():
                file.write(f"{key}: {value}\n")

        file.write("\nEND OF REPORT\n")



def generate_tabnet_report(
    history,
    metrics,
    optimized_metrics,
    best_threshold,
    report_path,
    dataset_info,
    training_info
):

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    history_metrics = list(history.keys())

    number_of_epochs = max(
        len(values) for values in history.values()
    )

    history_table = "\n".join(
        "| " + str(epoch + 1) + " | " +
        " | ".join(
            f"{history[metric][epoch]:.6f}"
            if epoch < len(history[metric])
            else ""
            for metric in history_metrics
        ) + " |"
        for epoch in range(number_of_epochs)
    )

    history_headers = (
        "| Epoch | " + " | ".join(history_metrics) + " |\n"
        "|---|" + "|".join(["---"] * len(history_metrics)) + "|"
    )

    default_confusion = metrics["confusion_matrix"]
    optimized_confusion = optimized_metrics["confusion_matrix"]

    report = f"""# TabNet Neural Network – Predictive Maintenance Report

**Report generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

---

## 1. Project Overview

This project uses TabNet for binary classification
to predict machine failures based on operational sensor data.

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

- One-Hot Encoding for categorical features.
- Standard Scaling for numerical features.
- Stratified Training, Validation, and Test split.
- Preprocessing pipeline fitted on training data only.

## 4. Model Architecture

| Parameter | Value |
|---|---|
| Model | {training_info["model"]} |
| n_d | {training_info["n_d"]} |
| n_a | {training_info["n_a"]} |
| n_steps | {training_info["n_steps"]} |
| Input dimension | {training_info["input_dim"]} |
| Output dimension | {training_info["output_dim"]} |
| Gamma | {training_info["gamma"]} |
| Seed | {training_info["seed"]} |

## 5. Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | {training_info["optimizer"]} |
| Maximum epochs | {training_info["max_epochs"]} |
| Completed epochs | {number_of_epochs} |
| Early stopping patience | {training_info["patience"]} |
| Batch size | {training_info["batch_size"]} |
| Virtual batch size | {training_info["virtual_batch_size"]} |
| Evaluation metric | {training_info["evaluation_metric"]} |

## 6. Training History

{history_headers}

{history_table}

## 7. Validation Evaluation - Default Threshold

- Classification threshold: {metrics["threshold"]}

### Confusion Matrix

| | Predicted: No Failure | Predicted: Failure |
|---|---:|---:|
| Actual: No Failure | {default_confusion[0][0]} | {default_confusion[0][1]} |
| Actual: Failure | {default_confusion[1][0]} | {default_confusion[1][1]} |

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

## 8. Threshold Optimization

The classification threshold was optimized using the validation dataset.
The selected threshold maximizes the F1-score.

- Default threshold: 0.50
- Optimized threshold: {best_threshold:.2f}

### Optimized Confusion Matrix

| | Predicted: No Failure | Predicted: Failure |
|---|---:|---:|
| Actual: No Failure | {optimized_confusion[0][0]} | {optimized_confusion[0][1]} |
| Actual: Failure | {optimized_confusion[1][0]} | {optimized_confusion[1][1]} |

### Optimized Evaluation Metrics

| Metric | Score |
|---|---:|
| Accuracy | {optimized_metrics["accuracy"]:.4f} |
| Precision | {optimized_metrics["precision"]:.4f} |
| Recall | {optimized_metrics["recall"]:.4f} |
| F1-Score | {optimized_metrics["f1"]:.4f} |
| Specificity | {optimized_metrics["specificity"]:.4f} |
| Average Precision | {optimized_metrics["average_precision"]:.4f} |
| ROC-AUC | {optimized_metrics["roc_auc"]:.4f} |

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
"""

    report_path.write_text(report, encoding="utf-8")

    print(f"\nTabNet report saved successfully at:\n{report_path}")

    return report_path

from pathlib import Path


def generate_ft_transformer_report(
    history,
    default_metrics,
    optimized_metrics,
    best_threshold,
    training_info,
    report_path
):

    report = f"""
# FT-Transformer Report

## Model Architecture

{training_info}

## Training Results

- Epochs: {len(history['train_loss'])}
- Best Training Loss: {min(history['train_loss']):.4f}
- Best Validation Loss: {min(history['val_loss']):.4f}

## Default Threshold Evaluation

- Threshold: {default_metrics['threshold']:.2f}
- Accuracy: {default_metrics['accuracy']:.4f}
- Precision: {default_metrics['precision']:.4f}
- Recall: {default_metrics['recall']:.4f}
- F1 Score: {default_metrics['f1']:.4f}
- Specificity: {default_metrics['specificity']:.4f}
- Average Precision: {default_metrics['average_precision']:.4f}
- ROC-AUC: {default_metrics['roc_auc']:.4f}

### Confusion Matrix

{default_metrics['confusion_matrix']}

## Optimized Threshold Evaluation

- Best Threshold: {best_threshold:.2f}
- Accuracy: {optimized_metrics['accuracy']:.4f}
- Precision: {optimized_metrics['precision']:.4f}
- Recall: {optimized_metrics['recall']:.4f}
- F1 Score: {optimized_metrics['f1']:.4f}
- Specificity: {optimized_metrics['specificity']:.4f}
- Average Precision: {optimized_metrics['average_precision']:.4f}
- ROC-AUC: {optimized_metrics['roc_auc']:.4f}

### Confusion Matrix

{optimized_metrics['confusion_matrix']}
"""

    report_path = Path(report_path)
    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    return report_path
