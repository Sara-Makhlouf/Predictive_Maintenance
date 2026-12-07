
import torch

from sklearn.metrics import (
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)


def evaluate_model(model, test_loader, threshold=0.5):
    """
    Evaluate the trained neural network on test data.

    Args:
        model: Trained neural network.
        test_loader: DataLoader containing test data.
        threshold: Classification threshold.

    Returns:
        dict: Evaluation metrics.
    """

    model.eval()

    y_true = []
    y_prob = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:

            logits = model(X_batch)
            probabilities = torch.sigmoid(logits)

            y_true.append(y_batch)
            y_prob.append(probabilities)

    y_true = torch.cat(y_true)
    y_prob = torch.cat(y_prob)

    y_true = y_true.numpy().flatten()
    y_prob = y_prob.numpy().flatten()

    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    TN = cm[0, 0]
    FP = cm[0, 1]
    FN = cm[1, 0]
    TP = cm[1, 1]

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0

    recall = TP / (TP + FN) if (TP + FN) > 0 else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0
    )

    accuracy = (TP + TN) / (TP + TN + FP + FN)

    specificity = (
        TN / (TN + FP)
        if (TN + FP) > 0 else 0
    )

    average_precision = average_precision_score(y_true, y_prob)

    roc_auc = (
        roc_auc_score(y_true, y_prob)
        if len(set(y_true)) == 2 else float("nan")
    )

    return {
        "confusion_matrix": cm,
        "true_negative": TN,
        "false_positive": FP,
        "false_negative": FN,
        "true_positive": TP,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "specificity": specificity,
        "average_precision": average_precision,
        "roc_auc": roc_auc,
        "threshold": threshold
    }
