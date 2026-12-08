
import torch

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    average_precision_score,
    roc_auc_score
)


def evaluate_ft_transformer(
    model,
    test_loader,
    threshold=0.5
):

    model.eval()

    all_probabilities = []
    all_targets = []

    with torch.no_grad():

        for X, y in test_loader:

            X = X.float()

            logits = model(X)

            probabilities = torch.sigmoid(logits)

            all_probabilities.extend(
                probabilities.cpu().numpy().flatten()
            )

            all_targets.extend(
                y.cpu().numpy().flatten()
            )

    predictions = [
        int(probability >= threshold)
        for probability in all_probabilities
    ]

    tn, fp, fn, tp = confusion_matrix(
        all_targets,
        predictions,
        labels=[0, 1]
    ).ravel()

    results = {
        "threshold": threshold,

        "confusion_matrix": [
            [int(tn), int(fp)],
            [int(fn), int(tp)]
        ],

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "precision": precision_score(
            all_targets,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            all_targets,
            predictions,
            zero_division=0
        ),

        "f1": f1_score(
            all_targets,
            predictions,
            zero_division=0
        ),

        "accuracy": accuracy_score(
            all_targets,
            predictions
        ),

        "specificity": (
            tn / (tn + fp)
            if (tn + fp) > 0 else 0
        ),

        "average_precision": average_precision_score(
            all_targets,
            all_probabilities
        ),

        "roc_auc": roc_auc_score(
            all_targets,
            all_probabilities
        )
    }

    return results
