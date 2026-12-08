
import torch
import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)


def optimize_mlp_threshold(model, val_loader):

    model.eval()

    probabilities = []
    targets = []

    with torch.no_grad():

        for X, y in val_loader:

            logits = model(X)

            probs = torch.sigmoid(logits)

            probabilities.extend(
                probs.cpu().numpy().flatten()
            )

            targets.extend(
                y.cpu().numpy().flatten()
            )

    probabilities = np.asarray(probabilities)
    targets = np.asarray(targets)

    thresholds = np.arange(0.05, 0.96, 0.01)

    best_threshold = 0.5
    best_f1 = 0.0

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            targets,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            targets,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            targets,
            predictions,
            zero_division=0
        )

        results.append({
            "threshold": float(threshold),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1)
        })

        if f1 > best_f1:

            best_f1 = f1
            best_threshold = float(threshold)

    return best_threshold, results
