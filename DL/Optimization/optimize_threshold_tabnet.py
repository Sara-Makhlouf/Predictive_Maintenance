
import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)


def optimize_threshold(model, X_val, y_val):

    probabilities = model.predict_proba(
        np.asarray(X_val, dtype=np.float32)
    )[:, 1]

    thresholds = np.arange(0.05, 0.96, 0.01)

    best_threshold = 0.5
    best_f1 = 0

    results = []

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_val,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_val,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_val,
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
