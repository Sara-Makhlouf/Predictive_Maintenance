
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)


def evaluate_tabnet(model, X, y, threshold=0.5):

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(np.int64)

    cm = confusion_matrix(y, predictions, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    results = {
        "confusion_matrix": cm.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "specificity": specificity,
        "average_precision": average_precision_score(y, probabilities),
        "roc_auc": roc_auc_score(y, probabilities),
        "threshold": threshold
    }

    return results
