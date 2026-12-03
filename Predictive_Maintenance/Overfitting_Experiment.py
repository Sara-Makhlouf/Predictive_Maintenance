
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler



BASE_DIR = Path(__file__).resolve().parent

train_path = BASE_DIR / "encoding_results" / "train_scaled.csv"
test_path = BASE_DIR / "encoding_results" / "test_scaled.csv"

OUTPUT_DIR = BASE_DIR / "overfitting_experiment_results"
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET = "machine_failure"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)



models = {

    # Logistic Regression
    "Logistic Regression Degree 2": Pipeline([
        ("oversampler", RandomOverSampler(random_state=42)),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("classifier", LogisticRegression(
            C=100,
            max_iter=5000,
            random_state=42
        ))
    ]),

    "Logistic Regression Degree 5": Pipeline([
        ("oversampler", RandomOverSampler(random_state=42)),
        ("poly", PolynomialFeatures(degree=5, include_bias=False)),
        ("classifier", LogisticRegression(
            C=1000,
            max_iter=5000,
            random_state=42
        ))
    ]),

    # SVM
    "SVM High C": Pipeline([
        ("oversampler", RandomOverSampler(random_state=42)),
        ("classifier", SVC(
            kernel="rbf",
            C=1000,
            gamma="scale",
            random_state=42
        ))
    ]),

    "SVM High Gamma": Pipeline([
        ("oversampler", RandomOverSampler(random_state=42)),
        ("classifier", SVC(
            kernel="rbf",
            C=1000,
            gamma=10,
            random_state=42
        ))
    ]),

    # KNN
    "KNN K=1": Pipeline([
        ("oversampler", RandomOverSampler(random_state=42)),
        ("classifier", KNeighborsClassifier(
            n_neighbors=1,
            weights="distance",
            p=2
        ))
    ]),

    "KNN K=3": Pipeline([
        ("oversampler", RandomOverSampler(random_state=42)),
        ("classifier", KNeighborsClassifier(
            n_neighbors=3,
            weights="distance",
            p=2
        ))
    ])
}



def get_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    return model.decision_function(X)


def evaluate_model(model, X, y):

    predictions = model.predict(X)
    scores = get_scores(model, X)

    return {
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, zero_division=0
        ),
        "F1": f1_score(
            y, predictions, zero_division=0
        ),
        "PR-AUC": average_precision_score(y, scores),
        "ROC-AUC": roc_auc_score(y, scores)
    }



results = []

for name, model in models.items():

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    model.fit(X_train, y_train)

    train_metrics = evaluate_model(
        model, X_train, y_train
    )

    test_metrics = evaluate_model(
        model, X_test, y_test
    )

    print("\nTraining Metrics:")
    for metric, value in train_metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nTesting Metrics:")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    result = {
        "Model": name
    }

    for metric in train_metrics:
        result[f"Train {metric}"] = train_metrics[metric]
        result[f"Test {metric}"] = test_metrics[metric]
        result[f"{metric} Gap"] = (
            train_metrics[metric] - test_metrics[metric]
        )

    results.append(result)

    predictions = model.predict(X_test)

    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[0, 1]
    )

    display.plot()
    plt.title(f"{name} - Test Confusion Matrix")
    plt.tight_layout()

    safe_name = name.replace(" ", "_")
    plt.savefig(
        OUTPUT_DIR / f"{safe_name}_confusion_matrix.png"
    )
    plt.close()



results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "overfitting_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("OVERFITTING EXPERIMENT COMPARISON")
print("=" * 65)

print(
    results_df[
        [
            "Model",
            "Train Accuracy",
            "Test Accuracy",
            "Accuracy Gap",
            "Train F1",
            "Test F1",
            "F1 Gap",
            "Train PR-AUC",
            "Test PR-AUC",
            "PR-AUC Gap"
        ]
    ].to_string(index=False)
)

print("\nResults saved in:", OUTPUT_DIR)
