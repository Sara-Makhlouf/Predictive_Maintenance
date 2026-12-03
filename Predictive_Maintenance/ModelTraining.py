
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.model_selection import GridSearchCV, StratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)



BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "encoding_results"
OUTPUT_DIR = BASE_DIR / "optimized_model_results"

OUTPUT_DIR.mkdir(exist_ok=True)

TARGET = "machine_failure"
RANDOM_STATE = 42



train_df = pd.read_csv(DATA_DIR / "train_scaled.csv")
test_df = pd.read_csv(DATA_DIR / "test_scaled.csv")

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

print("\n# DATA LOADING #")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nTraining distribution:")
print(y_train.value_counts())

print("\nTesting distribution:")
print(y_test.value_counts())



cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)




models = {

    "Logistic Regression": {

        "pipeline": Pipeline([
            ("oversampler", RandomOverSampler(
                random_state=RANDOM_STATE
            )),
            ("classifier", LogisticRegression(
                max_iter=3000,
                random_state=RANDOM_STATE
            ))
        ]),

        "parameters": {
            "classifier__C": [0.01, 0.1, 1, 10, 100],
            "classifier__solver": ["lbfgs"]
        }
    },


    "SVM": {

        "pipeline": Pipeline([
            ("oversampler", RandomOverSampler(
                random_state=RANDOM_STATE
            )),
            ("classifier", SVC(
                kernel="rbf",
                probability=True,
                random_state=RANDOM_STATE
            ))
        ]),

        "parameters": {
            "classifier__C": [0.1, 1, 10, 100],
            "classifier__gamma": ["scale", 0.01, 0.1]
        }
    },


    "KNN": {

        "pipeline": Pipeline([
            ("oversampler", RandomOverSampler(
                random_state=RANDOM_STATE
            )),
            ("classifier", KNeighborsClassifier())
        ]),

        "parameters": {
            "classifier__n_neighbors": [3, 5, 7, 11, 15],
            "classifier__weights": ["uniform", "distance"],
            "classifier__p": [1, 2]
        }
    }

}




results = []
predictions = {}

for name, config in models.items():

    print("\n" + "=" * 55)
    print("OPTIMIZING:", name)
    print("=" * 55)

    grid_search = GridSearchCV(
        estimator=config["pipeline"],
        param_grid=config["parameters"],
        scoring="average_precision",
        cv=cv,
        n_jobs=2,
        refit=True,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print(
        "Best Cross Validation PR-AUC:",
        round(grid_search.best_score_, 4)
    )

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    predictions[name] = y_pred

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    pr_auc = average_precision_score(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)

    results.append({
        "Model": name,
        "CV PR-AUC": grid_search.best_score_,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "PR-AUC": pr_auc,
        "ROC-AUC": roc_auc
    })

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    print("\nTest Metrics:")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-Score:", round(f1, 4))
    print("PR-AUC:", round(pr_auc, 4))
    print("ROC-AUC:", round(roc_auc, 4))

 

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Failure", "Failure"],
        yticklabels=["No Failure", "Failure"]
    )

    plt.title(f"Optimized Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        OUTPUT_DIR / f"{filename}_confusion_matrix.png"
    )

    plt.close()


    joblib.dump(
        best_model,
        OUTPUT_DIR / f"{filename}_best_model.pkl"
    )



results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="PR-AUC",
    ascending=False
)

print("\n# OPTIMIZED MODEL COMPARISON #")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR / "optimized_model_comparison.csv",
    index=False
)



metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "PR-AUC",
    "ROC-AUC"
]

results_plot = results_df.set_index("Model")[metrics]

results_plot.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Optimized Machine Learning Models Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "optimized_models_comparison.png"
)

plt.close()



predictions_df = pd.DataFrame({
    "Actual": y_test.to_numpy()
})

for name, prediction in predictions.items():

    column_name = name.lower().replace(" ", "_")
    predictions_df[column_name] = prediction

predictions_df.to_csv(
    OUTPUT_DIR / "optimized_model_predictions.csv",
    index=False
)



print("\n# OPTIMIZATION COMPLETED #")
print("Results saved in:", OUTPUT_DIR)
