
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from pytorch_tabnet.tab_model import TabNetClassifier

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve
)

from Models.mlp import MLP
from Models.ft_transformer import FTTransformer

from Preprocessing.load_data import load_data
from Preprocessing.feature_selection import feature_selection
from Preprocessing.split_data import split_data


def load_thresholds(save_path):

    thresholds_path = save_path / "thresholds.json"

    with open(thresholds_path, "r", encoding="utf-8") as file:
        thresholds = json.load(file)

    required_models = [
        "MLP",
        "TabNet",
        "FT-Transformer"
    ]

    for model_name in required_models:

        if model_name not in thresholds:
            raise ValueError(
                f"Missing threshold for {model_name}"
            )

    return thresholds


def load_test_data(project_path, save_path):

    data_path = project_path / "Data" / "data.csv"

    data_set = load_data(data_path)

    X, y = feature_selection(data_set)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = split_data(X, y)

    pipeline_path = (
        save_path / "preprocessing_pipeline.joblib"
    )

    preprocessing_pipeline = joblib.load(
        pipeline_path
    )

    X_test_transformed = (
        preprocessing_pipeline.transform(X_test)
    )

    X_test_transformed = np.asarray(
        X_test_transformed,
        dtype=np.float32
    )

    y_test = np.asarray(
        y_test,
        dtype=np.int64
    )

    print("Test features shape:", X_test_transformed.shape)
    print("Test targets shape:", y_test.shape)

    return X_test_transformed, y_test


def load_mlp(save_path):

    model = MLP()

    model_path = save_path / "mlp_model.pth"

    state_dict = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model


def load_tabnet(save_path):

    model = TabNetClassifier()

    model_path = save_path / "tabnet_model.zip"

    model.load_model(str(model_path))

    return model


def load_ft_transformer(save_path):

    model = FTTransformer(
        n_features=8,
        d_token=32,
        n_heads=4,
        n_layers=2,
        d_ffn=64,
        dropout=0.1
    )

    model_path = save_path / "ft_transformer_model.pth"

    state_dict = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model


def get_torch_probabilities(model, X):

    model.eval()

    probabilities = []

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    )

    batch_size = 512

    with torch.no_grad():

        for start in range(0, len(X_tensor), batch_size):

            X_batch = X_tensor[
                start:start + batch_size
            ]

            logits = model(X_batch)

            batch_probabilities = torch.sigmoid(
                logits
            )

            probabilities.extend(
                batch_probabilities.cpu().numpy().flatten()
            )

    return np.asarray(probabilities)


def evaluate_probabilities(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0
    )

    results = {

        "threshold": float(threshold),

        "confusion_matrix": cm.tolist(),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "specificity": float(specificity),

        "average_precision": float(
            average_precision_score(
                y_true,
                probabilities
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities
            )
        )
    }

    return results


def compare_mlp(model, X_test, y_test, threshold):

    probabilities = get_torch_probabilities(
        model,
        X_test
    )

    results = evaluate_probabilities(
        y_test,
        probabilities,
        threshold
    )

    return results, probabilities


def compare_tabnet(model, X_test, y_test, threshold):

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    results = evaluate_probabilities(
        y_test,
        probabilities,
        threshold
    )

    return results, probabilities


def compare_ft_transformer(
    model,
    X_test,
    y_test,
    threshold
):

    probabilities = get_torch_probabilities(
        model,
        X_test
    )

    results = evaluate_probabilities(
        y_test,
        probabilities,
        threshold
    )

    return results, probabilities


def save_comparison_csv(results, comparison_path):

    rows = []

    for model_name, metrics in results.items():

        row = {
            "Model": model_name
        }

        for metric, value in metrics.items():

            if metric != "confusion_matrix":
                row[metric] = value

        rows.append(row)

    comparison_df = pd.DataFrame(rows)

    comparison_df.to_csv(
        comparison_path / "model_comparison.csv",
        index=False
    )

    print("\n--- Model Comparison Table ---")
    print(comparison_df.to_string(index=False))

    return comparison_df


def save_comparison_json(results, comparison_path):

    results_path = (
        comparison_path / "model_comparison.json"
    )

    with open(
        results_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )


def save_metrics_plot(comparison_df, comparison_path):

    metrics = [
        "precision",
        "recall",
        "f1",
        "accuracy",
        "specificity",
        "average_precision",
        "roc_auc"
    ]

    plot_df = comparison_df.set_index("Model")

    ax = plot_df[metrics].plot(
        kind="bar",
        figsize=(13, 7)
    )

    ax.set_title("Neural Network Models Comparison")
    ax.set_xlabel("Models")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)

    plt.xticks(rotation=0)
    plt.legend(loc="lower right")
    plt.tight_layout()

    plt.savefig(
        comparison_path / "metrics_comparison.png",
        dpi=300
    )

    plt.close()


def save_confusion_matrices(results, comparison_path):

    model_names = list(results.keys())

    fig, axes = plt.subplots(
        1,
        len(model_names),
        figsize=(15, 4)
    )

    for ax, model_name in zip(axes, model_names):

        cm = np.asarray(
            results[model_name]["confusion_matrix"]
        )

        ax.imshow(cm)

        ax.set_title(model_name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(["No Failure", "Failure"])
        ax.set_yticklabels(["No Failure", "Failure"])

        for i in range(2):
            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center"
                )

    plt.tight_layout()

    plt.savefig(
        comparison_path / "confusion_matrices.png",
        dpi=300
    )

    plt.close()


def save_curves(y_test, probabilities, comparison_path):

    plt.figure(figsize=(8, 6))

    for model_name, probs in probabilities.items():

        precision, recall, _ = precision_recall_curve(
            y_test,
            probs
        )

        plt.plot(
            recall,
            precision,
            label=model_name
        )

    plt.title("Precision-Recall Curves")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid()

    plt.tight_layout()

    plt.savefig(
        comparison_path / "precision_recall_curves.png",
        dpi=300
    )

    plt.close()

    plt.figure(figsize=(8, 6))

    for model_name, probs in probabilities.items():

        fpr, tpr, _ = roc_curve(
            y_test,
            probs
        )

        plt.plot(
            fpr,
            tpr,
            label=model_name
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.title("ROC Curves")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid()

    plt.tight_layout()

    plt.savefig(
        comparison_path / "roc_curves.png",
        dpi=300
    )

    plt.close()


def generate_comparison_report(
    results,
    comparison_path
):

    report_path = (
        comparison_path / "Comparison_Report.md"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("# Neural Network Models Comparison\n\n")

        file.write("## Evaluation Methodology\n\n")

        file.write(
            "- All models were evaluated on the same Test Set.\n"
        )

        file.write(
            "- The dataset was split using stratified 70/15/15 splitting.\n"
        )

        file.write(
            "- The same preprocessing pipeline was used for all models.\n"
        )

        file.write(
            "- Each model used its threshold optimized on Validation Set.\n"
        )

        file.write(
            "- No threshold optimization was performed on Test Set.\n\n"
        )

        file.write("## Model Results\n\n")

        file.write(
            "| Model | Threshold | Precision | Recall | F1 | Accuracy | Specificity | PR-AUC | ROC-AUC |\n"
        )

        file.write(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        )

        for model_name, metrics in results.items():

            file.write(
                f"| {model_name} "
                f"| {metrics['threshold']:.2f} "
                f"| {metrics['precision']:.4f} "
                f"| {metrics['recall']:.4f} "
                f"| {metrics['f1']:.4f} "
                f"| {metrics['accuracy']:.4f} "
                f"| {metrics['specificity']:.4f} "
                f"| {metrics['average_precision']:.4f} "
                f"| {metrics['roc_auc']:.4f} |\n"
            )

        file.write("\n## Confusion Matrices\n\n")

        for model_name, metrics in results.items():

            file.write(f"### {model_name}\n\n")

            file.write(
                "```text\n"
                f"{metrics['confusion_matrix']}\n"
                "```\n\n"
            )

            file.write(
                f"- True Negatives: {metrics['tn']}\n"
            )

            file.write(
                f"- False Positives: {metrics['fp']}\n"
            )

            file.write(
                f"- False Negatives: {metrics['fn']}\n"
            )

            file.write(
                f"- True Positives: {metrics['tp']}\n\n"
            )

        file.write("## Interpretation\n\n")

        file.write(
            "The best model should be selected by considering "
            "the balance between Precision, Recall, and F1-score. "
            "For predictive maintenance, False Negatives are especially "
            "important because they represent failures that were not detected.\n"
        )


def main():

    project_path = Path(__file__).resolve().parent.parent

    save_path = project_path / "Saved_Models"

    comparison_path = project_path / "Comparison"

    comparison_path.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n--- Loading Thresholds ---")

    thresholds = load_thresholds(save_path)

    for name, value in thresholds.items():
        print(f"{name}: {float(value):.2f}")

    print("\n--- Loading Test Data ---")

    X_test, y_test = load_test_data(
        project_path,
        save_path
    )

    print("\n--- Loading MLP ---")

    mlp_model = load_mlp(save_path)

    print("\n--- Loading TabNet ---")

    tabnet_model = load_tabnet(save_path)

    print("\n--- Loading FT-Transformer ---")

    ft_model = load_ft_transformer(save_path)

    results = {}
    probabilities = {}

    print("\n--- Evaluating MLP ---")

    results["MLP"], probabilities["MLP"] = compare_mlp(
        mlp_model,
        X_test,
        y_test,
        float(thresholds["MLP"])
    )

    print("\n--- Evaluating TabNet ---")

    results["TabNet"], probabilities["TabNet"] = compare_tabnet(
        tabnet_model,
        X_test,
        y_test,
        float(thresholds["TabNet"])
    )

    print("\n--- Evaluating FT-Transformer ---")

    (
        results["FT-Transformer"],
        probabilities["FT-Transformer"]
    ) = compare_ft_transformer(
        ft_model,
        X_test,
        y_test,
        float(thresholds["FT-Transformer"])
    )

    print("\n--- Saving Comparison Results ---")

    comparison_df = save_comparison_csv(
        results,
        comparison_path
    )

    save_comparison_json(
        results,
        comparison_path
    )

    save_metrics_plot(
        comparison_df,
        comparison_path
    )

    save_confusion_matrices(
        results,
        comparison_path
    )

    save_curves(
        y_test,
        probabilities,
        comparison_path
    )

    generate_comparison_report(
        results,
        comparison_path
    )

    print("\nComparison completed successfully.")

    print(f"Results saved in: {comparison_path}")


if __name__ == "__main__":
    main()
