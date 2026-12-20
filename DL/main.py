
from pathlib import Path
import joblib
import torch
import json
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from Models.mlp import MLP
from Models.tabnet import create_tabnet_model
from Models.ft_transformer import FTTransformer

from Preprocessing.load_data import load_data, inspect_data
from Preprocessing.feature_selection import feature_selection
from Preprocessing.split_data import split_data
from Preprocessing.transform_data import transform_data, p

from Training.dataset_loader import create_dataset, create_dataloader
from Training.train import train_model
from Training.tabnet_train import train_tabnet
from Training.ft_transformer_train import train_ft_transformer

from Evaluation.evulate import evaluate_model
from Evaluation.evaluate_tabnet import evaluate_tabnet
from Evaluation.evaluate_ft_transformer import evaluate_ft_transformer

from Optimization.optimize_threshold_tabnet import optimize_threshold
from Optimization.optimize_ft_threshold import optimize_ft_threshold
from Optimization.optimize_mlp_threshold import optimize_mlp_threshold

from Reports.generate_report import (
    generate_mlp_report,
    generate_tabnet_report,
    generate_ft_transformer_report
)


def main():

    project_path = Path(__file__).parent

    save_path = project_path / "Saved_Models"
    reports_path = project_path / "Reports"

    data_path = project_path / "Data" / "data.csv"

    save_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)

    data_set = load_data(data_path)

    inspect_data(data_set)

    X, y = feature_selection(data_set)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = split_data(X, y)

    train_data, val_data, test_data = transform_data(
        X_train,
        X_val,
        X_test
    )

    train_dataset = create_dataset(train_data, y_train)
    val_dataset = create_dataset(val_data, y_val)
    test_dataset = create_dataset(test_data, y_test)

    batch_size = 64

    train_loader = create_dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = create_dataloader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = create_dataloader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    joblib.dump(
        p,
        save_path / "preprocessing_pipeline.joblib"
    )

    print("\n--- Data Results ---")

    print("Train:", train_data.shape, y_train.shape)
    print("Validation:", val_data.shape, y_val.shape)
    print("Test:", test_data.shape, y_test.shape)

    print("\n--- Dataset Results ---")

    print("Train:", len(train_dataset))
    print("Validation:", len(val_dataset))
    print("Test:", len(test_dataset))

    print("\n--- DataLoader Results ---")

    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Test batches:", len(test_loader))

    dataset_info = {
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "input_features": train_data.shape[1],
        "features": list(X.columns)
    }

    thresholds = {}

    print("\n--- MLP Model Creation ---")

    model = MLP()

    epochs = 100
    learning_rate = 0.001
    patience = 10

    print("\n--- MLP Training ---")

    model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        y_train=y_train,
        epochs=epochs,
        learning_rate=learning_rate,
        patience=patience
    )

    torch.save(
        model.state_dict(),
        save_path / "mlp_model.pth"
    )

    joblib.dump(
        history,
        save_path / "mlp_training_history.joblib"
    )

    print("\n--- MLP Default Validation Evaluation ---")

    mlp_default_results = evaluate_model(
        model=model,
        test_loader=val_loader,
        threshold=0.5
    )

    for metric, value in mlp_default_results.items():
        print(f"{metric}:\n{value}")

    print("\n--- MLP Threshold Optimization ---")

    mlp_best_threshold, mlp_threshold_results = optimize_mlp_threshold(
        model=model,
        val_loader=val_loader
    )

    thresholds["MLP"] = mlp_best_threshold

    print(f"Best MLP Threshold: {mlp_best_threshold:.2f}")

    print("\n--- MLP Optimized Validation Evaluation ---")

    mlp_optimized_results = evaluate_model(
        model=model,
        test_loader=val_loader,
        threshold=mlp_best_threshold
    )

    for metric, value in mlp_optimized_results.items():
        print(f"{metric}:\n{value}")

    mlp_training_info = {
        "input_size": 8,
        "hidden_size_1": 64,
        "hidden_size_2": 32,
        "dropout": 0.2,
        "optimizer": "Adam",
        "loss_function": "BCEWithLogitsLoss",
        "learning_rate": learning_rate,
        "max_epochs": epochs,
        "patience": patience,
        "batch_size": batch_size
    }

    generate_mlp_report(
        history=history,
        metrics=mlp_default_results,
        optimized_metrics=mlp_optimized_results,
        best_threshold=mlp_best_threshold,
        report_path=reports_path / "MLP_Report.md",
        dataset_info=dataset_info,
        training_info=mlp_training_info
    )

    print("\nMLP training and validation completed successfully.")
    print(f"Model saved at: {save_path / 'mlp_model.pth'}")
    print(f"Report saved at: {reports_path / 'MLP_Report.md'}")

    print("\n--- MLP Hyperparameter Tuning ---")

    experiments = [
        {
            "name": "Baseline",
            "hidden_size_1": 64,
            "hidden_size_2": 32,
            "dropout": 0.2,
            "learning_rate": 0.001,
            "batch_size": 64
        },
        {
            "name": "Larger Network",
            "hidden_size_1": 128,
            "hidden_size_2": 64,
            "dropout": 0.2,
            "learning_rate": 0.001,
            "batch_size": 64
        },
        {
            "name": "Smaller Network",
            "hidden_size_1": 32,
            "hidden_size_2": 16,
            "dropout": 0.2,
            "learning_rate": 0.001,
            "batch_size": 64
        },
        {
            "name": "Higher Dropout",
            "hidden_size_1": 64,
            "hidden_size_2": 32,
            "dropout": 0.4,
            "learning_rate": 0.001,
            "batch_size": 64
        },
        {
            "name": "Lower Learning Rate",
            "hidden_size_1": 64,
            "hidden_size_2": 32,
            "dropout": 0.2,
            "learning_rate": 0.0001,
            "batch_size": 64
        },
        {
            "name": "Higher Learning Rate",
            "hidden_size_1": 64,
            "hidden_size_2": 32,
            "dropout": 0.2,
            "learning_rate": 0.01,
            "batch_size": 64
        }
    ]

    experiment_results = []

    best_score = -1
    best_model = None
    best_history = None
    best_config = None

    for config in experiments:

        print(f"\n--- Experiment: {config['name']} ---")

        torch.manual_seed(42)

        current_train_loader = create_dataloader(
            train_dataset,
            batch_size=config["batch_size"],
            shuffle=True
        )

        current_val_loader = create_dataloader(
            val_dataset,
            batch_size=config["batch_size"],
            shuffle=False
        )

        current_model = MLP(
            input_size=train_data.shape[1],
            hidden_size_1=config["hidden_size_1"],
            hidden_size_2=config["hidden_size_2"],
            dropout=config["dropout"]
        )

        current_model, current_history = train_model(
            model=current_model,
            train_loader=current_train_loader,
            val_loader=current_val_loader,
            y_train=y_train,
            epochs=100,
            learning_rate=config["learning_rate"],
            patience=10
        )

        current_model.eval()

        probabilities = []

        with torch.no_grad():

            for X_batch, _ in current_val_loader:

                logits = current_model(X_batch)
                probs = torch.sigmoid(logits)

                probabilities.extend(
                    probs.cpu().numpy().flatten()
                )

        y_true = y_val.to_numpy()

        probabilities = pd.Series(
            probabilities
        ).to_numpy()

        y_pred = (probabilities >= 0.5).astype(int)

        pr_auc = average_precision_score(
            y_true,
            probabilities
        )

        f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

        experiment_results.append({
            "Experiment": config["name"],
            "Hidden 1": config["hidden_size_1"],
            "Hidden 2": config["hidden_size_2"],
            "Dropout": config["dropout"],
            "Learning Rate": config["learning_rate"],
            "Batch Size": config["batch_size"],
            "Validation F1": f1,
            "Validation PR-AUC": pr_auc
        })

        print(f"Validation F1: {f1:.4f}")
        print(f"Validation PR-AUC: {pr_auc:.4f}")

        if pr_auc > best_score:

            best_score = pr_auc
            best_model = current_model
            best_history = current_history
            best_config = config.copy()

    print("\n--- Best MLP Configuration ---")

    print(best_config)
    print(f"Best Validation PR-AUC: {best_score:.4f}")

    results_df = pd.DataFrame(experiment_results)

    results_df.to_csv(
        reports_path / "mlp_hyperparameter_results.csv",
        index=False
    )

    model = best_model
    history = best_history

    epochs = 100
    learning_rate = best_config["learning_rate"]
    patience = 10
    batch_size = best_config["batch_size"]

    torch.save(
        model.state_dict(),
        save_path / "mlp_model.pth"
    )

    joblib.dump(
        history,
        save_path / "mlp_training_history.joblib"
    )

    print("\n--- Best MLP Validation Evaluation ---")

    mlp_default_results = evaluate_model(
        model=model,
        test_loader=val_loader,
        threshold=0.5
    )

    mlp_best_threshold, mlp_threshold_results = optimize_mlp_threshold(
        model=model,
        val_loader=val_loader
    )

    thresholds["MLP"] = mlp_best_threshold

    mlp_optimized_results = evaluate_model(
        model=model,
        test_loader=val_loader,
        threshold=mlp_best_threshold
    )

    mlp_training_info = {
        "input_size": train_data.shape[1],
        "hidden_size_1": best_config["hidden_size_1"],
        "hidden_size_2": best_config["hidden_size_2"],
        "dropout": best_config["dropout"],
        "optimizer": "Adam",
        "loss_function": "BCEWithLogitsLoss",
        "learning_rate": learning_rate,
        "max_epochs": epochs,
        "patience": patience,
        "batch_size": batch_size
    }

    generate_mlp_report(
        history=history,
        metrics=mlp_default_results,
        optimized_metrics=mlp_optimized_results,
        best_threshold=mlp_best_threshold,
        report_path=reports_path / "MLP_Report.md",
        dataset_info=dataset_info,
        training_info=mlp_training_info
    )

    print("\nMLP Hyperparameter Tuning completed.")
    print(
        f"Results saved at: "
        f"{reports_path / 'mlp_hyperparameter_results.csv'}"
    )

    print("\n--- TabNet Model Creation ---")

    tabnet_model = create_tabnet_model(
        n_d=16,
        n_a=16,
        n_steps=3,
        input_dim=train_data.shape[1],
        output_dim=2
    )

    print("\n--- TabNet Training ---")

    tabnet_model = train_tabnet(
        model=tabnet_model,
        X_train=train_data,
        y_train=y_train,
        X_val=val_data,
        y_val=y_val
    )

    print("\n--- TabNet Training Completed ---")

    tabnet_model_path = save_path / "tabnet_model"

    saved_model_path = tabnet_model.save_model(
        str(tabnet_model_path)
    )

    print(f"TabNet model saved at: {saved_model_path}")

    tabnet_history = tabnet_model.history.history

    joblib.dump(
        tabnet_history,
        save_path / "tabnet_training_history.joblib"
    )

    print("\n--- TabNet Default Validation Evaluation ---")

    tabnet_default_results = evaluate_tabnet(
        model=tabnet_model,
        X=val_data,
        y=y_val,
        threshold=0.5
    )

    for metric, value in tabnet_default_results.items():
        print(f"{metric}:\n{value}")

    print("\n--- TabNet Threshold Optimization ---")

    tabnet_best_threshold, tabnet_threshold_results = optimize_threshold(
        model=tabnet_model,
        X_val=val_data,
        y_val=y_val
    )

    thresholds["TabNet"] = tabnet_best_threshold

    print(f"Best TabNet Threshold: {tabnet_best_threshold:.2f}")

    print("\n--- TabNet Optimized Validation Evaluation ---")

    tabnet_optimized_results = evaluate_tabnet(
        model=tabnet_model,
        X=val_data,
        y=y_val,
        threshold=tabnet_best_threshold
    )

    for metric, value in tabnet_optimized_results.items():
        print(f"{metric}:\n{value}")

    tabnet_training_info = {
        "model": "TabNetClassifier",
        "n_d": 16,
        "n_a": 16,
        "n_steps": 3,
        "input_dim": train_data.shape[1],
        "output_dim": 2,
        "gamma": 1.5,
        "seed": 42,
        "optimizer": "Adam",
        "max_epochs": 100,
        "patience": 10,
        "batch_size": 256,
        "virtual_batch_size": 128,
        "evaluation_metric": "AUC"
    }

    generate_tabnet_report(
        history=tabnet_history,
        metrics=tabnet_default_results,
        optimized_metrics=tabnet_optimized_results,
        best_threshold=tabnet_best_threshold,
        report_path=reports_path / "TabNet_Report.md",
        dataset_info=dataset_info,
        training_info=tabnet_training_info
    )

    print("\nTabNet training and validation completed successfully.")
    print(f"Model saved at: {saved_model_path}")
    print(f"Report saved at: {reports_path / 'TabNet_Report.md'}")

    print("\n--- FT-Transformer Model Creation ---")

    ft_model = FTTransformer(
        n_features=train_data.shape[1],
        d_token=32,
        n_heads=4,
        n_layers=2,
        d_ffn=64,
        dropout=0.1
    )

    print("\n--- FT-Transformer Training ---")

    ft_model, ft_history = train_ft_transformer(
        model=ft_model,
        train_loader=train_loader,
        val_loader=val_loader,
        y_train=y_train,
        epochs=100,
        learning_rate=0.001,
        patience=10
    )

    print("\n--- FT-Transformer Training Completed ---")

    torch.save(
        ft_model.state_dict(),
        save_path / "ft_transformer_model.pth"
    )

    torch.save(
        ft_history,
        save_path / "ft_transformer_history.pt"
    )

    print("\n--- FT-Transformer Default Validation Evaluation ---")

    ft_default_results = evaluate_ft_transformer(
        model=ft_model,
        test_loader=val_loader,
        threshold=0.5
    )

    for metric, value in ft_default_results.items():
        print(f"{metric}:\n{value}")

    print("\n--- FT-Transformer Threshold Optimization ---")

    ft_best_threshold, ft_threshold_results = optimize_ft_threshold(
        model=ft_model,
        val_loader=val_loader
    )

    thresholds["FT-Transformer"] = ft_best_threshold

    print(f"Best FT-Transformer Threshold: {ft_best_threshold:.2f}")

    print("\n--- FT-Transformer Optimized Validation Evaluation ---")

    ft_optimized_results = evaluate_ft_transformer(
        model=ft_model,
        test_loader=val_loader,
        threshold=ft_best_threshold
    )

    for metric, value in ft_optimized_results.items():
        print(f"{metric}:\n{value}")

    ft_training_info = {
        "model": "FT-Transformer",
        "n_features": train_data.shape[1],
        "d_token": 32,
        "n_heads": 4,
        "n_layers": 2,
        "d_ffn": 64,
        "dropout": 0.1,
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "loss_function": "Weighted BCEWithLogitsLoss",
        "epochs": len(ft_history["train_loss"]),
        "patience": 10,
        "batch_size": batch_size
    }

    generate_ft_transformer_report(
        history=ft_history,
        default_metrics=ft_default_results,
        optimized_metrics=ft_optimized_results,
        best_threshold=ft_best_threshold,
        training_info=ft_training_info,
        report_path=reports_path / "FT_Transformer_Report.md"
    )

    print("\nFT-Transformer training and validation completed successfully.")
    print(f"Model saved at: {save_path / 'ft_transformer_model.pth'}")
    print(f"Report saved at: {reports_path / 'FT_Transformer_Report.md'}")

    thresholds_path = save_path / "thresholds.json"

    with open(thresholds_path, "w", encoding="utf-8") as file:
        json.dump(
            thresholds,
            file,
            indent=4
        )

    print("\n--- Saved Thresholds ---")

    for model_name, value in thresholds.items():
        print(f"{model_name}: {value:.2f}")

    print(f"Thresholds saved at: {thresholds_path}")


if __name__ == "__main__":
    main()
