
from pathlib import Path
import joblib
import torch

from Models.mlp import MLP

from Preprocessing.load_data import load_data, inspect_data
from Preprocessing.feature_selection import feature_selection
from Preprocessing.split_data import split_data
from Preprocessing.transform_data import transform_data, p

from Training.dataset_loader import create_dataset, create_dataloader
from Training.train import train_model

from Evaluation.evulate import evaluate_model

from Reports.generate_report import generate_mlp_report


def main():

    project_path = Path(__file__).parent

    save_path = project_path / "Saved_Models"
    reports_path = project_path / "Reports"

    data_path = project_path / "Data" / "data.csv"

    save_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

   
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

    print("\n--- Validation Evaluation ---")

    threshold = 0.5

    val_results = evaluate_model(
        model=model,
        test_loader=val_loader,
        threshold=threshold
    )

    for metric, value in val_results.items():
        print(f"{metric}:\n{value}")

 
    torch.save(
        model.state_dict(),
        save_path / "mlp_model.pth"
    )

    joblib.dump(
        history,
        save_path / "mlp_training_history.joblib"
    )

    dataset_info = {
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "input_features": train_data.shape[1],
        "features": list(X.columns)
    }

    training_info = {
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
        metrics=val_results,
        report_path=reports_path / "MLP_Report.md",
        dataset_info=dataset_info,
        training_info=training_info
    )

    print("\nMLP training and validation completed successfully.")

    print(f"Model saved at: {save_path / 'mlp_model.pth'}")

    print(f"Report saved at: {reports_path / 'MLP_Report.md'}")


if __name__ == "__main__":
    main()
