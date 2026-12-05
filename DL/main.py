
from pathlib import Path

from Preprocessing.load_data import load_data, inspect_data
from Preprocessing.feature_selection import feature_selection
from Preprocessing.split_data import split_data
from Preprocessing.transform_data import transform_data
import joblib
from Preprocessing.transform_data import transform_data, p

def main():

    project_path = Path(__file__).parent
    save_path = project_path / "Saved_Models"

  
    data_path = project_path / "Data" / "data.csv"
    data_set = load_data(data_path)

  
    inspect_data(data_set)

    X, y = feature_selection(data_set)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    train_data, val_data, test_data = transform_data(
        X_train, X_val, X_test
    )

    save_path.mkdir(parents=True, exist_ok=True)

    joblib.dump(
    p,
    save_path / "preprocessing_pipeline.joblib"
)
    print("\n Final Results ")

    print("Train:", train_data.shape, y_train.shape)
    print("Validation:", val_data.shape, y_val.shape)
    print("Test:", test_data.shape, y_test.shape)

    print("\nData Type:", type(train_data))


if __name__ == "__main__":
    main()
