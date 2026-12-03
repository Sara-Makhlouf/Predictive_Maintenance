# Predictive Maintenance – Final Run Guide

## Final workflow

The final, leakage-safe workflow is implemented in `train_final.py` and the interactive dashboard is in `app.py`.

1. Install dependencies:
   ```powershell
   py -m pip install -r requirements.txt
   ```
2. Train and evaluate the final models:
   ```powershell
   py train_final.py
   ```
3. Launch the dashboard:
   ```powershell
   py -m streamlit run app.py
   ```

The training script reads `cleaned_data.csv`, uses a stratified 80/20 split, fits One-Hot Encoding and StandardScaler inside a `ColumnTransformer`, and applies RandomOverSampler inside an imbalanced-learn Pipeline. Therefore, oversampling is performed only on each training fold during cross-validation; the validation folds and final hold-out test set retain their original class distribution.

The selected model and all preprocessing steps are saved together as `final_model_results/final_model.joblib`. The GUI loads this complete pipeline, so it does not reimplement or mismatch the preprocessing.

## Output files

- `final_model_results/model_comparison.csv`: CV PR-AUC and hold-out test metrics for Logistic Regression, SVM, and KNN.
- `final_model_results/final_model.joblib`: selected fitted preprocessing + model pipeline.
- `final_model_results/model_metadata.json`: model and dataset metadata.
- `final_model_results/*_confusion_matrix.png`: confusion matrices.
- `final_model_results/holdout_test.csv`: held-out test rows for audit.

## Important interpretation

The dataset is highly imbalanced (only 339 failures out of 10,000 rows). Accuracy alone is not a suitable model-selection metric. Review Precision, Recall, F1, PR-AUC, ROC-AUC, and the confusion matrices together. The dashboard exposes a decision-threshold slider: lowering the threshold generally increases failure detection sensitivity but can also increase false alarms. Select an operational threshold with maintenance-cost considerations; the default 0.50 is only a starting point.

The current expedited search uses 3-fold stratified cross-validation and 2 sampled parameter settings per model to produce a same-day deliverable. This is a practical baseline, not an exhaustive hyperparameter search. The final model is selected by cross-validation PR-AUC, not by hold-out test performance.

The earlier scripts (`ModelTraining.py`, `HyperparameterTuning.py`, and `Overfitting_Experiment.py`) are retained as historical experiments. For the final end-to-end application, use `train_final.py` followed by `app.py`.

## Feature definitions

- `type`: machine type (L, M, H)
- `air_temperature_k`: air temperature in Kelvin
- `process_temperature_k`: process temperature in Kelvin
- `rotational_speed_rpm`: rotational speed in revolutions per minute
- `torque_nm`: torque in Newton-metres
- `tool_wear_min`: tool wear in minutes
- `machine_failure`: target (0 = no failure, 1 = failure)

Identifier columns and the individual failure-mode flags are excluded from predictors to avoid identifier learning and target leakage.

## Limitations

This model is a decision-support prototype, not a certified safety system. Predictions should be reviewed by qualified maintenance personnel and validated against real operating data before deployment.
