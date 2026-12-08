
# FT-Transformer Report

## Model Architecture

{'model': 'FT-Transformer', 'n_features': 8, 'd_token': 32, 'n_heads': 4, 'n_layers': 2, 'd_ffn': 64, 'dropout': 0.1, 'optimizer': 'Adam', 'learning_rate': 0.001, 'loss_function': 'Weighted BCEWithLogitsLoss', 'epochs': 30, 'patience': 10, 'batch_size': 64}

## Training Results

- Epochs: 30
- Best Training Loss: 0.4034
- Best Validation Loss: 0.4504

## Default Threshold Evaluation

- Threshold: 0.50
- Accuracy: 0.8880
- Precision: 0.2254
- Recall: 0.9412
- F1 Score: 0.3636
- Specificity: 0.8861
- Average Precision: 0.5672
- ROC-AUC: 0.9604

### Confusion Matrix

[[1284, 165], [3, 48]]

## Optimized Threshold Evaluation

- Best Threshold: 0.93
- Accuracy: 0.9687
- Precision: 0.5286
- Recall: 0.7255
- F1 Score: 0.6116
- Specificity: 0.9772
- Average Precision: 0.5672
- ROC-AUC: 0.9604

### Confusion Matrix

[[1416, 33], [14, 37]]
