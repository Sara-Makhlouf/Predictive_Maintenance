# Neural Network Models Comparison

## Evaluation Methodology

- All models were evaluated on the same Test Set.
- The dataset was split using stratified 70/15/15 splitting.
- The same preprocessing pipeline was used for all models.
- Each model used its threshold optimized on Validation Set.
- No threshold optimization was performed on Test Set.

## Model Results

| Model | Threshold | Precision | Recall | F1 | Accuracy | Specificity | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.95 | 0.6415 | 0.6667 | 0.6538 | 0.9760 | 0.9869 | 0.7105 | 0.9756 |
| TabNet | 0.17 | 0.5000 | 0.5882 | 0.5405 | 0.9660 | 0.9793 | 0.6137 | 0.9530 |
| FT-Transformer | 0.93 | 0.4337 | 0.7059 | 0.5373 | 0.9587 | 0.9676 | 0.6480 | 0.9686 |

## Confusion Matrices

### MLP

```text
[[1430, 19], [17, 34]]
```

- True Negatives: 1430
- False Positives: 19
- False Negatives: 17
- True Positives: 34

### TabNet

```text
[[1419, 30], [21, 30]]
```

- True Negatives: 1419
- False Positives: 30
- False Negatives: 21
- True Positives: 30

### FT-Transformer

```text
[[1402, 47], [15, 36]]
```

- True Negatives: 1402
- False Positives: 47
- False Negatives: 15
- True Positives: 36

## Interpretation

The best model should be selected by considering the balance between Precision, Recall, and F1-score. For predictive maintenance, False Negatives are especially important because they represent failures that were not detected.
