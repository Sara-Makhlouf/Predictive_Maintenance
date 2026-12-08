MLP MODEL REPORT
==================================================

DATASET INFORMATION
--------------------------------------------------
train_size: 7000
val_size: 1500
test_size: 1500
input_features: 8
features: ['Type', 'Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']

TRAINING INFORMATION
--------------------------------------------------
input_size: 8
hidden_size_1: 64
hidden_size_2: 32
dropout: 0.2
optimizer: Adam
loss_function: BCEWithLogitsLoss
learning_rate: 0.001
max_epochs: 100
patience: 10
batch_size: 64

TRAINING HISTORY
--------------------------------------------------
train_loss: 0.279343373298645
val_loss: 0.36601277442773184

DEFAULT THRESHOLD EVALUATION
--------------------------------------------------
confusion_matrix: [[1343  106]
 [   3   48]]
true_negative: 1343
false_positive: 106
false_negative: 3
true_positive: 48
precision: 0.3116883116883117
recall: 0.9411764705882353
f1: 0.46829268292682924
accuracy: 0.9273333333333333
specificity: 0.9268461007591442
average_precision: 0.7451462477359494
roc_auc: 0.9798779415147703
threshold: 0.5

OPTIMIZED THRESHOLD EVALUATION
--------------------------------------------------
Best Threshold: 0.9500000000000002

confusion_matrix: [[1430   19]
 [  15   36]]
true_negative: 1430
false_positive: 19
false_negative: 15
true_positive: 36
precision: 0.6545454545454545
recall: 0.7058823529411765
f1: 0.679245283018868
accuracy: 0.9773333333333334
specificity: 0.9868875086266391
average_precision: 0.7451462477359494
roc_auc: 0.9798779415147703
threshold: 0.9500000000000002

END OF REPORT
