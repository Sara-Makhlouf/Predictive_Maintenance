import numpy as np

def train_tabnet(model, X_train, y_train, X_val, y_val):
    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)

    X_val = np.asarray(X_val, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.int64)
    
    model.fit(
       X_train=X_train,
     y_train=y_train,
      eval_set=[(X_val, y_val)],
      max_epochs=100,
        patience=10,
    batch_size=256,
    virtual_batch_size=128,
    eval_metric=["auc"]
)
    return model