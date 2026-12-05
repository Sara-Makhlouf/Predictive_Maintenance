import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

categorical_features=["Type"]

numerical_features=["Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"]
one_encode = OneHotEncoder(sparse_output=False)
standar_scaler =StandardScaler()
transformers = [("categorical",one_encode,categorical_features),(
    "numerical",standar_scaler,numerical_features
)]
c = ColumnTransformer(transformers=transformers)
p = Pipeline(steps=[("preprocessing",c)])
def transform_data(X_train:pd.DataFrame,X_val:pd.DataFrame,X_test:pd.DataFrame):
    train_data=p.fit_transform(X_train)
    val_data = p.transform(X_val)
    test_data = p.transform(X_test)
    return train_data,val_data,test_data  
