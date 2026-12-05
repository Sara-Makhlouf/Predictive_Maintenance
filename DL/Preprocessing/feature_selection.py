import pandas as pd 
def feature_selection(data_set: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
 """Select The Input And The Target"""
 features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]
 target ='Machine failure'
 X = data_set[features]
 y = data_set[target]

 return X, y
