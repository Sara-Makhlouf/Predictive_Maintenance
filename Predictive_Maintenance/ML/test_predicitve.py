import numpy as np
import pandas as pd


def loadData(path):
  if path is None:
    return False
  else:
    dataframe=pd.read_csv(path)
    print("The First 5 items :",dataframe.head())
    print("The Counsts of Columns :",dataframe.columns)
    print('#'*10)

    dataframe.info()
    print('#'*10)
    print("The Type of DataFrame :", dataframe['Type'])
    print("The missing Value :", dataframe.isnull().sum())
    print("The Counts of class machine_failure :",dataframe['Machine failure'].value_counts())
    print("The Counts  of class machine_failure as persentage :", dataframe['Machine failure'].value_counts(normalize=True)*100)
    print("The Type of DataFrame unique:", dataframe['Type'].unique())
    print("The Counsts of Columns nuunique:",dataframe.nunique())
    print("The final description",dataframe.describe())

df=loadData('Predictive_Maintenance/data.csv')    