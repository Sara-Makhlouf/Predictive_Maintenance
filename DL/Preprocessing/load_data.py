import pandas as pd
import pathlib 

def load_data(file_path:str|pathlib.Path)-> pd.DataFrame:
    """Loading The Dataset as Csv From Data Folder""" 

    if(pathlib.Path(file_path).is_file()):
      data_set=  pd.read_csv(file_path)
      return data_set
    else:
     raise FileNotFoundError("The file does not exist")  
      

def inspect_data(data_set:pd.DataFrame)->None:
   """Information of Dateset To understand it""" 

   print('The shape of dateset ',data_set.shape)
   print('The numbers of rows',data_set.shape[0])
   print('The numbers of cols',data_set.shape[1])

   print('The numbers of missing value',data_set.isnull().sum())
   print('the all missing value',data_set.isnull().sum().sum())
   print('The names of colums',data_set.columns)   
   print('The duplicate',data_set.duplicated().sum())    
   print('The info ',data_set.info())
   print('The Type ',data_set.dtypes)  
   print('The Analyisis',data_set.describe()) 
   print('The Invalid Value',data_set.min())
   print('The invalid value in max',data_set.max())
   print(data_set["Machine failure"].unique())
   print(data_set["Type"].unique())
   print(data_set["Machine failure"].isin([0, 1]).all())
   valid_types = ["M", "L", "H"]

   invalid_types = ~data_set["Type"].isin(valid_types)

   has_invalid = invalid_types.any()

   print("Has invalid types:", has_invalid)
if __name__ == "__main__":
    dataset = load_data("DL/Data/data.csv")
    inspect_data(dataset)   

