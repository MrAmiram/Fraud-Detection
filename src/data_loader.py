import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

class DataLoader:
        # class for loading & management data 
    def __init__(self,filepath):
        self.filepath = filepath
        self.data = None

    def load_data(self):
        #loading data
        print("loading data ...")
        self.data = pd.read_csv(self.filepath)
        print(f"data loaded successfully! shape of data: {self.data.shape[0]} & {self.data.shape[1]}")
        return self.data
    
    def get_basic_info(self):
        #get basic info about data
        if self.data is None:
            raise ValueError("please importing data")
        
        info = {
        
            'shape': self.data.shape,
            'columens' : self.data.columns.tolist(),
            'dtypes' : self.data.dtypes.to_dict(),
            'missing_values' : self.data.isnull().sum().to_dict(),
            'fraud_count' : self.data['Class'].value_counts().to_dict()
        }

        return info
    
    def split_data(self, test_size = 0.2 , random_state = 42):
       #spliting data
       if self.data is None:
           raise ValueError("please importing data")

       x = self.data.drop('Class' , axis = 1) 
       y = self.data['Class']

       x_train , x_test , y_train , y_test  = train_test_split(
           x , y , test_size= test_size , random_state= random_state 
       )

       print(f"data was spliting succesfully:")
       print(f" Train: {x_train.shape[0]} ")
       print(f" Test: {x_test.shape[0]} ")
       print(f" Fraud in Train: {y_train.sum()} ({y_train.sum()/len(y_train)*100:.2f} %)")
       print(f" Fraud in Test: {y_test.sum()} ({y_test.sum()/len(y_test)*100:.2f} %)")

       return x_train , x_test , y_train , y_test
    
