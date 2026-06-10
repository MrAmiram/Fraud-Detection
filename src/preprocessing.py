import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek

class Preprocessing:
    #for preprocessing data

    def __init__(self):
        self.scaler = StandardScaler()

    def scale_features(self , x_train , x_test , columns_to_scale=['Amount', 'Time']):
        x_train_scaled = x_train.copy()
        x_test_scaled = x_test.copy()

        if columns_to_scale:
            x_train_scaled[columns_to_scale] = self.scaler.fit_transform(
                x_train[columns_to_scale]
            )
            x_test_scaled[columns_to_scale] = self.scaler.fit_transform(
                x_test[columns_to_scale]
            )   
            print(f"{columns_to_scale} be scaled successfully!")

        return x_train_scaled , x_test_scaled

    def handle_imbalance(self, x_train , y_train , method= 'smote'):
        print(f"Befor {method}:")
        print(f" Class 0: {(y_train == 0 ).sum()}")
        print(f" Class 1: {(y_train == 1 ).sum()}")
        
        if method == 'smote' :
            sampler = SMOTE(random_state=42)
        elif method == 'undersample' :
            sampler = RandomUnderSampler(random_state=42)
        elif method == 'smotetomek' :
            sampler = SMOTETomek(random_state=42)
        else:
            raise ValueError(f"{method} not supported!")
        
        x_resampled , y_resampled = sampler.fit_resample(x_train , y_train)

        print(f"After {method}: ")
        print(f" Class 0: {(y_resampled == 0).sum()}")
        print(f" Class 1: {(y_resampled == 1).sum()}")

        return x_resampled , y_resampled
    
