from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import time

class FraudDetectionModels:
    #for management models

    def __init__(self):
        self.models = {}
        self.trained_models = {}

    def initialize_models(self):
        #for creating models
        self.models = {
            'Logistic Regression': LogisticRegression(
                max_iter= 1000,
                random_state= 42
            ),

            'Random Forest': RandomForestClassifier(
                n_estimators= 100,
                max_depth= 10,
                random_state= 42,
                n_jobs= -1
            ),

            'XGBoost': XGBClassifier(
                n_estimators= 100,
                max_depth= 6,
                learning_rate= 0.1,
                random_state= 42,
                eval_metric= 'logloss'
            ),

            'LightGBM': LGBMClassifier(
                n_estimators= 100,
                max_depth= 6,
                learning_rate= 0.1,
                random_state= 42,
                verbose= -1
            )

        }
            
        print(f"{len(self.models)} models is ready!")
        
        return self.models

    def train_models(self ,model_name ,x_train ,y_train):
        #for learning one model

        if model_name not in self.models:
            raise ValueError(f"{model_name} not in models list!")
        
        print(f"{'='*50} \n")
        print(f'{model_name} selected for learning')
        print(f"{'='*50} \n")

        start_time = time.time()
        model = self.models[model_name]
        model.fit(x_train , y_train)
        traning_time = time.time() - start_time

        self.trained_models[model_name] = model

        print(f"model learned in {traning_time}S")

        return model, traning_time
    
    def train_all_models(self ,x_train ,y_train ):
        #for learning all of models

        results = {}

        for model_name in self.models.keys():
            model, traning_time = self.train_models(model_name ,x_train ,y_train )
            results[model_name]= {
                'model': model ,
                'training_time':traning_time
            }

        return results
    
