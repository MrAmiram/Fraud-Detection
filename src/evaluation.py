from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)
import pandas as pd
import numpy as np

class ModelEvaluator:
    
    def evaluate_model( self, model, x_test, y_test, model_name= "Model"):
        #for full evaluate a model

        print(f"{'='*50} \n")
        print(f"evaluating {model_name}")
        print(f"{'='*50} \n")

        #prediction
        y_pred= model.predict(x_test)
        y_pred_proba= model.predict_proba(x_test)[:,1]

        #metrics calculation
        metrics= {
            'Model': model_name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
        }

        #display results
        print("metrics calculation: \n")
        for metric, value in metrics.items():
            if metric != 'Model':
                print(f"{metric}: {value:.4f} \n")

        #confusion matrix

        cm = confusion_matrix(y_test ,y_pred)
        print("Confusion matrix: \n")
        print(f"  TN: {cm[0,0]:>6} | FP: {cm[0,1]:>6}")
        print(f"  FN: {cm[1,0]:>6} | TP: {cm[1,1]:>6}")

        return metrics, cm, y_pred, y_pred_proba
    
    def compare_models(self, results_dict):
        #for compare results of models

        comparison_df= pd.DataFrame(results_dict).T
        comparison_df= comparison_df.sort_values('F1-Score' ,ascending=False )

        print(f"{'='*70} \n")
        print("copmaring moddels: ")
        print(f"{'='*70} \n")
        print(comparison_df.to_string())

        return comparison_df
    
