"""Evaluate binary classifiers on the untouched test split."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class ModelEvaluator:
    """Report classification and ranking metrics for the fraud class (1)."""

    def evaluate_model(self, model, x_test, y_test, model_name="Model"):
        """Return metrics, a fixed 2x2 matrix, predictions and fraud scores.

        Ranking metrics are NaN for single-class targets, where comparison
        between positive and negative examples is not meaningful.
        """
        if len(y_test) == 0 or not set(np.unique(y_test)).issubset({0, 1}):
            raise ValueError("y_test must contain non-empty binary labels (0/1).")
        classes = list(model.classes_)
        if set(classes) != {0, 1}:
            raise ValueError("Model must be trained with both classes 0 and 1.")
        y_pred = model.predict(x_test)
        y_proba = model.predict_proba(x_test)[:, classes.index(1)]
        both_classes = len(np.unique(y_test)) == 2
        metrics = {
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-Score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_proba) if both_classes else np.nan,
            "Average Precision": (
                average_precision_score(y_test, y_proba) if both_classes else np.nan
            ),
        }
        return metrics, confusion_matrix(y_test, y_pred, labels=[0, 1]), y_pred, y_proba

    def compare_models(self, results_dict):
        """Sort reports by F1 without mixing numeric and string types."""
        if not results_dict:
            raise ValueError("No evaluation results to compare.")
        comparison = pd.DataFrame.from_dict(results_dict, orient="index")
        if "Model" not in comparison:
            comparison.insert(0, "Model", comparison.index)
        return comparison.sort_values("F1-Score", ascending=False).reset_index(
            drop=True
        )
