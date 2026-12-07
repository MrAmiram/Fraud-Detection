"""Initialize and train the four baseline classifiers."""

from time import perf_counter

from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


class FraudDetectionModels:
    """Small model registry shared by the modeling notebook."""

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.trained_models = {}

    def initialize_models(self):
        """Create fresh estimators with reproducible random seeds."""
        self.trained_models.clear()
        self.models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000, random_state=self.random_state
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=self.random_state,
                n_jobs=-1,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state,
                eval_metric="logloss",
                n_jobs=-1,
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state,
                verbosity=-1,
                n_jobs=-1,
            ),
        }
        return self.models

    def train_models(self, model_name, x_train, y_train):
        """Fit one model and return it with elapsed training seconds."""
        if model_name not in self.models:
            raise ValueError(
                f"Unknown model {model_name!r}; call initialize_models() first."
            )
        start = perf_counter()
        model = self.models[model_name]
        model.fit(x_train, y_train)
        elapsed = perf_counter() - start
        self.trained_models[model_name] = model
        return model, elapsed

    def train_all_models(self, x_train, y_train):
        """Train every initialized model; refuse an empty registry."""
        if not self.models:
            raise ValueError("Call initialize_models() first.")
        results = {}
        for name in self.models:
            model, elapsed = self.train_models(name, x_train, y_train)
            results[name] = {"model": model, "training_time": elapsed}
        return results
