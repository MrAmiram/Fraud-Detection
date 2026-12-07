"""Regression checks for the educational workflow."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier

from src.data_loader import DataLoader
from src.evaluation import ModelEvaluator
from src.models import FraudDetectionModels
from src.preprocessing import Preprocessing


def test_scaler_uses_training_statistics_without_mutating_inputs():
    train = pd.DataFrame({"Amount": [0.0, 2.0], "Time": [10.0, 30.0], "V1": [1.0, 3.0]})
    test = pd.DataFrame({"Amount": [10.0], "Time": [100.0], "V1": [4.0]})
    original = train.copy(deep=True)
    prep = Preprocessing()
    scaled_train, scaled_test = prep.scale_features(train, test)
    np.testing.assert_allclose(scaled_train["Amount"], [-1, 1])
    np.testing.assert_allclose(scaled_test["Amount"], [9])
    np.testing.assert_allclose(prep.scaler.mean_, [1, 20])
    pd.testing.assert_frame_equal(train, original)
    np.testing.assert_array_equal(scaled_test["V1"], test["V1"])


def test_loader_split_is_stratified_reproducible_and_disjoint(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"Amount": range(100), "Class": [0] * 90 + [1] * 10}).to_csv(
        path, index=False
    )
    loader = DataLoader(path)
    with pytest.raises(ValueError, match="load_data"):
        loader.split_data()
    loader.load_data()
    a, b, y_a, y_b = loader.split_data()
    assert y_a.sum() == 8 and y_b.sum() == 2
    assert not set(a.index).intersection(b.index)
    pd.testing.assert_frame_equal(a, loader.split_data()[0])
    assert "columns" in loader.get_basic_info()


@pytest.mark.parametrize(
    "bad",
    [
        {"Amount": [1, 2]},
        {"Amount": [1, np.nan], "Class": [0, 1]},
        {"Amount": [1, 2], "Class": [0, 2]},
        {"Amount": ["bad", "data"], "Class": [0, 1]},
    ],
)
def test_loader_rejects_invalid_csv(tmp_path, bad):
    path = tmp_path / "bad.csv"
    pd.DataFrame(bad).to_csv(path, index=False)
    with pytest.raises(ValueError):
        DataLoader(path).load_data()


@pytest.mark.parametrize("method", ["smote", "undersample", "smotetomek"])
def test_resampling_balances_training_data(method):
    x, y = make_classification(
        n_samples=100,
        n_features=5,
        n_informative=3,
        weights=[0.8, 0.2],
        random_state=42,
    )
    _, resampled = Preprocessing().handle_imbalance(x, y, method=method)
    counts = np.bincount(resampled)
    assert counts[0] == counts[1]


def test_evaluation_handles_no_positive_predictions_and_single_class_test():
    model = DummyClassifier(strategy="constant", constant=0).fit([[0], [1]], [0, 1])
    evaluator = ModelEvaluator()
    metrics, cm, _, _ = evaluator.evaluate_model(model, [[0], [1]], [0, 1])
    assert metrics["Precision"] == 0
    assert cm.shape == (2, 2)
    assert metrics["Average Precision"] == 0.5
    single, cm, _, _ = evaluator.evaluate_model(model, [[0]], [0])
    assert np.isnan(single["ROC-AUC"])
    assert cm.shape == (2, 2)
    table = evaluator.compare_models({"dummy": metrics})
    assert table["F1-Score"].dtype.kind == "f"
    with pytest.raises(ValueError):
        evaluator.compare_models({})


def test_all_four_models_train_and_evaluate():
    x, y = make_classification(
        n_samples=150,
        n_features=6,
        n_informative=4,
        weights=[0.8, 0.2],
        random_state=42,
    )
    registry = FraudDetectionModels()
    with pytest.raises(ValueError):
        registry.train_all_models(x, y)
    registry.initialize_models()
    # Small smoke test; full notebook execution uses the default 100 trees.
    for model in registry.models.values():
        if "n_estimators" in model.get_params():
            model.set_params(n_estimators=5, n_jobs=1)
    results = registry.train_all_models(x, y)
    assert len(results) == 4
    for name, result in results.items():
        report, matrix, _, scores = ModelEvaluator().evaluate_model(
            result["model"], x, y, name
        )
        assert result["training_time"] >= 0
        assert matrix.sum() == len(y)
        assert 0 <= report["ROC-AUC"] <= 1
        assert np.isfinite(scores).all()
