"""Load and validate binary credit-card transaction data."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


class DataLoader:
    """Read a numeric CSV with Class (0=normal, 1=fraud) as target."""

    def __init__(self, filepath):
        self.filepath = Path(filepath)
        self.data = None

    def load_data(self):
        """Reject incomplete or invalid data before preprocessing."""
        data = pd.read_csv(self.filepath)
        if "Class" not in data.columns or data.shape[1] < 2:
            raise ValueError("CSV must contain features and a 'Class' target column.")
        if data.empty or not all(pd.api.types.is_numeric_dtype(t) for t in data.dtypes):
            raise ValueError("CSV must contain non-empty, numeric data.")
        if not np.isfinite(data.to_numpy()).all():
            raise ValueError("CSV contains missing or infinite values.")
        if set(data["Class"].unique()) != {0, 1}:
            raise ValueError("Class must contain both labels: 0 and 1.")
        self.data = data
        return self.data

    def _require_data(self):
        if self.data is None:
            raise ValueError("Call load_data() first.")

    def get_basic_info(self):
        """Return dimensions, types, missing values and class counts."""
        self._require_data()
        return {
            "shape": self.data.shape,
            "columns": self.data.columns.tolist(),
            "dtypes": self.data.dtypes.to_dict(),
            "missing_values": self.data.isna().sum().to_dict(),
            "fraud_count": self.data["Class"].value_counts().to_dict(),
        }

    def split_data(self, test_size=0.2, random_state=42):
        """Keep class proportions in a reproducible train/test split."""
        self._require_data()
        x = self.data.drop(columns="Class")
        y = self.data["Class"]
        return train_test_split(
            x, y, test_size=test_size, random_state=random_state, stratify=y
        )
