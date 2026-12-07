"""Training-only scaling and resampling."""

from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.preprocessing import StandardScaler


class Preprocessing:
    """Fit preprocessing on training data; leave the test distribution intact."""

    def __init__(self, random_state=42):
        self.scaler = StandardScaler()
        self.random_state = random_state

    def scale_features(self, x_train, x_test, columns_to_scale=None):
        """Scale Amount/Time by default using training statistics only.

        Pass an empty sequence to leave all columns unchanged.
        Inputs are copied, so the original dataframes are not modified.
        """
        columns = (
            ["Amount", "Time"] if columns_to_scale is None else list(columns_to_scale)
        )
        train, test = x_train.copy(), x_test.copy()
        if columns:
            train[columns] = self.scaler.fit_transform(x_train[columns])
            test[columns] = self.scaler.transform(x_test[columns])
        return train, test

    def handle_imbalance(self, x_train, y_train, method="smote"):
        """Resample training data only (SMOTE needs >=6 minority samples)."""
        samplers = {
            "smote": SMOTE,
            "undersample": RandomUnderSampler,
            "smotetomek": SMOTETomek,
        }
        if method not in samplers:
            raise ValueError(
                f"Unknown method {method!r}. Choose from {list(samplers)}."
            )
        return samplers[method](random_state=self.random_state).fit_resample(
            x_train, y_train
        )
