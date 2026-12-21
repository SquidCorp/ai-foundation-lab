import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from labs.tp01.dataset import FEATURE_COLUMNS


def split_dataset(
    dataset: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if "label" not in dataset.columns:
        raise ValueError("dataset must contain a 'label' column")
    if dataset.empty:
        raise ValueError("dataset must not be empty")

    labels = dataset["label"]
    if labels.isna().any():
        raise ValueError("dataset['label'] must not contain missing values")
    if pd.api.types.is_bool_dtype(labels) or not labels.isin([0, 1]).all():
        raise ValueError("dataset['label'] must contain only binary labels 0 and 1")

    class_counts = labels.value_counts()
    if len(class_counts) < 2 or (class_counts < 3).any():
        raise ValueError(
            "each class must be present with at least 3 samples for stratified 70/15/15 splitting"
        )

    train_df, temp_df = train_test_split(
        dataset,
        test_size=0.30,
        stratify=labels,
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=seed,
    )

    return train_df.copy(deep=True), val_df.copy(deep=True), test_df.copy(deep=True)


class Standardizer:
    def __init__(self):
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    @staticmethod
    def _validate_features(X: pd.DataFrame) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")

        if list(X.columns) != FEATURE_COLUMNS:
            raise ValueError(
                f"X must have exact columns {FEATURE_COLUMNS} in order, got {list(X.columns)}"
            )

        if X.empty:
            raise ValueError("X must not be empty")

        for col in FEATURE_COLUMNS:
            dtype = X[col].dtype
            if pd.api.types.is_bool_dtype(dtype) or not pd.api.types.is_numeric_dtype(dtype):
                raise ValueError(f"Column '{col}' must be numeric, got {dtype}")

        values = X.to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(values).all():
            raise ValueError("X must not contain NaN or infinite values")

        return values

    def fit(
        self,
        X: pd.DataFrame,
    ) -> "Standardizer":
        values = self._validate_features(X)
        mean = np.mean(values, axis=0)
        std = np.std(values, axis=0, ddof=0)
        scale = np.where(std == 0.0, 1.0, std)

        self.mean_ = mean
        self.std_ = std
        self.scale_ = scale
        return self

    def transform(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Standardizer must be fitted before calling transform()")

        values = self._validate_features(X)
        transformed = (values - self.mean_) / self.scale_
        return np.asarray(transformed, dtype=np.float64)

    def fit_transform(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:
        return self.fit(X).transform(X)


def to_tensors(
    dataset: pd.DataFrame,
    scaler: Standardizer,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("dataset must be a pandas DataFrame")
    if not isinstance(scaler, Standardizer):
        raise TypeError("scaler must be a Standardizer")
    if "label" not in dataset.columns:
        raise ValueError("dataset must contain a 'label' column")
    if dataset.empty:
        raise ValueError("dataset must not be empty")

    features = dataset.drop(columns=["label"])
    scaled_features = scaler.transform(features)

    labels = dataset["label"]
    if labels.isna().any():
        raise ValueError("dataset['label'] must not contain missing values")
    if pd.api.types.is_bool_dtype(labels) or not pd.api.types.is_numeric_dtype(labels):
        raise ValueError("dataset['label'] must contain numeric binary labels 0 and 1")

    label_values = labels.to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(label_values).all():
        raise ValueError("dataset['label'] must not contain NaN or infinite values")
    if not np.isin(label_values, [0.0, 1.0]).all():
        raise ValueError("dataset['label'] must contain only binary labels 0 and 1")

    X_tensor = torch.tensor(scaled_features, dtype=torch.float32, device="cpu")
    if not torch.isfinite(X_tensor).all():
        raise ValueError("transformed features must not contain NaN or infinite values")

    y_tensor = torch.tensor(label_values, dtype=torch.float32, device="cpu").reshape(-1, 1)
    return X_tensor, y_tensor
