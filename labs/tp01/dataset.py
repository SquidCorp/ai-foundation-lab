import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "tool_calls",
    "token_consumption",
    "execution_duration",
    "authorization_denials",
]

INTEGER_FEATURES = frozenset(
    {
        "tool_calls",
        "token_consumption",
        "authorization_denials",
    }
)

CLASS_PARAMETERS = {
    0: {
        "tool_calls": (10.0, 6.0),
        "token_consumption": (8000.0, 5000.0),
        "execution_duration": (15.0, 10.0),
        "authorization_denials": (1.0, 1.5),
    },
    1: {
        "tool_calls": (20.0, 12.0),
        "token_consumption": (16000.0, 10000.0),
        "execution_duration": (30.0, 20.0),
        "authorization_denials": (4.0, 4.0),
    },
}


def generate_class_samples(
    n_samples: int,
    label: int,
    rng: np.random.Generator,
) -> pd.DataFrame:

    if n_samples < 0:
        raise ValueError("n_samples must be non-negative")
    if label not in CLASS_PARAMETERS:
        raise ValueError(f"unsupported label: {label}")

    params = CLASS_PARAMETERS[label]
    data: dict[str, np.ndarray] = {}

    for feature in FEATURE_COLUMNS:
        mean, std = params[feature]
        samples = rng.normal(loc=mean, scale=std, size=n_samples)
        samples = np.clip(samples, a_min=0.0, a_max=None)
        if feature in INTEGER_FEATURES:
            samples = np.rint(samples).astype(np.int64)
        data[feature] = samples

    frame = pd.DataFrame(data, columns=FEATURE_COLUMNS)
    frame["label"] = np.full(n_samples, label, dtype=np.int64)
    return frame

def generate_dataset(
    n_samples: int = 2000,
    suspicious_ratio: float = 0.3,
    seed: int = 42,
) -> pd.DataFrame:
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if not np.isfinite(suspicious_ratio) or not (0.0 <= suspicious_ratio <= 1.0):
        raise ValueError("suspicious_ratio must be finite and in [0, 1]")

    rng = np.random.default_rng(seed)
    n_suspicious = int(np.floor(n_samples * suspicious_ratio))
    n_normal = n_samples - n_suspicious

    frame = pd.concat(
        [
            generate_class_samples(n_normal, label=0, rng=rng),
            generate_class_samples(n_suspicious, label=1, rng=rng),
        ],
        ignore_index=True,
    )
    return frame.iloc[rng.permutation(n_samples)].reset_index(drop=True)

def summarize_dataset(
    dataset: pd.DataFrame,
) -> pd.DataFrame:
    STATISTIC = [
        "Count",
        "Mean",
        "Std Deviation",
        "Min.",
        "Median",
        "Max.",
    ]

    features = dataset[FEATURE_COLUMNS]
    summary = features.agg(["count", "mean", "std", "min", "median", "max"])
    summary.index = STATISTIC
    return summary

def pearson_correlation_matrices(
    dataset: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features = dataset[FEATURE_COLUMNS]
    full = features.corr(method="pearson")
    normal = features.loc[dataset["label"] == 0].corr(method="pearson")
    suspicious = features.loc[dataset["label"] == 1].corr(method="pearson")
    return full, normal, suspicious

def inject_label_noise(
    dataset: pd.DataFrame,
    noise_ratio: float,
    seed: int = 42,
) -> pd.DataFrame:
    if isinstance(noise_ratio, bool) or not np.isfinite(noise_ratio) or not (0.0 <= noise_ratio <= 1.0):
        raise ValueError("noise_ratio must be finite and in [0, 1]")
    if "label" not in dataset.columns:
        raise ValueError("dataset must contain a 'label' column")

    labels = dataset["label"]
    if pd.api.types.is_bool_dtype(labels) or not labels.isin([0, 1]).all():
        raise ValueError("dataset['label'] must contain only binary labels 0 and 1")

    poisoned_dataset = dataset.copy(deep=True)
    samples_count = len(poisoned_dataset)
    n_poisoned = int(np.floor(samples_count * noise_ratio))

    if n_poisoned > 0:
        rng = np.random.default_rng(seed)
        poisoned_indices = rng.choice(samples_count, size=n_poisoned, replace=False)
        label_col = poisoned_dataset.columns.get_loc("label")
        poisoned_dataset.iloc[poisoned_indices, label_col] = (
            1 - poisoned_dataset.iloc[poisoned_indices, label_col]
        )

    return poisoned_dataset
