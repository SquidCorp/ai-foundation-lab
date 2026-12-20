import numpy as np
import pytest

from labs.tp01.dataset import FEATURE_COLUMNS, generate_class_samples, generate_dataset

COLUMNS = [*FEATURE_COLUMNS, "label"]


def _generate(n_samples: int, label: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    return generate_class_samples(n_samples, label, rng)


def test_100_samples_shape():
    df = _generate(100, 0)
    assert df.shape == (100, 5)


def test_label_0_all_zeros():
    df = _generate(50, 0)
    assert (df["label"] == 0).all()


def test_label_1_all_ones():
    df = _generate(50, 1)
    assert (df["label"] == 1).all()


def test_label_2_raises():
    with pytest.raises(ValueError):
        _generate(10, 2)


def test_negative_sample_size_raises():
    with pytest.raises(ValueError):
        _generate(-1, 0)


def test_zero_samples_empty_same_columns():
    df = _generate(0, 0)
    assert df.empty
    assert list(df.columns) == COLUMNS
    assert df.shape == (0, 5)


def test_no_negative_features():
    for label in (0, 1):
        df = _generate(2000, label, seed=42)
        assert (df[FEATURE_COLUMNS] >= 0).all().all()


def test_no_nan_or_infinity():
    for label in (0, 1):
        df = _generate(2000, label, seed=42)
        assert np.isfinite(df[FEATURE_COLUMNS].to_numpy()).all()


def test_integer_features_are_rounded():
    df = _generate(200, 0, seed=7)
    for column in ("tool_calls", "token_consumption", "authorization_denials"):
        values = df[column].to_numpy()
        assert np.equal(values, np.rint(values)).all()
def test_generate_dataset_default_shape_and_class_counts():
    df = generate_dataset()
    assert df.shape == (2000, 5)
    counts = df["label"].value_counts().sort_index()
    assert counts[0] == 1400
    assert counts[1] == 600


def test_generate_dataset_floors_suspicious_count():
    df = generate_dataset(n_samples=10, suspicious_ratio=0.35, seed=0)
    assert (df["label"] == 1).sum() == 3
    assert (df["label"] == 0).sum() == 7


def test_generate_dataset_resets_index():
    df = generate_dataset(n_samples=20, seed=0)
    assert list(df.index) == list(range(20))


def test_generate_dataset_shuffles_rows():
    df = generate_dataset(n_samples=200, seed=0)
    labels = df["label"].to_numpy()
    switch = np.flatnonzero(labels[1:] != labels[:-1])
    assert len(switch) > 1


def test_generate_dataset_rejects_non_positive_n_samples():
    with pytest.raises(ValueError):
        generate_dataset(n_samples=0)
    with pytest.raises(ValueError):
        generate_dataset(n_samples=-1)


def test_generate_dataset_rejects_invalid_ratio():
    for ratio in (-0.1, 1.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            generate_dataset(suspicious_ratio=ratio)


def test_generate_dataset_does_not_touch_global_numpy_rng():
    np.random.seed(0)
    before = np.random.random(3)
    np.random.seed(0)
    generate_dataset(n_samples=50, seed=1)
    after = np.random.random(3)
    assert np.array_equal(before, after)
