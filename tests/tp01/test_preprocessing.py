import numpy as np
import pandas as pd
import pytest
import torch

from labs.tp01.dataset import FEATURE_COLUMNS, generate_dataset
from labs.tp01.preprocessing import Standardizer, split_dataset, to_tensors


def test_split_dataset_sizes_and_stratification():
    df = generate_dataset(n_samples=2000, suspicious_ratio=0.3, seed=42)
    train, val, test = split_dataset(df, seed=42)

    assert len(train) == 1400
    assert len(val) == 300
    assert len(test) == 300

    assert int((train["label"] == 1).sum()) == 420
    assert int((val["label"] == 1).sum()) == 90
    assert int((test["label"] == 1).sum()) == 90


def test_split_dataset_indices_disjoint_complete_and_preserved():
    df = generate_dataset(n_samples=100, suspicious_ratio=0.3, seed=0)
    custom_index = [f"row-{i}" for i in range(len(df))]
    df.index = custom_index

    train, val, test = split_dataset(df, seed=7)

    idx_train = set(train.index)
    idx_val = set(val.index)
    idx_test = set(test.index)

    assert idx_train.isdisjoint(idx_val)
    assert idx_train.isdisjoint(idx_test)
    assert idx_val.isdisjoint(idx_test)
    assert (idx_train | idx_val | idx_test) == set(custom_index)

    pd.testing.assert_frame_equal(train, df.loc[train.index])
    pd.testing.assert_frame_equal(val, df.loc[val.index])
    pd.testing.assert_frame_equal(test, df.loc[test.index])


def test_split_dataset_reproducible_for_same_seed():
    df = generate_dataset(n_samples=200, suspicious_ratio=0.3, seed=1)
    train_a, val_a, test_a = split_dataset(df, seed=123)
    train_b, val_b, test_b = split_dataset(df, seed=123)

    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(val_a, val_b)
    pd.testing.assert_frame_equal(test_a, test_b)


def test_split_dataset_does_not_mutate_original():
    df = generate_dataset(n_samples=100, suspicious_ratio=0.3, seed=2)
    snapshot = df.copy(deep=True)

    train, val, test = split_dataset(df, seed=42)
    pd.testing.assert_frame_equal(df, snapshot)

    train.iloc[0, 0] = -999
    val.iloc[0, 0] = -999
    test.iloc[0, 0] = -999
    pd.testing.assert_frame_equal(df, snapshot)


def test_split_dataset_rejects_missing_label_column():
    df = generate_dataset(n_samples=20, seed=0).drop(columns=["label"])
    with pytest.raises(ValueError):
        split_dataset(df)


def test_split_dataset_rejects_empty_dataset():
    df = generate_dataset(n_samples=20, seed=0).iloc[0:0]
    with pytest.raises(ValueError):
        split_dataset(df)


def test_split_dataset_rejects_nan_labels():
    df = generate_dataset(n_samples=20, seed=0)
    df.loc[0, "label"] = np.nan
    with pytest.raises(ValueError):
        split_dataset(df)


def test_split_dataset_rejects_single_class_or_underrepresented_classes():
    df_single_class = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "label": [0, 0, 0, 0]})
    with pytest.raises(ValueError):
        split_dataset(df_single_class)

    df_too_few_in_class = pd.DataFrame(
        {"x": list(range(10)), "label": [0] * 8 + [1] * 2}
    )
    with pytest.raises(ValueError):
        split_dataset(df_too_few_in_class)

    df_four_in_class = pd.DataFrame(
        {"x": list(range(14)), "label": [0] * 10 + [1] * 4}
    )
    with pytest.raises(ValueError):
        split_dataset(df_four_in_class)


def _make_valid_features(n_samples: int = 20, seed: int = 0) -> pd.DataFrame:
    return generate_dataset(n_samples=n_samples, seed=seed)[FEATURE_COLUMNS]


def test_standardizer_fit_transform_zero_mean_unit_variance():
    X_train = _make_valid_features(n_samples=100, seed=42)
    scaler = Standardizer()

    returned = scaler.fit(X_train)
    assert returned is scaler

    X_scaled = scaler.transform(X_train)
    assert isinstance(X_scaled, np.ndarray)
    assert X_scaled.dtype == np.float64
    assert X_scaled.shape == (100, 4)

    np.testing.assert_allclose(X_scaled.mean(axis=0), np.zeros(4), atol=1e-12)
    np.testing.assert_allclose(X_scaled.std(axis=0, ddof=0), np.ones(4), atol=1e-12)


def test_standardizer_transform_uses_fitted_params_and_does_not_mutate():
    X_train = pd.DataFrame(
        {
            "tool_calls": [1, 2, 3, 4],
            "token_consumption": [10.0, 20.0, 30.0, 40.0],
            "execution_duration": [2.0, 4.0, 6.0, 8.0],
            "authorization_denials": [0, 1, 2, 3],
        }
    )
    X_val = pd.DataFrame(
        {
            "tool_calls": [5, 6],
            "token_consumption": [50.0, 60.0],
            "execution_duration": [10.0, 12.0],
            "authorization_denials": [4, 5],
        }
    )
    val_snapshot = X_val.copy(deep=True)

    scaler = Standardizer().fit(X_train)
    expected_mean = X_train.to_numpy(dtype=np.float64).mean(axis=0)
    expected_std = X_train.to_numpy(dtype=np.float64).std(axis=0, ddof=0)
    expected_val = (X_val.to_numpy(dtype=np.float64) - expected_mean) / expected_std

    result = scaler.transform(X_val)
    np.testing.assert_allclose(result, expected_val, atol=1e-12)
    pd.testing.assert_frame_equal(X_val, val_snapshot)


def test_standardizer_fit_transform_matches_fit_then_transform():
    X = _make_valid_features(n_samples=30, seed=7)
    s1 = Standardizer()
    s2 = Standardizer()

    res1 = s1.fit_transform(X)
    res2 = s2.fit(X).transform(X)

    assert res1.dtype == np.float64
    np.testing.assert_allclose(res1, res2, atol=1e-15)


def test_standardizer_rejects_transform_before_fit():
    X = _make_valid_features(n_samples=10, seed=0)
    scaler = Standardizer()
    with pytest.raises(RuntimeError):
        scaler.transform(X)


def test_standardizer_zero_variance_feature_uses_scale_one():
    X_train = pd.DataFrame(
        {
            "tool_calls": [1, 2, 3, 4, 5],
            "token_consumption": [10.0, 20.0, 30.0, 40.0, 50.0],
            "execution_duration": [5.0, 5.0, 5.0, 5.0, 5.0],
            "authorization_denials": [0, 0, 0, 0, 0],
        }
    )
    scaler = Standardizer()
    X_train_scaled = scaler.fit_transform(X_train)

    assert np.isfinite(X_train_scaled).all()
    np.testing.assert_allclose(X_train_scaled[:, 2], np.zeros(5), atol=1e-12)
    np.testing.assert_allclose(X_train_scaled[:, 3], np.zeros(5), atol=1e-12)

    X_test = pd.DataFrame(
        {
            "tool_calls": [3],
            "token_consumption": [30.0],
            "execution_duration": [7.0],
            "authorization_denials": [2],
        }
    )
    X_test_scaled = scaler.transform(X_test)
    np.testing.assert_allclose(X_test_scaled[0, 2], 2.0, atol=1e-12)
    np.testing.assert_allclose(X_test_scaled[0, 3], 2.0, atol=1e-12)


@pytest.mark.parametrize(
    "bad_df",
    [
        # Missing column
        pd.DataFrame(
            {
                "tool_calls": [1, 2],
                "token_consumption": [10.0, 20.0],
                "execution_duration": [1.0, 2.0],
            }
        ),
        # Extra column (e.g. label)
        pd.DataFrame(
            {
                "tool_calls": [1, 2],
                "token_consumption": [10.0, 20.0],
                "execution_duration": [1.0, 2.0],
                "authorization_denials": [0, 1],
                "label": [0, 1],
            }
        ),
        # Wrong column order
        pd.DataFrame(
            {
                "token_consumption": [10.0, 20.0],
                "tool_calls": [1, 2],
                "execution_duration": [1.0, 2.0],
                "authorization_denials": [0, 1],
            }
        ),
        # Non-numeric string column
        pd.DataFrame(
            {
                "tool_calls": ["1", "2"],
                "token_consumption": [10.0, 20.0],
                "execution_duration": [1.0, 2.0],
                "authorization_denials": [0, 1],
            }
        ),
        # Boolean column
        pd.DataFrame(
            {
                "tool_calls": [True, False],
                "token_consumption": [10.0, 20.0],
                "execution_duration": [1.0, 2.0],
                "authorization_denials": [0, 1],
            }
        ),
        # NaN value
        pd.DataFrame(
            {
                "tool_calls": [1.0, np.nan],
                "token_consumption": [10.0, 20.0],
                "execution_duration": [1.0, 2.0],
                "authorization_denials": [0, 1],
            }
        ),
        # Infinite value
        pd.DataFrame(
            {
                "tool_calls": [1.0, np.inf],
                "token_consumption": [10.0, 20.0],
                "execution_duration": [1.0, 2.0],
                "authorization_denials": [0, 1],
            }
        ),
        # Empty DataFrame
        pd.DataFrame(columns=FEATURE_COLUMNS, dtype=float),
    ],
)
def test_standardizer_rejects_invalid_inputs(bad_df):
    scaler = Standardizer()
    with pytest.raises(ValueError):
        scaler.fit(bad_df)

    valid_df = _make_valid_features(n_samples=10, seed=0)
    scaler.fit(valid_df)
    with pytest.raises(ValueError):
        scaler.transform(bad_df)


def test_to_tensors_shapes_dtypes_device_and_values():
    df = generate_dataset(n_samples=2000, suspicious_ratio=0.3, seed=42)
    train_df, val_df, test_df = split_dataset(df, seed=42)

    scaler = Standardizer().fit(train_df[FEATURE_COLUMNS])

    X_train, y_train = to_tensors(train_df, scaler)
    X_val, y_val = to_tensors(val_df, scaler)
    X_test, y_test = to_tensors(test_df, scaler)

    for X_t, y_t, expected_rows, src_df in [
        (X_train, y_train, 1400, train_df),
        (X_val, y_val, 300, val_df),
        (X_test, y_test, 300, test_df),
    ]:
        assert isinstance(X_t, torch.Tensor)
        assert isinstance(y_t, torch.Tensor)
        assert X_t.shape == (expected_rows, 4)
        assert y_t.shape == (expected_rows, 1)
        assert X_t.dtype == torch.float32
        assert y_t.dtype == torch.float32
        assert X_t.device == torch.device("cpu")
        assert y_t.device == torch.device("cpu")
        assert torch.isfinite(X_t).all()
        assert torch.isfinite(y_t).all()

        # Labels preserved in exact order and strictly 0 or 1
        expected_labels = torch.tensor(
            src_df["label"].to_numpy(dtype=np.float32), dtype=torch.float32
        ).reshape(-1, 1)
        assert torch.equal(y_t, expected_labels)
        assert torch.isin(y_t, torch.tensor([0.0, 1.0])).all()

        # Features match scaler.transform without refitting
        expected_x = torch.tensor(
            scaler.transform(src_df[FEATURE_COLUMNS]), dtype=torch.float32
        )
        assert torch.equal(X_t, expected_x)


def test_to_tensors_does_not_call_fit_and_rejects_unfitted_scaler(monkeypatch):
    df = generate_dataset(n_samples=20, seed=0)
    unfitted = Standardizer()
    with pytest.raises(RuntimeError):
        to_tensors(df, unfitted)

    fitted = Standardizer().fit(df[FEATURE_COLUMNS])

    def _forbid_fit(*args, **kwargs):
        raise AssertionError("fit() must not be called inside to_tensors()")

    monkeypatch.setattr(fitted, "fit", _forbid_fit)
    X_t, y_t = to_tensors(df, fitted)
    assert X_t.shape == (20, 4)
    assert y_t.shape == (20, 1)


@pytest.mark.parametrize(
    "bad_dataset",
    [
        # Missing label column
        generate_dataset(n_samples=10, seed=0).drop(columns=["label"]),
        # Empty dataset
        generate_dataset(n_samples=10, seed=0).iloc[0:0],
        # Extra feature column
        generate_dataset(n_samples=10, seed=0).assign(extra=1.0),
        # Non-binary label
        generate_dataset(n_samples=10, seed=0).assign(label=2),
        # NaN label
        generate_dataset(n_samples=10, seed=0).assign(label=np.nan),
        # Boolean label
        generate_dataset(n_samples=10, seed=0).assign(label=True),
        # NaN feature
        generate_dataset(n_samples=10, seed=0).assign(tool_calls=np.nan),
        # Infinite feature
        generate_dataset(n_samples=10, seed=0).assign(execution_duration=np.inf),
    ],
)
def test_to_tensors_rejects_invalid_datasets(bad_dataset):
    train_df = generate_dataset(n_samples=20, seed=0)
    scaler = Standardizer().fit(train_df[FEATURE_COLUMNS])
    with pytest.raises(ValueError):
        to_tensors(bad_dataset, scaler)
