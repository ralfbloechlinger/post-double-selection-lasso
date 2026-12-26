#!/usr/bin/env python
import numpy as np
import pandas as pd

from pdslasso.partial_out import (
    build_fixed_effects,
    build_fixed_effects_with_labels,
    partial_out,
)


def _make_fe_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "d": [0, 1, 0, 1, 0, 1],
            "x0": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            "x1": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            "fe": pd.Categorical([0, 0, 1, 1, 2, 2]),
        }
    )


def test_partial_out_series_matches_group_mean() -> None:
    df = _make_fe_data()
    fe_matrix = build_fixed_effects(df, ["fe"])
    y_resid = partial_out(df["y"], fe_matrix)
    group_mean = df.groupby("fe", observed=False)["y"].transform("mean")
    expected = df["y"] - group_mean
    assert np.allclose(y_resid.to_numpy(), expected.to_numpy())


def test_partial_out_dataframe_matches_group_mean() -> None:
    df = _make_fe_data()
    fe_matrix = build_fixed_effects(df, ["fe"])
    values = df[["x0", "x1"]]
    x_resid = partial_out(values, fe_matrix)
    group_means = df.groupby("fe", observed=False)[["x0", "x1"]].transform("mean")
    expected = values - group_means
    assert np.allclose(x_resid.to_numpy(), expected.to_numpy())


def test_partial_out_without_controls_centers_series() -> None:
    df = _make_fe_data()
    y_resid = partial_out(df["y"], None)
    expected = df["y"] - df["y"].mean()
    assert isinstance(y_resid, pd.Series)
    assert y_resid.index.equals(df.index)
    assert y_resid.name == "y"
    assert np.allclose(y_resid.to_numpy(), expected.to_numpy())


def test_partial_out_without_controls_centers_matrix_inputs() -> None:
    df = _make_fe_data()
    values = df[["x0", "x1"]]

    frame_resid = partial_out(values, None)
    array_resid = partial_out(values.to_numpy(), None)
    vector_resid = partial_out(values["x0"].to_numpy(), None)
    expected = values - values.mean()

    assert isinstance(frame_resid, pd.DataFrame)
    assert frame_resid.index.equals(values.index)
    assert frame_resid.columns.equals(values.columns)
    assert np.allclose(frame_resid.to_numpy(), expected.to_numpy())
    assert isinstance(array_resid, np.ndarray)
    assert array_resid.shape == values.shape
    assert np.allclose(array_resid, expected.to_numpy())
    assert isinstance(vector_resid, np.ndarray)
    assert vector_resid.shape == (len(values),)
    assert np.allclose(vector_resid, expected["x0"].to_numpy())


def test_fixed_effects_are_numeric() -> None:
    df = _make_fe_data()
    fe_matrix = build_fixed_effects(df, ["fe"])
    assert fe_matrix is not None
    assert all(dtype.kind in ("i", "u", "f") for dtype in fe_matrix.dtypes)


def test_partial_out_zeroes_absorbed_columns_across_scales() -> None:
    df = _make_fe_data()
    fe_matrix = build_fixed_effects(df, ["fe"])
    absorbed = pd.DataFrame(
        {
            "const_col": np.full(len(df), 1e8),
            "fe_col": df["fe"].astype(float) * 1e8,
        }
    )
    resid = partial_out(absorbed, fe_matrix)
    assert isinstance(resid, pd.DataFrame)
    assert np.array_equal(resid.to_numpy(), np.zeros_like(resid.to_numpy()))


def test_partial_out_preserves_variation_under_large_constant_offset() -> None:
    rng = np.random.default_rng(7)
    n = 512
    fe = pd.Categorical(np.tile(["a", "b", "c", "d"], n // 4))
    df = pd.DataFrame({"fe": fe})
    fe_matrix = build_fixed_effects(df, ["fe"])

    y_base = pd.Series(rng.normal(scale=1.5, size=n), name="y")
    y_offset = y_base + 1e12

    resid_no_fe_base = partial_out(y_base, None)
    resid_no_fe_off = partial_out(y_offset, None)
    np.testing.assert_allclose(resid_no_fe_off, resid_no_fe_base, atol=1e-3, rtol=1e-3)

    resid_fe_base = partial_out(y_base, fe_matrix)
    resid_fe_off = partial_out(y_offset, fe_matrix)
    np.testing.assert_allclose(resid_fe_off, resid_fe_base, atol=1e-3, rtol=1e-3)


def test_partial_out_is_scale_invariant_to_nuisance_controls() -> None:
    rng = np.random.default_rng(123)
    n = 80
    z = rng.normal(size=n)
    y = pd.Series(2.5 * z + rng.normal(size=n), name="y")

    resid_unit = partial_out(y, pd.DataFrame({"z": z}))
    resid_huge = partial_out(y, pd.DataFrame({"z": z * 1e10}))
    resid_tiny = partial_out(y, pd.DataFrame({"z": z * 1e-10}))

    np.testing.assert_allclose(resid_huge, resid_unit, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(resid_tiny, resid_unit, atol=1e-12, rtol=1e-12)


def test_build_fixed_effects_avoids_name_collisions() -> None:
    df = pd.DataFrame(
        {
            "a": ["0", "b_1", "0", "b_1"],
            "a_b": ["0", "0", "1", "1"],
        }
    )
    fe_matrix, fe_labels = build_fixed_effects_with_labels(
        df,
        ["a", "a_b"],
        reserved_names={"a_b_1"},
    )
    assert fe_matrix is not None
    assert fe_labels == [("a", 1), ("a_b", 1)]
    assert fe_matrix.columns.is_unique
    assert "a_b_1" not in fe_matrix.columns


def main() -> None:
    tests = [
        test_partial_out_series_matches_group_mean,
        test_partial_out_dataframe_matches_group_mean,
        test_partial_out_without_controls_centers_series,
        test_partial_out_without_controls_centers_matrix_inputs,
        test_fixed_effects_are_numeric,
    ]
    for test in tests:
        test()
        print("OK:", test.__name__)


if __name__ == "__main__":
    main()
