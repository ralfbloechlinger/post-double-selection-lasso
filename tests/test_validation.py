#!/usr/bin/env python
"""Tests for input validation, edge cases, and degenerate data handling."""

import re

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from pdslasso import PDSLasso
from pdslasso.inference import fit_final_ols


def assert_raises(exc_type, func, *args, match=None, **kwargs):
    """Helper to assert that a function raises an exception."""
    try:
        func(*args, **kwargs)
        raise AssertionError(
            f"Expected {exc_type.__name__} but no exception was raised"
        )
    except exc_type as e:
        if match is not None and not re.search(match, str(e)):
            raise AssertionError(
                f"Exception message '{e}' does not match pattern '{match}'"
            ) from e
        return True
    except Exception as e:
        raise AssertionError(
            f"Expected {exc_type.__name__} but got {type(e).__name__}: {e}"
        ) from e


# =============================================================================
# Input Validation Tests - ValueError cases
# =============================================================================


def test_y_in_always_include_raises():
    """Passing outcome variable in control_always_include should raise ValueError."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "d": [0, 1, 0, 1],
            "x0": [1.0, 2.0, 3.0, 4.0],
        }
    )
    assert_raises(
        ValueError,
        PDSLasso,
        data=df,
        y="y",
        d="d",
        control_cols=["x0"],
        control_always_include=["y"],
        match="control_always_include cannot contain the outcome",
    )


def test_d_in_always_include_raises():
    """Passing treatment variable in control_always_include should raise ValueError."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "d": [0, 1, 0, 1],
            "x0": [1.0, 2.0, 3.0, 4.0],
        }
    )
    assert_raises(
        ValueError,
        PDSLasso,
        data=df,
        y="y",
        d="d",
        control_cols=["x0"],
        control_always_include=["d"],
        match="control_always_include cannot contain the outcome or treatment",
    )


def test_fe_col_is_y_raises():
    """Setting fixed_effect_col to outcome variable should raise ValueError."""
    df = pd.DataFrame(
        {
            "y": pd.Categorical([0, 0, 1, 1]),
            "d": [0, 1, 0, 1],
            "x0": [1.0, 2.0, 3.0, 4.0],
        }
    )
    assert_raises(
        ValueError,
        PDSLasso,
        data=df,
        y="y",
        d="d",
        control_cols=["x0"],
        fixed_effect_col="y",
        match="fixed_effect_col cannot be the outcome or treatment",
    )


def test_fe_col_is_d_raises():
    """Setting fixed_effect_col to treatment variable should raise ValueError."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "d": pd.Categorical([0, 1, 0, 1]),
            "x0": [1.0, 2.0, 3.0, 4.0],
        }
    )
    assert_raises(
        ValueError,
        PDSLasso,
        data=df,
        y="y",
        d="d",
        control_cols=["x0"],
        fixed_effect_col="d",
        match="fixed_effect_col cannot be the outcome or treatment",
    )


def test_fe_col_in_always_include_raises():
    """Putting fixed_effect_col in control_always_include should raise ValueError."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "d": [0, 1, 0, 1],
            "x0": [1.0, 2.0, 3.0, 4.0],
            "fe": pd.Categorical([0, 0, 1, 1]),
        }
    )
    assert_raises(
        ValueError,
        PDSLasso,
        data=df,
        y="y",
        d="d",
        control_cols=["x0"],
        control_always_include=["fe"],
        fixed_effect_col="fe",
        match="fixed_effect_col should not be included in control_always_include",
    )


def test_fe_col_in_control_cols_raises():
    """Putting fixed_effect_col in control_cols should raise ValueError."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "d": [0, 1, 0, 1],
            "x0": [1.0, 2.0, 3.0, 4.0],
            "fe": pd.Categorical([0, 0, 1, 1]),
        }
    )
    assert_raises(
        ValueError,
        PDSLasso,
        data=df,
        y="y",
        d="d",
        control_cols=["x0", "fe"],
        fixed_effect_col="fe",
        match="fixed_effect_col should not be listed in control_cols",
    )


def test_outcome_and_treatment_must_be_distinct():
    """The same column cannot serve as both outcome and treatment."""
    df = pd.DataFrame({"value": [0.0, 1.0, 2.0, 3.0]})
    assert_raises(
        ValueError,
        PDSLasso,
        data=df,
        y="value",
        d="value",
        control_cols=None,
        match="Outcome and treatment columns must be distinct",
    )


def test_outcome_in_candidate_controls_raises():
    """Outcome leakage into the selection and final designs is rejected."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "dose": [0.0, 1.0, 0.0, 1.0],
            "x0": [1.0, 2.0, 3.0, 4.0],
        }
    )
    assert_raises(
        ValueError,
        PDSLasso,
        data=df,
        y="y",
        d="dose",
        control_cols=["x0", "y"],
        match="control_cols cannot contain outcome column 'y'",
    )


def test_treatment_in_candidate_controls_raises():
    """Treatment cannot enter either side of its own selection equation."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "dose": [0.0, 1.0, 0.0, 1.0],
            "x0": [1.0, 2.0, 3.0, 4.0],
        }
    )
    assert_raises(
        ValueError,
        PDSLasso,
        data=df,
        y="y",
        d="dose",
        control_cols=["dose", "x0"],
        match="control_cols cannot contain treatment column 'dose'",
    )


# =============================================================================
# Input Validation Tests - KeyError cases
# =============================================================================


def test_missing_y_column_raises():
    """Missing outcome column should raise KeyError on prep_data or fit."""
    df = pd.DataFrame(
        {
            "outcome": [1.0, 2.0, 3.0, 4.0],
            "d": [0, 1, 0, 1],
            "x0": [1.0, 2.0, 3.0, 4.0],
        }
    )
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"])
    assert_raises(KeyError, model.fit)


def test_missing_d_column_raises():
    """Missing treatment column should raise KeyError on prep_data or fit."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "treatment": [0, 1, 0, 1],
            "x0": [1.0, 2.0, 3.0, 4.0],
        }
    )
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"])
    assert_raises(KeyError, model.fit)


def test_missing_control_column_raises():
    """Missing control column should raise KeyError on fit."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "d": [0, 1, 0, 1],
            "x0": [1.0, 2.0, 3.0, 4.0],
        }
    )
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0", "x1"])
    assert_raises(KeyError, model.fit)


def test_missing_always_include_column_raises():
    """Missing always-include column should raise KeyError on fit."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "d": [0, 1, 0, 1],
            "x0": [1.0, 2.0, 3.0, 4.0],
        }
    )
    model = PDSLasso(
        data=df, y="y", d="d", control_cols=["x0"], control_always_include=["x1"]
    )
    assert_raises(KeyError, model.fit)


def test_missing_fe_column_raises():
    """Missing fixed effect column should raise KeyError on fit."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "d": [0, 1, 0, 1],
            "x0": [1.0, 2.0, 3.0, 4.0],
        }
    )
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"], fixed_effect_col="fe")
    assert_raises(KeyError, model.fit)


# =============================================================================
# Missing Values (NaN) Tests
# =============================================================================


def test_nan_in_outcome_raises():
    """NaN in outcome should raise an outcome-specific ValueError."""
    rng = np.random.default_rng(42)
    n = 50
    x0 = rng.normal(size=n)
    d = rng.normal(size=n)
    y = 2.0 * d + 0.5 * x0 + rng.normal(scale=0.5, size=n)
    y[10] = np.nan  # Introduce NaN

    df = pd.DataFrame({"y": y, "d": d, "x0": x0})
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"])

    assert_raises(
        ValueError,
        model.fit,
        match="Outcome column 'y' contains missing or non-finite values",
    )


def test_nan_in_treatment_raises():
    """NaN in treatment should raise a treatment-specific ValueError."""
    rng = np.random.default_rng(42)
    n = 50
    x0 = rng.normal(size=n)
    d = rng.normal(size=n)
    y = 2.0 * d + 0.5 * x0 + rng.normal(scale=0.5, size=n)
    d[5] = np.nan  # Introduce NaN

    df = pd.DataFrame({"y": y, "d": d, "x0": x0})
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"])

    assert_raises(
        ValueError,
        model.fit,
        match="Treatment column 'd' contains missing or non-finite values",
    )


def test_nan_in_controls_propagates():
    """NaN in controls should raise a control-specific ValueError."""
    rng = np.random.default_rng(42)
    n = 50
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    d = rng.normal(size=n)
    y = 2.0 * d + 0.5 * x0 + rng.normal(scale=0.5, size=n)
    x0[15] = np.nan  # Introduce NaN

    df = pd.DataFrame({"y": y, "d": d, "x0": x0, "x1": x1})
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0", "x1"])

    assert_raises(
        ValueError,
        model.fit,
        match="Control column 'x0' contains missing or non-finite values",
    )


def test_all_nan_control_column():
    """A control column that is entirely NaN should raise ValueError."""
    rng = np.random.default_rng(42)
    n = 50
    x0 = np.full(n, np.nan)  # All NaN
    x1 = rng.normal(size=n)
    d = rng.normal(size=n)
    y = 2.0 * d + rng.normal(scale=0.5, size=n)

    df = pd.DataFrame({"y": y, "d": d, "x0": x0, "x1": x1})
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0", "x1"])

    assert_raises(
        ValueError,
        model.fit,
        match="Control column 'x0' contains missing or non-finite values",
    )


# =============================================================================
# Constant and Zero-Variance Column Tests
# =============================================================================


def test_constant_control_column():
    """A constant control column (zero variance) should not break the algorithm."""
    rng = np.random.default_rng(42)
    n = 100
    x_const = np.ones(n) * 5.0  # Constant column
    x_normal = rng.normal(size=n)
    d = 0.5 * x_normal + rng.normal(scale=0.5, size=n)
    y = 2.0 * d + 0.3 * x_normal + rng.normal(scale=0.5, size=n)

    df = pd.DataFrame({"y": y, "d": d, "x_const": x_const, "x_normal": x_normal})
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x_const", "x_normal"])

    res = model.fit()
    # Should complete without error; constant column shouldn't be selected
    assert np.isfinite(res.params["d"])
    # Constant column should not be selected (it has no variance to explain)
    assert "x_const" not in model.selected_controls


def test_all_zero_control_column():
    """A control column that is all zeros should not break the algorithm."""
    rng = np.random.default_rng(42)
    n = 100
    x_zero = np.zeros(n)
    x_normal = rng.normal(size=n)
    d = 0.5 * x_normal + rng.normal(scale=0.5, size=n)
    y = 2.0 * d + 0.3 * x_normal + rng.normal(scale=0.5, size=n)

    df = pd.DataFrame({"y": y, "d": d, "x_zero": x_zero, "x_normal": x_normal})
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x_zero", "x_normal"])

    res = model.fit()
    assert np.isfinite(res.params["d"])
    # Zero column should not be selected
    assert "x_zero" not in model.selected_controls


def test_near_constant_control_column():
    """A near-constant column (very small variance) should be handled gracefully."""
    rng = np.random.default_rng(42)
    n = 100
    x_near_const = np.ones(n) * 5.0 + rng.normal(scale=1e-10, size=n)
    x_normal = rng.normal(size=n)
    d = 0.5 * x_normal + rng.normal(scale=0.5, size=n)
    y = 2.0 * d + 0.3 * x_normal + rng.normal(scale=0.5, size=n)

    df = pd.DataFrame(
        {"y": y, "d": d, "x_near_const": x_near_const, "x_normal": x_normal}
    )
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x_near_const", "x_normal"])

    res = model.fit()
    assert np.isfinite(res.params["d"])


def test_multiple_constant_columns():
    """Multiple constant columns should all be handled properly."""
    rng = np.random.default_rng(42)
    n = 100
    x_const1 = np.ones(n) * 3.0
    x_const2 = np.ones(n) * -2.0
    x_normal = rng.normal(size=n)
    d = 0.5 * x_normal + rng.normal(scale=0.5, size=n)
    y = 2.0 * d + 0.3 * x_normal + rng.normal(scale=0.5, size=n)

    df = pd.DataFrame(
        {
            "y": y,
            "d": d,
            "x_const1": x_const1,
            "x_const2": x_const2,
            "x_normal": x_normal,
        }
    )
    model = PDSLasso(
        data=df, y="y", d="d", control_cols=["x_const1", "x_const2", "x_normal"]
    )

    res = model.fit()
    assert np.isfinite(res.params["d"])
    assert "x_const1" not in model.selected_controls
    assert "x_const2" not in model.selected_controls


# =============================================================================
# Degenerate Data / Edge Case Tests
# =============================================================================


def test_very_small_sample():
    """Very small sample size (n=10) with few controls should work."""
    rng = np.random.default_rng(42)
    n = 10
    x0 = rng.normal(size=n)
    d = rng.normal(size=n)
    y = 2.0 * d + 0.5 * x0 + rng.normal(scale=0.5, size=n)

    df = pd.DataFrame({"y": y, "d": d, "x0": x0})
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"])

    res = model.fit()
    assert np.isfinite(res.params["d"])


def test_single_control_column():
    """Single control column should work correctly."""
    rng = np.random.default_rng(42)
    n = 100
    x0 = rng.normal(size=n)
    d = 1.5 * x0 + rng.normal(scale=0.5, size=n)
    y = 2.0 * d + 0.8 * x0 + rng.normal(scale=0.5, size=n)

    df = pd.DataFrame({"y": y, "d": d, "x0": x0})
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"])

    res = model.fit()
    assert np.isfinite(res.params["d"])
    # x0 is a confounder, should be selected
    assert "x0" in model.selected_controls


def test_n_equals_p():
    """Edge case where n equals p (square design)."""
    rng = np.random.default_rng(42)
    n = 50
    p = 50
    X = rng.normal(size=(n, p))
    d = X[:, 0] + rng.normal(scale=0.5, size=n)
    y = 2.0 * d + X[:, 0] + X[:, 1] + rng.normal(scale=0.5, size=n)

    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(p)])
    df["y"] = y
    df["d"] = d

    control_cols = [f"x{i}" for i in range(p)]
    model = PDSLasso(data=df, y="y", d="d", control_cols=control_cols)

    res = model.fit()
    assert np.isfinite(res.params["d"])


def test_all_controls_are_noise():
    """When all controls are pure noise, selection should be sparse or empty."""
    rng = np.random.default_rng(42)
    n = 200
    p = 20
    X = rng.normal(size=(n, p))  # All noise, no relation to d or y
    d = rng.normal(size=n)
    y = 2.0 * d + rng.normal(scale=0.5, size=n)  # y only depends on d

    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(p)])
    df["y"] = y
    df["d"] = d

    control_cols = [f"x{i}" for i in range(p)]
    model = PDSLasso(data=df, y="y", d="d", control_cols=control_cols)

    res = model.fit()
    assert np.isfinite(res.params["d"])
    # With pure noise controls, we expect few or no selections
    # (depends on random chance, but should be sparse)
    assert len(model.selected_controls) <= p // 2


def test_perfectly_collinear_controls():
    """Perfectly collinear controls should be handled."""
    rng = np.random.default_rng(42)
    n = 100
    x0 = rng.normal(size=n)
    x1 = 2.0 * x0  # Perfectly collinear with x0
    x2 = rng.normal(size=n)  # Independent
    d = 0.5 * x0 + rng.normal(scale=0.5, size=n)
    y = 2.0 * d + 0.3 * x0 + 0.2 * x2 + rng.normal(scale=0.5, size=n)

    df = pd.DataFrame({"y": y, "d": d, "x0": x0, "x1": x1, "x2": x2})
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0", "x1", "x2"])

    # Should complete - Lasso handles collinearity by selecting one
    res = model.fit()
    assert np.isfinite(res.params["d"])


def test_binary_treatment():
    """Binary treatment indicator should work correctly."""
    rng = np.random.default_rng(42)
    n = 200
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    d_latent = 0.8 * x0 + rng.normal(scale=0.5, size=n)
    d = (d_latent > 0).astype(float)  # Binary treatment
    y = 3.0 * d + 0.5 * x0 + 0.3 * x1 + rng.normal(scale=0.5, size=n)

    df = pd.DataFrame({"y": y, "d": d, "x0": x0, "x1": x1})
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0", "x1"])

    res = model.fit()
    assert np.isfinite(res.params["d"])
    # Treatment effect should be roughly close to 3.0
    assert abs(res.params["d"] - 3.0) < 1.5


@pytest.mark.parametrize(
    "treatment",
    [
        np.array([False, True] * 40),
        pd.Series([False, True] * 40, dtype="boolean"),
        np.array([0, 1] * 40, dtype=np.int8),
        np.array([0, 1] * 40, dtype=np.uint8),
        pd.Series([0, 1] * 40, dtype="Int64"),
        np.array([0.0, 1.0] * 40),
    ],
    ids=[
        "native-bool",
        "nullable-bool",
        "int8",
        "uint8",
        "nullable-int",
        "float-binary",
    ],
)
def test_common_binary_treatment_dtypes_are_supported(treatment):
    """Binary values are accepted independently of their numeric dtype."""
    rng = np.random.default_rng(20260718)
    n = len(treatment)
    x0 = rng.normal(size=n)
    treatment_numeric = np.asarray(treatment, dtype=float)
    y = 2.0 * treatment_numeric + 0.5 * x0 + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"y": y, "dose": treatment, "x0": x0})

    result = PDSLasso(
        data=df,
        y="y",
        d="dose",
        control_cols=["x0"],
    ).fit()

    assert np.isfinite(result.params["dose"])


def test_continuous_treatment_is_supported():
    """The partially linear treatment equation supports continuous values."""
    rng = np.random.default_rng(1234)
    n = 200
    x0 = rng.normal(size=n)
    dose = 0.8 * x0 + rng.normal(scale=0.7, size=n)
    y = 1.75 * dose + 0.4 * x0 + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"y": y, "dose": dose, "x0": x0})

    result = PDSLasso(
        data=df,
        y="y",
        d="dose",
        control_cols=["x0"],
    ).fit()

    assert np.isfinite(result.params["dose"])
    assert abs(result.params["dose"] - 1.75) < 0.5


def test_nullable_boolean_treatment_does_not_mutate_caller_data():
    """Internal numeric conversion preserves the caller's values and dtype."""
    rng = np.random.default_rng(987)
    n = 80
    x0 = rng.normal(size=n)
    dose = pd.Series([False, True] * (n // 2), dtype="boolean")
    y = 2.0 * dose.astype(float) + 0.3 * x0 + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "dose": dose, "x0": x0})
    original = df.copy(deep=True)

    PDSLasso(df, y="y", d="dose", control_cols=["x0"]).fit()

    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize(
    "treatment",
    [
        ["low", "high"] * 20,
        pd.Categorical([0, 1] * 20),
        np.array([0 + 0j, 1 + 1j] * 20),
    ],
    ids=["string", "categorical", "complex"],
)
def test_non_real_numeric_treatment_raises(treatment):
    """Treatment must use a real numeric or Boolean dtype."""
    df = pd.DataFrame(
        {
            "y": np.arange(40, dtype=float),
            "dose": treatment,
            "x0": np.linspace(-1.0, 1.0, 40),
        }
    )
    model = PDSLasso(df, y="y", d="dose", control_cols=["x0"])

    assert_raises(
        ValueError,
        model.fit,
        match="Treatment column 'dose' must contain real numeric values",
    )


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf])
def test_infinite_treatment_raises(bad_value):
    """Positive and negative infinity are rejected before estimation."""
    dose = np.linspace(-1.0, 1.0, 40)
    dose[5] = bad_value
    df = pd.DataFrame(
        {
            "y": np.arange(40, dtype=float),
            "dose": dose,
            "x0": np.linspace(1.0, 2.0, 40),
        }
    )
    model = PDSLasso(df, y="y", d="dose", control_cols=["x0"])

    assert_raises(
        ValueError,
        model.fit,
        match="Treatment column 'dose' contains missing or non-finite values",
    )


@pytest.mark.parametrize(
    "treatment",
    [np.zeros(40), np.ones(40), np.full(40, 2.5)],
    ids=["all-zero", "all-one", "constant-continuous"],
)
def test_constant_treatment_raises(treatment):
    """Finite-looking OLS output is not returned for constant treatment."""
    df = pd.DataFrame(
        {
            "y": np.arange(40, dtype=float),
            "dose": treatment,
            "x0": np.linspace(-1.0, 1.0, 40),
        }
    )
    model = PDSLasso(df, y="y", d="dose", control_cols=["x0"])

    assert_raises(
        ValueError,
        model.fit,
        match="Treatment column 'dose' must vary across observations",
    )


def test_treatment_absorbed_by_always_include_raises():
    """Treatment must vary after partialling out always-included controls."""
    x0 = np.linspace(-2.0, 2.0, 80)
    dose = 1.0 + 2.0 * x0
    df = pd.DataFrame({"y": 3.0 * dose + x0, "dose": dose, "x0": x0})
    model = PDSLasso(
        df,
        y="y",
        d="dose",
        control_cols=None,
        control_always_include=["x0"],
    )

    assert_raises(
        ValueError,
        model.fit,
        match="Treatment column 'dose' is not identified in the partialled-out treatment equation",
    )


def test_treatment_absorbed_by_fixed_effects_raises():
    """Treatment must have within-group variation when fixed effects are used."""
    groups = np.repeat(np.arange(4), 20)
    dose = groups.astype(float)
    df = pd.DataFrame(
        {
            "y": 2.0 * dose + np.tile(np.arange(20), 4),
            "dose": dose,
            "fe": pd.Categorical(groups),
        }
    )
    model = PDSLasso(
        df,
        y="y",
        d="dose",
        control_cols=None,
        fixed_effect_col="fe",
    )

    assert_raises(
        ValueError,
        model.fit,
        match="Treatment column 'dose' is not identified in the partialled-out treatment equation",
    )


def test_treatment_collinear_with_selected_control_raises():
    """Treatment must add rank to the selected final regression design."""
    rng = np.random.default_rng(2468)
    dose = rng.normal(size=200)
    df = pd.DataFrame(
        {
            "y": 2.0 * dose + rng.normal(size=200),
            "dose": dose,
            "dose_alias": dose,
        }
    )
    model = PDSLasso(
        df,
        y="y",
        d="dose",
        control_cols=["dose_alias"],
    )

    assert_raises(
        ValueError,
        model.fit,
        match="Treatment column 'dose' is not identified in the final regression",
    )


def test_duplicate_treatment_labels_raise_during_fit():
    """A treatment name must identify exactly one DataFrame column."""
    values = np.column_stack(
        [
            np.arange(40, dtype=float),
            np.tile([0.0, 1.0], 20),
            np.linspace(-1.0, 1.0, 40),
        ]
    )
    df = pd.DataFrame(values, columns=["y", "dose", "dose"])
    model = PDSLasso(df, y="y", d="dose", control_cols=None)

    assert_raises(
        ValueError,
        model.fit,
        match="Treatment column 'dose' must identify exactly one DataFrame column",
    )


def test_single_fe_group():
    """Single fixed effect group should behave like no FE (constant absorbed)."""
    rng = np.random.default_rng(42)
    n = 100
    x0 = rng.normal(size=n)
    d = rng.normal(size=n)
    y = 2.0 * d + 0.5 * x0 + rng.normal(scale=0.5, size=n)
    fe = pd.Categorical(np.zeros(n, dtype=int))  # Single group

    df = pd.DataFrame({"y": y, "d": d, "x0": x0, "fe": fe})
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"], fixed_effect_col="fe")

    # Single FE group produces empty FE matrix after drop_first
    res = model.fit()
    assert np.isfinite(res.params["d"])


def test_string_fixed_effects():
    """String categorical fixed effects should work."""
    rng = np.random.default_rng(42)
    n = 60
    groups = np.array(["A", "B", "C"] * 20)
    x0 = rng.normal(size=n)
    fe_effects = {"A": 1.0, "B": -0.5, "C": 0.5}
    d = x0 + np.array([fe_effects[g] for g in groups]) + rng.normal(scale=0.5, size=n)
    y = (
        2.0 * d
        + 0.5 * x0
        + np.array([fe_effects[g] for g in groups])
        + rng.normal(scale=0.5, size=n)
    )

    df = pd.DataFrame({"y": y, "d": d, "x0": x0, "fe": pd.Categorical(groups)})
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"], fixed_effect_col="fe")

    res = model.fit()
    assert np.isfinite(res.params["d"])


def test_integer_fixed_effects():
    """Integer (non-Categorical) fixed effects should work."""
    rng = np.random.default_rng(42)
    n = 60
    groups = np.tile([0, 1, 2], 20)  # Plain integers
    x0 = rng.normal(size=n)
    d = rng.normal(size=n)
    y = 2.0 * d + 0.5 * x0 + rng.normal(scale=0.5, size=n)

    df = pd.DataFrame({"y": y, "d": d, "x0": x0, "fe": groups})
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"], fixed_effect_col="fe")

    res = model.fit()
    assert np.isfinite(res.params["d"])


def test_many_fe_groups():
    """Large number of FE groups should be handled."""
    rng = np.random.default_rng(42)
    n_groups = 50
    n_per_group = 10
    n = n_groups * n_per_group
    groups = np.repeat(np.arange(n_groups), n_per_group)
    x0 = rng.normal(size=n)
    d = rng.normal(size=n)
    y = 2.0 * d + 0.5 * x0 + rng.normal(scale=0.5, size=n)

    df = pd.DataFrame({"y": y, "d": d, "x0": x0, "fe": pd.Categorical(groups)})
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"], fixed_effect_col="fe")

    res = model.fit()
    assert np.isfinite(res.params["d"])


# =============================================================================
# Penalty Parameter Validation Tests
# =============================================================================


def test_invalid_penalty_gamma_zero():
    """penalty_gamma = 0 should raise ValueError."""
    rng = np.random.default_rng(42)
    n = 50
    df = pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "d": rng.normal(size=n),
            "x0": rng.normal(size=n),
        }
    )
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"], penalty_gamma=0.0)
    assert_raises(ValueError, model.fit, match="penalty_gamma must be between 0 and 1")


def test_invalid_penalty_gamma_one():
    """penalty_gamma = 1 should raise ValueError."""
    rng = np.random.default_rng(42)
    n = 50
    df = pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "d": rng.normal(size=n),
            "x0": rng.normal(size=n),
        }
    )
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"], penalty_gamma=1.0)
    assert_raises(ValueError, model.fit, match="penalty_gamma must be between 0 and 1")


def test_invalid_penalty_gamma_negative():
    """Negative penalty_gamma should raise ValueError."""
    rng = np.random.default_rng(42)
    n = 50
    df = pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "d": rng.normal(size=n),
            "x0": rng.normal(size=n),
        }
    )
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"], penalty_gamma=-0.1)
    assert_raises(ValueError, model.fit, match="penalty_gamma must be between 0 and 1")


def test_invalid_penalty_c_zero():
    """penalty_c = 0 should raise ValueError."""
    rng = np.random.default_rng(42)
    n = 50
    df = pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "d": rng.normal(size=n),
            "x0": rng.normal(size=n),
        }
    )
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"], penalty_c=0.0)
    assert_raises(ValueError, model.fit, match="penalty_c must be positive")


def test_invalid_penalty_c_negative():
    """Negative penalty_c should raise ValueError."""
    rng = np.random.default_rng(42)
    n = 50
    df = pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "d": rng.normal(size=n),
            "x0": rng.normal(size=n),
        }
    )
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"], penalty_c=-1.0)
    assert_raises(ValueError, model.fit, match="penalty_c must be positive")


# =============================================================================
# Estimation Sample Validation & Normalization Regressions
# =============================================================================


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_ols_only_nonfinite_outcome_raises(bad_value):
    """OLS-only path (control_cols=None) rejects missing or infinite outcomes."""
    df = pd.DataFrame(
        {
            "y": [1.0, bad_value, 3.0, 4.0, 5.0, 6.0],
            "d": [0, 1, 0, 1, 0, 1],
        }
    )
    model = PDSLasso(data=df, y="y", d="d", control_cols=None)

    assert_raises(
        ValueError,
        model.fit,
        match="Outcome column 'y' contains missing or non-finite values",
    )


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_nonfinite_always_include_control_raises(bad_value):
    """Always-include controls must contain finite real numeric values."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.5, 3.1, 4.8, 5.2, 6.9],
            "d": [0, 1, 0, 1, 0, 1],
            "z": [0.5, bad_value, 1.5, 2.0, 2.5, 3.0],
        }
    )
    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=None,
        control_always_include=["z"],
    )

    assert_raises(
        ValueError,
        model.fit,
        match="Always-include control column 'z' contains missing or non-finite values",
    )


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf])
def test_infinite_control_raises(bad_value):
    """Candidate controls reject infinite values."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.5, 3.1, 4.8, 5.2, 6.9],
            "d": [0, 1, 0, 1, 0, 1],
            "x0": [0.5, bad_value, 1.5, 2.0, 2.5, 3.0],
        }
    )
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"])

    assert_raises(
        ValueError,
        model.fit,
        match="Control column 'x0' contains missing or non-finite values",
    )


@pytest.mark.parametrize(
    ("role", "column", "values", "kwargs"),
    [
        (
            "Outcome",
            "y",
            ["1.0", "2.0", "3.0", "4.0", "5.0", "6.0"],
            {"control_cols": None},
        ),
        (
            "Outcome",
            "y",
            [1 + 0j, 2 + 1j, 3 + 0j, 4 + 0j, 5 + 0j, 6 + 0j],
            {"control_cols": None},
        ),
        (
            "Control",
            "x0",
            ["a", "b", "a", "b", "a", "b"],
            {"control_cols": ["x0"]},
        ),
        (
            "Control",
            "x0",
            pd.Categorical([0, 1, 0, 1, 0, 1]),
            {"control_cols": ["x0"]},
        ),
        (
            "Always-include control",
            "z",
            ["low", "high", "low", "high", "low", "high"],
            {"control_cols": None, "control_always_include": ["z"]},
        ),
    ],
)
def test_non_real_numeric_outcome_or_controls_raise(role, column, values, kwargs):
    """Outcome and control columns must be real numeric or Boolean."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.5, 3.1, 4.8, 5.2, 6.9],
            "d": [0, 1, 0, 1, 0, 1],
            "x0": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            "z": [1.0, 0.5, 2.0, 1.5, 3.0, 2.5],
        }
    )
    df[column] = values
    model = PDSLasso(data=df, y="y", d="d", **kwargs)

    assert_raises(
        ValueError,
        model.fit,
        match=f"{role} column '{column}' must contain real numeric values",
    )


@pytest.mark.parametrize(
    "fe_values",
    [
        ["a", "a", "b", "b", None, None],
        [0.0, 0.0, 1.0, 1.0, np.nan, 1.0],
        pd.Series(["g1", "g1", "g2", "g2", pd.NA, "g2"], dtype="string"),
        pd.Categorical(["a", "a", "b", "b", None, "b"]),
    ],
)
@pytest.mark.parametrize("control_cols", [None, ["x0"]])
def test_missing_fixed_effect_labels_raise(fe_values, control_cols):
    """Missing FE labels must raise ValueError rather than merging into reference."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.2, 3.1, 4.5, 5.0, 6.4],
            "d": [0, 1, 0, 1, 0, 1],
            "x0": [0.2, 0.8, 1.1, 1.9, 2.3, 2.7],
            "fe": fe_values,
        }
    )
    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=control_cols,
        fixed_effect_col="fe",
    )

    assert_raises(
        ValueError,
        model.fit,
        match="Fixed effect column 'fe' contains missing values",
    )


@pytest.mark.parametrize(
    ("role", "dup_col", "kwargs"),
    [
        ("Outcome", "y", {"control_cols": None}),
        ("Control", "x0", {"control_cols": ["x0"]}),
        (
            "Always-include control",
            "z",
            {"control_cols": None, "control_always_include": ["z"]},
        ),
        ("Fixed effect", "fe", {"control_cols": None, "fixed_effect_col": "fe"}),
        ("Cluster", "cl", {"control_cols": None, "cluster_cov": "cl"}),
    ],
)
def test_duplicate_dataframe_column_labels_raise_for_all_roles(role, dup_col, kwargs):
    """Every active role must resolve to a single unique DataFrame column."""
    base = pd.DataFrame(
        {
            "y": [1.0, 2.2, 3.1, 4.5, 5.0, 6.4],
            "d": [0, 1, 0, 1, 0, 1],
            "x0": [0.2, 0.8, 1.1, 1.9, 2.3, 2.7],
            "z": [1.0, 0.3, 1.5, 0.7, 2.0, 1.2],
            "fe": ["a", "a", "b", "b", "c", "c"],
            "cl": [0, 0, 1, 1, 2, 2],
        }
    )
    dup_df = pd.concat([base, base[[dup_col]]], axis=1)
    model = PDSLasso(data=dup_df, y="y", d="d", **kwargs)

    assert_raises(
        ValueError,
        model.fit,
        match=f"{role} column '{dup_col}' must identify exactly one DataFrame column",
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"control_cols": ["x0", "x0"]},
            "control_cols cannot contain duplicate column names",
        ),
        (
            {"control_cols": None, "control_always_include": ["x0", "x0"]},
            "control_always_include cannot contain duplicate column names",
        ),
        (
            {"control_cols": None, "fixed_effect_col": ["fe", "fe"]},
            "fixed_effect_col cannot contain duplicate column names",
        ),
    ],
)
def test_duplicate_names_in_role_arguments_raise(kwargs, match):
    """Duplicate names inside role lists are rejected at initialization."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "d": [0, 1, 0, 1],
            "x0": [1.0, 2.0, 3.0, 4.0],
            "fe": ["a", "a", "b", "b"],
        }
    )
    assert_raises(ValueError, PDSLasso, data=df, y="y", d="d", match=match, **kwargs)


def test_nullable_numeric_columns_across_roles_match_float64():
    """Valid nullable Float64, Int64, and boolean columns work without mutating data."""
    rng = np.random.default_rng(2026)
    n = 80
    x_int = rng.integers(-5, 6, size=n)
    x_bool = rng.integers(0, 2, size=n).astype(bool)
    z_int = rng.integers(0, 10, size=n)
    fe = np.tile(["g0", "g1", "g2", "g3"], n // 4)
    d_int = (0.4 * x_int + 0.8 * x_bool + rng.normal(size=n) > 0).astype(int)
    y_float = (
        2.5 * d_int
        + 0.7 * x_int
        - 1.1 * x_bool
        + 0.3 * z_int
        + rng.normal(scale=0.5, size=n)
    )

    df_nullable = pd.DataFrame(
        {
            "y": pd.Series(y_float, dtype="Float64"),
            "d": pd.Series(d_int, dtype="Int64"),
            "x_int": pd.Series(x_int, dtype="Int64"),
            "x_bool": pd.Series(x_bool, dtype="boolean"),
            "z_int": pd.Series(z_int, dtype="Int64"),
            "fe": pd.Series(fe, dtype="string"),
        }
    )
    df_float = pd.DataFrame(
        {
            "y": y_float.astype(float),
            "d": d_int.astype(float),
            "x_int": x_int.astype(float),
            "x_bool": x_bool.astype(float),
            "z_int": z_int.astype(float),
            "fe": fe,
        }
    )

    original_dtypes = df_nullable.dtypes.copy()

    model_nullable = PDSLasso(
        data=df_nullable,
        y="y",
        d="d",
        control_cols=["x_int", "x_bool"],
        control_always_include=["z_int"],
        fixed_effect_col="fe",
    )
    res_nullable = model_nullable.fit()

    model_float = PDSLasso(
        data=df_float,
        y="y",
        d="d",
        control_cols=["x_int", "x_bool"],
        control_always_include=["z_int"],
        fixed_effect_col="fe",
    )
    res_float = model_float.fit()

    assert model_nullable.selected_controls == model_float.selected_controls
    np.testing.assert_allclose(res_nullable.params["d"], res_float.params["d"])
    np.testing.assert_allclose(res_nullable.bse["d"], res_float.bse["d"])
    assert df_nullable.dtypes.equals(original_dtypes)

    # Also verify OLS-only path with nullable y, d, and always-include controls
    ols_nullable = PDSLasso(
        data=df_nullable,
        y="y",
        d="d",
        control_cols=None,
        control_always_include=["z_int"],
    ).fit()
    ols_float = PDSLasso(
        data=df_float,
        y="y",
        d="d",
        control_cols=None,
        control_always_include=["z_int"],
    ).fit()
    np.testing.assert_allclose(ols_nullable.params["d"], ols_float.params["d"])
    np.testing.assert_allclose(ols_nullable.bse["d"], ols_float.bse["d"])


def test_empty_dataframe_raises():
    """Empty input DataFrame is rejected cleanly."""
    df = pd.DataFrame(
        {
            "y": pd.Series([], dtype=float),
            "d": pd.Series([], dtype=float),
            "x0": pd.Series([], dtype=float),
        }
    )
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x0"])
    assert_raises(ValueError, model.fit)


def test_prep_data_returns_normalized_float64_and_rejects_bad_inputs():
    """prep_data uses the same validation and float64 normalization path as fit."""
    df = pd.DataFrame(
        {
            "y": pd.Series([1.0, 2.0, 3.0, 4.0], dtype="Float64"),
            "d": pd.Series([True, False, True, False], dtype="boolean"),
            "x0": pd.Series([1, 2, 3, 4], dtype="Int64"),
        }
    )
    prepared = PDSLasso(data=df, y="y", d="d", control_cols=["x0"]).prep_data()

    assert prepared.y.dtype == np.dtype("float64")
    assert prepared.d.dtype == np.dtype("float64")
    assert prepared.X is not None
    assert prepared.X["x0"].dtype == np.dtype("float64")

    df_bad = df.copy()
    df_bad.loc[0, "y"] = pd.NA
    bad_model = PDSLasso(data=df_bad, y="y", d="d", control_cols=["x0"])
    assert_raises(
        ValueError,
        bad_model.prep_data,
        match="Outcome column 'y' contains missing or non-finite values",
    )


def test_nullable_control_with_pd_na_raises():
    """Missing values in nullable control dtypes are rejected with column name."""
    df = pd.DataFrame(
        {
            "y": pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype="Float64"),
            "d": pd.Series([0, 1, 0, 1, 0, 1], dtype="Int64"),
            "x_ok": pd.Series([True, False, True, False, True, False], dtype="boolean"),
            "x_na": pd.Series([1, 2, pd.NA, 4, 5, 6], dtype="Int64"),
        }
    )
    model = PDSLasso(data=df, y="y", d="d", control_cols=["x_ok", "x_na"])
    assert_raises(
        ValueError,
        model.fit,
        match="Control column 'x_na' contains missing or non-finite values",
    )


def test_unrelated_duplicate_columns_do_not_break_active_roles():
    """Duplicate labels on unused columns do not interfere with unique active roles."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.5, 3.1, 4.8, 5.2, 6.9],
            "d": [0, 1, 0, 1, 0, 1],
            "x0": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            "unused": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    )
    df_with_unused_dup = pd.concat([df, df[["unused"]]], axis=1)
    res = PDSLasso(data=df_with_unused_dup, y="y", d="d", control_cols=["x0"]).fit()
    assert np.isfinite(res.params["d"])


# =============================================================================
# Consistent Design, Rank Checks, and Collision-Safe Naming
# =============================================================================


def test_scale_aware_treatment_identification_accepts_independent_tiny_treatment():
    """Large nuisance scale must not falsely reject an independent tiny treatment."""
    rng = np.random.default_rng(7)
    n = 100
    x_big = rng.normal(scale=1e10, size=n)
    d_tiny = rng.normal(scale=1e-4, size=n)
    y = 2.0 * d_tiny + 1e-10 * x_big + rng.normal(scale=1e-5, size=n)
    df = pd.DataFrame({"y": y, "d": d_tiny, "x_big": x_big})

    res = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=None,
        control_always_include=["x_big"],
    ).fit()

    assert np.isfinite(res.params["d"])
    assert np.isfinite(res.bse["d"])
    assert abs(res.params["d"] - 2.0) < 0.1


def test_scale_aware_treatment_identification_rejects_scaled_collinear_treatment():
    """A treatment collinear with a huge-scale nuisance control is still rejected."""
    rng = np.random.default_rng(8)
    n = 100
    x_big = rng.normal(scale=1e8, size=n)
    d_collinear = 1.0 + 1e-12 * x_big
    y = 2.0 * d_collinear + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "d": d_collinear, "x_big": x_big})

    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=None,
        control_always_include=["x_big"],
    )
    assert_raises(
        ValueError,
        model.fit,
        match="Treatment column 'd' is not identified in the partialled-out treatment equation",
    )


@pytest.mark.parametrize(
    ("label", "kwargs"),
    [
        ("HC0", {"cov_type": "HC0"}),
        ("HC1", {"cov_type": "HC1"}),
        ("HC2", {"cov_type": "HC2"}),
        ("HC3", {"cov_type": "HC3"}),
        ("nonrobust", {"cov_type": "nonrobust"}),
        ("None", {"cov_type": None}),
        ("cluster", {"cluster_cov": "cl"}),
    ],
)
def test_equilibrated_ols_preserves_covariance_under_extreme_scale_ratios(
    label, kwargs
):
    """Final OLS preserves coef and SE under 1e16 control-to-treatment scale ratios."""
    rng = np.random.default_rng(99)
    n = 120
    cl = np.repeat(np.arange(12), 10)
    x0 = rng.normal(size=n)
    d0 = 0.6 * x0 + rng.normal(scale=0.5, size=n)
    y0 = 2.0 * d0 + 0.8 * x0 + rng.normal(scale=0.5, size=n)

    df_base = pd.DataFrame({"y": y0, "d": d0, "x0": x0, "cl": cl})
    df_ext = pd.DataFrame({"y": y0 * 1e-4, "d": d0 * 1e-8, "x0": x0 * 1e8, "cl": cl})

    res_base = PDSLasso(
        data=df_base,
        y="y",
        d="d",
        control_cols=None,
        control_always_include=["x0"],
        **kwargs,
    ).fit()
    res_ext = PDSLasso(
        data=df_ext,
        y="y",
        d="d",
        control_cols=None,
        control_always_include=["x0"],
        **kwargs,
    ).fit()

    np.testing.assert_allclose(
        res_ext.params["d"] * 1e-4,
        res_base.params["d"],
        rtol=1e-10,
        atol=1e-10,
        err_msg=f"coef mismatch for {label}",
    )
    np.testing.assert_allclose(
        res_ext.bse["d"] * 1e-4,
        res_base.bse["d"],
        rtol=1e-10,
        atol=1e-10,
        err_msg=f"SE mismatch for {label}",
    )


@pytest.mark.parametrize("cov_type", ["HC1", "HC0", "nonrobust", None])
def test_saturated_final_design_raises_for_all_cov_types(cov_type):
    """Saturated final regression (df_resid == 0) raises ValueError instead of NaN SEs."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 4.0],
            "d": [0.0, 1.0, 0.0],
            "x0": [0.0, 0.0, 1.0],
        }
    )
    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=None,
        control_always_include=["x0"],
        cov_type=cov_type,
    )
    assert_raises(
        ValueError,
        model.fit,
        match="positive residual degrees of freedom",
    )


def test_collinear_always_include_controls_raise_value_error():
    """Collinear, constant, or FE-absorbed always-include controls must raise."""
    rng = np.random.default_rng(314)
    n = 120
    groups = np.tile(np.arange(4), n // 4)
    x0 = rng.normal(size=n)
    x1 = 3.0 * x0
    x_const = np.full(n, 7.0)
    x_group = groups.astype(float)
    d = 0.6 * x0 + rng.normal(scale=0.5, size=n)
    y = 2.0 * d + 0.8 * x0 + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame(
        {
            "y": y,
            "d": d,
            "x0": x0,
            "x1": x1,
            "x_const": x_const,
            "x_group": x_group,
            "fe": pd.Categorical(groups),
        }
    )

    assert_raises(
        ValueError,
        PDSLasso(
            data=df,
            y="y",
            d="d",
            control_cols=None,
            control_always_include=["x0", "x1"],
        ).fit,
        match=r"Always-include control\(s\) \['x1'\] are collinear",
    )
    assert_raises(
        ValueError,
        PDSLasso(
            data=df,
            y="y",
            d="d",
            control_cols=None,
            control_always_include=["x0", "x_const"],
        ).fit,
        match=r"Always-include control\(s\) \['x_const'\] are collinear",
    )
    assert_raises(
        ValueError,
        PDSLasso(
            data=df,
            y="y",
            d="d",
            control_cols=None,
            control_always_include=["x_group"],
            fixed_effect_col="fe",
        ).fit,
        match=r"Always-include control\(s\) \['x_group'\] are collinear",
    )


def test_redundant_selected_control_matches_full_rank_hc1_with_user_warning(recwarn):
    """Redundant Lasso-selected controls warn with UserWarning (not SingularMatrixWarning) and match full rank."""
    rng = np.random.default_rng(314)
    n = 120
    x0 = rng.normal(size=n)
    x1 = 3.0 * x0
    x_const = np.full(n, 7.0)
    d = 0.6 * x0 + rng.normal(scale=0.5, size=n)
    y = 2.0 * d + 0.8 * x0 + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"y": y, "d": d, "x0": x0, "x1": x1, "x_const": x_const})

    ref = fit_final_ols(
        df["y"],
        df[["d", "x0"]],
        treatment_name="d",
        fe_dummy_names=[],
        fe_labels=[],
    )
    redundant = fit_final_ols(
        df["y"],
        df[["d", "x0", "x1", "x_const"]],
        treatment_name="d",
        fe_dummy_names=[],
        fe_labels=[],
    )

    assert redundant.df_resid == ref.df_resid
    np.testing.assert_allclose(redundant.params["d"], ref.params["d"])
    np.testing.assert_allclose(redundant.bse["d"], ref.bse["d"])
    singular_warnings = [
        w for w in recwarn if "SingularMatrixWarning" in w.category.__name__
    ]
    assert singular_warnings == []
    collinear_warnings = [
        str(w.message)
        for w in recwarn
        if issubclass(w.category, UserWarning)
        and "Dropped collinear nuisance column(s)" in str(w.message)
    ]
    assert len(collinear_warnings) == 1
    assert "x1" in collinear_warnings[0]
    assert "x_const" in collinear_warnings[0]
    assert (
        "Dropped collinear controls from final OLS: x1, x_const."
        in redundant.summary().as_text()
    )


def test_nested_fixed_effects_match_full_rank_and_report_absorbed_counts():
    """Nested FE designs warn, match the fine-FE model, and report actual absorbed counts."""
    rng = np.random.default_rng(271)
    n = 180
    fe_fine = np.tile(np.arange(6), n // 6)
    fe_coarse = fe_fine // 3
    x0 = rng.normal(size=n)
    d = 0.5 * x0 + 0.3 * fe_fine + rng.normal(scale=0.6, size=n)
    y = 1.8 * d + 0.7 * x0 - 0.4 * fe_fine + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame(
        {
            "y": y,
            "d": d,
            "x0": x0,
            "fe_fine": pd.Categorical(fe_fine),
            "fe_coarse": pd.Categorical(fe_coarse),
        }
    )

    ref = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=None,
        control_always_include=["x0"],
        fixed_effect_col="fe_fine",
    ).fit()
    with pytest.warns(UserWarning, match=r"fixed effects=\[fe_coarse \(1\)\]"):
        fine_then_coarse = PDSLasso(
            data=df,
            y="y",
            d="d",
            control_cols=None,
            control_always_include=["x0"],
            fixed_effect_col=["fe_fine", "fe_coarse"],
        ).fit()
    with pytest.warns(UserWarning, match=r"fixed effects=\[fe_fine \(1\)\]"):
        coarse_then_fine = PDSLasso(
            data=df,
            y="y",
            d="d",
            control_cols=None,
            control_always_include=["x0"],
            fixed_effect_col=["fe_coarse", "fe_fine"],
        ).fit()

    for res in (fine_then_coarse, coarse_then_fine):
        assert res.df_resid == ref.df_resid
        np.testing.assert_allclose(res.params["d"], ref.params["d"])
        np.testing.assert_allclose(res.bse["d"], ref.bse["d"])

    summary_fc = fine_then_coarse.summary().as_text()
    assert "Includes FE for fe_fine (5 absorbed dummies)." in summary_fc
    assert (
        "Fixed effect for fe_coarse dropped (0 absorbed dummies, collinear with other regressors)."
        in summary_fc
    )

    summary_cf = coarse_then_fine.summary().as_text()
    assert "Includes FE for fe_coarse (1 absorbed dummies)." in summary_cf
    assert "Includes FE for fe_fine (4 absorbed dummies)." in summary_cf


@pytest.mark.parametrize(
    ("pds_kwargs", "ols_kwargs"),
    [
        ({"cov_type": "HC1"}, {"cov_type": "HC1"}),
        ({"cov_type": "HC3"}, {"cov_type": "HC3"}),
        ({"cov_type": "nonrobust"}, {"cov_type": "nonrobust"}),
        ({"cov_type": None}, {}),
        ({"cluster_cov": "cl"}, {"cov_type": "cluster"}),
    ],
)
def test_non_edge_full_rank_pds_matches_direct_statsmodels_ols(
    pds_kwargs,
    ols_kwargs,
    recwarn,
):
    """Well-conditioned full-rank PDS fits match vanilla sm.OLS with zero warnings."""
    rng = np.random.default_rng(20261226)
    n = 200
    cl = np.repeat(np.arange(20), 10)
    fe = pd.Categorical(np.tile(["g0", "g1", "g2", "g3"], n // 4))
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    z0 = rng.normal(size=n)
    fe_num = fe.codes.astype(float)
    d = 0.9 * x0 + 0.4 * z0 + 0.5 * fe_num + rng.normal(scale=0.6, size=n)
    y = (
        2.5 * d
        + 1.1 * x0
        + 0.8 * x1
        - 0.5 * z0
        + 0.7 * fe_num
        + rng.normal(scale=0.6, size=n)
    )
    df = pd.DataFrame(
        {
            "y": y,
            "d": d,
            "x0": x0,
            "x1": x1,
            "x2": x2,
            "z0": z0,
            "fe": fe,
            "cl": cl,
        }
    )

    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=["x0", "x1", "x2"],
        control_always_include=["z0"],
        fixed_effect_col="fe",
        **pds_kwargs,
    )
    res = model.fit()

    assert len(recwarn) == 0

    fe_dummies = pd.get_dummies(df["fe"], prefix="fe", drop_first=True).astype(float)
    X_direct = sm.add_constant(
        pd.concat([df[["d"]], df[model.selected_controls], fe_dummies], axis=1),
        has_constant="add",
    )
    fit_kw = dict(ols_kwargs)
    if fit_kw.get("cov_type") == "cluster":
        fit_kw["cov_kwds"] = {"groups": df["cl"]}
    expected = sm.OLS(df["y"], X_direct).fit(**fit_kw)

    assert res.df_model == expected.df_model
    assert res.df_resid == expected.df_resid
    np.testing.assert_allclose(res.rsquared, expected.rsquared, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.params, expected.params, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.bse, expected.bse, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.tvalues, expected.tvalues, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.pvalues, expected.pvalues, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        res.conf_int(), expected.conf_int(), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        res.cov_params(), expected.cov_params(), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize(
    ("n_obs", "exponent"),
    [(128, 40), (1024, 40), (128, 42)],
)
def test_pruning_cannot_mask_unidentified_treatment_in_near_collinear_controls(
    n_obs,
    exponent,
):
    """Treatment in span(x1, x1 + 2^-k * d) must be rejected rather than unmasked by pruning."""
    rng = np.random.default_rng(7)
    x1 = rng.normal(size=n_obs)
    d = rng.normal(size=n_obs)
    x2 = x1 + (2.0**-exponent) * d
    y = 2.0 * d + x1 + rng.normal(size=n_obs)
    df = pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2})

    # As selected controls in final OLS, pruning must not mask unidentified d.
    assert_raises(
        ValueError,
        fit_final_ols,
        df["y"],
        df[["d", "x1", "x2"]],
        treatment_name="d",
        fe_dummy_names=[],
        fe_labels=[],
        match="Treatment column 'd' is not .*identified",
    )

    # As forced always-include controls, fit() also rejects the design.
    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=None,
        control_always_include=["x1", "x2"],
    )
    assert_raises(
        ValueError,
        model.fit,
        match=r"(Treatment column 'd' is not .*identified|Always-include control\(s\) .* are collinear)",
    )


def test_ambiguous_near_collinear_nuisance_affecting_treatment_is_rejected():
    """Dropping a borderline near-dependent nuisance direction where SVD rank disagrees raises."""
    rng = np.random.default_rng(7)
    n = 128
    x1 = rng.normal(size=n)
    d = rng.normal(size=n)
    z = rng.normal(size=n)
    x2 = x1 + (2.0**-42) * (0.5 * d + 0.5 * z)
    y = 2.0 * d + x1 + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2})

    assert_raises(
        ValueError,
        fit_final_ols,
        df["y"],
        df[["d", "x1", "x2"]],
        treatment_name="d",
        fe_dummy_names=[],
        fe_labels=[],
        match="not reliably identified",
    )
    assert_raises(
        ValueError,
        PDSLasso(
            data=df,
            y="y",
            d="d",
            control_cols=None,
            control_always_include=["x1", "x2"],
        ).fit,
        match="collinear",
    )


@pytest.mark.parametrize("with_fe", [False, True])
def test_large_outcome_offset_preserves_selected_controls_and_estimate(with_fe):
    """Adding a 1e12 offset to y must not erase centered variation before Lasso."""
    rng = np.random.default_rng(7)
    n = 512
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    fe = pd.Categorical(np.tile(["a", "b", "c", "d"], n // 4))
    d = rng.normal(size=n)
    y = 2.0 * d + 1.0 * x1 + rng.normal(scale=0.5, size=n)

    df_base = pd.DataFrame({"y": y, "d": d, "x0": x0, "x1": x1, "fe": fe})
    df_offset = df_base.assign(y=y + 1e12)
    kwargs = {"fixed_effect_col": "fe"} if with_fe else {}

    m_base = PDSLasso(data=df_base, y="y", d="d", control_cols=["x0", "x1"], **kwargs)
    res_base = m_base.fit()

    m_offset = PDSLasso(
        data=df_offset, y="y", d="d", control_cols=["x0", "x1"], **kwargs
    )
    res_offset = m_offset.fit()

    assert m_base.selected_controls == ["x1"]
    assert m_offset.selected_controls == m_base.selected_controls
    np.testing.assert_allclose(
        res_offset.params["d"], res_base.params["d"], atol=1e-3, rtol=1e-3
    )


def test_collision_safe_intercept_and_fe_dummy_names():
    """Columns named 'const' or colliding with FE dummy labels work without conflict."""
    rng = np.random.default_rng(555)
    n = 90
    fe = np.tile([0, 1, 2], n // 3)
    fe_alt = np.tile([0, 1], n // 2)
    treat_const = rng.normal(size=n)
    ctrl_fe1 = rng.normal(size=n)
    y = 2.2 * treat_const + 0.9 * ctrl_fe1 + 0.4 * fe + rng.normal(scale=0.4, size=n)

    df = pd.DataFrame(
        {
            "y": y,
            "const": treat_const,
            "fe_1": ctrl_fe1,
            "fe": pd.Categorical(fe),
            "fe_alt": pd.Categorical(fe_alt),
        }
    )
    res_colliding = PDSLasso(
        data=df,
        y="y",
        d="const",
        control_cols=None,
        control_always_include=["fe_1"],
        fixed_effect_col="fe",
    ).fit()

    df_renamed = df.rename(columns={"const": "d", "fe_1": "x0"})
    res_renamed = PDSLasso(
        data=df_renamed,
        y="y",
        d="d",
        control_cols=None,
        control_always_include=["x0"],
        fixed_effect_col="fe",
    ).fit()

    assert res_colliding.params.index.is_unique
    np.testing.assert_allclose(res_colliding.params["const"], res_renamed.params["d"])
    np.testing.assert_allclose(res_colliding.bse["const"], res_renamed.bse["d"])
    np.testing.assert_allclose(res_colliding.params["fe_1"], res_renamed.params["x0"])

    summary_text = res_colliding.summary().as_text()
    assert "fe_1" in summary_text
    assert "Includes FE for fe (2 absorbed dummies)." in summary_text


# =============================================================================
# Test runner for non-pytest execution
# =============================================================================


def main() -> None:
    """Run all tests without pytest."""
    tests = [
        # Input validation - ValueError
        test_y_in_always_include_raises,
        test_d_in_always_include_raises,
        test_fe_col_is_y_raises,
        test_fe_col_is_d_raises,
        test_fe_col_in_always_include_raises,
        test_fe_col_in_control_cols_raises,
        # Input validation - KeyError
        test_missing_y_column_raises,
        test_missing_d_column_raises,
        test_missing_control_column_raises,
        test_missing_always_include_column_raises,
        test_missing_fe_column_raises,
        # NaN handling
        test_nan_in_outcome_raises,
        test_nan_in_treatment_raises,
        test_nan_in_controls_propagates,
        test_all_nan_control_column,
        # Constant/zero columns
        test_constant_control_column,
        test_all_zero_control_column,
        test_near_constant_control_column,
        test_multiple_constant_columns,
        # Degenerate/edge cases
        test_very_small_sample,
        test_single_control_column,
        test_n_equals_p,
        test_all_controls_are_noise,
        test_perfectly_collinear_controls,
        test_binary_treatment,
        test_single_fe_group,
        test_string_fixed_effects,
        test_integer_fixed_effects,
        test_many_fe_groups,
        # Penalty validation
        test_invalid_penalty_gamma_zero,
        test_invalid_penalty_gamma_one,
        test_invalid_penalty_gamma_negative,
        test_invalid_penalty_c_zero,
        test_invalid_penalty_c_negative,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            print(f"OK: {test.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL: {test.__name__} - {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR: {test.__name__} - {type(e).__name__}: {e}")
            failed += 1

    print(f"\n{passed} passed, {failed} failed")


if __name__ == "__main__":
    main()
