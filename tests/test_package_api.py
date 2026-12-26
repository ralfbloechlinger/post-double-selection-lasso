"""Tests for the public package API and modular internal structure."""

import numpy as np
import pandas as pd

import pdslasso
from pdslasso import PDSData, PDSLasso, __version__, simulate_pds_data
from pdslasso.estimator import PDSData as EstimatorPDSData
from pdslasso.estimator import PDSLasso as EstimatorPDSLasso
from pdslasso.inference import build_summary_with_fe_notes, fit_final_ols
from pdslasso.lasso import (
    FeasibleLassoResult,
    fit_feasible_lasso,
    penalty_level,
    post_lasso_residuals,
    run_feasible_lasso,
)
from pdslasso.partial_out import (
    build_fixed_effects,
    build_fixed_effects_with_labels,
    build_partial_out_matrix,
    partial_out,
)
from pdslasso.validation import (
    build_column_index,
    select_full_rank_basis,
    validate_column_roles,
    validate_controls,
    validate_outcome,
    validate_treatment,
    validate_treatment_identification,
)


def test_public_api_exports() -> None:
    """Top-level package exports match the documented public API."""
    assert pdslasso.__all__ == [
        "PDSLasso",
        "PDSData",
        "simulate_pds_data",
        "__version__",
    ]
    assert PDSLasso is EstimatorPDSLasso
    assert PDSData is EstimatorPDSData
    assert pdslasso.sim_data.simulate_pds_data is simulate_pds_data
    assert isinstance(__version__, str) and __version__


def test_internal_modules_are_independently_usable() -> None:
    """Refactored validation, partial-out, lasso, and inference modules work cleanly."""
    rng = np.random.default_rng(123)
    n = 80
    fe_groups = pd.Categorical(np.tile(["a", "b", "c", "d"], n // 4))
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    d = 0.9 * x0 + rng.normal(scale=0.5, size=n)
    y = 2.0 * d + 0.7 * x0 + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"y": y, "d": d, "x0": x0, "x1": x1, "fe": fe_groups})

    validate_column_roles(
        y="y",
        d="d",
        control_cols=["x0", "x1"],
        control_always_include=[],
        fixed_effect_col=["fe"],
    )
    col_idx = build_column_index(df)
    y_vec = validate_outcome(df, "y", column_index=col_idx)
    d_vec = validate_treatment(df, "d", column_index=col_idx)
    controls_df = validate_controls(df, ["x0", "x1"], [], column_index=col_idx)

    fe_matrix, fe_labels = build_fixed_effects_with_labels(
        df, ["fe"], column_index=col_idx
    )
    assert fe_matrix is not None
    assert fe_labels == [("fe", 3)]
    assert build_fixed_effects(df, ["fe"], column_index=col_idx) is not None

    po_matrix = build_partial_out_matrix(
        df, ["x0", "x1"], [], fe_matrix, controls_df=controls_df
    )
    validate_treatment_identification(d_vec, "d", po_matrix, "test equation")

    X_resid = partial_out(controls_df, po_matrix)
    d_resid = partial_out(d_vec, po_matrix)
    y_resid = partial_out(y_vec, po_matrix)

    lam = penalty_level(n, 2, penalty_c=1.1, penalty_gamma=0.05)
    assert lam > 0

    _, sel_d = run_feasible_lasso(X_resid, d_resid, ["x0", "x1"])
    stage_y = fit_feasible_lasso(X_resid, y_resid, ["x0", "x1"])
    assert isinstance(stage_y, FeasibleLassoResult)
    assert stage_y.converged is True
    assert stage_y.loadings.shape == (2,)
    assert "x0" in set(sel_d + stage_y.selected)

    basis, kept = select_full_rank_basis(np.asarray(X_resid))
    assert basis.shape == (n, 2)
    assert kept == [0, 1]

    resid = post_lasso_residuals(
        np.asarray(X_resid), np.asarray(y_resid), np.array([0])
    )
    assert resid.shape == (n,)

    X_final = pd.concat([d_vec, controls_df[["x0"]], fe_matrix], axis=1)
    fit = fit_final_ols(
        y_vec,
        X_final,
        treatment_name="d",
        fe_dummy_names=list(fe_matrix.columns),
        fe_labels=fe_labels,
    )
    summary_text = build_summary_with_fe_notes(
        fit, list(fe_matrix.columns), fe_labels, "d"
    ).as_text()
    assert "Includes FE for fe (3 absorbed dummies)." in summary_text
    assert "fe_b" not in summary_text
