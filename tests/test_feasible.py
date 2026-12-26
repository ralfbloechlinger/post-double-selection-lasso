#!/usr/bin/env python
import numpy as np
import pandas as pd
import pytest

from pdslasso import PDSLasso
from pdslasso.lasso import fit_feasible_lasso
from pdslasso.sim_data import simulate_pds_data


def _make_signal_data(n: int = 500, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    d = 1.5 * x0 + 1.2 * x1 + rng.normal(scale=0.5, size=n)
    y = 2.0 * d + 1.0 * x0 + 0.8 * x2 + rng.normal(scale=0.5, size=n)
    return pd.DataFrame(
        {
            "y": y,
            "d": d,
            "x0": x0,
            "x1": x1,
            "x2": x2,
            "x3": x3,
        }
    )


def _make_fe_zero_control_data(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_groups = 6
    n_per = 30
    groups = np.repeat(np.arange(n_groups), n_per)
    n = groups.size
    x_group = groups.astype(float)
    x_noise = rng.normal(size=n)
    fe_d = rng.normal(scale=0.5, size=n_groups)
    fe_y = rng.normal(scale=0.5, size=n_groups)
    d = 0.8 * x_noise + fe_d[groups] + rng.normal(scale=0.5, size=n)
    y = 1.5 * d + 0.5 * x_noise + fe_y[groups] + rng.normal(scale=0.5, size=n)
    return pd.DataFrame(
        {
            "y": y,
            "d": d,
            "x_group": x_group,
            "x_noise": x_noise,
            "fe": pd.Categorical(groups),
        }
    )


def _make_location_invariance_data(
    n: int = 300,
    seed: int = 20260718,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    controls = rng.normal(size=(n, 8))
    d_latent = -1.5 + 1.4 * controls[:, 0] - 0.9 * controls[:, 1] + rng.normal(size=n)
    d = (d_latent > 0).astype(int)
    y = 4.0 + 1.5 * d + 1.2 * controls[:, 2] - 0.8 * controls[:, 3] + rng.normal(size=n)
    control_cols = [f"x{i}" for i in range(controls.shape[1])]
    return pd.DataFrame(controls, columns=control_cols).assign(d=d, y=y)


def _selected_stage_controls(
    model: PDSLasso,
    stage_name: str,
    control_cols: list[str],
) -> set[str]:
    stage = getattr(model, stage_name)
    return {
        control
        for control, coefficient in zip(control_cols, stage.coef_, strict=True)
        if coefficient != 0
    }


def _assert_location_invariance(lasso_penalty_cv: bool) -> None:
    df = _make_location_invariance_data()
    control_cols = [column for column in df if column.startswith("x")]
    shifted = df.copy()
    shifted[control_cols] = shifted[control_cols] + 100.0
    shifted["y"] = shifted["y"] + 100.0

    base_model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=control_cols,
        lasso_penalty_cv=lasso_penalty_cv,
    )
    base_result = base_model.fit()
    shifted_model = PDSLasso(
        data=shifted,
        y="y",
        d="d",
        control_cols=control_cols,
        lasso_penalty_cv=lasso_penalty_cv,
    )
    shifted_result = shifted_model.fit()

    for stage_name in ("first_stage_lasso", "second_stage_lasso"):
        assert _selected_stage_controls(
            base_model, stage_name, control_cols
        ) == _selected_stage_controls(shifted_model, stage_name, control_cols)
    assert set(base_model.selected_controls) == set(shifted_model.selected_controls)
    assert np.isclose(
        base_result.params["d"],
        shifted_result.params["d"],
        rtol=1e-8,
        atol=1e-8,
    )


def test_location_invariance_with_parametric_penalty() -> None:
    _assert_location_invariance(lasso_penalty_cv=False)


def test_location_invariance_with_cross_validated_penalty() -> None:
    _assert_location_invariance(lasso_penalty_cv=True)


def test_constant_control_is_removed_by_intercept_residualization() -> None:
    df = _make_location_invariance_data()
    df["x_const"] = 5.0
    control_cols = [column for column in df if column.startswith("x")]
    model = PDSLasso(data=df, y="y", d="d", control_cols=control_cols)

    result = model.fit()

    assert np.isfinite(result.params["d"])
    assert "x_const" not in model.selected_controls


def test_no_controls_simple_ols() -> None:
    rng = np.random.default_rng(0)
    n = 200
    d = rng.normal(size=n)
    y = 2.5 * d + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"y": y, "d": d})
    model = PDSLasso(data=df, y="y", d="d", control_cols=None)
    res = model.fit()
    assert model.selected_controls == []
    assert "d" in res.params.index
    assert abs(res.params["d"] - 2.5) < 0.5


def test_empty_lasso_cols_keeps_always_include() -> None:
    rng = np.random.default_rng(1)
    n = 150
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    d = 1.2 * x0 + rng.normal(scale=0.5, size=n)
    y = 2.0 * d + 0.7 * x1 + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"y": y, "d": d, "x0": x0, "x1": x1})
    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=["x0", "x1"],
        control_always_include=["x0", "x1"],
    )
    model.fit()
    assert model.selected_controls == ["x0", "x1"]


def test_selected_controls_preserve_input_order(monkeypatch) -> None:
    rng = np.random.default_rng(20260718)
    n = 100
    df = pd.DataFrame(
        {
            "x3": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "z": rng.normal(size=n),
        }
    )
    df["d"] = 0.6 * df["x3"] + rng.normal(size=n)
    df["y"] = 1.5 * df["d"] + 0.4 * df["x2"] + rng.normal(size=n)
    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=["x3", "x1", "x2"],
        control_always_include=["x1", "z"],
    )
    stage_selections = iter(
        [
            ["x2", "x3"],
            ["x3"],
        ]
    )

    def fake_run_lasso(*, X_ctrl, y_vec, feature_names):
        return None, next(stage_selections)

    monkeypatch.setattr(model, "_run_lasso", fake_run_lasso)
    result = model.fit()

    assert model.selected_controls == ["x3", "x1", "x2", "z"]
    assert list(result.params.index) == ["const", "d", "x3", "x1", "x2", "z"]


def test_scaling_invariance_selection_and_coef() -> None:
    df = _make_signal_data()
    control_cols = ["x0", "x1", "x2", "x3"]
    model_base = PDSLasso(data=df, y="y", d="d", control_cols=control_cols)
    res_base = model_base.fit()

    df_scaled = df.copy()
    df_scaled["x1"] = df_scaled["x1"] * 0.1
    model_scaled = PDSLasso(data=df_scaled, y="y", d="d", control_cols=control_cols)
    res_scaled = model_scaled.fit()

    assert set(model_base.selected_controls) == set(model_scaled.selected_controls)
    assert abs(res_base.params["d"] - res_scaled.params["d"]) < 1e-6


def test_p_gt_n_stress() -> None:
    df, _ = simulate_pds_data(n=40, p=200, random_seed=321)
    control_cols = [c for c in df.columns if c.startswith("x")]
    model = PDSLasso(data=df, y="y", d="d", control_cols=control_cols)
    res = model.fit()
    assert np.isfinite(res.params["d"])
    assert set(model.selected_controls).issubset(set(control_cols))


def test_zeroed_control_after_partial_out() -> None:
    df = _make_fe_zero_control_data()
    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=["x_group", "x_noise"],
        fixed_effect_col="fe",
    )
    model.fit()
    assert "x_group" not in model.selected_controls


def test_summary_hides_fixed_effect_rows() -> None:
    df = _make_fe_zero_control_data()
    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=["x_group", "x_noise"],
        fixed_effect_col="fe",
    )
    res = model.fit()
    summary_text = res.summary().as_text()

    assert "fe_1" not in summary_text
    assert "fe_2" not in summary_text
    assert "fe_3" not in summary_text
    assert "fe_4" not in summary_text
    assert "fe_5" not in summary_text
    assert "OLS with PDS-selected variables and full regressor set." in summary_text
    assert (
        "Standard errors and t statistics valid for the following variables only: d."
        in summary_text
    )
    assert "Includes FE for fe (5 absorbed dummies)." in summary_text


def test_summary_handles_multiple_fixed_effect_columns() -> None:
    df = _make_fe_zero_control_data()
    df = df.copy()
    df["fe_alt"] = pd.Categorical((df["x_noise"] > df["x_noise"].median()).astype(int))
    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=["x_group", "x_noise"],
        fixed_effect_col=["fe", "fe_alt"],
    )
    res = model.fit()
    summary_text = res.summary().as_text()

    assert "fe_1" not in summary_text
    assert "fe_alt_1" not in summary_text
    assert "OLS with PDS-selected variables and full regressor set." in summary_text
    assert (
        "Standard errors and t statistics valid for the following variables only: d."
        in summary_text
    )
    assert "Includes FE for fe (5 absorbed dummies)." in summary_text
    assert "Includes FE for fe_alt (1 absorbed dummies)." in summary_text


def test_rescaling_controls_by_1e_minus_5_preserves_selection_and_effect() -> None:
    """Scale-invariant stopping preserves selections and estimates under 1e-5 scaling."""
    rng = np.random.default_rng(7)
    n, p = 300, 40
    X = rng.normal(size=(n, p))
    d = 0.6 * X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.5, size=n)
    y = 2.0 * d + 2.5 * X[:, 0] + 0.35 * X[:, 2] + rng.normal(scale=0.5, size=n)
    control_cols = [f"x{i}" for i in range(p)]
    df = pd.DataFrame(X, columns=control_cols).assign(d=d, y=y)

    df_scaled = df.copy()
    df_scaled[control_cols] = df_scaled[control_cols] * 1e-5

    base_model = PDSLasso(data=df, y="y", d="d", control_cols=control_cols)
    base_res = base_model.fit()

    scaled_model = PDSLasso(data=df_scaled, y="y", d="d", control_cols=control_cols)
    scaled_res = scaled_model.fit()

    assert scaled_model.selected_controls == base_model.selected_controls
    assert scaled_model.first_stage_converged is True
    assert scaled_model.second_stage_converged is True
    assert scaled_model.first_stage_n_iter == base_model.first_stage_n_iter
    assert scaled_model.second_stage_n_iter == base_model.second_stage_n_iter
    np.testing.assert_allclose(
        scaled_res.params["d"], base_res.params["d"], rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        scaled_res.bse["d"], base_res.bse["d"], rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize(
    ("scale_x", "scale_y"),
    [
        (1e-8, 1e-8),
        (1e8, 1e8),
        (1e-8, 1e8),
        (1e8, 1e-8),
    ],
)
def test_feasible_lasso_is_invariant_to_extreme_control_and_response_scales(
    scale_x: float,
    scale_y: float,
) -> None:
    """fit_feasible_lasso preserves selection, iterations, and scaled loadings."""
    rng = np.random.default_rng(42)
    n, p = 200, 15
    X = rng.normal(size=(n, p))
    X = X - X.mean(axis=0)
    y = 1.5 * X[:, 0] - 1.1 * X[:, 2] + rng.normal(scale=0.5, size=n)
    y = y - y.mean()
    names = [f"x{i}" for i in range(p)]

    base = fit_feasible_lasso(X, y, names)
    scaled = fit_feasible_lasso(X * scale_x, y * scale_y, names)

    assert scaled.selected == base.selected
    assert scaled.converged == base.converged
    assert scaled.n_iter == base.n_iter
    np.testing.assert_allclose(
        scaled.loadings,
        base.loadings * (scale_x * scale_y),
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize("scale", [1e-8, 1e-7, 1e6])
def test_pdslasso_preserves_selection_under_tiny_and_large_scales(
    scale: float,
) -> None:
    """End-to-end PDSLasso selection does not collapse under tiny or large scales."""
    rng = np.random.default_rng(42)
    n = 200
    x_sig = rng.normal(size=n)
    x_noise = rng.normal(size=n)
    d_base = 1.2 * x_sig + rng.normal(scale=0.5, size=n)
    y_base = 2.0 * d_base + 1.0 * x_sig + rng.normal(scale=0.5, size=n)

    base_df = pd.DataFrame(
        {"y": y_base, "d": d_base, "x_sig": x_sig, "x_noise": x_noise}
    )
    base_model = PDSLasso(data=base_df, y="y", d="d", control_cols=["x_sig", "x_noise"])
    base_res = base_model.fit()

    scaled_df = pd.DataFrame(
        {
            "y": y_base * scale,
            "d": d_base * scale,
            "x_sig": x_sig * scale,
            "x_noise": x_noise * scale,
        }
    )
    scaled_model = PDSLasso(
        data=scaled_df, y="y", d="d", control_cols=["x_sig", "x_noise"]
    )
    scaled_res = scaled_model.fit()

    assert scaled_model.selected_controls == base_model.selected_controls
    assert scaled_model.first_stage_converged is True
    assert scaled_model.second_stage_converged is True
    np.testing.assert_allclose(
        scaled_res.params["d"], base_res.params["d"], rtol=1e-6, atol=1e-6
    )


def test_stage_convergence_and_loadings_metadata_are_exposed() -> None:
    """PDSLasso exposes loadings, convergence, and iteration counts per stage."""
    df = _make_fe_zero_control_data()
    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=["x_group", "x_noise"],
        fixed_effect_col="fe",
    )
    model.fit()

    assert model.first_stage_converged is True
    assert model.second_stage_converged is True
    assert model.first_stage_n_iter is not None and model.first_stage_n_iter >= 1
    assert model.second_stage_n_iter is not None and model.second_stage_n_iter >= 1
    assert model.first_stage_loadings is not None
    assert model.second_stage_loadings is not None
    assert list(model.first_stage_loadings.index) == ["x_group", "x_noise"]
    assert model.first_stage_loadings["x_group"] == 0.0
    assert model.first_stage_loadings["x_noise"] > 0.0
    assert model.second_stage_loadings["x_group"] == 0.0
    assert model.second_stage_loadings["x_noise"] > 0.0


def test_nonconvergent_single_iteration_reports_false_and_used_loadings() -> None:
    """Stopping at max_iter=1 before convergence warns and records initial loadings."""
    rng = np.random.default_rng(7)
    n, p = 300, 40
    X = rng.normal(size=(n, p))
    X = X - X.mean(axis=0)
    y = 2.5 * X[:, 0] + 0.35 * X[:, 2] + rng.normal(scale=0.5, size=n)
    y = y - y.mean()
    names = [f"x{i}" for i in range(p)]

    with pytest.warns(UserWarning, match="did not converge within max_iter=1"):
        result = fit_feasible_lasso(X, y, names, max_iter=1, tol=1e-6)
    expected_init_loadings = np.sqrt(np.mean((X**2) * (y[:, None] ** 2), axis=0))

    assert result.converged is False
    assert result.n_iter == 1
    assert result.max_rel_change > 1e-6
    np.testing.assert_allclose(result.loadings, expected_init_loadings, rtol=1e-12)


def test_degenerate_zero_outcome_and_all_absorbed_controls() -> None:
    """Zero residual outcome or fully absorbed controls terminate cleanly."""
    rng = np.random.default_rng(11)
    n = 60
    groups = np.repeat(np.arange(3), 20)
    d = rng.normal(size=n)
    x_abs = groups.astype(float)
    df = pd.DataFrame(
        {
            "y": np.full(n, 3.0),
            "d": d,
            "x_abs": x_abs,
            "x_sig": rng.normal(size=n),
            "fe": pd.Categorical(groups),
        }
    )

    model_const_y = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=["x_abs", "x_sig"],
        fixed_effect_col="fe",
    )
    res_const_y = model_const_y.fit()
    assert np.isclose(res_const_y.params["d"], 0.0, atol=1e-12)
    assert model_const_y.second_stage_converged is True
    assert model_const_y.second_stage_n_iter == 0
    assert model_const_y.second_stage_loadings is not None
    assert (model_const_y.second_stage_loadings == 0.0).all()

    df_all_abs = df.assign(y=2.0 * d + rng.normal(scale=0.5, size=n))
    model_all_abs = PDSLasso(
        data=df_all_abs,
        y="y",
        d="d",
        control_cols=["x_abs"],
        fixed_effect_col="fe",
    )
    res_all_abs = model_all_abs.fit()
    assert model_all_abs.selected_controls == []
    assert model_all_abs.first_stage_converged is True
    assert model_all_abs.first_stage_n_iter == 0
    assert np.isfinite(res_all_abs.params["d"])


def test_exact_noiseless_and_saturated_post_lasso_edge_cases() -> None:
    """Noiseless exact fit converges cleanly; saturated Post-Lasso flags non-convergence."""
    rng = np.random.default_rng(19)
    n = 80
    X = rng.normal(size=(n, 5))
    X = X - X.mean(axis=0)
    y_exact = 3.0 * X[:, 0]
    names = [f"x{i}" for i in range(5)]

    res_exact = fit_feasible_lasso(X, y_exact, names)
    assert res_exact.selected == ["x0"]
    assert res_exact.converged is True
    assert np.all(res_exact.loadings > 0.0)

    X_sat = rng.normal(size=(12, 30))
    X_sat = X_sat - X_sat.mean(axis=0)
    y_sat = rng.normal(size=12)
    y_sat = y_sat - y_sat.mean()
    with pytest.warns(UserWarning, match="Post-Lasso selection saturated the sample"):
        res_sat = fit_feasible_lasso(
            X_sat,
            y_sat,
            [f"x{i}" for i in range(30)],
            penalty_c=1e-8,
            max_iter=6,
        )
    assert res_sat.converged is False


def test_no_selection_fit_clears_stage_diagnostics() -> None:
    """No-selection fits set stage models, loadings, and convergence flags to None."""
    rng = np.random.default_rng(23)
    df = pd.DataFrame({"y": rng.normal(size=40), "d": rng.normal(size=40)})
    model = PDSLasso(data=df, y="y", d="d", control_cols=None)
    model.fit()

    assert model.first_stage_lasso is None
    assert model.second_stage_lasso is None
    assert model.first_stage_loadings is None
    assert model.second_stage_loadings is None
    assert model.first_stage_converged is None
    assert model.second_stage_converged is None
    assert model.first_stage_n_iter is None
    assert model.second_stage_n_iter is None


@pytest.mark.parametrize("with_fe", [False, True])
def test_large_outcome_offset_does_not_zero_out_outcome_stage(with_fe: bool) -> None:
    """Adding a 1e12 offset to y preserves post-intercept variation in stage 2."""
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


def main() -> None:
    tests = [
        test_no_controls_simple_ols,
        test_empty_lasso_cols_keeps_always_include,
        test_scaling_invariance_selection_and_coef,
        test_location_invariance_with_parametric_penalty,
        test_location_invariance_with_cross_validated_penalty,
        test_constant_control_is_removed_by_intercept_residualization,
        test_p_gt_n_stress,
        test_zeroed_control_after_partial_out,
        test_summary_hides_fixed_effect_rows,
        test_summary_handles_multiple_fixed_effect_columns,
    ]
    for test in tests:
        test()
        print("OK:", test.__name__)


if __name__ == "__main__":
    main()
