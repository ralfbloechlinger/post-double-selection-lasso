"""Regression tests for one-way clustered final-stage inference."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from pdslasso import PDSLasso
from pdslasso.inference import fit_final_ols


def _make_cluster_data(
    n_clusters: int = 12,
    observations_per_cluster: int = 10,
    seed: int = 20260718,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_clusters), observations_per_cluster)
    cluster_shock = rng.normal(scale=0.8, size=n_clusters)[groups]
    x = rng.normal(size=groups.size)
    d_latent = 0.8 * x + 0.4 * cluster_shock + rng.normal(size=groups.size)
    d = (d_latent > 0).astype(int)
    y = 1.5 * d + 0.7 * x + cluster_shock + rng.normal(size=groups.size)
    return pd.DataFrame({"y": y, "d": d, "x": x, "cluster": groups})


def _fit_direct_clustered_ols(df: pd.DataFrame):
    design = sm.add_constant(df[["d"]], has_constant="add")
    return sm.OLS(df["y"], design).fit(
        cov_type="cluster",
        cov_kwds={"groups": df["cluster"]},
    )


def test_valid_cluster_column_matches_statsmodels() -> None:
    df = _make_cluster_data()

    result = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=None,
        cluster_cov="cluster",
    ).fit()
    expected = _fit_direct_clustered_ols(df)

    assert result.cov_type == "cluster"
    np.testing.assert_allclose(result.params, expected.params)
    np.testing.assert_allclose(result.bse, expected.bse)
    np.testing.assert_allclose(result.cov_params(), expected.cov_params())


def test_missing_cluster_column_raises_value_error() -> None:
    df = _make_cluster_data().drop(columns="cluster")
    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=None,
        cluster_cov="cluster",
    )

    with pytest.raises(ValueError, match="Cluster column 'cluster' not found"):
        model.fit()


def test_missing_cluster_identifier_raises_value_error() -> None:
    df = _make_cluster_data()
    df.loc[df.index[3], "cluster"] = np.nan
    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=None,
        cluster_cov="cluster",
    )

    with pytest.raises(
        ValueError,
        match="Cluster column 'cluster' contains missing values",
    ):
        model.fit()


def test_single_cluster_raises_value_error() -> None:
    df = _make_cluster_data(n_clusters=1, observations_per_cluster=40)
    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=None,
        cluster_cov="cluster",
    )

    with pytest.raises(
        ValueError,
        match="must contain at least two distinct clusters",
    ):
        model.fit()


def test_two_clusters_are_accepted() -> None:
    df = _make_cluster_data(n_clusters=2, observations_per_cluster=40)

    result = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=None,
        cluster_cov="cluster",
    ).fit()

    assert result.cov_type == "cluster"
    assert np.isfinite(result.bse["d"])


def test_cluster_groups_follow_shuffled_nondefault_index() -> None:
    df = _make_cluster_data().sample(frac=1.0, random_state=42)
    df.index = np.arange(1000, 1000 + len(df)) * 3

    result = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=None,
        cluster_cov="cluster",
    ).fit()
    expected = _fit_direct_clustered_ols(df)

    np.testing.assert_allclose(result.bse, expected.bse)
    np.testing.assert_allclose(result.cov_params(), expected.cov_params())


def test_clustered_se_matches_full_rank_design_with_redundant_selected_control() -> (
    None
):
    """Adding a collinear selected control must not change clustered treatment inference."""
    df = _make_cluster_data(n_clusters=15, observations_per_cluster=10, seed=101)
    df["x_dup"] = 2.5 * df["x"]

    full_rank = fit_final_ols(
        df["y"],
        df[["d", "x"]],
        treatment_name="d",
        fe_dummy_names=[],
        fe_labels=[],
        cluster_groups=df["cluster"],
    )
    with pytest.warns(UserWarning, match="x_dup"):
        with_redundant = fit_final_ols(
            df["y"],
            df[["d", "x", "x_dup"]],
            treatment_name="d",
            fe_dummy_names=[],
            fe_labels=[],
            cluster_groups=df["cluster"],
        )

    assert full_rank.df_resid == with_redundant.df_resid
    np.testing.assert_allclose(with_redundant.params["d"], full_rank.params["d"])
    np.testing.assert_allclose(with_redundant.bse["d"], full_rank.bse["d"])
    np.testing.assert_allclose(
        with_redundant.cov_params().loc["d", "d"],
        full_rank.cov_params().loc["d", "d"],
    )


@pytest.mark.parametrize(
    "fe_order",
    [["fe_fine", "fe_coarse"], ["fe_coarse", "fe_fine"]],
)
def test_clustered_se_matches_full_rank_design_with_nested_fe(
    fe_order: list[str],
) -> None:
    """Nested fixed effects produce identical clustered SEs to the fine-FE design."""
    df = _make_cluster_data(n_clusters=12, observations_per_cluster=10, seed=202)
    df["fe_fine"] = pd.Categorical(np.tile(np.arange(6), len(df) // 6))
    df["fe_coarse"] = pd.Categorical((df["fe_fine"].astype(int) // 3).astype(int))

    ref = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=None,
        control_always_include=["x"],
        fixed_effect_col="fe_fine",
        cluster_cov="cluster",
    ).fit()
    with pytest.warns(UserWarning, match="Dropped collinear nuisance column"):
        nested = PDSLasso(
            data=df,
            y="y",
            d="d",
            control_cols=None,
            control_always_include=["x"],
            fixed_effect_col=fe_order,
            cluster_cov="cluster",
        ).fit()

    assert nested.df_resid == ref.df_resid
    np.testing.assert_allclose(nested.params["d"], ref.params["d"])
    np.testing.assert_allclose(nested.bse["d"], ref.bse["d"])


def test_saturated_clustered_fit_raises_value_error() -> None:
    """Saturated designs raise ValueError instead of ZeroDivisionError."""
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 4.0],
            "d": [0.0, 1.0, 0.0],
            "x0": [0.0, 0.0, 1.0],
            "cluster": [0, 0, 1],
        }
    )
    model = PDSLasso(
        data=df,
        y="y",
        d="d",
        control_cols=None,
        control_always_include=["x0"],
        cluster_cov="cluster",
    )

    with pytest.raises(ValueError, match="positive residual degrees of freedom"):
        model.fit()
