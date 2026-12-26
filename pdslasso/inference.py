"""Final-stage OLS estimation and summary formatting helpers."""

import warnings
from collections.abc import Iterable
from types import MethodType

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.iolib.summary import Summary
from statsmodels.regression.linear_model import OLSResults, RegressionResultsWrapper

from pdslasso.validation import resolve_full_rank_nuisance_and_validate_treatment


def _choose_intercept_name(existing_columns: Iterable[object]) -> str:
    """Return a collision-safe column name for the final-OLS intercept."""
    existing = {str(col) for col in existing_columns}
    if "const" not in existing:
        return "const"

    candidate = "_pds_const"
    suffix = 1
    while candidate in existing:
        candidate = f"_pds_const_{suffix}"
        suffix += 1
    return candidate


def _compute_absorbed_fe_labels(
    fe_dummy_names: list[str],
    fe_labels: list[tuple[str, int]],
    kept_nuisance_names: set[str],
) -> tuple[list[str], list[tuple[str, int]]]:
    """Return retained FE dummy names and actual absorbed dummy counts per FE."""
    kept_fe_dummies = [name for name in fe_dummy_names if name in kept_nuisance_names]
    absorbed_labels: list[tuple[str, int]] = []
    offset = 0
    for fe_col, n_generated in fe_labels:
        col_dummies = fe_dummy_names[offset : offset + n_generated]
        offset += n_generated
        n_absorbed = sum(1 for name in col_dummies if name in kept_nuisance_names)
        absorbed_labels.append((fe_col, n_absorbed))
    return kept_fe_dummies, absorbed_labels


def _fit_equilibrated_ols(
    y_vec: pd.Series,
    X_design: pd.DataFrame,
    *,
    cov_type: str | None,
    cluster_groups: pd.Series | None,
) -> RegressionResultsWrapper:
    """Fit verified full-rank OLS via column-equilibrated QR for scale invariance.

    Replaces ``sm.OLS.fit()``'s unscaled SVD pseudoinverse, which can truncate
    small-scale columns when regressors differ by many orders of magnitude.
    Each column is normalized to unit l2 norm (``X_eq = X @ D^-1``), factored
    with reduced QR, mapped back to original units (``X^+ = D^-1 @ R^-1 @ Q^T``),
    and passed to ``statsmodels`` ``OLSResults`` via the same model attributes
    ``OLS.fit()`` populates (``pinv_wexog``, ``normalized_cov_params``,
    ``wexog_singular_values``, ``rank``, ``_df_model``, ``df_resid``).
    """
    fin_reg = sm.OLS(y_vec, X_design)
    wexog = fin_reg.wexog
    n_obs, n_params = wexog.shape

    col_scales = np.empty(n_params, dtype=float)
    for col_idx in range(n_params):
        col = wexog[:, col_idx]
        max_abs = float(np.max(np.abs(col)))
        col_scales[col_idx] = max_abs * float(np.linalg.norm(col / max_abs))

    X_eq = wexog / col_scales
    Q_mat, R_mat = np.linalg.qr(X_eq, mode="reduced")
    pinv_eq = np.linalg.solve(R_mat, Q_mat.T)
    pinv_wexog = pinv_eq / col_scales[:, None]

    fin_reg.pinv_wexog = pinv_wexog
    fin_reg.normalized_cov_params = pinv_wexog @ pinv_wexog.T
    fin_reg.wexog_singular_values = np.linalg.svd(wexog, compute_uv=False)
    fin_reg.rank = n_params
    fin_reg._df_model = float(fin_reg.rank - fin_reg.k_constant)
    fin_reg.df_resid = float(n_obs - fin_reg.rank)

    beta = np.linalg.solve(R_mat, Q_mat.T @ fin_reg.wendog) / col_scales

    if cluster_groups is not None:
        resolved_cov_type = "cluster"
        cov_kwds: dict[str, object] | None = {"groups": cluster_groups}
    elif cov_type is not None:
        resolved_cov_type = cov_type
        cov_kwds = None
    else:
        resolved_cov_type = "nonrobust"
        cov_kwds = None

    results = OLSResults(
        fin_reg,
        beta,
        normalized_cov_params=fin_reg.normalized_cov_params,
        cov_type=resolved_cov_type,
        cov_kwds=cov_kwds,
    )
    return RegressionResultsWrapper(results)


def _warn_dropped_collinear_nuisance(
    dropped_controls: list[str],
    dropped_fe: list[tuple[str, int]],
) -> None:
    """Emit a UserWarning when redundant nuisance columns are pruned from final OLS."""
    if not dropped_controls and not dropped_fe:
        return

    parts: list[str] = []
    if dropped_controls:
        parts.append(f"controls={dropped_controls}")
    if dropped_fe:
        fe_desc = ", ".join(f"{col} ({count})" for col, count in dropped_fe)
        parts.append(f"fixed effects=[{fe_desc}]")

    warnings.warn(
        "Dropped collinear nuisance column(s) from final OLS design to preserve "
        f"full rank: {'; '.join(parts)}.",
        UserWarning,
        stacklevel=3,
    )


def build_summary_with_fe_notes(
    results: RegressionResultsWrapper,
    fe_dummy_names: list[str],
    fe_labels: list[tuple[str, int]],
    treatment_name: str,
    *,
    fe_raw_labels: list[tuple[str, int]] | None = None,
    dropped_controls: list[str] | None = None,
) -> Summary:
    """Return a statsmodels summary with FE coefficient rows removed."""
    summary = results._results.summary()
    extra_txt = [
        "OLS with PDS-selected variables and full regressor set.",
        f"Standard errors and t statistics valid for the following variables only: {treatment_name}.",
    ]
    if dropped_controls:
        extra_txt.append(
            f"Dropped collinear controls from final OLS: {', '.join(dropped_controls)}."
        )

    if not fe_dummy_names and not fe_labels:
        summary.add_extra_txt(extra_txt)
        return summary

    fe_dummy_set = set(fe_dummy_names)
    param_table = summary.tables[1]
    filtered_rows = [
        row for row in param_table if not row.data or row.data[0] not in fe_dummy_set
    ]
    param_table[:] = filtered_rows

    raw_counts = (
        {fe_col: count for fe_col, count in fe_raw_labels}
        if fe_raw_labels is not None
        else {}
    )
    for fe_col, n_dummies in fe_labels:
        if n_dummies > 0:
            extra_txt.append(
                f"Includes FE for {fe_col} ({n_dummies} absorbed dummies)."
            )
        elif raw_counts.get(fe_col, 0) > 0:
            extra_txt.append(
                f"Fixed effect for {fe_col} dropped (0 absorbed dummies, collinear with other regressors)."
            )
        else:
            extra_txt.append(
                f"Fixed effect for {fe_col} dropped (0 absorbed dummies, single category)."
            )
    summary.add_extra_txt(extra_txt)
    return summary


def fit_final_ols(
    y_vec: pd.Series,
    X_final_df: pd.DataFrame,
    *,
    treatment_name: str,
    fe_dummy_names: list[str],
    fe_labels: list[tuple[str, int]],
    always_include_cols: list[str] | None = None,
    cov_type: str | None = "HC1",
    cluster_groups: pd.Series | None = None,
) -> RegressionResultsWrapper:
    """Fit full-rank final OLS regression and attach FE-aware summary formatting."""
    if treatment_name not in X_final_df.columns:
        raise KeyError(
            f"Treatment column {treatment_name!r} not found in final design."
        )

    n_obs = len(y_vec)
    treatment_series = X_final_df[treatment_name]
    nuisance_df = X_final_df.drop(columns=[treatment_name])
    always_include_list = (
        [] if always_include_cols is None else list(always_include_cols)
    )
    always_include_set = set(always_include_list)

    # Prioritize always-include controls ahead of other selected controls when
    # pruning so a collinear Lasso-selected control cannot displace a forced one.
    fe_dummy_set = set(fe_dummy_names)
    ordered_nuisance_cols = (
        [col for col in nuisance_df.columns if str(col) in always_include_set]
        + [
            col
            for col in nuisance_df.columns
            if str(col) not in always_include_set and str(col) not in fe_dummy_set
        ]
        + [col for col in nuisance_df.columns if str(col) in fe_dummy_set]
    )
    nuisance_for_rank = nuisance_df[ordered_nuisance_cols]

    const_name = _choose_intercept_name(X_final_df.columns)
    nuisance_basis, kept_nuisance_indices = (
        resolve_full_rank_nuisance_and_validate_treatment(
            treatment_series,
            treatment_name,
            nuisance_for_rank,
            "final regression",
        )
    )

    kept_ordered_set = {
        str(nuisance_for_rank.columns[idx - 1])
        for idx in kept_nuisance_indices
        if idx > 0
    }
    dropped_always = [col for col in always_include_list if col not in kept_ordered_set]
    if dropped_always:
        raise ValueError(
            f"Always-include control(s) {dropped_always} are collinear with the "
            "intercept, fixed effects, or other always-include controls and "
            "cannot be retained in a full-rank design."
        )

    kept_nuisance_cols = [
        col for col in nuisance_df.columns if str(col) in kept_ordered_set
    ]
    full_rank = nuisance_basis.shape[1] + 1
    if n_obs - full_rank <= 0:
        raise ValueError(
            "Final regression requires positive residual degrees of freedom "
            f"(n_obs={n_obs}, rank={full_rank})."
        )

    const_series = pd.Series(1.0, index=X_final_df.index, name=const_name)
    design_pieces: list[pd.Series | pd.DataFrame] = [const_series, treatment_series]
    if kept_nuisance_cols:
        design_pieces.append(nuisance_df[kept_nuisance_cols])
    X_design = pd.concat(design_pieces, axis=1)

    kept_nuisance_set = {str(col) for col in kept_nuisance_cols}
    kept_fe_dummies, absorbed_fe_labels = _compute_absorbed_fe_labels(
        fe_dummy_names,
        fe_labels,
        kept_nuisance_set,
    )
    dropped_controls = [
        str(col)
        for col in nuisance_df.columns
        if str(col) not in kept_nuisance_set and str(col) not in fe_dummy_set
    ]
    dropped_fe = [
        (fe_col, n_gen - n_abs)
        for (fe_col, n_gen), (_, n_abs) in zip(
            fe_labels, absorbed_fe_labels, strict=True
        )
        if n_gen > n_abs
    ]
    _warn_dropped_collinear_nuisance(dropped_controls, dropped_fe)

    fin_reg_fit = _fit_equilibrated_ols(
        y_vec,
        X_design,
        cov_type=cov_type,
        cluster_groups=cluster_groups,
    )

    fin_reg_fit.summary = MethodType(
        lambda self: build_summary_with_fe_notes(
            self,
            kept_fe_dummies,
            absorbed_fe_labels,
            treatment_name,
            fe_raw_labels=fe_labels,
            dropped_controls=dropped_controls,
        ),
        fin_reg_fit,
    )
    return fin_reg_fit
