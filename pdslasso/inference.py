"""Final-stage OLS estimation and summary formatting helpers."""

from types import MethodType

import pandas as pd
import statsmodels.api as sm
from statsmodels.iolib.summary import Summary
from statsmodels.regression.linear_model import RegressionResultsWrapper


def build_summary_with_fe_notes(
    results: RegressionResultsWrapper,
    fe_dummy_names: list[str],
    fe_labels: list[tuple[str, int]],
    treatment_name: str,
) -> Summary:
    """Return a statsmodels summary with FE coefficient rows removed."""
    summary = results._results.summary()
    if not fe_dummy_names and not fe_labels:
        summary.add_extra_txt(
            [
                "OLS with PDS-selected variables and full regressor set.",
                f"Standard errors and t statistics valid for the following variables only: {treatment_name}.",
            ]
        )
        return summary

    param_table = summary.tables[1]
    filtered_rows = [
        row for row in param_table if not row.data or row.data[0] not in fe_dummy_names
    ]
    param_table[:] = filtered_rows

    extra_txt = [
        "OLS with PDS-selected variables and full regressor set.",
        f"Standard errors and t statistics valid for the following variables only: {treatment_name}.",
    ]
    # To-Do: actually count how many dummies were absorbed for each FE column and report that in the summary notes
    # currently we only count number of dummies generated in OHE (but columns may be dropped due to multi-colinearity)
    for fe_col, n_dummies in fe_labels:
        if n_dummies > 0:
            extra_txt.append(
                f"Includes FE for {fe_col} ({n_dummies} absorbed dummies)."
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
    cov_type: str | None = "HC1",
    cluster_groups: pd.Series | None = None,
) -> RegressionResultsWrapper:
    """Fit the final OLS regression and attach FE-aware summary formatting."""
    X_final_vec = sm.add_constant(X_final_df, has_constant="add")
    fin_reg = sm.OLS(y_vec, X_final_vec)

    if cluster_groups is not None:
        fin_reg_fit = fin_reg.fit(
            cov_type="cluster",
            cov_kwds={"groups": cluster_groups},
        )
    elif cov_type is not None:
        fin_reg_fit = fin_reg.fit(cov_type=cov_type)
    else:
        fin_reg_fit = fin_reg.fit()

    fin_reg_fit.summary = MethodType(
        lambda self: build_summary_with_fe_notes(
            self,
            fe_dummy_names,
            fe_labels,
            treatment_name,
        ),
        fin_reg_fit,
    )
    return fin_reg_fit
