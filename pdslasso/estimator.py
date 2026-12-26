"""Post-double-selection Lasso estimator for a single treatment effect.

Implements the procedure described in Belloni, Chernozhukov, and Hansen (2014)
to select controls via two Lasso fits and then estimate the treatment effect
with OLS using heteroskedasticity-robust or one-way cluster-robust standard
errors.

Algorithm overview:
1) Feasible Lasso: d on X with penalty loadings to select controls predictive of treatment.
2) Feasible Lasso: y on X with penalty loadings to select controls predictive of outcome.
3) OLS: y on d and the union of selected controls.

Example:
    from pdslasso import PDSLasso
    est = PDSLasso(data=df, y="y", d="d", control_cols=["x0", "x1"])
    res = est.fit()
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LassoCV
from statsmodels.regression.linear_model import RegressionResultsWrapper

from pdslasso.inference import fit_final_ols
from pdslasso.lasso import (
    FeasibleLassoResult,
    fit_feasible_lasso,
    validate_lasso_hyperparams,
    zero_absorbed_residuals,
)
from pdslasso.partial_out import (
    build_fixed_effects_with_labels,
    build_partial_out_matrix,
    partial_out,
)
from pdslasso.validation import (
    build_column_index,
    normalize_optional_columns,
    validate_cluster_groups,
    validate_column_roles,
    validate_controls,
    validate_outcome,
    validate_treatment,
    validate_treatment_identification,
)


class PDSData(NamedTuple):
    y: pd.Series
    d: pd.Series
    X: pd.DataFrame | None


class PDSLasso:
    """Post-double-selection Lasso estimator for a single treatment effect."""

    def __init__(
        self,
        data: pd.DataFrame,
        y: str,
        d: str,
        control_cols: list[str] | None = None,
        control_always_include: list[str] | str | None = None,
        fixed_effect_col: str | list[str] | None = None,
        lasso_penalty_cv: bool = False,
        penalty_c: float = 1.1,
        penalty_gamma: float = 0.05,
        penalty_sigma: float | None = None,
        feasible_lasso_max_iter: int = 6,
        feasible_lasso_tol: float = 1e-4,
        feasible_lasso_eps: float = 1e-12,
        cov_type: str | None = "HC1",
        cluster_cov: str | None = None,
    ):
        """Initialize the estimator with data columns and penalty settings.

        Args:
            data: Input DataFrame containing outcome, treatment, and controls.
                The treatment column may contain binary or continuous finite
                real numeric values.
            y: Column name for the outcome variable.
            d: Column name for a binary or continuous treatment variable. The
                column must contain finite real numeric or Boolean values.
            control_cols: Column names for candidate controls. The outcome and
                treatment columns cannot be included. If None, fit OLS with
                only the treatment variable.
            control_always_include: Column names for controls that should always be
                included in the final OLS step (I3 in the paper) and partialed
                out in the Lasso steps. A single column name can be passed as a
                string.
            fixed_effect_col: Optional column name for fixed effects. This column
                is one-hot-encoded and included as a non-penalized control in
                both Lasso steps (via partialing out) and the final OLS step.
            lasso_penalty_cv: If True, use cross-validation to select the Lasso
                penalty; otherwise use the parametric penalty from Belloni et al.
            penalty_c: Positive constant for the parametric penalty formula.
            penalty_gamma: Value in (0, 1) for the parametric penalty formula.
            penalty_sigma: Optional fixed sigma for the parametric penalty.
                Currently unused with feasible Lasso; retained for compatibility.
            feasible_lasso_max_iter: Maximum iterations for feasible Lasso loadings.
            feasible_lasso_tol: Tolerance for feasible Lasso loading convergence.
            feasible_lasso_eps: Floor to avoid zero penalty loadings.
            cov_type: Type of covariance matrix to use for inference.
            cluster_cov: Optional column name for one-way clustered standard
                errors in the final OLS regression. This overrides cov_type but
                does not make the Lasso penalty loadings cluster-aware.
        Raises:
            ValueError: If column roles conflict or contain duplicate names.
                Column presence, uniqueness, numeric dtypes, finite values,
                fixed-effect/cluster labels, and treatment identification are
                validated when fit is called.
        """
        self.data = data
        self.y = y
        self.d = d
        self.control_cols = None if control_cols is None else list(control_cols)
        self.control_always_include = normalize_optional_columns(control_always_include)
        self.fixed_effect_col = normalize_optional_columns(fixed_effect_col)

        self.lasso_penalty = lasso_penalty_cv
        self.penalty_c = penalty_c
        self.penalty_gamma = penalty_gamma
        self.penalty_sigma = penalty_sigma
        self.feasible_lasso_max_iter = feasible_lasso_max_iter
        self.feasible_lasso_tol = feasible_lasso_tol
        self.feasible_lasso_eps = feasible_lasso_eps
        self.cov_type = cov_type
        self.cluster_cov = cluster_cov
        self._last_lasso_result: FeasibleLassoResult | None = None

        validate_column_roles(
            y=self.y,
            d=self.d,
            control_cols=self.control_cols,
            control_always_include=self.control_always_include,
            fixed_effect_col=self.fixed_effect_col,
        )

    def __repr__(self) -> str:
        return (
            f"PDS-Lasso class with dependent variable {self.y}, "
            f"variable of interest {self.d}"
        )

    def prep_data(self) -> PDSData:
        """Prepare and return validated float64 response, treatment, and controls."""
        column_index = build_column_index(self.data)
        y_vec = validate_outcome(self.data, self.y, column_index=column_index)
        d_vec = validate_treatment(self.data, self.d, column_index=column_index)
        controls_df = validate_controls(
            self.data,
            self.control_cols,
            self.control_always_include,
            column_index=column_index,
        )
        X_ctrl = None if self.control_cols is None else controls_df[self.control_cols]
        return PDSData(y=y_vec, d=d_vec, X=X_ctrl)

    def _ordered_selected_controls(
        self,
        selected_cols_d_on_X: list[str],
        selected_cols_y_on_X: list[str],
    ) -> list[str]:
        """Return the selected-control union in stable user-supplied order."""
        selected = set(
            selected_cols_d_on_X + selected_cols_y_on_X + self.control_always_include
        )
        ordered_candidates = [] if self.control_cols is None else self.control_cols
        ordered_pool = ordered_candidates + self.control_always_include
        return list(dict.fromkeys(col for col in ordered_pool if col in selected))

    def _run_lasso(
        self,
        X_ctrl: np.ndarray | pd.DataFrame,
        y_vec: np.ndarray | pd.Series,
        feature_names: list[str],
    ) -> tuple[Lasso | LassoCV, list[str]]:
        """Run feasible Lasso with penalty loadings and return fitted model and selected controls."""
        result = fit_feasible_lasso(
            X_ctrl=X_ctrl,
            y_vec=y_vec,
            feature_names=feature_names,
            lasso_penalty_cv=self.lasso_penalty,
            penalty_c=self.penalty_c,
            penalty_gamma=self.penalty_gamma,
            max_iter=self.feasible_lasso_max_iter,
            tol=self.feasible_lasso_tol,
            eps=self.feasible_lasso_eps,
        )
        self._last_lasso_result = result
        return result.model, result.selected

    def _run_lasso_stage(
        self,
        X_ctrl: pd.DataFrame,
        y_vec: pd.Series,
        feature_names: list[str],
    ) -> tuple[
        Lasso | LassoCV | None,
        list[str],
        pd.Series | None,
        bool | None,
        int | None,
    ]:
        """Run a single feasible-Lasso selection stage and capture stage diagnostics."""
        self._last_lasso_result = None
        lasso_model, selected_cols = self._run_lasso(
            X_ctrl=X_ctrl,
            y_vec=y_vec,
            feature_names=feature_names,
        )
        stage_res = self._last_lasso_result
        self._last_lasso_result = None
        if stage_res is None:
            return lasso_model, selected_cols, None, None, None
        loadings_series = pd.Series(
            stage_res.loadings,
            index=feature_names,
            dtype=float,
        )
        return (
            lasso_model,
            selected_cols,
            loadings_series,
            stage_res.converged,
            stage_res.n_iter,
        )

    def fit(self) -> RegressionResultsWrapper:
        """Fit the post-double-selection model and return the final regression.

        Returns:
            Statsmodels OLS results using cov_type, or one-way cluster-robust
            standard errors when cluster_cov is provided.

        Raises:
            KeyError: If outcome, treatment, control, always-include, or fixed
                effect columns are missing from data.
            ValueError: If required columns are duplicated, non-numeric,
                non-finite, contain missing fixed-effect or cluster labels,
                treatment identification fails, or feasible Lasso
                hyperparameters are invalid.
        """
        column_index = build_column_index(self.data)
        d_vec = validate_treatment(self.data, self.d, column_index=column_index)
        y_vec = validate_outcome(self.data, self.y, column_index=column_index)
        controls_df = validate_controls(
            self.data,
            self.control_cols,
            self.control_always_include,
            column_index=column_index,
        )
        cluster_groups = validate_cluster_groups(
            self.data, self.cluster_cov, column_index=column_index
        )

        # Build partialling-out matrix to residualize y, d, X for Lasso steps
        # (always-include controls and fixed effects).
        control_always_include = list(self.control_always_include)
        fe_matrix, fe_labels = build_fixed_effects_with_labels(
            self.data,
            self.fixed_effect_col,
            column_index=column_index,
        )
        partial_out_matrix = build_partial_out_matrix(
            self.data,
            self.control_cols,
            control_always_include,
            fe_matrix,
            controls_df=controls_df,
        )
        validate_treatment_identification(
            d_vec,
            self.d,
            partial_out_matrix,
            "partialled-out treatment equation",
        )

        lasso_1: Lasso | LassoCV | None = None
        lasso_2: Lasso | LassoCV | None = None
        loadings_1: pd.Series | None = None
        loadings_2: pd.Series | None = None
        converged_1: bool | None = None
        converged_2: bool | None = None
        n_iter_1: int | None = None
        n_iter_2: int | None = None

        # No controls => simple OLS
        if self.control_cols is None:
            selected_conts = self._ordered_selected_controls([], [])
        else:
            validate_lasso_hyperparams(
                lasso_penalty_cv=self.lasso_penalty,
                penalty_c=self.penalty_c,
                penalty_gamma=self.penalty_gamma,
                max_iter=self.feasible_lasso_max_iter,
                tol=self.feasible_lasso_tol,
                eps=self.feasible_lasso_eps,
            )
            # Controls for Lasso (excluding always-include controls)
            always_include_set = set(control_always_include)
            lasso_cols = [
                col for col in self.control_cols if col not in always_include_set
            ]
            X_lasso = controls_df[lasso_cols]

            # Residualize X, y, d with respect to FE and always-included controls
            n_nuisance = (
                1
                if partial_out_matrix is None
                else int(partial_out_matrix.shape[1]) + 1
            )
            X_lasso_resid = partial_out(X_lasso, partial_out_matrix)
            y_resid = partial_out(y_vec, partial_out_matrix)
            d_resid = partial_out(d_vec, partial_out_matrix)
            assert isinstance(X_lasso_resid, pd.DataFrame)
            assert isinstance(y_resid, pd.Series)
            assert isinstance(d_resid, pd.Series)
            X_lasso_clean = zero_absorbed_residuals(
                X_lasso_resid, X_lasso, n_nuisance=n_nuisance
            )
            y_resid_clean = zero_absorbed_residuals(
                y_resid, y_vec, n_nuisance=n_nuisance
            )
            assert isinstance(X_lasso_clean, pd.DataFrame)
            assert isinstance(y_resid_clean, pd.Series)

            if lasso_cols:
                # Lasso 1: treatment on candidate controls
                (
                    lasso_1,
                    selected_cols_d_on_X,
                    loadings_1,
                    converged_1,
                    n_iter_1,
                ) = self._run_lasso_stage(
                    X_ctrl=X_lasso_clean,
                    y_vec=d_resid,
                    feature_names=lasso_cols,
                )
                # Lasso 2: outcome on candidate controls
                (
                    lasso_2,
                    selected_cols_y_on_X,
                    loadings_2,
                    converged_2,
                    n_iter_2,
                ) = self._run_lasso_stage(
                    X_ctrl=X_lasso_clean,
                    y_vec=y_resid_clean,
                    feature_names=lasso_cols,
                )
            else:
                selected_cols_d_on_X = []
                selected_cols_y_on_X = []

            # Preserve candidate-control order, then append always-included
            # controls that were not listed as candidates.
            selected_conts = self._ordered_selected_controls(
                selected_cols_d_on_X,
                selected_cols_y_on_X,
            )

        # Assemble final regression design: treatment + selected controls + FE
        X_final_pieces: list[pd.Series | pd.DataFrame] = [d_vec]
        if selected_conts:
            X_final_pieces.append(controls_df[selected_conts])
        fe_dummy_names: list[str] = []
        if fe_matrix is not None:
            X_final_pieces.append(fe_matrix)
            fe_dummy_names = list(fe_matrix.columns)
        X_final_df = pd.concat(X_final_pieces, axis=1)
        validate_treatment_identification(
            d_vec,
            self.d,
            X_final_df.drop(columns=self.d),
            "final regression",
        )

        fin_reg_fit = fit_final_ols(
            y_vec,
            X_final_df,
            treatment_name=self.d,
            fe_dummy_names=fe_dummy_names,
            fe_labels=fe_labels,
            cov_type=self.cov_type,
            cluster_groups=cluster_groups,
        )

        self.first_stage_lasso = lasso_1
        self.second_stage_lasso = lasso_2
        self.first_stage_loadings = loadings_1
        self.second_stage_loadings = loadings_2
        self.first_stage_converged = converged_1
        self.second_stage_converged = converged_2
        self.first_stage_n_iter = n_iter_1
        self.second_stage_n_iter = n_iter_2
        self.final_regression = fin_reg_fit
        self.selected_controls = selected_conts
        return fin_reg_fit
