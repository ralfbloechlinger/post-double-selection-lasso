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

import math
from statistics import NormalDist
from types import MethodType
from typing import NamedTuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import Lasso, LassoCV
from statsmodels.iolib.summary import Summary
from statsmodels.regression.linear_model import RegressionResultsWrapper


class PDSData(NamedTuple):
    y: pd.Series
    d: pd.Series
    X: pd.DataFrame | None


def _build_summary_with_fe_notes(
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
        if control_always_include is None:
            self.control_always_include = []
        elif isinstance(control_always_include, str):
            self.control_always_include = [control_always_include]
        else:
            self.control_always_include = list(control_always_include)
        if fixed_effect_col is None:
            self.fixed_effect_col = []
        elif isinstance(fixed_effect_col, str):
            self.fixed_effect_col = [fixed_effect_col]
        else:
            self.fixed_effect_col = list(fixed_effect_col)

        self.lasso_penalty = lasso_penalty_cv
        self.penalty_c = penalty_c
        self.penalty_gamma = penalty_gamma
        self.penalty_sigma = penalty_sigma
        self.feasible_lasso_max_iter = feasible_lasso_max_iter
        self.feasible_lasso_tol = feasible_lasso_tol
        self.feasible_lasso_eps = feasible_lasso_eps
        self.cov_type = cov_type
        self.cluster_cov = cluster_cov

        # checks on column names and overlaps
        if self.y == self.d:
            raise ValueError("Outcome and treatment columns must be distinct.")
        if self.control_cols is not None and self.y in self.control_cols:
            raise ValueError(f"control_cols cannot contain outcome column {self.y!r}.")
        if self.control_cols is not None and self.d in self.control_cols:
            raise ValueError(
                f"control_cols cannot contain treatment column {self.d!r}."
            )
        if any(col in self.control_always_include for col in [self.y, self.d]):
            raise ValueError(
                "control_always_include cannot contain the outcome or treatment variable."
            )
        if any(col in [self.y, self.d] for col in self.fixed_effect_col):
            raise ValueError(
                "fixed_effect_col cannot be the outcome or treatment variable."
            )
        if any(
            fe_col in self.control_always_include for fe_col in self.fixed_effect_col
        ):
            raise ValueError(
                "fixed_effect_col should not be included in control_always_include."
            )
        if self.control_cols is not None and any(
            fe_col in self.control_cols for fe_col in self.fixed_effect_col
        ):
            raise ValueError(
                "fixed_effect_col should not be listed in control_cols; pass it separately."
            )
        if self.control_cols is not None and len(set(self.control_cols)) != len(
            self.control_cols
        ):
            raise ValueError("control_cols cannot contain duplicate column names.")
        if len(set(self.control_always_include)) != len(self.control_always_include):
            raise ValueError(
                "control_always_include cannot contain duplicate column names."
            )
        if len(set(self.fixed_effect_col)) != len(self.fixed_effect_col):
            raise ValueError("fixed_effect_col cannot contain duplicate column names.")

    def __repr__(self) -> str:
        repr_str = f"PDS-Lasso class with dependent variable {self.y}, variable of interest {self.d}"
        return repr_str

    def _build_column_index(self) -> dict[object, list[int]]:
        """Map each DataFrame column label to its integer positions in one pass."""
        positions: dict[object, list[int]] = {}
        for idx, col in enumerate(self.data.columns):
            positions.setdefault(col, []).append(idx)
        return positions

    @staticmethod
    def _is_real_numeric_dtype(dtype: object) -> bool:
        """Return True for real numeric or Boolean pandas/NumPy dtypes."""
        return (
            pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
        ) and not pd.api.types.is_complex_dtype(dtype)

    def _get_unique_column_position(
        self,
        col: str,
        role: str,
        *,
        column_index: dict[object, list[int]] | None = None,
        missing_exc: type[Exception] = KeyError,
    ) -> int:
        """Return the sole integer column position for ``col`` after validating."""
        index_map = self._build_column_index() if column_index is None else column_index
        positions = index_map.get(col)
        if not positions:
            raise missing_exc(f"{role} column {col!r} not found in data.")
        if len(positions) > 1:
            raise ValueError(
                f"{role} column {col!r} must identify exactly one DataFrame column."
            )
        return positions[0]

    def _get_unique_column(
        self,
        col: str,
        role: str,
        *,
        column_index: dict[object, list[int]] | None = None,
        missing_exc: type[Exception] = KeyError,
    ) -> pd.Series:
        """Return a single Series after checking column existence and uniqueness."""
        pos = self._get_unique_column_position(
            col,
            role,
            column_index=column_index,
            missing_exc=missing_exc,
        )
        series = self.data.iloc[:, pos]
        assert isinstance(series, pd.Series)
        return series

    def _validate_numeric_column(
        self,
        col: str,
        role: str,
        *,
        column_index: dict[object, list[int]] | None = None,
    ) -> pd.Series:
        """Validate and convert a real numeric or Boolean column to float64."""
        series = self._get_unique_column(col, role, column_index=column_index)
        if not self._is_real_numeric_dtype(series.dtype):
            raise ValueError(f"{role} column {col!r} must contain real numeric values.")

        values = series.to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all():
            raise ValueError(
                f"{role} column {col!r} contains missing or non-finite values."
            )
        return pd.Series(values, index=series.index, name=col)

    def _validate_outcome(
        self,
        *,
        column_index: dict[object, list[int]] | None = None,
    ) -> pd.Series:
        """Return validated outcome values as float64."""
        outcome = self._validate_numeric_column(
            self.y, "Outcome", column_index=column_index
        )
        if outcome.size == 0:
            raise ValueError(
                f"Outcome column {self.y!r} must contain at least one observation."
            )
        return outcome

    def _validate_controls(
        self,
        *,
        column_index: dict[object, list[int]] | None = None,
    ) -> pd.DataFrame:
        """Validate and normalize all candidate and always-include controls."""
        ordered_candidates = [] if self.control_cols is None else self.control_cols
        ordered_all = list(
            dict.fromkeys(ordered_candidates + self.control_always_include)
        )
        if not ordered_all:
            return pd.DataFrame(index=self.data.index)

        index_map = self._build_column_index() if column_index is None else column_index
        candidate_set = set(ordered_candidates)
        dtypes = self.data.dtypes.to_numpy()
        col_positions: list[int] = []
        roles: list[str] = []
        for col in ordered_all:
            role = "Control" if col in candidate_set else "Always-include control"
            pos = self._get_unique_column_position(col, role, column_index=index_map)
            if not self._is_real_numeric_dtype(dtypes[pos]):
                raise ValueError(
                    f"{role} column {col!r} must contain real numeric values."
                )
            col_positions.append(pos)
            roles.append(role)

        values = self.data.iloc[:, col_positions].to_numpy(dtype=float, na_value=np.nan)
        finite_cols = np.isfinite(values).all(axis=0)
        if not finite_cols.all():
            bad_idx = int(np.flatnonzero(~finite_cols)[0])
            raise ValueError(
                f"{roles[bad_idx]} column {ordered_all[bad_idx]!r} contains "
                "missing or non-finite values."
            )
        return pd.DataFrame(values, index=self.data.index, columns=ordered_all)

    def prep_data(self) -> PDSData:
        """Prepare and return validated float64 response, treatment, and controls."""
        column_index = self._build_column_index()
        y_vec = self._validate_outcome(column_index=column_index)
        d_vec = self._validate_treatment(column_index=column_index)
        controls_df = self._validate_controls(column_index=column_index)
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

    def _validate_treatment(
        self,
        *,
        column_index: dict[object, list[int]] | None = None,
    ) -> pd.Series:
        """Return treatment as floats after validating its data contract."""
        treatment = self._validate_numeric_column(
            self.d, "Treatment", column_index=column_index
        )
        treatment_values = treatment.to_numpy(dtype=float)
        if treatment_values.size == 0 or np.all(
            treatment_values == treatment_values[0]
        ):
            raise ValueError(
                f"Treatment column {self.d!r} must vary across observations."
            )
        return treatment

    def _validate_treatment_identification(
        self,
        treatment: pd.Series,
        nuisance: pd.DataFrame | None,
        context: str,
    ) -> None:
        """Require treatment to increase numerical rank over nuisance terms."""
        treatment_values = treatment.to_numpy(dtype=float).reshape(-1, 1)
        if nuisance is None or nuisance.shape[1] == 0:
            nuisance_values = np.ones((len(treatment), 1))
        else:
            nuisance_values = sm.add_constant(
                nuisance,
                has_constant="add",
            ).to_numpy(dtype=float)

        nuisance_rank = np.linalg.matrix_rank(nuisance_values)
        full_rank = np.linalg.matrix_rank(
            np.column_stack([nuisance_values, treatment_values])
        )
        if full_rank <= nuisance_rank:
            raise ValueError(
                f"Treatment column {self.d!r} is not identified in the {context}."
            )

    def _validate_cluster_groups(
        self,
        *,
        column_index: dict[object, list[int]] | None = None,
    ) -> pd.Series | None:
        """Return validated one-way cluster identifiers for final inference."""
        if self.cluster_cov is None:
            return None
        groups = self._get_unique_column(
            self.cluster_cov,
            "Cluster",
            column_index=column_index,
            missing_exc=ValueError,
        )
        if groups.isna().any():
            raise ValueError(
                f"Cluster column {self.cluster_cov!r} contains missing values."
            )
        if groups.nunique() < 2:
            raise ValueError(
                f"Cluster column {self.cluster_cov!r} must contain at least "
                "two distinct clusters."
            )
        return groups

    def _validate_fixed_effect_column(
        self,
        fe_col_name: str,
        *,
        column_index: dict[object, list[int]] | None = None,
    ) -> pd.Series:
        """Validate a fixed effect column and return it as categorical values."""
        fe_raw = self._get_unique_column(
            fe_col_name, "Fixed effect", column_index=column_index
        )
        if fe_raw.isna().any():
            raise ValueError(
                f"Fixed effect column {fe_col_name!r} contains missing values."
            )
        if not isinstance(fe_raw.dtype, pd.CategoricalDtype):
            fe_raw = fe_raw.astype("category")
        return fe_raw

    def _build_fixed_effects_with_labels(
        self,
        *,
        column_index: dict[object, list[int]] | None = None,
    ) -> tuple[pd.DataFrame | None, list[tuple[str, int]]]:
        """Validate and one-hot-encode fixed effect columns with dummy counts."""
        if not self.fixed_effect_col:
            return None, []

        index_map = self._build_column_index() if column_index is None else column_index
        all_fe_dummies = []
        fe_labels: list[tuple[str, int]] = []
        for fe_col_name in self.fixed_effect_col:  # fixed_effect_col is always a list
            fe_cat = self._validate_fixed_effect_column(
                fe_col_name, column_index=index_map
            )
            dummies = pd.get_dummies(
                fe_cat, prefix=fe_col_name, drop_first=True
            ).astype(float)
            fe_labels.append((fe_col_name, dummies.shape[1]))
            if dummies.shape[1] > 0:
                all_fe_dummies.append(dummies)

        if not all_fe_dummies:
            return None, fe_labels
        return pd.concat(all_fe_dummies, axis=1), fe_labels

    def _build_fixed_effects(self) -> pd.DataFrame | None:
        """
        Convert fixed effect column(s) to one-hot-encoded DataFrame.
        """
        fe_matrix, _ = self._build_fixed_effects_with_labels()
        return fe_matrix

    def _build_partial_out_matrix(
        self,
        control_always_include: list[str],
        fe_matrix: pd.DataFrame | None,
        controls_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame | None:
        """
        Build matrix of variables to partial out in Lasso steps:
        - always-include controls
        - fixed effects
        """
        pieces = []
        if control_always_include:
            source = self._validate_controls() if controls_df is None else controls_df
            pieces.append(source[control_always_include])
        if fe_matrix is not None:
            pieces.append(fe_matrix)
        if not pieces:
            return None
        return pd.concat(pieces, axis=1)

    def _partial_out(
        self,
        values: pd.Series | pd.DataFrame | np.ndarray,
        fe_matrix: pd.DataFrame | None,
    ) -> pd.Series | pd.DataFrame | np.ndarray:
        """
        Partial out a constant and any non-penalized controls using OLS.

        Fixed effects and always-include controls must be included in fe_matrix.
        The constant is always removed so downstream Lasso fits can consistently
        use fit_intercept=False.
        Logic follows from Frisch-Waugh-Lovell.
        Values may be a matrix or vector (DataFrame, Series, or ndarray).
        """
        # convert values to numpy array with correct shape for least squares
        if isinstance(values, pd.Series):
            y_mat = values.to_numpy(dtype=float).reshape(-1, 1)
        elif isinstance(values, pd.DataFrame):
            y_mat = values.to_numpy(dtype=float)
        else:
            y_mat = np.asarray(values, dtype=float)
            if y_mat.ndim == 1:
                y_mat = y_mat.reshape(-1, 1)

        if fe_matrix is None:
            design = np.ones((y_mat.shape[0], 1), dtype=float)
        else:
            design = sm.add_constant(fe_matrix, has_constant="add").to_numpy(
                dtype=float
            )

        coef, _, _, _ = np.linalg.lstsq(design, y_mat, rcond=None)
        resid = y_mat - design @ coef

        # return residuals in same format as input values
        if isinstance(values, pd.Series):
            return pd.Series(resid.ravel(), index=values.index, name=values.name)
        if isinstance(values, pd.DataFrame):
            return pd.DataFrame(resid, index=values.index, columns=values.columns)
        if resid.shape[1] == 1:
            return resid.ravel()
        return resid

    def _estimate_sigma(self, y_vec: np.ndarray | pd.Series) -> float:
        """Estimate sigma for the parametric penalty if not provided."""
        if self.penalty_sigma is not None:
            return float(self.penalty_sigma)
        return float(np.std(y_vec, ddof=1))

    def _penalty_level(self, n_obs: int, n_ctrl: int) -> float:
        """Compute parametric penalty level from Belloni et al. (2014), eq. (2.12)."""
        if not 0 < self.penalty_gamma < 1:
            raise ValueError("penalty_gamma must be between 0 and 1.")
        if self.penalty_c <= 0:
            raise ValueError("penalty_c must be positive.")
        if n_ctrl <= 0:
            raise ValueError("n_ctrl must be positive.")
        quantile = NormalDist().inv_cdf(1 - self.penalty_gamma / (2 * n_ctrl))
        return 2 * self.penalty_c * math.sqrt(n_obs) * quantile

    def _post_lasso_residuals(
        self,
        X_ctrl: np.ndarray,
        y_vec: np.ndarray,
        selected_idx: np.ndarray,
    ) -> np.ndarray:
        """Compute residuals from inputs already residualized on a constant."""
        if selected_idx.size == 0:
            return y_vec
        X_sel = X_ctrl[:, selected_idx]
        coef, _, _, _ = np.linalg.lstsq(X_sel, y_vec, rcond=None)
        return y_vec - X_sel @ coef

    def _run_lasso(
        self,
        X_ctrl: np.ndarray | pd.DataFrame,
        y_vec: np.ndarray | pd.Series,
        feature_names: list[str],
    ) -> tuple[Lasso | LassoCV, list[str]]:
        """Run feasible Lasso with penalty loadings and return fitted model and selected controls."""
        X_mat = np.asarray(X_ctrl)
        y_arr = np.asarray(y_vec).ravel()
        if X_mat.ndim == 1:
            X_mat = X_mat.reshape(-1, 1)
        n_obs, n_ctrl = X_mat.shape
        if n_ctrl == 0:
            return Lasso(alpha=0.0), []

        # Inputs are residualized on a constant and any non-penalized controls.
        # The empty initial model on these residualized inputs therefore needs no
        # additional intercept.
        loadings = np.sqrt(np.mean((X_mat**2) * (y_arr[:, None] ** 2), axis=0))
        loadings = np.maximum(loadings, self.feasible_lasso_eps)

        # initialize now to handle 0 iteration case
        last_fit: Lasso | LassoCV | None = None
        last_beta = np.zeros(n_ctrl)
        # iterate until loadings converge or max iterations are reached
        for _ in range(self.feasible_lasso_max_iter):
            X_scaled = X_mat / loadings
            # Use CV to select alpha if lasso_penalty_cv is True, otherwise use parametric penalty level
            if self.lasso_penalty:
                lasso_fit = LassoCV(fit_intercept=False, max_iter=10000).fit(
                    X=X_scaled,
                    y=y_arr,
                )
                theta_hat = lasso_fit.coef_
            else:
                penalty_level = self._penalty_level(n_obs, n_ctrl)
                alpha = penalty_level / (2 * n_obs)
                lasso_fit = Lasso(alpha=alpha, fit_intercept=False, max_iter=10000).fit(
                    X=X_scaled,
                    y=y_arr,
                )
                theta_hat = lasso_fit.coef_

            beta_hat = theta_hat / loadings
            selected_idx = np.flatnonzero(beta_hat)
            s_k = selected_idx.size
            resid = self._post_lasso_residuals(X_mat, y_arr, selected_idx)

            loadings_new = np.sqrt(np.mean((X_mat**2) * (resid[:, None] ** 2), axis=0))
            loadings_new *= math.sqrt(n_obs / max(n_obs - s_k, 1))  # df correction
            loadings_new = np.maximum(loadings_new, self.feasible_lasso_eps)

            last_fit = lasso_fit
            last_beta = beta_hat
            if np.max(np.abs(loadings_new - loadings)) <= self.feasible_lasso_tol:
                loadings = loadings_new
                break
            loadings = loadings_new

        selected = [
            col for col, c in zip(feature_names, last_beta, strict=True) if c != 0
        ]
        if last_fit is None:
            last_fit = Lasso(alpha=0.0, fit_intercept=False)
        return last_fit, selected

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
                treatment identification fails, or penalty settings are invalid
                when using the parametric penalty (see _run_lasso).
        """

        column_index = self._build_column_index()
        d_vec = self._validate_treatment(column_index=column_index)
        y_vec = self._validate_outcome(column_index=column_index)
        controls_df = self._validate_controls(column_index=column_index)
        cluster_groups = self._validate_cluster_groups(column_index=column_index)

        # build partialling out matrix to residualise y,d,X for Lasso steps
        # partialling out always-include controls and fixed effects
        control_always_include = list(self.control_always_include)
        fe_matrix, fe_labels = self._build_fixed_effects_with_labels(
            column_index=column_index
        )
        partial_out_matrix = self._build_partial_out_matrix(
            control_always_include, fe_matrix, controls_df
        )
        self._validate_treatment_identification(
            d_vec,
            partial_out_matrix,
            "partialled-out treatment equation",
        )

        # no controls => simple OLS
        if self.control_cols is None:
            selected_conts = self._ordered_selected_controls([], [])

        else:
            # controls for lasso (excluding always-include controls)
            always_include_set = set(control_always_include)
            lasso_cols = [
                col for col in self.control_cols if col not in always_include_set
            ]
            X_lasso = controls_df[lasso_cols]

            # Residualise each of X,y,d with respect to FE and always included controls
            X_lasso_resid = self._partial_out(X_lasso, partial_out_matrix)
            y_resid = self._partial_out(y_vec, partial_out_matrix)
            d_resid = self._partial_out(d_vec, partial_out_matrix)

            if lasso_cols:
                # Lasso 1: treatment on all other controls
                lasso_1, selected_cols_d_on_X = self._run_lasso(
                    X_ctrl=X_lasso_resid,
                    y_vec=d_resid,
                    feature_names=lasso_cols,
                )
                # Lasso 2: outcome on all other controls
                lasso_2, selected_cols_y_on_X = self._run_lasso(
                    X_ctrl=X_lasso_resid,
                    y_vec=y_resid,
                    feature_names=lasso_cols,
                )

            else:
                lasso_1 = None
                lasso_2 = None
                selected_cols_d_on_X = []
                selected_cols_y_on_X = []

            self.first_stage_lasso = lasso_1
            self.second_stage_lasso = lasso_2

            # Preserve candidate-control order, then append always-included
            # controls that were not listed as candidates.
            selected_conts = self._ordered_selected_controls(
                selected_cols_d_on_X,
                selected_cols_y_on_X,
            )

        # final matrix of X: variable of interest plus selected contrs
        X_final_pieces: list[pd.Series | pd.DataFrame] = [d_vec]
        if selected_conts:
            X_final_pieces.append(controls_df[selected_conts])
        fe_dummy_names: list[str] = []
        if fe_matrix is not None:
            X_final_pieces.append(fe_matrix)
            fe_dummy_names = list(fe_matrix.columns)
        X_final_df = pd.concat(X_final_pieces, axis=1)
        self._validate_treatment_identification(
            d_vec,
            X_final_df.drop(columns=self.d),
            "final regression",
        )
        X_final_vec = sm.add_constant(X_final_df, has_constant="add")

        # fit object
        fin_reg = sm.OLS(y_vec, X_final_vec)
        if cluster_groups is not None:
            fin_reg_fit = fin_reg.fit(
                cov_type="cluster",
                cov_kwds={"groups": cluster_groups},
            )
        elif self.cov_type is not None:
            fin_reg_fit = fin_reg.fit(cov_type=self.cov_type)
        else:
            fin_reg_fit = fin_reg.fit()

        self.final_regression = fin_reg_fit
        self.selected_controls = selected_conts
        treatment_name = self.d
        fin_reg_fit.summary = MethodType(
            lambda self: _build_summary_with_fe_notes(
                self,
                fe_dummy_names,
                fe_labels,
                treatment_name,
            ),
            fin_reg_fit,
        )

        return fin_reg_fit
