"""Feasible Lasso penalty level, loadings iteration, and selection helpers."""

import math
import warnings
from statistics import NormalDist
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LassoCV


class FeasibleLassoResult(NamedTuple):
    """Fitted stage Lasso model together with selection and convergence details."""

    model: Lasso | LassoCV
    selected: list[str]
    loadings: np.ndarray
    converged: bool
    n_iter: int
    max_rel_change: float


def _is_finite_real_number(value: object) -> bool:
    """Return True for non-Boolean finite real numbers."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(value))


def _relative_zero_tolerance(n_obs: int, n_cols: int) -> float:
    """Return a LAPACK-scaled relative tolerance for absorbed/zero-residual checks."""
    return float(max(n_obs, n_cols, 1)) * float(np.finfo(float).eps) * 10.0


def validate_lasso_hyperparams(
    *,
    lasso_penalty_cv: bool,
    penalty_c: float,
    penalty_gamma: float,
    max_iter: int,
    tol: float,
    eps: float,
) -> None:
    """Validate feasible Lasso hyperparameters before running selection."""
    if (
        isinstance(max_iter, bool)
        or not isinstance(max_iter, (int, np.integer))
        or int(max_iter) <= 0
    ):
        raise ValueError("max_iter must be a positive integer.")
    if not _is_finite_real_number(tol) or float(tol) < 0.0:
        raise ValueError("tol must be non-negative and finite.")
    if not _is_finite_real_number(eps) or float(eps) <= 0.0:
        raise ValueError("eps must be positive and finite.")
    if not lasso_penalty_cv:
        if not _is_finite_real_number(penalty_gamma) or not (
            0.0 < float(penalty_gamma) < 1.0
        ):
            raise ValueError("penalty_gamma must be between 0 and 1.")
        if not _is_finite_real_number(penalty_c) or float(penalty_c) <= 0.0:
            raise ValueError("penalty_c must be positive and finite.")


def penalty_level(
    n_obs: int,
    n_ctrl: int,
    penalty_c: float,
    penalty_gamma: float,
) -> float:
    """Compute parametric penalty level from Belloni et al. (2014), eq. (2.12)."""
    if (
        isinstance(n_obs, bool)
        or not isinstance(n_obs, (int, np.integer))
        or int(n_obs) <= 0
    ):
        raise ValueError("n_obs must be positive.")
    if (
        isinstance(n_ctrl, bool)
        or not isinstance(n_ctrl, (int, np.integer))
        or int(n_ctrl) <= 0
    ):
        raise ValueError("n_ctrl must be positive.")
    if not _is_finite_real_number(penalty_gamma) or not (
        0.0 < float(penalty_gamma) < 1.0
    ):
        raise ValueError("penalty_gamma must be between 0 and 1.")
    if not _is_finite_real_number(penalty_c) or float(penalty_c) <= 0.0:
        raise ValueError("penalty_c must be positive and finite.")
    quantile = NormalDist().inv_cdf(1.0 - float(penalty_gamma) / (2 * int(n_ctrl)))
    return 2.0 * float(penalty_c) * math.sqrt(int(n_obs)) * quantile


def safe_rms(vec: np.ndarray) -> float:
    """Compute root-mean-square without squaring overflow or underflow."""
    if vec.size == 0:
        return 0.0
    max_abs = float(np.max(np.abs(vec)))
    if max_abs == 0.0:
        return 0.0
    scaled = vec / max_abs
    return max_abs * math.sqrt(float(np.mean(scaled * scaled)))


def _is_absorbed_residual(
    resid_col: np.ndarray,
    raw_col: np.ndarray,
    *,
    tol: float,
    has_non_intercept_nuisance: bool,
) -> bool:
    """Return True if ``raw_col`` is constant or absorbed beyond the intercept."""
    if raw_col.size == 0 or np.all(raw_col == raw_col[0]):
        return True
    if not has_non_intercept_nuisance:
        return False
    centered_raw = raw_col - float(np.mean(raw_col))
    centered_rms = safe_rms(centered_raw)
    if centered_rms == 0.0:
        return True
    return safe_rms(resid_col) <= tol * centered_rms


def zero_absorbed_residuals(
    residual: pd.DataFrame | pd.Series,
    raw: pd.DataFrame | pd.Series,
    *,
    n_nuisance: int = 1,
) -> pd.DataFrame | pd.Series:
    """Zero out residualized columns absorbed by the partial-out basis."""
    has_non_intercept = n_nuisance > 1
    if isinstance(residual, pd.Series) and isinstance(raw, pd.Series):
        n_obs = len(residual)
        tol = _relative_zero_tolerance(n_obs, n_nuisance + 1)
        if _is_absorbed_residual(
            residual.to_numpy(dtype=float),
            raw.to_numpy(dtype=float),
            tol=tol,
            has_non_intercept_nuisance=has_non_intercept,
        ):
            return pd.Series(
                np.zeros(n_obs, dtype=float),
                index=residual.index,
                name=residual.name,
            )
        return residual

    assert isinstance(residual, pd.DataFrame) and isinstance(raw, pd.DataFrame)
    n_obs = len(residual)
    tol = _relative_zero_tolerance(n_obs, n_nuisance + 1)
    cleaned = residual.to_numpy(dtype=float, copy=True)
    raw_arr = raw.to_numpy(dtype=float)
    for col_idx in range(cleaned.shape[1]):
        if _is_absorbed_residual(
            cleaned[:, col_idx],
            raw_arr[:, col_idx],
            tol=tol,
            has_non_intercept_nuisance=has_non_intercept,
        ):
            cleaned[:, col_idx] = 0.0
    return pd.DataFrame(cleaned, index=residual.index, columns=residual.columns)


def post_lasso_residuals(
    X_ctrl: np.ndarray,
    y_vec: np.ndarray,
    selected_idx: np.ndarray,
) -> np.ndarray:
    """Compute Post-Lasso residuals from inputs already residualized on a constant."""
    y_arr = np.asarray(y_vec, dtype=float).ravel()
    if selected_idx.size == 0:
        return y_arr.copy()
    X_sel = np.asarray(X_ctrl, dtype=float)[:, selected_idx]
    col_scales = np.array(
        [safe_rms(X_sel[:, j]) for j in range(X_sel.shape[1])],
        dtype=float,
    )
    active = col_scales > 0.0
    if not np.any(active):
        return y_arr.copy()
    X_norm = X_sel[:, active] / col_scales[active]
    coef, _, _, _ = np.linalg.lstsq(X_norm, y_arr, rcond=None)
    return y_arr - X_norm @ coef


def _make_zero_lasso(n_ctrl: int) -> Lasso:
    """Create a zero-coefficient Lasso placeholder for degenerate or empty inputs."""
    model = Lasso(alpha=0.0, fit_intercept=False)
    model.coef_ = np.zeros(n_ctrl, dtype=float)
    model.intercept_ = 0.0
    return model


def fit_feasible_lasso(
    X_ctrl: np.ndarray | pd.DataFrame,
    y_vec: np.ndarray | pd.Series,
    feature_names: list[str],
    *,
    lasso_penalty_cv: bool = False,
    penalty_c: float = 1.1,
    penalty_gamma: float = 0.05,
    max_iter: int = 6,
    tol: float = 1e-4,
    eps: float = 1e-12,
) -> FeasibleLassoResult:
    """Run feasible Lasso with iterative penalty loadings and return full stage details.

    Inputs are internally normalized by per-column and response RMS so the
    weighted Lasso objective, loading floor, and relative convergence check are
    invariant to arbitrary positive rescalings of controls and responses.
    """
    validate_lasso_hyperparams(
        lasso_penalty_cv=lasso_penalty_cv,
        penalty_c=penalty_c,
        penalty_gamma=penalty_gamma,
        max_iter=max_iter,
        tol=tol,
        eps=eps,
    )
    max_iter_int = int(max_iter)
    tol_val = float(tol)
    eps_val = float(eps)

    X_mat = np.asarray(X_ctrl, dtype=float)
    y_arr = np.asarray(y_vec, dtype=float).ravel()
    if X_mat.ndim == 1:
        X_mat = X_mat.reshape(-1, 1)
    n_obs, n_ctrl = X_mat.shape

    if len(feature_names) != n_ctrl:
        raise ValueError(
            f"feature_names length ({len(feature_names)}) must match X_ctrl columns ({n_ctrl})."
        )
    if n_obs == 0:
        raise ValueError("X_ctrl and y_vec must contain at least one observation.")
    if y_arr.shape[0] != n_obs:
        raise ValueError(
            f"y_vec length ({y_arr.shape[0]}) must match X_ctrl rows ({n_obs})."
        )
    if not np.isfinite(X_mat).all() or not np.isfinite(y_arr).all():
        raise ValueError("X_ctrl and y_vec must contain only finite values.")

    if n_ctrl == 0:
        return FeasibleLassoResult(
            model=_make_zero_lasso(0),
            selected=[],
            loadings=np.zeros(0, dtype=float),
            converged=True,
            n_iter=0,
            max_rel_change=0.0,
        )

    y_scale = safe_rms(y_arr)
    x_scales = np.array([safe_rms(X_mat[:, j]) for j in range(n_ctrl)], dtype=float)
    active_mask = x_scales > 0.0

    # Degenerate response (e.g., constant or fully absorbed y) or all-absorbed
    # controls cannot produce meaningful selections.
    if y_scale == 0.0 or not np.any(active_mask):
        return FeasibleLassoResult(
            model=_make_zero_lasso(n_ctrl),
            selected=[],
            loadings=np.zeros(n_ctrl, dtype=float),
            converged=True,
            n_iter=0,
            max_rel_change=0.0,
        )

    x_act_scales = x_scales[active_mask]
    X_norm = X_mat[:, active_mask] / x_act_scales
    y_norm = y_arr / y_scale

    # Inputs are residualized on a constant and any non-penalized controls.
    # Initial loadings on the normalized scale are O(1) and scale-invariant.
    l_bar = np.sqrt(np.mean((X_norm**2) * (y_norm[:, None] ** 2), axis=0))
    l_bar = np.maximum(l_bar, eps_val)

    alpha: float | None = None
    if not lasso_penalty_cv:
        lam = penalty_level(n_obs, n_ctrl, penalty_c, penalty_gamma)
        alpha = lam / (2.0 * n_obs)

    last_fit: Lasso | LassoCV | None = None
    last_beta_bar = np.zeros(X_norm.shape[1], dtype=float)
    last_l_bar = l_bar.copy()
    converged = False
    saturated = False
    n_iter = 0
    max_rel_change = float("inf")

    for iteration in range(1, max_iter_int + 1):
        X_scaled = X_norm / l_bar
        if lasso_penalty_cv:
            lasso_fit: Lasso | LassoCV = LassoCV(
                fit_intercept=False, max_iter=10000
            ).fit(
                X=X_scaled,
                y=y_norm,
            )
        else:
            assert alpha is not None
            lasso_fit = Lasso(alpha=alpha, fit_intercept=False, max_iter=10000).fit(
                X=X_scaled,
                y=y_norm,
            )

        theta_bar = np.asarray(lasso_fit.coef_, dtype=float)
        beta_bar = theta_bar / l_bar
        selected_idx = np.flatnonzero(beta_bar)
        s_k = int(selected_idx.size)

        last_fit = lasso_fit
        last_beta_bar = beta_bar
        last_l_bar = l_bar.copy()
        n_iter = iteration

        # Saturated Post-Lasso has zero residual degrees of freedom.
        if s_k >= n_obs:
            converged = False
            saturated = True
            max_rel_change = float("inf")
            warnings.warn(
                f"Feasible Lasso stopped early at iteration {iteration}: Post-Lasso "
                f"selection saturated the sample (selected={s_k}, n_obs={n_obs}).",
                UserWarning,
                stacklevel=2,
            )
            break

        resid_norm = post_lasso_residuals(X_norm, y_norm, selected_idx)
        resid_tol = _relative_zero_tolerance(n_obs, s_k + 1)
        if safe_rms(resid_norm) <= resid_tol:
            # Exact noiseless fit: avoid collapsing loadings to eps on the next pass.
            converged = True
            max_rel_change = 0.0
            break

        l_bar_new = np.sqrt(np.mean((X_norm**2) * (resid_norm[:, None] ** 2), axis=0))
        l_bar_new *= math.sqrt(n_obs / (n_obs - s_k))
        l_bar_new = np.maximum(l_bar_new, eps_val)

        denom = np.maximum(np.maximum(l_bar, l_bar_new), eps_val)
        max_rel_change = float(np.max(np.abs(l_bar_new - l_bar) / denom))
        if max_rel_change <= tol_val:
            converged = True
            break
        l_bar = l_bar_new

    if not converged and not saturated:
        warnings.warn(
            f"Feasible Lasso did not converge within max_iter={max_iter_int} "
            f"iterations (max_rel_change={max_rel_change:.3e}, tol={tol_val:.3e}).",
            UserWarning,
            stacklevel=2,
        )

    assert last_fit is not None

    # Map loadings and weighted-Lasso coefficients back to original input scales
    # and full candidate-control alignment.
    loadings_full = np.zeros(n_ctrl, dtype=float)
    loadings_act = x_act_scales * y_scale * last_l_bar
    loadings_full[active_mask] = loadings_act

    beta_act = (y_scale / x_act_scales) * last_beta_bar
    theta_full = np.zeros(n_ctrl, dtype=float)
    theta_full[active_mask] = beta_act * loadings_act
    last_fit.coef_ = theta_full

    selected_full = np.zeros(n_ctrl, dtype=bool)
    selected_full[active_mask] = last_beta_bar != 0.0
    selected = [
        col for col, is_sel in zip(feature_names, selected_full, strict=True) if is_sel
    ]

    return FeasibleLassoResult(
        model=last_fit,
        selected=selected,
        loadings=loadings_full,
        converged=converged,
        n_iter=n_iter,
        max_rel_change=max_rel_change,
    )


def run_feasible_lasso(
    X_ctrl: np.ndarray | pd.DataFrame,
    y_vec: np.ndarray | pd.Series,
    feature_names: list[str],
    *,
    lasso_penalty_cv: bool = False,
    penalty_c: float = 1.1,
    penalty_gamma: float = 0.05,
    max_iter: int = 6,
    tol: float = 1e-4,
    eps: float = 1e-12,
) -> tuple[Lasso | LassoCV, list[str]]:
    """Run feasible Lasso with iterative penalty loadings and return fit and selection."""
    result = fit_feasible_lasso(
        X_ctrl=X_ctrl,
        y_vec=y_vec,
        feature_names=feature_names,
        lasso_penalty_cv=lasso_penalty_cv,
        penalty_c=penalty_c,
        penalty_gamma=penalty_gamma,
        max_iter=max_iter,
        tol=tol,
        eps=eps,
    )
    return result.model, result.selected
