"""Feasible Lasso penalty level, loadings iteration, and selection helpers."""

import math
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LassoCV


def estimate_sigma(
    y_vec: np.ndarray | pd.Series,
    penalty_sigma: float | None = None,
) -> float:
    """Estimate sigma for the parametric penalty if not provided."""
    if penalty_sigma is not None:
        return float(penalty_sigma)
    return float(np.std(y_vec, ddof=1))


def penalty_level(
    n_obs: int,
    n_ctrl: int,
    penalty_c: float,
    penalty_gamma: float,
) -> float:
    """Compute parametric penalty level from Belloni et al. (2014), eq. (2.12)."""
    if not 0 < penalty_gamma < 1:
        raise ValueError("penalty_gamma must be between 0 and 1.")
    if penalty_c <= 0:
        raise ValueError("penalty_c must be positive.")
    if n_ctrl <= 0:
        raise ValueError("n_ctrl must be positive.")
    quantile = NormalDist().inv_cdf(1 - penalty_gamma / (2 * n_ctrl))
    return 2 * penalty_c * math.sqrt(n_obs) * quantile


def post_lasso_residuals(
    X_ctrl: np.ndarray,
    y_vec: np.ndarray,
    selected_idx: np.ndarray,
) -> np.ndarray:
    """Compute Post-Lasso residuals from inputs already residualized on a constant."""
    if selected_idx.size == 0:
        return y_vec
    X_sel = X_ctrl[:, selected_idx]
    coef, _, _, _ = np.linalg.lstsq(X_sel, y_vec, rcond=None)
    return y_vec - X_sel @ coef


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
    loadings = np.maximum(loadings, eps)

    # Initialize before loop to handle 0-iteration edge case.
    last_fit: Lasso | LassoCV | None = None
    last_beta = np.zeros(n_ctrl)
    for _ in range(max_iter):
        X_scaled = X_mat / loadings
        if lasso_penalty_cv:
            lasso_fit: Lasso | LassoCV = LassoCV(
                fit_intercept=False, max_iter=10000
            ).fit(
                X=X_scaled,
                y=y_arr,
            )
            theta_hat = lasso_fit.coef_
        else:
            lam = penalty_level(n_obs, n_ctrl, penalty_c, penalty_gamma)
            alpha = lam / (2 * n_obs)
            lasso_fit = Lasso(alpha=alpha, fit_intercept=False, max_iter=10000).fit(
                X=X_scaled,
                y=y_arr,
            )
            theta_hat = lasso_fit.coef_

        beta_hat = theta_hat / loadings
        selected_idx = np.flatnonzero(beta_hat)
        s_k = selected_idx.size
        resid = post_lasso_residuals(X_mat, y_arr, selected_idx)

        loadings_new = np.sqrt(np.mean((X_mat**2) * (resid[:, None] ** 2), axis=0))
        loadings_new *= math.sqrt(n_obs / max(n_obs - s_k, 1))
        loadings_new = np.maximum(loadings_new, eps)

        last_fit = lasso_fit
        last_beta = beta_hat
        if np.max(np.abs(loadings_new - loadings)) <= tol:
            loadings = loadings_new
            break
        loadings = loadings_new

    selected = [col for col, c in zip(feature_names, last_beta, strict=True) if c != 0]
    if last_fit is None:
        last_fit = Lasso(alpha=0.0, fit_intercept=False)
    return last_fit, selected
