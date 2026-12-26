"""Fixed-effect encoding and Frisch-Waugh-Lovell partialling-out helpers."""

from collections.abc import Iterable

import numpy as np
import pandas as pd

from pdslasso.validation import (
    build_column_index,
    default_rank_tolerance,
    select_full_rank_basis,
    validate_controls,
    validate_fixed_effect_column,
)


def _make_unique_dummy_name(
    preferred: str,
    fe_col_name: str,
    used_names: set[str],
) -> str:
    """Return a collision-safe column name for a generated fixed-effect dummy."""
    if preferred not in used_names:
        used_names.add(preferred)
        return preferred

    base = f"__pds_fe_{fe_col_name}_{preferred}"
    candidate = base
    suffix = 1
    while candidate in used_names:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used_names.add(candidate)
    return candidate


def build_fixed_effects_with_labels(
    data: pd.DataFrame,
    fixed_effect_col: list[str],
    *,
    column_index: dict[object, list[int]] | None = None,
    reserved_names: Iterable[str] | None = None,
) -> tuple[pd.DataFrame | None, list[tuple[str, int]]]:
    """Validate and one-hot-encode fixed effect columns with dummy counts."""
    if not fixed_effect_col:
        return None, []

    index_map = build_column_index(data) if column_index is None else column_index
    used_names: set[str] = set() if reserved_names is None else set(reserved_names)
    all_fe_dummies: list[pd.DataFrame] = []
    fe_labels: list[tuple[str, int]] = []
    for fe_col_name in fixed_effect_col:
        fe_cat = validate_fixed_effect_column(data, fe_col_name, column_index=index_map)
        dummies = pd.get_dummies(fe_cat, prefix=fe_col_name, drop_first=True).astype(
            float
        )
        if dummies.shape[1] > 0:
            dummies.columns = pd.Index(
                [
                    _make_unique_dummy_name(str(col), fe_col_name, used_names)
                    for col in dummies.columns
                ]
            )
            all_fe_dummies.append(dummies)
        fe_labels.append((fe_col_name, dummies.shape[1]))

    if not all_fe_dummies:
        return None, fe_labels
    return pd.concat(all_fe_dummies, axis=1), fe_labels


def build_fixed_effects(
    data: pd.DataFrame,
    fixed_effect_col: list[str],
    *,
    column_index: dict[object, list[int]] | None = None,
    reserved_names: Iterable[str] | None = None,
) -> pd.DataFrame | None:
    """Convert fixed effect column(s) to an one-hot-encoded DataFrame."""
    fe_matrix, _ = build_fixed_effects_with_labels(
        data,
        fixed_effect_col,
        column_index=column_index,
        reserved_names=reserved_names,
    )
    return fe_matrix


def build_partial_out_matrix(
    data: pd.DataFrame,
    control_cols: list[str] | None,
    control_always_include: list[str],
    fe_matrix: pd.DataFrame | None,
    controls_df: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """Build matrix of non-penalized variables to partial out before Lasso steps."""
    pieces: list[pd.DataFrame] = []
    if control_always_include:
        source = (
            validate_controls(data, control_cols, control_always_include)
            if controls_df is None
            else controls_df
        )
        pieces.append(source[control_always_include])
    if fe_matrix is not None:
        pieces.append(fe_matrix)
    if not pieces:
        return None
    return pd.concat(pieces, axis=1)


def partial_out(
    values: pd.Series | pd.DataFrame | np.ndarray,
    fe_matrix: pd.DataFrame | None,
) -> pd.Series | pd.DataFrame | np.ndarray:
    """Partial out a constant and any non-penalized controls using OLS.

    Fixed effects and always-include controls must be included in ``fe_matrix``.
    The constant is always removed so downstream Lasso fits can consistently
    use ``fit_intercept=False``. Logic follows from Frisch-Waugh-Lovell.
    """
    if isinstance(values, pd.Series):
        y_mat = values.to_numpy(dtype=float).reshape(-1, 1)
    elif isinstance(values, pd.DataFrame):
        y_mat = values.to_numpy(dtype=float)
    else:
        y_mat = np.asarray(values, dtype=float)
        if y_mat.ndim == 1:
            y_mat = y_mat.reshape(-1, 1)

    n_obs, n_targets = y_mat.shape
    if n_obs == 0 or n_targets == 0:
        resid = y_mat.copy()
    else:
        # Remove the intercept first so large constant offsets do not distort
        # projection accuracy or make genuine centered variation look like noise.
        centered = y_mat - np.mean(y_mat, axis=0, keepdims=True)
        for col_idx in range(n_targets):
            col = y_mat[:, col_idx]
            if np.all(col == col[0]):
                centered[:, col_idx] = 0.0

        if fe_matrix is None or fe_matrix.shape[1] == 0:
            resid = centered
        else:
            const_col = np.ones((n_obs, 1), dtype=float)
            design = np.column_stack([const_col, fe_matrix.to_numpy(dtype=float)])
            tol = default_rank_tolerance(n_obs, design.shape[1] + 1)
            basis, _ = select_full_rank_basis(design, tol=tol)

            # Two-pass orthogonal projection on centered inputs keeps residuals
            # scale-invariant and avoids offset cancellation.
            resid = centered - basis @ (basis.T @ centered)
            resid = resid - basis @ (basis.T @ resid)

            # Zero out columns fully absorbed by the nuisance terms beyond the
            # intercept, measured relative to post-intercept centered variation.
            for col_idx in range(n_targets):
                c_col = centered[:, col_idx]
                c_max = float(np.max(np.abs(c_col)))
                if c_max == 0.0:
                    resid[:, col_idx] = 0.0
                    continue
                centered_norm = c_max * float(np.linalg.norm(c_col / c_max))
                r_col = resid[:, col_idx]
                r_max = float(np.max(np.abs(r_col)))
                if r_max == 0.0:
                    continue
                resid_norm = r_max * float(np.linalg.norm(r_col / r_max))
                if resid_norm <= tol * centered_norm:
                    resid[:, col_idx] = 0.0

    if isinstance(values, pd.Series):
        return pd.Series(resid.ravel(), index=values.index, name=values.name)
    if isinstance(values, pd.DataFrame):
        return pd.DataFrame(resid, index=values.index, columns=values.columns)
    if resid.shape[1] == 1:
        return resid.ravel()
    return resid
