"""Fixed-effect encoding and Frisch-Waugh-Lovell partialling-out helpers."""

import numpy as np
import pandas as pd

from pdslasso.validation import (
    build_column_index,
    validate_controls,
    validate_fixed_effect_column,
)


def build_fixed_effects_with_labels(
    data: pd.DataFrame,
    fixed_effect_col: list[str],
    *,
    column_index: dict[object, list[int]] | None = None,
) -> tuple[pd.DataFrame | None, list[tuple[str, int]]]:
    """Validate and one-hot-encode fixed effect columns with dummy counts."""
    if not fixed_effect_col:
        return None, []

    index_map = build_column_index(data) if column_index is None else column_index
    all_fe_dummies: list[pd.DataFrame] = []
    fe_labels: list[tuple[str, int]] = []
    for fe_col_name in fixed_effect_col:
        fe_cat = validate_fixed_effect_column(data, fe_col_name, column_index=index_map)
        dummies = pd.get_dummies(fe_cat, prefix=fe_col_name, drop_first=True).astype(
            float
        )
        fe_labels.append((fe_col_name, dummies.shape[1]))
        if dummies.shape[1] > 0:
            all_fe_dummies.append(dummies)

    if not all_fe_dummies:
        return None, fe_labels
    return pd.concat(all_fe_dummies, axis=1), fe_labels


def build_fixed_effects(
    data: pd.DataFrame,
    fixed_effect_col: list[str],
    *,
    column_index: dict[object, list[int]] | None = None,
) -> pd.DataFrame | None:
    """Convert fixed effect column(s) to an one-hot-encoded DataFrame."""
    fe_matrix, _ = build_fixed_effects_with_labels(
        data, fixed_effect_col, column_index=column_index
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

    const_col = np.ones((y_mat.shape[0], 1), dtype=float)
    if fe_matrix is None or fe_matrix.shape[1] == 0:
        design = const_col
    else:
        design = np.column_stack([const_col, fe_matrix.to_numpy(dtype=float)])

    coef, _, _, _ = np.linalg.lstsq(design, y_mat, rcond=None)
    resid = y_mat - design @ coef

    if isinstance(values, pd.Series):
        return pd.Series(resid.ravel(), index=values.index, name=values.name)
    if isinstance(values, pd.DataFrame):
        return pd.DataFrame(resid, index=values.index, columns=values.columns)
    if resid.shape[1] == 1:
        return resid.ravel()
    return resid
