"""Input validation, column lookup, and sample normalization helpers."""

import numpy as np
import pandas as pd


def normalize_optional_columns(value: list[str] | str | None) -> list[str]:
    """Normalize an optional column name or sequence of column names to a list."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def validate_column_roles(
    *,
    y: str,
    d: str,
    control_cols: list[str] | None,
    control_always_include: list[str],
    fixed_effect_col: list[str],
) -> None:
    """Validate that configured column roles do not conflict or duplicate names."""
    if y == d:
        raise ValueError("Outcome and treatment columns must be distinct.")
    if control_cols is not None and y in control_cols:
        raise ValueError(f"control_cols cannot contain outcome column {y!r}.")
    if control_cols is not None and d in control_cols:
        raise ValueError(f"control_cols cannot contain treatment column {d!r}.")
    if any(col in control_always_include for col in [y, d]):
        raise ValueError(
            "control_always_include cannot contain the outcome or treatment variable."
        )
    if any(col in [y, d] for col in fixed_effect_col):
        raise ValueError(
            "fixed_effect_col cannot be the outcome or treatment variable."
        )
    if any(fe_col in control_always_include for fe_col in fixed_effect_col):
        raise ValueError(
            "fixed_effect_col should not be included in control_always_include."
        )
    if control_cols is not None and any(
        fe_col in control_cols for fe_col in fixed_effect_col
    ):
        raise ValueError(
            "fixed_effect_col should not be listed in control_cols; pass it separately."
        )
    if control_cols is not None and len(set(control_cols)) != len(control_cols):
        raise ValueError("control_cols cannot contain duplicate column names.")
    if len(set(control_always_include)) != len(control_always_include):
        raise ValueError(
            "control_always_include cannot contain duplicate column names."
        )
    if len(set(fixed_effect_col)) != len(fixed_effect_col):
        raise ValueError("fixed_effect_col cannot contain duplicate column names.")


def build_column_index(data: pd.DataFrame) -> dict[object, list[int]]:
    """Map each DataFrame column label to its integer positions in one pass."""
    positions: dict[object, list[int]] = {}
    for idx, col in enumerate(data.columns):
        positions.setdefault(col, []).append(idx)
    return positions


def is_real_numeric_dtype(dtype: object) -> bool:
    """Return True for real numeric or Boolean pandas/NumPy dtypes."""
    return (
        pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
    ) and not pd.api.types.is_complex_dtype(dtype)


def get_unique_column_position(
    data: pd.DataFrame,
    col: str,
    role: str,
    *,
    column_index: dict[object, list[int]] | None = None,
    missing_exc: type[Exception] = KeyError,
) -> int:
    """Return the sole integer column position for ``col`` after validating."""
    index_map = build_column_index(data) if column_index is None else column_index
    positions = index_map.get(col)
    if not positions:
        raise missing_exc(f"{role} column {col!r} not found in data.")
    if len(positions) > 1:
        raise ValueError(
            f"{role} column {col!r} must identify exactly one DataFrame column."
        )
    return positions[0]


def get_unique_column(
    data: pd.DataFrame,
    col: str,
    role: str,
    *,
    column_index: dict[object, list[int]] | None = None,
    missing_exc: type[Exception] = KeyError,
) -> pd.Series:
    """Return a single Series after checking column existence and uniqueness."""
    pos = get_unique_column_position(
        data,
        col,
        role,
        column_index=column_index,
        missing_exc=missing_exc,
    )
    series = data.iloc[:, pos]
    assert isinstance(series, pd.Series)
    return series


def validate_numeric_column(
    data: pd.DataFrame,
    col: str,
    role: str,
    *,
    column_index: dict[object, list[int]] | None = None,
) -> pd.Series:
    """Validate and convert a real numeric or Boolean column to float64."""
    series = get_unique_column(data, col, role, column_index=column_index)
    if not is_real_numeric_dtype(series.dtype):
        raise ValueError(f"{role} column {col!r} must contain real numeric values.")

    values = series.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError(
            f"{role} column {col!r} contains missing or non-finite values."
        )
    return pd.Series(values, index=series.index, name=col)


def validate_outcome(
    data: pd.DataFrame,
    y: str,
    *,
    column_index: dict[object, list[int]] | None = None,
) -> pd.Series:
    """Return validated outcome values as float64."""
    outcome = validate_numeric_column(data, y, "Outcome", column_index=column_index)
    if outcome.size == 0:
        raise ValueError(f"Outcome column {y!r} must contain at least one observation.")
    return outcome


def validate_treatment(
    data: pd.DataFrame,
    d: str,
    *,
    column_index: dict[object, list[int]] | None = None,
) -> pd.Series:
    """Return treatment as float64 after validating its data contract."""
    treatment = validate_numeric_column(data, d, "Treatment", column_index=column_index)
    treatment_values = treatment.to_numpy(dtype=float)
    if treatment_values.size == 0 or np.all(treatment_values == treatment_values[0]):
        raise ValueError(f"Treatment column {d!r} must vary across observations.")
    return treatment


def validate_controls(
    data: pd.DataFrame,
    control_cols: list[str] | None,
    control_always_include: list[str],
    *,
    column_index: dict[object, list[int]] | None = None,
) -> pd.DataFrame:
    """Validate and normalize all candidate and always-include controls."""
    ordered_candidates = [] if control_cols is None else control_cols
    ordered_all = list(dict.fromkeys(ordered_candidates + control_always_include))
    if not ordered_all:
        return pd.DataFrame(index=data.index)

    index_map = build_column_index(data) if column_index is None else column_index
    candidate_set = set(ordered_candidates)
    dtypes = data.dtypes.to_numpy()
    col_positions: list[int] = []
    roles: list[str] = []
    for col in ordered_all:
        role = "Control" if col in candidate_set else "Always-include control"
        pos = get_unique_column_position(data, col, role, column_index=index_map)
        if not is_real_numeric_dtype(dtypes[pos]):
            raise ValueError(f"{role} column {col!r} must contain real numeric values.")
        col_positions.append(pos)
        roles.append(role)

    values = data.iloc[:, col_positions].to_numpy(dtype=float, na_value=np.nan)
    finite_cols = np.isfinite(values).all(axis=0)
    if not finite_cols.all():
        bad_idx = int(np.flatnonzero(~finite_cols)[0])
        raise ValueError(
            f"{roles[bad_idx]} column {ordered_all[bad_idx]!r} contains "
            "missing or non-finite values."
        )
    return pd.DataFrame(values, index=data.index, columns=ordered_all)


def validate_cluster_groups(
    data: pd.DataFrame,
    cluster_cov: str | None,
    *,
    column_index: dict[object, list[int]] | None = None,
) -> pd.Series | None:
    """Return validated one-way cluster identifiers for final inference."""
    if cluster_cov is None:
        return None
    groups = get_unique_column(
        data,
        cluster_cov,
        "Cluster",
        column_index=column_index,
        missing_exc=ValueError,
    )
    if groups.isna().any():
        raise ValueError(f"Cluster column {cluster_cov!r} contains missing values.")
    if groups.nunique() < 2:
        raise ValueError(
            f"Cluster column {cluster_cov!r} must contain at least "
            "two distinct clusters."
        )
    return groups


def validate_fixed_effect_column(
    data: pd.DataFrame,
    fe_col_name: str,
    *,
    column_index: dict[object, list[int]] | None = None,
) -> pd.Series:
    """Validate a fixed effect column and return it as categorical values."""
    fe_raw = get_unique_column(
        data, fe_col_name, "Fixed effect", column_index=column_index
    )
    if fe_raw.isna().any():
        raise ValueError(
            f"Fixed effect column {fe_col_name!r} contains missing values."
        )
    if not isinstance(fe_raw.dtype, pd.CategoricalDtype):
        fe_raw = fe_raw.astype("category")
    return fe_raw


def default_rank_tolerance(n_obs: int, n_cols: int) -> float:
    """Return a LAPACK-scaled relative tolerance for full-rank basis pruning."""
    return float(max(n_obs, n_cols, 1)) * float(np.finfo(float).eps) * 10.0


def _svd_rank_tolerance(n_obs: int, n_cols: int) -> float:
    """Return the standard LAPACK relative SVD tolerance for rank checks."""
    return float(max(n_obs, n_cols, 1)) * float(np.finfo(float).eps)


def _normalize_column(col: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Return a unit-l2-norm copy of ``col`` and its l2 norm without overflow."""
    max_abs = float(np.max(np.abs(col))) if col.size > 0 else 0.0
    if max_abs == 0.0:
        return None, 0.0
    scaled = col / max_abs
    scaled_norm = float(np.linalg.norm(scaled))
    if scaled_norm == 0.0:
        return None, 0.0
    return scaled / scaled_norm, max_abs * scaled_norm


def _residual_norm(unit_col: np.ndarray, basis: np.ndarray) -> float:
    """Return the l2 norm of ``unit_col`` orthogonal to orthonormal ``basis``."""
    residual = unit_col
    if basis.size > 0:
        residual = residual - basis @ (basis.T @ residual)
        residual = residual - basis @ (basis.T @ residual)
    return float(np.linalg.norm(residual))


def select_full_rank_basis(
    matrix: np.ndarray,
    *,
    tol: float | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Build a scale-aware orthonormal basis and return kept column indices.

    Columns are processed in order using overflow-safe unit-norm scaling and
    two-pass Modified Gram-Schmidt orthogonalization so rescaling any column
    leaves rank decisions invariant.
    """
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n_obs, n_cols = arr.shape
    if n_obs == 0 or n_cols == 0:
        return np.empty((n_obs, 0), dtype=float), []

    rank_tol = default_rank_tolerance(n_obs, n_cols) if tol is None else float(tol)
    basis_cols: list[np.ndarray] = []
    kept_indices: list[int] = []
    basis_mat = np.empty((n_obs, 0), dtype=float)

    for col_idx in range(n_cols):
        unit_col, _ = _normalize_column(arr[:, col_idx])
        if unit_col is None:
            continue

        residual = unit_col
        if basis_cols:
            # Two-pass projection maintains orthogonality to machine precision.
            residual = residual - basis_mat @ (basis_mat.T @ residual)
            residual = residual - basis_mat @ (basis_mat.T @ residual)

        resid_norm = float(np.linalg.norm(residual))
        if resid_norm > rank_tol:
            q_col = residual / resid_norm
            basis_cols.append(q_col)
            kept_indices.append(col_idx)
            basis_mat = np.column_stack(basis_cols)

    return basis_mat, kept_indices


def is_column_independent(
    column: np.ndarray,
    basis: np.ndarray,
    *,
    tol: float,
) -> bool:
    """Return True if ``column`` increases numerical rank over ``basis``."""
    unit_col, _ = _normalize_column(np.asarray(column, dtype=float).ravel())
    if unit_col is None:
        return False
    return _residual_norm(unit_col, basis) > tol


def resolve_full_rank_nuisance_and_validate_treatment(
    treatment: pd.Series,
    d_name: str,
    nuisance: pd.DataFrame | None,
    context: str,
    *,
    tol: float | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Validate treatment identification on the full nuisance design before pruning.

    Uses overflow-safe unit-l2-normalized columns:
    1. Checks SVD rank on the full unpruned nuisance design at standard LAPACK
       tolerance ``max(n, k) * eps`` so near-dependent columns cannot be pruned
       away to mask an unidentified treatment.
    2. Builds a full-rank nuisance basis via ``select_full_rank_basis`` and
       requires the pruned basis rank to match the full-design SVD rank,
       rejecting ambiguous borderline cases where pruning drops a resolvable
       direction.
    """
    treatment_values = treatment.to_numpy(dtype=float)
    n_obs = treatment_values.shape[0]
    const_col = np.ones((n_obs, 1), dtype=float)
    if nuisance is None or nuisance.shape[1] == 0:
        nuisance_values = const_col
    else:
        nuisance_values = np.column_stack([const_col, nuisance.to_numpy(dtype=float)])

    total_cols = nuisance_values.shape[1] + 1
    svd_tol = _svd_rank_tolerance(n_obs, total_cols)
    prune_tol = default_rank_tolerance(n_obs, total_cols) if tol is None else float(tol)
    if tol is not None:
        svd_tol = min(svd_tol, prune_tol)

    d_norm, _ = _normalize_column(treatment_values)
    if d_norm is None:
        raise ValueError(
            f"Treatment column {d_name!r} is not identified in the {context}."
        )

    nonzero_nuisance_cols: list[np.ndarray] = []
    for col_idx in range(nuisance_values.shape[1]):
        unit_col, _ = _normalize_column(nuisance_values[:, col_idx])
        if unit_col is not None:
            nonzero_nuisance_cols.append(unit_col)

    Z_norm = np.column_stack(nonzero_nuisance_cols)

    # 1) Check identification against the full unpruned nuisance design first.
    sv_z = np.linalg.svd(Z_norm, compute_uv=False)
    sv_zd = np.linalg.svd(np.column_stack([Z_norm, d_norm]), compute_uv=False)
    rank_z = int(np.sum(sv_z > sv_z[0] * svd_tol))
    rank_zd = int(np.sum(sv_zd > sv_zd[0] * svd_tol))
    if rank_zd <= rank_z:
        raise ValueError(
            f"Treatment column {d_name!r} is not identified in the {context}."
        )

    # 2) Build pruned full-rank basis and require exact agreement with full SVD rank.
    basis, kept_indices = select_full_rank_basis(nuisance_values, tol=prune_tol)
    if basis.shape[1] != rank_z:
        raise ValueError(
            f"Treatment column {d_name!r} is not reliably identified in the "
            f"{context}: pruning near-collinear nuisance columns changes the "
            "design rank."
        )
    if _residual_norm(d_norm, basis) <= prune_tol:
        raise ValueError(
            f"Treatment column {d_name!r} is not identified in the {context}."
        )

    return basis, kept_indices


def validate_always_include_controls(
    always_include_df: pd.DataFrame,
    fe_matrix: pd.DataFrame | None,
    *,
    tol: float | None = None,
) -> None:
    """Require every always-include control to add rank over intercept and FE."""
    if always_include_df.shape[1] == 0:
        return

    n_obs = always_include_df.shape[0]
    const_col = np.ones((n_obs, 1), dtype=float)
    base_mat = (
        const_col
        if fe_matrix is None or fe_matrix.shape[1] == 0
        else np.column_stack([const_col, fe_matrix.to_numpy(dtype=float)])
    )
    always_values = always_include_df.to_numpy(dtype=float)
    combined = np.column_stack([base_mat, always_values])

    total_cols = combined.shape[1]
    svd_tol = _svd_rank_tolerance(n_obs, total_cols)
    prune_tol = default_rank_tolerance(n_obs, total_cols) if tol is None else float(tol)
    if tol is not None:
        svd_tol = min(svd_tol, prune_tol)

    _, kept_indices = select_full_rank_basis(combined, tol=prune_tol)
    base_width = base_mat.shape[1]
    kept_set = set(kept_indices)
    dropped_always = [
        str(col)
        for offset, col in enumerate(always_include_df.columns)
        if (base_width + offset) not in kept_set
    ]
    if dropped_always:
        raise ValueError(
            f"Always-include control(s) {dropped_always} are collinear with the "
            "intercept, fixed effects, or other always-include controls and "
            "cannot be retained in a full-rank design."
        )

    # Also verify full-design SVD rank agrees that all always-include columns add rank.
    base_norm_cols = [
        u
        for idx in range(base_mat.shape[1])
        if (u := _normalize_column(base_mat[:, idx])[0]) is not None
    ]
    always_norm_cols = [
        u
        for idx in range(always_values.shape[1])
        if (u := _normalize_column(always_values[:, idx])[0]) is not None
    ]
    sv_base = np.linalg.svd(np.column_stack(base_norm_cols), compute_uv=False)
    sv_full = np.linalg.svd(
        np.column_stack(base_norm_cols + always_norm_cols), compute_uv=False
    )
    rank_base = int(np.sum(sv_base > sv_base[0] * svd_tol))
    rank_full = int(np.sum(sv_full > sv_full[0] * svd_tol))
    if rank_full < rank_base + always_include_df.shape[1]:
        raise ValueError(
            f"Always-include controls {list(always_include_df.columns)} are "
            "collinear with the intercept, fixed effects, or one another and "
            "cannot all be retained in a full-rank design."
        )


def validate_treatment_identification(
    treatment: pd.Series,
    d_name: str,
    nuisance: pd.DataFrame | None,
    context: str,
    *,
    tol: float | None = None,
) -> None:
    """Require treatment to increase scale-aware numerical rank over nuisance terms."""
    resolve_full_rank_nuisance_and_validate_treatment(
        treatment,
        d_name,
        nuisance,
        context,
        tol=tol,
    )
