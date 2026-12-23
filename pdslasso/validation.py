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


def validate_treatment_identification(
    treatment: pd.Series,
    d_name: str,
    nuisance: pd.DataFrame | None,
    context: str,
) -> None:
    """Require treatment to increase numerical rank over nuisance terms."""
    treatment_values = treatment.to_numpy(dtype=float).reshape(-1, 1)
    const_col = np.ones((len(treatment), 1), dtype=float)
    if nuisance is None or nuisance.shape[1] == 0:
        nuisance_values = const_col
    else:
        nuisance_values = np.column_stack([const_col, nuisance.to_numpy(dtype=float)])

    nuisance_rank = np.linalg.matrix_rank(nuisance_values)
    full_rank = np.linalg.matrix_rank(
        np.column_stack([nuisance_values, treatment_values])
    )
    if full_rank <= nuisance_rank:
        raise ValueError(
            f"Treatment column {d_name!r} is not identified in the {context}."
        )
