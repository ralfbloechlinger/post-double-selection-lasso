#!/usr/bin/env python
"""Compare PDSLasso output against the frozen Stata reference run.

The tracked fixture at ``tests/fixtures/pdslasso_sim.csv`` was generated with
``simulate_pds_data(n=500, p=50, true_effect=3.0, random_seed=2024)`` using
NumPy's legacy MT19937 RNG and frozen so future RNG updates do not invalidate
``stata/pdslasso_results.csv``.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from pdslasso import PDSLasso


# Paths relative to the project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = _PROJECT_ROOT / "tests" / "fixtures" / "pdslasso_sim.csv"
STATA_RESULTS_PATH = _PROJECT_ROOT / "stata" / "pdslasso_results.csv"
COEF_TOL = 1e-3


def _parse_selected_controls(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    if "," not in text:
        text = text.replace(" ", ",")
    parts = [part.strip() for part in text.split(",")]
    return [part for part in parts if part]


def _read_stata_results(path: Path | str) -> tuple[float, list[str]]:
    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        rows = [row for row in reader if row]
    if len(rows) < 2:
        raise ValueError(f"Stata results file is empty: {path}")
    header = [col.strip() for col in rows[0]]
    data = rows[1]
    if "treatment_coef" not in header:
        raise ValueError(f"Stata results missing treatment_coef header: {path}")
    if "selected_controls" not in header:
        raise ValueError(f"Stata results missing selected_controls header: {path}")
    if not data:
        raise ValueError(f"Stata results data row is empty: {path}")

    coef_idx = header.index("treatment_coef")
    sel_idx = header.index("selected_controls")
    d_coef = float(data[coef_idx])

    # Support legacy 2-column files where selected_controls was unquoted.
    if len(header) == 2 and sel_idx == 1 and len(data) > 2:
        selected = [value.strip() for value in data[1:] if value.strip()]
    else:
        selected = _parse_selected_controls(
            data[sel_idx] if sel_idx < len(data) else ""
        )
    return d_coef, selected


def test_read_stata_results_supports_versioned_metadata_columns(tmp_path: Path) -> None:
    results_file = tmp_path / "pdslasso_results.csv"
    results_file.write_text(
        "treatment_coef,selected_controls,stata_version,pdslasso_version,rlasso_version\n"
        '2.772540539141,"x0,x1,x2",16.0,1.1.01,1.0.10\n',
        encoding="utf-8",
    )

    d_coef, selected = _read_stata_results(results_file)

    assert np.isclose(d_coef, 2.772540539141)
    assert selected == ["x0", "x1", "x2"]


def test_compare_stata_results() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing tracked Stata fixture: {DATA_PATH}")
    if not STATA_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Missing Stata results file: {STATA_RESULTS_PATH}. "
            "Run stata/pdslasso_compare.do to generate it."
        )

    df = pd.read_csv(DATA_PATH)
    control_cols = [c for c in df.columns if c.startswith("x")]
    model = PDSLasso(data=df, y="y", d="d", control_cols=control_cols)
    res = model.fit()
    selected_py = set(model.selected_controls)
    d_coef_py = float(res.params["d"])

    d_coef_stata, selected_stata_list = _read_stata_results(STATA_RESULTS_PATH)
    selected_stata = set(selected_stata_list)

    if selected_py != selected_stata:
        raise AssertionError(
            f"Selected controls differ. Python={sorted(selected_py)} "
            f"Stata={sorted(selected_stata)}"
        )
    if not np.isclose(d_coef_py, d_coef_stata, atol=COEF_TOL, rtol=0.0):
        raise AssertionError(
            f"Treatment coefficient differs. Python={d_coef_py:.6f} "
            f"Stata={d_coef_stata:.6f} (tol={COEF_TOL})"
        )


def main() -> None:
    test_compare_stata_results()
    print("OK: test_compare_stata_results")


if __name__ == "__main__":
    main()
