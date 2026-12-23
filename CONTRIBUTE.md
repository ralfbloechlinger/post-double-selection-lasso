# Contributing to `pdslasso`

Thank you for contributing! This repository is a minimal, research-oriented implementation of Post-Double Selection LASSO (Belloni, Chernozhukov, and Hansen, 2014). Clarity, correctness, and reproducibility take precedence over heavy abstractions.

## Development Environment (Pixi)

Development environments are managed with [Pixi](https://pixi.sh/) via `pyproject.toml` and tracked in `pixi.lock`.

### Initial setup

```bash
git clone https://github.com/ralfblochlinger/post-double-selection-lasso.git
cd post-double-selection-lasso
pixi install
pixi run pre-commit-install
```

### Environments and tasks

| Command | Purpose |
| --- | --- |
| `pixi run test` | Run the full `pytest` test suite in the default environment |
| `pixi run smoke` | Run the end-to-end simulation smoke script (`tests/smoke_test.py`) |
| `pixi run lint` | Run Ruff linter on `pdslasso/`, `tests/`, and `docs/examples/` |
| `pixi run format` | Format `pdslasso/`, `tests/`, and `docs/examples/` with Ruff |
| `pixi run typecheck` | Run `mypy` type checking on `pdslasso/` |
| `pixi run pre-commit` | Run all configured pre-commit hooks across the repository |
| `pixi run -e notebooks notebook` | Launch JupyterLab for `docs/examples/example.py` (Jupytext `# %%` percent-format notebook; includes `jupytext`, `matplotlib`, and `seaborn`) |
| `pixi run -e build build` | Build source and wheel distributions into `dist/` |
| `pixi run -e py310 test` | Run tests under a specific Python version (`py310`, `py311`, `py312`, `py313`) |
| `pixi shell` | Activate the default development shell |

### Pre-commit hooks

Pre-commit hooks are configured in `.pre-commit-config.yaml` using standard upstream templates:

- **`pre-commit/pre-commit-hooks`**: whitespace/EOF hygiene, YAML/TOML validation, merge-conflict checks, large-file guard, and debug-statement checks.
- **`astral-sh/ruff-pre-commit`**: Ruff linting (`--fix`) and formatting for Python files.
- **Local `mypy` hook**: runs `pixi run typecheck` so `mypy` checks `pdslasso/` against the locked Pixi environment.

Enable hooks locally with `pixi run pre-commit-install`. They then run automatically on staged files at commit time.

### Updating dependencies

1. Edit `[project.dependencies]` or `[project.optional-dependencies]` (or `[tool.pixi.*]` for conda-forge packages) in `pyproject.toml`.
2. Regenerate the lockfile with `pixi lock`.
3. Include both `pyproject.toml` and `pixi.lock` in your MR/PR.

## Branching and Merge/Pull Requests

- Always branch from `main` using a short, descriptive branch name (for example, `fix/sample-validation`, `feat/cluster-loadings`, `chore/pixi-env`).
- Keep each MR/PR focused on a single logical change—avoid mixing unrelated refactors with behavior changes.
- MRs/PRs are **squash-merged** into `main`, so the MR/PR title becomes the commit message on `main`.

## MR / PR and Commit Title Convention

Use the [Conventional Commits](https://www.conventionalcommits.org/) format for MR/PR titles and squash commit messages:

```text
<type>(<scope>): <description>
```

If a change spans the entire repository and no single scope fits, `<scope>` may be omitted (`<type>: <description>`).

### Types

| Type | When to use |
| --- | --- |
| `feat` | New user-facing functionality or estimator capability |
| `fix` | Bug fix, numerical/statistical correctness fix, or broken test/fixture fix |
| `refactor` | Internal restructuring with no intended behavior change |
| `test` | Adding or updating tests without fixing a bug or changing production code |
| `docs` | Documentation-only changes (`README.md`, `CONTRIBUTE.md`, docstrings, notes) |
| `ci` | GitHub Actions workflows or CI configuration |
| `chore` | Tooling, environment management, dependency/lockfile maintenance, release prep |
| `perf` | Performance improvements with unchanged behavior |
| `build` | Packaging or build-system changes (`pyproject.toml` packaging metadata) |

### Suggested scopes

Use short, lowercase scopes that identify the affected area:

- `estimator` — `PDSLasso` orchestration and public API (`pdslasso/estimator.py`, `pdslasso/__init__.py`)
- `validation` — column role, sample, and identification checks (`pdslasso/validation.py`)
- `lasso` — feasible Lasso loop, penalty levels, and loadings (`pdslasso/lasso.py`)
- `fe` — fixed-effect encoding and partialling out (`pdslasso/partial_out.py`)
- `inference` — final OLS estimation, standard errors, clustering, and summary output (`pdslasso/inference.py`)
- `cv` — cross-validation penalty path
- `sim` — data simulator (`pdslasso/sim_data.py`)
- `tests` — test suite, fixtures, and test configuration
- `stata` — Stata reference scripts and comparison outputs
- `env` — Pixi environment, lockfile, and developer tooling
- `ci` — CI workflows
- `docs` — README, contributor docs, and example notebook

### Style rules

- Use the **imperative present tense** ("add", "fix", "validate", not "added" or "fixes").
- Write the description in **lowercase** with **no trailing period**.
- Keep the full title concise (ideally **72 characters or fewer**).

### Examples

```text
fix(tests): add tracked fixture for stata comparison
chore(env): migrate development environment to pixi
fix(core): validate estimation sample and nullable numeric dtypes
fix(lasso): use scale-invariant stopping rule for feasible loadings
feat(inference): add cluster-aware penalty loadings
docs(readme): add missing pandas import to usage example
```

## Testing and Verification

Before opening or merging an MR/PR:

1. Run `pixi run test` and ensure all tests pass.
2. Run `pixi run smoke` to verify the simulation walkthrough.
3. Run `pixi run lint`, `pixi run format-check`, and `pixi run typecheck` (or let the pre-commit hooks run on your staged changes).
4. Add targeted regression tests in `tests/test_*.py` for every bug fix or new feature.
5. Keep the tracked Stata fixture (`tests/fixtures/pdslasso_sim.csv`) frozen unless intentionally regenerating `stata/pdslasso_results.csv` via `stata/pdslasso_compare.do`.

## Code Style

- Follow PEP 8 with 4-space indentation.
- Use `PascalCase` for classes (e.g., `PDSLasso`) and `snake_case` for functions and variables.
- Keep example data column names explicit (`y`, `d`, `x0`, `x1`).
- Prefer clear, readable implementations and tidy diffs.
