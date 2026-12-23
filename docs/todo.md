# Post-double-selection Lasso TODO

## Baseline

`main` at `f5094c6` includes the tracked Stata comparison fixture and CI (`6d4d4a7`), the Pixi + pre-commit + `CONTRIBUTE.md` tooling refactor (`07fe02a`), and the conversion of `example.ipynb` to percent-format `example.py` (`f5094c6`). Start upcoming fixes from `main`.

The estimator runs the two weighted Lasso selections on residualized data and fits OLS on treatment and the union of selected and forced controls. The default penalty formula and iterative Post-Lasso loadings are implemented. All 81 tests, the smoke test, and pre-commit checks (`ruff`, `mypy`, and hygiene hooks) pass from a clean checkout via Pixi.

## Correctness and reproducibility

- [ ] **Validate and normalize the estimation sample in `pdslasso/core.py`.** Apply column existence and uniqueness checks to every input role. Use one numeric conversion path for outcome, treatment, and controls. Reject nonfinite numeric values and define explicit handling for missing FE and cluster labels. The OLS-only path currently returns a `NaN` treatment result for a missing outcome, and missing FE labels are silently treated like the reference category. Add regressions for both and for valid nullable numeric columns.
- [ ] **Make treatment identification and covariance use a consistent design.** Use scale-aware rank checks with a consistent tolerance, retain a full-rank nuisance basis or explicitly reject unidentified designs, and require positive residual degrees of freedom for inference. Use collision-safe names for intercepts and FE dummies. A saturated fit returns `NaN` HC1 standard errors or raises `ZeroDivisionError` with clustering. Adding a redundant control reproduced a change in the clustered treatment SE with the same coefficient and residual degrees of freedom. Test covariance against equivalent full-rank designs, including nested FE.
- [ ] **Harden the feasible Lasso loop.** Validate finite positive penalties and loading floors, a valid tolerance, and a positive iteration limit. Zero iterations currently disables selection silently. Detect absorbed or degenerate inputs, use a scale-aware stopping rule, and expose convergence and the loadings used for each stage's returned fit. Verify the stopping and final-fit convention against Appendix A. Rescaling controls by `1e-5` changed selection and the estimated treatment effect in a seeded case. Cover this alongside large and tiny treatment and nuisance scales. [Belloni, Chernozhukov, and Hansen (2014)](https://doi.org/10.1093/restud/rdt044)

## Inference and method validation

- [ ] **Document when the treatment confidence interval is supported.** Replace the blanket validity statement in the summary with the assumptions and covariance method used. Treat observation-level selection with final-OLS clustering as the current behavior. If dependent-data PDS is a target, implement and validate cluster-aware loadings and the corresponding penalty calibration before claiming that support. [Belloni, Chernozhukov, Hansen, and Kozbur](https://arxiv.org/abs/1411.6507)
- [ ] **Resolve the CV path.** Fit outcome- and treatment-dependent preprocessing, residualization, and loadings within training folds if keeping CV. The current folds receive quantities estimated using the full sample, including validation outcomes. Validate fold feasibility for small samples and choose group-aware folds for clustered data if supported. Document CV as a separate tuning option with its own inference limitations.
- [ ] **Expand reference and simulation checks.** Compare stage selections, treatment coefficients, standard errors, and degrees of freedom against Stata or R under matched settings, including continuous treatment, forced controls and fixed effects. Add bias and interval coverage checks under heteroskedasticity and within-cluster dependence, and reproduce one public empirical example.

## Maintenance

- [ ] **Make estimator state and the examples easier to use.** Update fit attributes together after successful fits and clear stage results for no-selection fits. Document the legacy no-op `penalty_sigma` argument and the scale of stored Lasso coefficients. Fix the README's missing `import pandas as pd`, and define the simulator's supported `p` range and random-state behavior.
- [ ] **Prepare a release after validation.** Refresh any remaining stale local agent docs (`AGENTS.md`, `GEMINI.md`), verify an installed wheel and `example.py`, and publish with `twine upload dist/*` when ready.
