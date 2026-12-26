# Feasible Lasso with penalty loadings (Belloni–Chernozhukov–Hansen, 2014)

This document specifies an implementation-ready algorithm for the **feasible Lasso** (heteroskedasticity-robust Lasso with **iteratively estimated penalty loadings**) used in Belloni, Chernozhukov, and Hansen (2014), eq. (2.12) and Algorithm 1 in Appendix A.

The algorithm below is written to integrate cleanly with the `pdslasso` package structure (`pdslasso/estimator.py`, `pdslasso/partial_out.py`, and `pdslasso/lasso.py`), where `y`, `d`, and the candidate controls `X` are **residualized** (“partialled out”) with respect to:

- a constant,
- always-include controls, and
- fixed effects (one-hot dummies),
  via Frisch–Waugh–Lovell before the Lasso steps.

---

## 1. Notation and mapping to the codebase

Let:

- `y_vec` be the dependent variable in a Lasso step (either the residualized outcome `y_resid` or residualized treatment `d_resid`).
- `X_ctrl` be the candidate control matrix in that Lasso step (the residualized controls `X_lasso_resid`), with shape `(n, p)`.
- `feature_names[j]` name the `j`-th column of `X_ctrl`.

We want to solve the **weighted (loaded) Lasso** problem

$$
\min_{\beta\in\mathbb{R}^p} \; \frac{1}{n}\sum_{i=1}^n (y_i - x_i'\beta)^2
\; + \; \frac{\lambda}{n} \sum_{j=1}^p \ell_j |\beta_j|.
$$

where:

- `λ` is the penalty level (same for all coefficients),
- `ℓ_j` is the penalty loading for regressor `j` (estimated from the data).

---

## 2. Penalty level $\lambda$ (eq. 2.12)

For a given Lasso step with `n` observations and `p` candidate controls:

$$
\lambda = 2 c \sqrt{n}\; \Phi^{-1}\left(1 - \frac{\gamma}{2p}\right),
$$

where:

- `c` corresponds to `penalty_c` (typical default 1.1),
- `γ` corresponds to `penalty_gamma` (typical default 0.05),
- `Φ^{-1}` is the standard normal quantile function.

### Mapping to scikit-learn’s `Lasso(alpha=...)`

`sklearn.linear_model.Lasso` uses objective

$$
\frac{1}{2n}\|y - X\beta\|_2^2 + \alpha\|\beta\|_1.
$$

To match the paper’s objective, set:

$$
\alpha = \frac{\lambda}{2n}.
$$

(If you use the scaling trick in Section 3, the same `α` is used; the loadings enter through the design rescaling.)

---

## 3. Implementing loadings via column rescaling

A weighted penalty $\sum_j \ell_j |\beta_j|$ can be turned into an unweighted penalty by defining:

- rescaled design: $\tilde X_{ij} = X_{ij} / \ell_j$,
- transformed coefficients: $\theta_j = \ell_j \beta_j$,
- Note that these two aspects cancel out. Via insertion into the objective function we can see that the approach is correct.
- Due to rescaling of coefficients we do NOT want to standardise X before the algoirthm.

Then:

$$
y - X\beta = y - \tilde X\theta, \qquad
\sum_j \ell_j |\beta_j| = \sum_j |\theta_j|.
$$

So we can fit an **ordinary Lasso** on `X_scaled = X / loadings`, obtain `theta_hat`,
and map back:

$$
\beta\_hat = \theta\_hat / \ell.
$$

Implementation details:

- Let `loadings` be a length-`p` array.
- Compute `X_scaled = X_ctrl / loadings` **columnwise**.
- Fit `Lasso(alpha=lambda_/(2n), fit_intercept=False, max_iter=...)` to `(X_scaled, y_vec)`.
- Unscale coefficients to the original regressors: `beta_hat = theta_hat / loadings`.

> **Numerical stability:** enforce a floor, e.g. `loadings = np.maximum(loadings, eps)`.

---

## 4. Estimating penalty loadings (Algorithm 1, Appendix A)

### 4.1 Inputs and hyperparameters

Inputs per Lasso step:

- `y`: array shape `(n,)`
- `X`: array shape `(n, p)`
- `c, γ` (penalty hyperparameters)
- stopping parameters:
  - `K` (max iterations), e.g. 5–10
  - `ν` (tolerance), e.g. `1e-4` or `1e-3`
- `eps` loading floor, e.g. `1e-12`

### 4.2 Initialization (important)

Algorithm 1 initializes loadings from residuals of an initial “small” model `I0`.
In our integration, the clean choice is:

- If the code already **residualized `y` and `X`** with respect to a constant, fixed effects, and always-include controls,
  take residuals from `I0 = {}` on the residualized data, i.e.:

  - `e0 = y` (since `y` is already partialled out)
  - `ℓ_{j,0} = sqrt( mean( X[:,j]^2 * e0^2 ) )`

- If you run feasible Lasso on *raw* (non-residualized) data, then a faithful choice is `I0 = {intercept}`,
  i.e. `e0 = y - mean(y)`.

### 4.3 Iteration

For `k = 0, 1, ..., K-1`:

1) **Compute penalty level**
   `λ = 2*c*sqrt(n)*Phi^{-1}(1 - γ/(2p))`

2) **Weighted Lasso via rescaling**

   - `X_scaled = X / ℓ_k` (columnwise)
   - `alpha = λ / (2n)`
   - Fit Lasso on `(X_scaled, y)` → `theta_hat`
   - Map back: `beta_hat = theta_hat / ℓ_k`
   - Selected set `T_k = { j : beta_hat[j] != 0 }`
   - Let `s_k = |T_k|`

3) **Post-Lasso (OLS refit on selected set)**

   - If `T_k` is empty: set `e_k = y`
   - Else:
     - Solve OLS on the original scale using only selected columns:
       `beta_pl = argmin_b || y - X_T b ||_2^2`
     - Residuals: `e_k = y - X_T @ beta_pl`

   Notes:

   - Since `y` and `X` are residualized in the PDS workflow, **do not add an intercept** in Post-Lasso.
   - Use `np.linalg.lstsq` (or statsmodels OLS without constant) for numerical robustness.

4) **Update loadings with df correction**
   Compute the raw loading update:

   $$
   \tilde\ell_{j,k+1} = \sqrt{ \frac{1}{n}\sum_{i=1}^n x_{ij}^2 e_{k,i}^2 }.
   $$

   Apply the degrees-of-freedom correction from Algorithm 1:

   $$
   \ell_{j,k+1} = \tilde\ell_{j,k+1}\;\sqrt{\frac{n}{\max(n - s_k,\; 1)}}.
   $$

   Then clip:

   - `ℓ_{k+1} = np.maximum(ℓ_{k+1}, eps)`.

5) **Check convergence (scale-invariant relative criterion)**

   To ensure invariance to arbitrary positive rescalings of controls or responses, `pdslasso/lasso.py` runs the iteration on RMS-normalized active columns $\bar X_j = X_j / \mathrm{rms}(X_j)$ and $\bar y = y / \mathrm{rms}(y)$ (which is mathematically equivalent to the weighted Lasso objective above), applies `eps` as a relative floor on the normalized loadings $\bar\ell$, and checks the relative change:

   $$
   \delta_k = \max_{j \in \text{active}} \frac{|\bar\ell_{j,k+1} - \bar\ell_{j,k}|}{\max(\bar\ell_{j,k}, \bar\ell_{j,k+1}, \varepsilon)}.
   $$

   - If $\delta_k \le \nu$ (`tol`), stop with `converged = True`.
   - If the iteration limit `max_iter` is reached without satisfying $\delta_k \le \nu$, stop with `converged = False`.

### Stopping and final-fit convention (Appendix A alignment)

In Belloni, Chernozhukov, and Hansen (2014) Appendix A (Algorithm 1), each iteration $k$ computes Post-Lasso residuals from the Lasso fit using loadings $\ell_k$, updates to $\ell_{k+1}$, and stops once the loading change is within $\nu$ or the iteration cap is reached. In `pdslasso/lasso.py`:

- Up to `max_iter` Lasso fits are executed (`max_iter` must be a positive integer).
- The returned `FeasibleLassoResult` (`model`, `selected`, `loadings`, `converged`, `n_iter`, `max_rel_change`) stores the exact original-scale `loadings` used to fit the returned `model` (so `model.coef_[active] / loadings[active]` matches the unscaled Lasso coefficients $\hat\beta$). When the loop converges to a fixed support, $\ell_{k+1} = \ell_k$ identically ($\delta_k = 0$).
- Absorbed/zero candidate columns ($\mathrm{rms}(X_j) = 0$) are excluded from the active Lasso solve and assigned zero coefficient and zero loading; a zero residual response ($\mathrm{rms}(y) = 0$) returns an empty selection with `converged = True` and `n_iter = 0`.
- An exact noiseless Post-Lasso fit stops immediately with `converged = True` (preventing loadings from collapsing to `eps`), while a saturated Post-Lasso fit ($s_k \ge n$) stops with `converged = False`.

### 4.4 Pseudocode

```python
def fit_feasible_lasso(y, X, c=1.1, gamma=0.05, K=6, nu=1e-4, eps=1e-12):
    n, p = X.shape

    # Detect zero response or absorbed/zero columns; normalize active columns to unit RMS
    y_scale = rms(y)
    x_scales = np.array([rms(X[:, j]) for j in range(p)])
    active = x_scales > 0
    if y_scale == 0 or not np.any(active):
        return zero_result(p)

    X_norm = X[:, active] / x_scales[active]
    y_norm = y / y_scale

    # Initial normalized loadings (y already partialled out on constant/FE/forced controls)
    l_bar = np.maximum(np.sqrt(np.mean((X_norm**2) * (y_norm[:, None]**2), axis=0)), eps)
    lam = 2 * c * np.sqrt(n) * norm.ppf(1 - gamma / (2 * p))
    alpha = lam / (2 * n)

    converged = False
    for iteration in range(1, K + 1):
        fit = Lasso(alpha=alpha, fit_intercept=False, max_iter=10000).fit(X_norm / l_bar, y_norm)
        beta_bar = fit.coef_ / l_bar
        T = np.flatnonzero(beta_bar != 0)
        s = len(T)
        used_l_bar = l_bar.copy()

        if s >= n:  # saturated Post-Lasso
            break

        resid = post_lasso_residuals(X_norm, y_norm, T)
        if rms(resid) <= rank_tol:  # exact noiseless fit
            converged = True
            break

        l_bar_new = np.sqrt(np.mean((X_norm**2) * (resid[:, None]**2), axis=0))
        l_bar_new *= np.sqrt(n / (n - s))
        l_bar_new = np.maximum(l_bar_new, eps)

        rel_diff = np.max(np.abs(l_bar_new - l_bar) / np.maximum(np.maximum(l_bar, l_bar_new), eps))
        if rel_diff <= nu:
            converged = True
            break
        l_bar = l_bar_new

    loadings = x_scales[active] * y_scale * used_l_bar
    return fit, T, loadings, converged, iteration
```

---

## 5. Integration into `pdslasso` (post-double selection)

In `fit()` (current structure):

1) Prepare data: `y_vec`, `d_vec`, candidate controls `X_lasso`.
2) Build `partial_out_matrix` (always-include controls + FE dummies); the
   residualization helper always adds a constant to this design.
3) Residualize:
   - `X_lasso_resid = partial_out(X_lasso, partial_out_matrix)`
   - `y_resid = partial_out(y_vec, partial_out_matrix)`
   - `d_resid = partial_out(d_vec, partial_out_matrix)`

Then run **two feasible-Lasso selections**:

- Lasso step A (treatment model): feasible Lasso of `d_resid` on `X_lasso_resid`
  → selected set `T_d`

- Lasso step B (outcome model): feasible Lasso of `y_resid` on `X_lasso_resid`
  → selected set `T_y`

Union:

- `T = T_d ∪ T_y ∪ always_include_controls`

Final regression (unchanged from existing code):

- OLS of **raw** `y` on **raw** `d` and selected controls (plus FE dummies),
  with `cov_type="HC1"`.

---

## 6. Implementation notes and edge cases

- **No candidate controls (`p = 0`)**: skip feasible Lasso and return empty selection.
- **All-zero / near-zero columns** after partial-out can produce near-zero loadings:
  - clip `ℓ_j` to `eps` and optionally drop columns whose variance is numerically zero.
- **fit_intercept**:
  - In the PDS workflow (after partialling out a constant and any other
    non-penalized controls), set `fit_intercept=False` for both Lasso and
    Post-Lasso.
- **Determinism**:
  - sklearn’s coordinate descent is deterministic given the same inputs (no random seed needed),
    but upstream preprocessing should preserve column ordering and alignment.

---

## 7. Recommended defaults

Good “paper-like” defaults:

- `penalty_c = 1.1`
- `penalty_gamma = 0.05`
- `K = 6`
- `nu = 1e-4` (or `1e-3` if you want fewer iterations)
- `eps = 1e-12`
