# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Post-Double-Selection Lasso Walkthrough
#
# This notebook demonstrates `PDSLasso` on simulated high-dimensional data and
# compares its sampling distribution against standard `LassoCV` and unadjusted
# OLS in a Monte Carlo experiment.

# %%
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler

from pdslasso import PDSLasso, simulate_pds_data

# %% [markdown]
# ## Single Simulated Dataset

# %%
BETA = 3.0

df, meta = simulate_pds_data(true_effect=BETA)
control_cols = [col for col in df.columns if col.startswith("x")]
y_col = "y"
d_col = "d"

print(df.head())

pds_lasso_obj = PDSLasso(df, y_col, d_col, control_cols)
fit_lasso = pds_lasso_obj.fit()

print("Selected controls:", pds_lasso_obj.selected_controls)
fit_lasso.summary()

# %% [markdown]
# ## Monte Carlo Comparison: PDS-Lasso vs. Regular Lasso vs. OLS

# %%
beta_hat_list = []

N_sim = 500

for i in range(N_sim):
    df, meta = simulate_pds_data(true_effect=BETA, random_seed=i)
    control_cols = [col for col in df.columns if col.startswith("x")]
    y_col = "y"
    d_col = "d"

    pds_lasso_obj = PDSLasso(df, y_col, d_col, control_cols)
    fit_lasso = pds_lasso_obj.fit()
    beta_hat_pds = fit_lasso.params["d"]

    # Regular Lasso with standardized controls
    X_controls = pd.DataFrame(
        StandardScaler().fit_transform(df[control_cols]),
        columns=control_cols,
    )
    X = pd.concat([df[d_col], X_controls], axis=1)
    y = df[y_col]

    regular_lasso = LassoCV().fit(X, y)
    beta_hat_lasso = regular_lasso.coef_[0]

    # Regular OLS without controls
    regular_reg = sm.OLS(endog=y, exog=sm.add_constant(df[d_col])).fit()
    beta_hat_ols = regular_reg.params["d"]

    beta_hat_list.append(
        {
            "pds": beta_hat_pds,
            "lasso": beta_hat_lasso,
            "ols": beta_hat_ols,
        }
    )

beta_hat_df = pd.DataFrame(beta_hat_list)

# %% [markdown]
# ## Sampling Distributions

# %%
plt.figure(figsize=(10, 6))
sns.kdeplot(beta_hat_df["pds"], label="Post-double-selection Lasso")
sns.kdeplot(beta_hat_df["lasso"], label="Regular Lasso")
sns.kdeplot(beta_hat_df["ols"], label="Regular OLS (no controls)")
plt.axvline(BETA, color="black", linestyle="--", label="True effect")
plt.legend()
plt.title(f"Distributions of estimates over {N_sim} simulations")
plt.xlabel("Estimated effect")
plt.ylabel("Density")
plt.show()
