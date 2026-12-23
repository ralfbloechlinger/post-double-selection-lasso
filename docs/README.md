# Documentation

Reference notes, algorithm specifications, roadmap, and runnable examples for `pdslasso`.

## Contents

- [Post-Double-Selection Lasso overview](pds_lasso.md) — Model setup, approximate sparsity, and the PDS estimation steps.
- [Feasible Lasso algorithm](feasible_lasso_algo.md) — Detailed specification of the BCH (2014) penalty level, rescaled weighted Lasso, and iterative Post-Lasso penalty loadings.
- [Development roadmap](todo.md) — Active correctness, inference, and maintenance tasks.
- [Example notebook](examples/example.py) — Runnable Jupytext percent-format walkthrough comparing PDS-Lasso, standard Lasso, and OLS on simulated data (open with `pixi run -e notebooks notebook`).
