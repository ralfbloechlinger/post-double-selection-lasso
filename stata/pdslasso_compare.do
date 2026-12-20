version 16.0
clear all
set more off

* Run from the repository root (or pass optional data_path and out_path args):
*   stata -b do stata/pdslasso_compare.do
*
* Fixture provenance:
*   Generated with pdslasso.sim_data.simulate_pds_data(
*       n=500, p=50, true_effect=3.0, random_seed=2024
*   ) using NumPy legacy MT19937 RNG and frozen at tests/fixtures/pdslasso_sim.csv.
*
* If needed: ssc install lassopack, replace

args data_path out_path
if ("`data_path'" == "") local data_path "tests/fixtures/pdslasso_sim.csv"
if ("`out_path'" == "") local out_path "stata/pdslasso_results.csv"

* Record installed Stata and lassopack versions in the log.
di "Stata version: `c(stata_version)'"
capture noisily which pdslasso
capture noisily which rlasso

import delimited using "`data_path'", clear

* Candidate controls are x* columns.
ds x*
local controls `r(varlist)'

pdslasso y d (`controls'), loptions(c(1.1) gamma(0.05))

local stata_ver "`c(stata_version)'"
local pdslasso_ver ""
capture local pdslasso_ver "`e(version)'"
local rlasso_ver ""
capture {
    quietly rlasso, version
    local rlasso_ver "`r(version)'"
}

* Extract coefficient on treatment.
matrix b = e(b)
local d_col = colnumb(b, "d")
if (`d_col' == .) {
    di as error "Treatment variable 'd' not found in e(b) colnames."
    exit 198
}
scalar d_coef = b[1, `d_col']

* Selected controls from final regression coefficients.
local selected ""
local names : colnames b
foreach name of local names {
    if ("`name'" != "d" & "`name'" != "_cons") {
        local selected "`selected' `name'"
    }
}
local selected = trim("`selected'")
local selected_csv : subinstr local selected " " ",", all

* Write output CSV (quote selected controls to keep them in one column).
local d_coef_str = string(d_coef, "%21.12f")
file open outf using "`out_path'", write replace
file write outf "treatment_coef,selected_controls,stata_version,pdslasso_version,rlasso_version" _n
file write outf `"`d_coef_str',"`selected_csv'",`stata_ver',`pdslasso_ver',`rlasso_ver'"' _n
file close outf
