*===============================================================================
* Replication Script: Quadros de Pessoal (2010 - 2023 / 2010 - 2022)
* Package: Assessing and Interpreting the Sickness Absence Gap (Employer-Employee Panel)
* Authors: João Rocha-Gomes, Judite Gonçalves, Pedro S. Martins,
*          Mário Amorim-Lopes, Enzo Aragão
*
* Requirements: Stata 17/18 with `reghdfe` and `ftools` installed
*   (Guimarães and Portugal, 2010):
*   ssc install ftools, replace
*   ssc install reghdfe, replace
*
* Usage:
*   Set global QP_DATA_PATH to the local path of your authorised Quadros de
*   Pessoal worker-October extract before running this script.
*===============================================================================

clear all
set more off

if "$QP_DATA_PATH" == "" {
    global QP_DATA_PATH "./data/qp2010_2023doenca.dta"
}
if "$QP_OUT_DIR" == "" {
    global QP_OUT_DIR "./output/qp"
}
cap mkdir "$QP_OUT_DIR"

use "$QP_DATA_PATH", clear

* Restrict to private-sector salaried employees aged 18 - 65 (reference month: October)
keep if inrange(idade, 18, 65)

* Core covariates
gen double idade2 = (idade^2) / 100
gen double ten2   = (ten^2) / 100
gen byte fem_parent2 = fem * parent2

* Absence margins in October
*   doenca       : Any sickness absence in October (0/1)
*   doenca_3d    : Unpaid waiting-period sickness <= 3 working days (0/1)
*   doenca_4d    : Statutory-threshold sickness > 3.5 working days (0/1)
*   horas_doenca : Hours absent due to sickness in October
*   dias_doenca  : Days absent due to sickness in October
*   acidente     : Workplace accident absence in October (0/1)
cap gen byte doenca_3d = (doenca == 1 & dias_doenca <= 3)
cap gen byte doenca_4d = (doenca == 1 & dias_doenca > 3.5)

global X_DEMO "idade idade2 foreigner"
global X_FULL "idade idade2 foreigner ten ten2 nonperm"

*-------------------------------------------------------------------------------
* Part 1: Sequential High-Dimensional Fixed Effects (2010 - 2022)
*         (Model 1: Year FE; Model 2: + Demo/Educ; Model 3: + 4-digit Occ FE;
*          Model 4: + Firm FE)
*-------------------------------------------------------------------------------
preserve
keep if inrange(ano, 2010, 2022)

foreach y in doenca doenca_4d horas_doenca {
    di as text "=== Sequential HDFE for outcome: `y' ==="
    reghdfe `y' fem, absorb(ano) vce(cluster ntrab)
    reghdfe `y' fem $X_FULL, absorb(ano habil2) vce(cluster ntrab)
    reghdfe `y' fem $X_FULL, absorb(ano habil2 prof) vce(cluster ntrab)
    reghdfe `y' fem $X_FULL, absorb(ano habil2 prof NPC_FIC) vce(cluster ntrab)
}

* Ages 55+ subsample (Firm FE)
reghdfe doenca fem $X_FULL if idade >= 55, absorb(ano habil2 prof NPC_FIC) vce(cluster ntrab)

*-------------------------------------------------------------------------------
* Part 2: Within-Firm Parenthood Interaction and Workplace-Accident Placebo
*-------------------------------------------------------------------------------
foreach y in doenca dias_doenca acidente {
    di as text "=== Within-firm parenthood interaction for outcome: `y' ==="
    reghdfe `y' fem parent2 fem_parent2, absorb(ano) vce(cluster ntrab)
    reghdfe `y' fem parent2 fem_parent2 $X_FULL, absorb(ano habil2) vce(cluster ntrab)
    reghdfe `y' fem parent2 fem_parent2 $X_FULL, absorb(ano habil2 prof) vce(cluster ntrab)
    reghdfe `y' fem parent2 fem_parent2 $X_FULL, absorb(ano habil2 prof NPC_FIC) vce(cluster ntrab)
}

*-------------------------------------------------------------------------------
* Part 4: Oaxaca-Blinder Unpaid-Absence Accounting in the Wage Gap
*         (Oaxaca, 1973; Online Appendix Section A1.3, Equation A5)
*-------------------------------------------------------------------------------
local H0 = 173       // Standard monthly contractual hours (40h x 4.325 weeks)
local GPG_PCT = 16.7 // Benchmark national gender pay gap (CIG, 2017)

qui reghdfe horas_doenca fem $X_FULL, absorb(ano habil2 prof) vce(cluster ntrab)
scalar dh_occ    = _b[fem]
scalar wedge_occ = (dh_occ / `H0') * 100
scalar share_occ = (wedge_occ / `GPG_PCT') * 100

qui reghdfe horas_doenca fem $X_FULL, absorb(ano habil2 prof NPC_FIC) vce(cluster ntrab)
scalar dh_firm    = _b[fem]
scalar wedge_firm = (dh_firm / `H0') * 100
scalar share_firm = (wedge_firm / `GPG_PCT') * 100

di as result "=== Unpaid-Absence Wage-Gap Accounting (H0 = 173h, GPG = 16.7%) ==="
di as text   "Within-occupation extra hours: " %6.2f dh_occ  " -> earnings wedge = " %5.2f wedge_occ  "% (" %4.1f share_occ  "% of GPG)"
di as text   "Within-firm+occ extra hours  : " %6.2f dh_firm " -> earnings wedge = " %5.2f wedge_firm "% (" %4.1f share_firm "% of GPG)"
restore

*-------------------------------------------------------------------------------
* Part 3: Full 2010 - 2023 Logit Average Marginal Effects (October Margins)
*-------------------------------------------------------------------------------
foreach y in doenca doenca_3d acidente {
    di as text "=== Logit AMEs (2010 - 2023) for outcome: `y' ==="
    logit `y' i.fem i.ano, vce(cluster ntrab)
    margins, dydx(fem)

    logit `y' i.fem $X_DEMO i.habil2 i.ano, vce(cluster ntrab)
    margins, dydx(fem)

    logit `y' i.fem $X_FULL i.habil2 i.prof i.ano, vce(cluster ntrab)
    margins, dydx(fem)
}

di as result "Quadros de Pessoal replication script completed."
