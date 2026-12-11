# Replication Package: Why Do Women Take More Sick Leave?

**Paper:** *Why Do Women Take More Sick Leave? Morbidity, Caregiving, Financial Incentives, and Selection in Parallel Administrative Panels*
**Authors:** Joao Rocha-Gomes, Judite Goncalves, Pedro S. Martins, Mario Amorim-Lopes, and Enzo Aragao

---

## Overview

This repository provides the full Python and Stata replication code for the econometric analyses and publication figures in the manuscript. The pipeline evaluates competing explanations of the gender gap in sickness absence in parallel across two Portuguese administrative panels:

1. **Social Security Information System & NHS Hospital Discharge Linkage (`2005 - 2012`, Python):**
   - **Decree-Law 146/2005 (September 1, 2005):** Matched-season outpatient difference-in-differences and hospitalisation triple-difference evaluating the `55% -> 65%` statutory sick-pay replacement-rate increase, with archive burn-in audit (`2005m1 - 2005m3` excluded).
   - **Decree-Law 91/2009 (May 1, 2009):** Symmetric 24-month within-employer triple-difference (`2007m5 - 2011m4`, ages `25 - 42` vs. `48 - 62`) evaluating shared parental leave and paid child-sickness attendance leave expansion, with `2006 - 2008` pre-trends and acute hospitalisation placebo.
   - **Portaria No. 337/2004 (Physician Gatekeeping):** Exact 1-day-bin densities, discrete Kaplan-Meier survival curves, excess-bunching ratios at statutory certification caps (`9`, `39`, and `69` paid days), within-employer acuity, and 7-subgroup adjusted all-cause mortality models.
   - **Parallel Dynamic Event Studies (`[-12, +24]` months):** Balanced worker-month event studies around first acute hospitalisation (`SDOIT`) versus first outpatient spell (`SDO`) on formal employment, proportional earnings, and conditional log daily wages.
   - **Publication Figures:** Generates Figures 1 - 3 in high-resolution PNG (`300 DPI`) and vector PDF.
2. **Quadros de Pessoal Employer-Employee Census (`2010 - 2023` / `2010 - 2022`, Stata):**
   - Sequential high-dimensional fixed-effects (`reghdfe`) decompositions absorbing 4-digit occupation and employer fixed effects, within-firm parenthood interactions, workplace-accident placebos, and logit average marginal effects.

---

## Repository Structure

```text
.
├── CITATION.cff                                      # Software citation metadata (CFF 1.2.0)
├── LICENSE                                           # MIT License
├── README.md                                         # Replication instructions
├── requirements.txt                                  # Python dependencies
├── .zenodo.json                                      # Zenodo archival metadata for DOI minting
├── src/
│   └── 01_social_security_econometrics_and_figures.py
└── stata/
    └── 02_quadros_de_pessoal_hdfe.do
```

---

## Data Availability and Confidentiality

**No confidential administrative microdata are included in this repository.** Both underlying datasets are governed by Portuguese statistical secrecy and data protection agreements:

- **Portuguese Social Security Microdata (`2005 - 2012`):** Obtained under research protocol from *Instituto de Informatica, I.P.* (Ministry of Labour, Solidarity and Social Security), linked to National Health Service hospital discharge records (*Administracao Central do Sistema de Saude*, ACSS). Researchers with authorised access should place the three Stata extracts in `./data/`:
  - `sdoenca3.dta` (monthly sickness benefit spells: `niss`, `y`, `t`, `mes_ref`, `cod_regime`, `fem`, `ano_nasc`, `ano_obito`, `estrang`, `sdoit`, `qtd_dias_pagar`, `taxa`, `data_ini`, `n_proc`)
  - `rem 2017-12-28.dta` (monthly employer-payroll records: `niss`, `ano_mes`, `valor`, `ee`)
  - `niss_dist_conc.dta` (worker municipality registry: `niss`, `dist_morada`, `conc_morada`)
- **Quadros de Pessoal (`2010 - 2023`):** Maintained by *Gabinete de Estrategia e Planeamento* (GEP/MTSSS) and accessible to accredited researchers via *Instituto Nacional de Estatistica* (INE) safe-center protocols.

---

## Software Requirements & Reproduction

### 1. Python Pipeline (Social Security Econometrics & Figures 1 - 3)

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run full econometric estimation and generate Figures 1 - 3
python src/01_social_security_econometrics_and_figures.py --data-dir ./data --output-dir ./output

# Optional: regenerate Figures 1 - 3 directly from a precomputed JSON results file
python src/01_social_security_econometrics_and_figures.py --figures-only-from-json ./output/results/econometric_results.json --output-dir ./output
```

### 2. Stata Pipeline (Quadros de Pessoal HDFE & AMEs)

Install `ftools` and `reghdfe` in Stata 17/18, set `$QP_DATA_PATH` to your authorised extract, and run:

```stata
global QP_DATA_PATH "/path/to/qp2010_2023doenca.dta"
do stata/02_quadros_de_pessoal_hdfe.do
```

---

## Archival Citation (Zenodo)

This repository includes `CITATION.cff` and `.zenodo.json` metadata for archival DOI minting via Zenodo upon tagged release (`v1.0.0`).
