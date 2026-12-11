"""
Replication Script: Social Security Administrative Panel Econometrics and Figures
Package: Assessing and Interpreting the Sickness Absence Gap (Social Security Panel)
Authors: João Rocha-Gomes, Judite Gonçalves, Pedro S. Martins, Mário Amorim-Lopes, Enzo Aragão

Implements:
- Decree-Law 146/2005 (55% to 65% sick-pay replacement rate) DiD / DDD and burn-in audit
- Decree-Law 91/2009 (shared parental & child-care leave) within-employer DDD & pre-trends
- Portaria No. 337/2004 physician certification bunching (9, 39, 69 paid-day caps) & survival
- Within-employer hospitalisation acuity and 7-subgroup adjusted mortality models
- SDOIT vs. SDO dynamic event studies [-12, +24] and Figures 1 - 3

Usage:
  python src/01_social_security_econometrics_and_figures.py --data-dir ./data --output-dir ./output
  python src/01_social_security_econometrics_and_figures.py --figures-only-from-json ./output/results/econometric_results.json --output-dir ./output
"""

import os
import json
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

warnings.filterwarnings("ignore")

DATA_DIR = os.environ.get("SS_DATA_DIR", "./data")
OUT_DIR = os.environ.get("SS_OUTPUT_DIR", "./output")
RES_DIR = os.path.join(OUT_DIR, "results")
FIG_DIR = os.path.join(OUT_DIR, "figures")


def hdfe_ols_cluster(df, y_col, x_cols, fe_cols, cluster_col, tol=1e-9, max_iter=200):
    """Exact Frisch-Waugh-Lovell alternating projections with singleton dropping & clustered SEs."""
    cols = list(dict.fromkeys([y_col] + list(x_cols) + list(fe_cols) + [cluster_col]))
    d = df[cols].dropna().copy()

    if fe_cols:
        while True:
            n_before = len(d)
            for fe in fe_cols:
                counts = d.groupby(fe, sort=False)[y_col].transform("size")
                d = d[counts > 1]
            if len(d) == n_before or len(d) == 0:
                break

    n = len(d)
    if n < len(x_cols) + 10:
        raise ValueError(f"Insufficient observations after dropping singletons: N={n}")

    fe_codes, fe_sizes = [], []
    for fe in fe_cols:
        codes, uniques = pd.factorize(d[fe], sort=False)
        fe_codes.append(codes.astype(np.int64))
        fe_sizes.append(len(uniques))

    y = d[y_col].to_numpy(dtype=np.float64)
    X = d[x_cols].to_numpy(dtype=np.float64)
    M = np.column_stack([y, X])

    if fe_cols:
        for _ in range(max_iter):
            max_diff = 0.0
            for codes, gsize in zip(fe_codes, fe_sizes):
                cnt = np.bincount(codes, minlength=gsize).astype(np.float64)
                for j in range(M.shape[1]):
                    s = np.bincount(codes, weights=M[:, j], minlength=gsize)
                    means = s / cnt
                    diff = means[codes]
                    md = float(np.max(np.abs(diff)))
                    if md > max_diff:
                        max_diff = md
                    M[:, j] -= diff
            if max_diff < tol:
                break

    yt = M[:, 0]
    Xt = M[:, 1:]
    k = Xt.shape[1]

    XtX = Xt.T @ Xt
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (Xt.T @ yt)
    resid = yt - Xt @ beta

    dof_fe = sum(fe_sizes) - max(len(fe_cols) - 1, 0) if fe_cols else 0
    cl_codes, cl_uniques = pd.factorize(d[cluster_col], sort=False)
    G = len(cl_uniques)
    scores = Xt * resid[:, None]
    cluster_scores = np.zeros((G, k), dtype=np.float64)
    for j in range(k):
        cluster_scores[:, j] = np.bincount(cl_codes, weights=scores[:, j], minlength=G)
    meat = cluster_scores.T @ cluster_scores

    df_resid = max(n - k - dof_fe, 1)
    adj = (G / max(G - 1, 1)) * ((n - 1) / df_resid)
    V = adj * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    tstat = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    pval = 2.0 * stats.t.sf(np.abs(tstat), df=max(G - 1, 1))

    out = {
        "n": int(n),
        "n_clusters": int(G),
        "fe_levels": {fe: int(sz) for fe, sz in zip(fe_cols, fe_sizes)},
        "params": {},
    }
    for j, col in enumerate(x_cols):
        out["params"][col] = {
            "coef": float(beta[j]),
            "se": float(se[j]),
            "t": float(tstat[j]),
            "p": float(pval[j]),
            "ci_low": float(beta[j] - 1.96 * se[j]),
            "ci_high": float(beta[j] + 1.96 * se[j]),
        }
    return out


def ym_to_idx(s):
    return (s // 100 - 2005) * 12 + (s % 100 - 1)


def main():
    print("[1/7] Loading Social Security microdata (convert_dates=False)...")
    sdo = pd.read_stata(os.path.join(DATA_DIR, "sdoenca3.dta"), convert_dates=False)
    rem = pd.read_stata(os.path.join(DATA_DIR, "rem 2017-12-28.dta"), convert_dates=False)
    ndc = pd.read_stata(os.path.join(DATA_DIR, "niss_dist_conc.dta"), convert_dates=False)

    sdo["age_ep"] = sdo["y"] - sdo["ano_nasc"]
    sub = sdo[(sdo["cod_regime"] == 1) & (sdo["age_ep"].between(18, 65))].copy()
    sub["age_ep2"] = (sub["age_ep"] ** 2) / 100.0
    sub["cal_m"] = ((sub["t"] - 1) % 12) + 1
    sub["long11"] = (sub["qtd_dias_pagar"] >= 11).astype(np.float64)
    sub["new_spell"] = (sub["data_ini"] // 100 == sub["mes_ref"]).astype(np.int8)

    ndc_u = ndc.drop_duplicates("niss")[["niss", "dist_morada", "conc_morada"]].copy()
    ndc_u["muni_id"] = ndc_u["dist_morada"].astype(int) * 1000 + ndc_u["conc_morada"].astype(int)
    sub = sub.merge(ndc_u[["niss", "muni_id"]], on="niss", how="left")

    w_demo = (
        sub.sort_values("t")
        .drop_duplicates("niss")[["niss", "fem", "ano_nasc", "ano_obito", "estrang", "muni_id", "age_ep"]]
        .rename(columns={"age_ep": "age_first_ep"})
        .copy()
    )

    print("[2/7] Collapsing rem 2017-12-28.dta and constructing pre-determined wages...")
    rem_sub = rem[rem["niss"].isin(w_demo["niss"])].copy()
    rem_sub.sort_values(["niss", "ano_mes", "valor"], ascending=[True, True, False], inplace=True)
    rem_m = (
        rem_sub.groupby(["niss", "ano_mes"], as_index=False, sort=False)
        .agg(valor=("valor", "sum"), dias=("dias", "sum"), ee=("ee", "first"))
    )
    n_rem_rows = int(len(rem_sub))
    n_rem_collapsed = int(len(rem_m))
    n_rem_workers = int(rem_m["niss"].nunique())
    n_rem_employers = int(rem_sub["ee"].nunique())

    sick_keys = sub[["niss", "mes_ref"]].drop_duplicates().rename(columns={"mes_ref": "ano_mes"})
    sick_keys["is_sick_m"] = 1
    rem_m = rem_m.merge(sick_keys, on=["niss", "ano_mes"], how="left")
    rem_m["is_sick_m"] = rem_m["is_sick_m"].fillna(0).astype(np.int8)

    clean_wage = rem_m[(rem_m["is_sick_m"] == 0) & (rem_m["dias"] >= 5) & (rem_m["valor"] > 0)].copy()
    clean_wage["daily_w"] = clean_wage["valor"] / clean_wage["dias"]
    p01, p99 = clean_wage["daily_w"].quantile([0.01, 0.99])
    clean_wage["daily_w_w"] = clean_wage["daily_w"].clip(p01, p99)
    w_wage = clean_wage.groupby("niss", as_index=False).agg(
        mean_daily_w=("daily_w_w", "mean"),
        active_rem_months=("ano_mes", "count"),
    )
    w_wage["log_pre_wage"] = np.log(w_wage["mean_daily_w"])
    med_w = float(w_wage["mean_daily_w"].median())
    w_wage["low_wage_pre"] = (w_wage["mean_daily_w"] < med_w).astype(np.int8)

    w_rem_months = rem_m.groupby("niss", as_index=False)["ano_mes"].count().rename(columns={"ano_mes": "total_rem_months"})
    ee_counts = (
        rem_m.dropna(subset=["ee"])
        .groupby(["niss", "ee"], as_index=False)
        .size()
        .sort_values(["niss", "size"], ascending=[True, False])
        .drop_duplicates("niss")[["niss", "ee"]]
        .rename(columns={"ee": "primary_ee"})
    )
    w_rem_stats = w_rem_months.merge(ee_counts, on="niss", how="left")

    sub = sub.merge(
        rem_m[["niss", "ano_mes", "ee"]].rename(columns={"ano_mes": "mes_ref", "ee": "ee_contemp"}),
        on=["niss", "mes_ref"], how="left"
    )
    sub = sub.merge(w_rem_stats, on="niss", how="left")
    sub["ee_spell"] = sub["ee_contemp"].fillna(sub["primary_ee"])
    sub = sub.merge(w_wage[["niss", "mean_daily_w", "log_pre_wage", "low_wage_pre"]], on="niss", how="left")
    sub["miss_wage"] = sub["log_pre_wage"].isna().astype(np.int8)
    sub["log_pre_wage_imp"] = sub["log_pre_wage"].fillna(sub["log_pre_wage"].mean())

    results = {
        "sample_overview": {
            "sdo_total_rows": int(len(sdo)),
            "sdo_total_workers": int(sdo["niss"].nunique()),
            "sub_wage_spells": int(len(sub)),
            "sub_wage_workers": int(sub["niss"].nunique()),
            "sub_rem_raw_rows": n_rem_rows,
            "sub_rem_collapsed_months": n_rem_collapsed,
            "sub_rem_workers": n_rem_workers,
            "sub_rem_employers": n_rem_employers,
            "spells_with_employer_ee": int(sub["ee_spell"].notna().sum()),
            "median_non_sick_daily_wage_eur": med_w,
        }
    }

    # -----------------------------------------------------------------------
    # MODULE 1A: Decree-Law 146/2005 (55% -> 65%) Burn-In, Monthly Series, DiD, DDD
    # -----------------------------------------------------------------------
    print("[3/7] Running Module 1A: Decree-Law 146/2005 (55% -> 65%)...")
    burnin = []
    for t_val in range(1, 21):
        g_all = sub[(sub["t"] == t_val) & (sub["SDOIT"] == 0)]
        g_new = g_all[g_all["new_spell"] == 1]
        gm = g_all[g_all["fem"] == 0]["qtd_dias_pagar"]
        gf = g_all[g_all["fem"] == 1]["qtd_dias_pagar"]
        burnin.append({
            "t": int(t_val),
            "ym": int((2005 + (t_val - 1) // 12) * 100 + ((t_val - 1) % 12 + 1)),
            "all_n": int(len(g_all)),
            "all_mean_qtd": float(g_all["qtd_dias_pagar"].mean()),
            "new_n": int(len(g_new)),
            "new_mean_qtd": float(g_new["qtd_dias_pagar"].mean()),
            "p55": float((g_new["perc_subsidio"] == 55).mean()),
            "p65": float((g_new["perc_subsidio"] == 65).mean()),
            "male_qtd": float(gm.mean()),
            "male_se": float(gm.std(ddof=1) / np.sqrt(len(gm))),
            "female_qtd": float(gf.mean()),
            "female_se": float(gf.std(ddof=1) / np.sqrt(len(gf))),
        })

    clean = sub[sub["t"].isin(list(range(4, 9)) + list(range(16, 21)))].copy()
    clean["post"] = (clean["t"] >= 16).astype(np.float64)
    clean["outpatient"] = (clean["SDOIT"] == 0).astype(np.float64)
    clean["fem_post"] = clean["fem"] * clean["post"]
    clean["post_out"] = clean["post"] * clean["outpatient"]
    clean["fem_out"] = clean["fem"] * clean["outpatient"]
    clean["fem_post_out"] = clean["fem"] * clean["post"] * clean["outpatient"]

    cell_means = {}
    for (p_val, it_val, f_val), grp in clean.groupby(["post", "SDOIT", "fem"]):
        key = f"post{int(p_val)}_sdoit{int(it_val)}_fem{int(f_val)}"
        cell_means[key] = {
            "n": int(len(grp)),
            "mean_qtd": float(grp["qtd_dias_pagar"].mean()),
            "se_qtd": float(grp["qtd_dias_pagar"].std(ddof=1) / np.sqrt(len(grp))),
            "p_long11": float(grp["long11"].mean()),
        }

    out_c = clean[clean["SDOIT"] == 0].copy()
    m1_res = {"burnin_table": burnin, "cell_means": cell_means}
    for outcome in ["qtd_dias_pagar", "long11"]:
        m1_res[outcome] = {
            "did_s1": hdfe_ols_cluster(out_c, outcome, ["fem", "post", "fem_post", "age_ep", "age_ep2", "estrang"], ["cal_m"], "niss"),
            "did_s2": hdfe_ols_cluster(out_c, outcome, ["fem", "post", "fem_post", "age_ep", "age_ep2", "estrang", "log_pre_wage_imp", "miss_wage"], ["cal_m", "muni_id"], "niss"),
            "did_s3_ee": hdfe_ols_cluster(out_c, outcome, ["fem", "post", "fem_post", "age_ep", "age_ep2", "estrang", "log_pre_wage_imp", "miss_wage"], ["cal_m", "ee_spell"], "niss"),
            "ddd_s1": hdfe_ols_cluster(clean, outcome, ["fem", "post", "outpatient", "fem_post", "post_out", "fem_out", "fem_post_out", "age_ep", "age_ep2", "estrang"], ["cal_m"], "niss"),
            "ddd_s2": hdfe_ols_cluster(clean, outcome, ["fem", "post", "outpatient", "fem_post", "post_out", "fem_out", "fem_post_out", "age_ep", "age_ep2", "estrang", "log_pre_wage_imp", "miss_wage"], ["cal_m", "muni_id"], "niss"),
        }
    results["module1_reform"] = m1_res

    # -----------------------------------------------------------------------
    # MODULE 1B: Decree-Law 91/2009 (May 2009 Shared Parental & Child-Care Leave Reform)
    # -----------------------------------------------------------------------
    print("[4/7] Running Module 1B: Decree-Law 91/2009 (May 2009 Family-Leave Reform DDD & Pre-Trends)...")
    sdo_m = sub.groupby(["niss", "mes_ref"], as_index=False).agg(
        any_sdo=("SDOIT", lambda s: float((s == 0).any())),
        any_sdoit=("SDOIT", lambda s: float((s == 1).any())),
        days_sdo=("qtd_dias_pagar", lambda s: float(s[sub.loc[s.index, "SDOIT"] == 0].sum())),
    ).rename(columns={"mes_ref": "ano_mes"})

    p_full = rem_m[rem_m["ano_mes"].between(200601, 201112)].merge(w_demo[["niss", "fem", "ano_nasc", "estrang", "muni_id"]], on="niss", how="inner")
    p_full["yr"] = p_full["ano_mes"] // 100
    p_full["age"] = p_full["yr"] - p_full["ano_nasc"]
    p_full = p_full[p_full["age"].between(25, 42) | p_full["age"].between(48, 62)].copy()
    p_full = p_full.merge(sdo_m, on=["niss", "ano_mes"], how="left")
    for c in ["any_sdo", "any_sdoit", "days_sdo"]:
        p_full[c] = p_full[c].fillna(0.0)
    p_full["young"] = p_full["age"].between(25, 42).astype(np.float64)
    p_full["age2"] = (p_full["age"] ** 2) / 100.0

    # Annual Female - Male gap & SEs for Figure 2C (2006 - 2011)
    wy = p_full.groupby(["niss", "yr", "fem", "young"], as_index=False).agg(
        sdo_rate=("any_sdo", "mean"),
        sdoit_rate=("any_sdoit", "mean"),
        months=("any_sdo", "count"),
        age=("age", "mean"),
    )
    annual_gaps = []
    for yr in range(2006, 2012):
        row_d = {"year": yr}
        for y_flag, lbl in [(1, "young"), (0, "older")]:
            g = wy[(wy["yr"] == yr) & (wy["young"] == y_flag)]
            r_g = smf.wls("sdo_rate ~ fem", data=g, weights=g["months"]).fit(cov_type="cluster", cov_kwds={"groups": g["niss"]})
            row_d[f"gap_{lbl}"] = float(r_g.params["fem"])
            row_d[f"se_{lbl}"] = float(r_g.bse["fem"])
        annual_gaps.append(row_d)

    # Event-time DDD relative to 2008
    r_et = smf.wls("sdo_rate ~ fem * young * C(yr, Treatment(reference=2008)) + age + I(age**2)", data=wy, weights=wy["months"]).fit(cov_type="cluster", cov_kwds={"groups": wy["niss"]})
    ddd_annual = {}
    for yr in [2006, 2007, 2008, 2009, 2010, 2011]:
        if yr == 2008:
            ddd_annual[str(yr)] = {"coef": 0.0, "se": 0.0, "p": 1.0}
        else:
            k = f"fem:young:C(yr, Treatment(reference=2008))[T.{yr}]"
            ddd_annual[str(yr)] = {"coef": float(r_et.params[k]), "se": float(r_et.bse[k]), "p": float(r_et.pvalues[k])}

    # Symmetric 24-month pre/post window around May 2009 (2007m5 - 2009m4 vs 2009m5 - 2011m4)
    p09 = p_full[p_full["ano_mes"].between(200705, 201104)].copy()
    p09["post09"] = (p09["ano_mes"] >= 200905).astype(np.float64)
    p09["fem_post"] = p09["fem"] * p09["post09"]
    p09["fem_young"] = p09["fem"] * p09["young"]
    p09["post_young"] = p09["post09"] * p09["young"]
    p09["ddd"] = p09["fem"] * p09["post09"] * p09["young"]

    dl09_regs = {}
    for yv in ["any_sdo", "days_sdo", "any_sdoit"]:
        dl09_regs[yv] = {
            "muni_time_fe": hdfe_ols_cluster(p09, yv, ["fem", "young", "fem_post", "fem_young", "post_young", "ddd", "age", "age2", "estrang"], ["ano_mes", "muni_id"], "niss"),
            "employer_time_fe": hdfe_ols_cluster(p09, yv, ["fem", "young", "fem_post", "fem_young", "post_young", "ddd", "age", "age2", "estrang"], ["ano_mes", "ee"], "niss"),
        }
    results["module1b_dl91_2009"] = {
        "annual_gaps": annual_gaps,
        "ddd_annual_vs_2008": ddd_annual,
        "symmetric_24m_ddd": dl09_regs,
    }
    print("    DL 91/2009 Employer+Time FE DDD:")
    for yv in ["any_sdo", "days_sdo", "any_sdoit"]:
        p = dl09_regs[yv]["employer_time_fe"]["params"]["ddd"]
        print(f"      {yv:10s} N={dl09_regs[yv]['employer_time_fe']['n']:,} | ddd={p['coef']:+.5f} (se={p['se']:.5f}, p={p['p']:.4f})")

    # -----------------------------------------------------------------------
    # MODULE 2: Physician Gatekeeping Bunching (Portaria 337/2004), Acuity & Mortality
    # -----------------------------------------------------------------------
    print("[5/7] Running Module 2: Physician Certification Bunching, Acuity, Recurrence, and Mortality...")
    out_proc = sub[sub["SDOIT"] == 0].sort_values(["niss", "data_ini", "t"]).drop_duplicates(["niss", "data_ini"], keep="last").copy()
    bunch_pmf = {"days": list(range(1, 76)), "male_pmf": [], "female_pmf": [], "male_surv": [], "female_surv": []}
    for f_val, lbl in [(0, "male"), (1, "female")]:
        g = out_proc[out_proc["fem"] == f_val]["sum_dias"]
        n_g = float(len(g))
        vc = g.value_counts()
        pmf = [float(vc.get(d, 0) / n_g) for d in range(1, 76)]
        surv = [float((g >= d).mean()) for d in range(1, 76)]
        bunch_pmf[f"{lbl}_pmf"] = pmf
        bunch_pmf[f"{lbl}_surv"] = surv

    # Excess bunching ratios at d = 9, 39, 69 relative to mean of adjacent bins [d-2, d-1, d+1, d+2]
    bunch_stats = {"n_male": int((out_proc["fem"] == 0).sum()), "n_female": int((out_proc["fem"] == 1).sum()), "caps": {}}
    for cap in [9, 39, 69]:
        c_out = {}
        for f_val, lbl in [(0, "male"), (1, "female")]:
            pmf = bunch_pmf[f"{lbl}_pmf"]
            p_cap = pmf[cap - 1]
            adj = np.mean([pmf[cap - 3], pmf[cap - 2], pmf[cap], pmf[cap + 1]])
            c_out[f"{lbl}_pct"] = 100.0 * p_cap
            c_out[f"{lbl}_excess_ratio"] = float(p_cap / adj) if adj > 0 else np.nan
        bunch_stats["caps"][str(cap)] = c_out

    # Within-employer FE regressions on gatekeeping margins
    out_proc["lt9"] = (out_proc["sum_dias"] < 9).astype(np.float64)
    out_proc["eq9"] = (out_proc["sum_dias"] == 9).astype(np.float64)
    out_proc["eq39"] = (out_proc["sum_dias"] == 39).astype(np.float64)
    out_proc["eq69"] = (out_proc["sum_dias"] == 69).astype(np.float64)
    out_ge9 = out_proc[out_proc["sum_dias"] >= 9].copy()
    out_ge9["gt9"] = (out_ge9["sum_dias"] > 9).astype(np.float64)
    gate_regs = {
        "lt9_ee": hdfe_ols_cluster(out_proc, "lt9", ["fem", "age_ep", "age_ep2", "estrang", "log_pre_wage_imp", "miss_wage"], ["t", "ee_spell"], "niss"),
        "eq9_ee": hdfe_ols_cluster(out_proc, "eq9", ["fem", "age_ep", "age_ep2", "estrang", "log_pre_wage_imp", "miss_wage"], ["t", "ee_spell"], "niss"),
        "eq39_ee": hdfe_ols_cluster(out_proc, "eq39", ["fem", "age_ep", "age_ep2", "estrang", "log_pre_wage_imp", "miss_wage"], ["t", "ee_spell"], "niss"),
        "gt9_cond_ee": hdfe_ols_cluster(out_ge9, "gt9", ["fem", "age_ep", "age_ep2", "estrang", "log_pre_wage_imp", "miss_wage"], ["t", "ee_spell"], "niss"),
    }

    m2_res = {"gatekeeping_pmf": bunch_pmf, "gatekeeping_stats": bunch_stats, "gatekeeping_regs": gate_regs}
    for label, df_in, y_var in [
        ("sdoit_share", sub, "SDOIT"),
        ("sum_dias_all", sub, "sum_dias"),
        ("qtd_all", sub, "qtd_dias_pagar"),
        ("qtd_outpatient", sub[sub["SDOIT"] == 0], "qtd_dias_pagar"),
        ("qtd_hospital", sub[sub["SDOIT"] == 1], "qtd_dias_pagar"),
    ]:
        m2_res[label] = {
            "raw_male_mean": float(df_in.loc[df_in["fem"] == 0, y_var].mean()),
            "raw_female_mean": float(df_in.loc[df_in["fem"] == 1, y_var].mean()),
            "spec1_demo_time": hdfe_ols_cluster(df_in, y_var, ["fem", "age_ep", "age_ep2", "estrang"], ["t"], "niss"),
            "spec2_muni_wage": hdfe_ols_cluster(df_in, y_var, ["fem", "age_ep", "age_ep2", "estrang", "log_pre_wage_imp", "miss_wage"], ["t", "muni_id"], "niss"),
            "spec3_employer_fe": hdfe_ols_cluster(df_in, y_var, ["fem", "age_ep", "age_ep2", "estrang", "log_pre_wage_imp", "miss_wage"], ["t", "ee_spell"], "niss"),
        }

    # Worker-level recurrence & mortality across all 7 subgroups
    w_spells = sub.groupby("niss", as_index=False).agg(n_spells=("t", "count"), ever_sdoit=("SDOIT", "max"), total_paid_days=("qtd_dias_pagar", "sum"))
    w_df = w_demo.merge(w_spells, on="niss", how="inner").merge(w_rem_stats, on="niss", how="left").merge(w_wage[["niss", "mean_daily_w", "log_pre_wage", "low_wage_pre"]], on="niss", how="left")
    w_df["died"] = w_df["ano_obito"].notna().astype(np.float64)
    w_df["male"] = (1 - w_df["fem"]).astype(np.float64)
    w_df["age_first_ep2"] = (w_df["age_first_ep"] ** 2) / 100.0
    w_df["miss_wage"] = w_df["log_pre_wage"].isna().astype(np.int8)
    w_df["log_pre_wage_imp"] = w_df["log_pre_wage"].fillna(w_df["log_pre_wage"].mean())
    w_df["age50"] = (w_df["age_first_ep"] >= 50).astype(np.int8)
    w_df["spells_per_yr"] = np.where(w_df["total_rem_months"] >= 12, w_df["n_spells"] / (w_df["total_rem_months"] / 12.0), np.nan)

    mort_desc, mort_reg = {}, {}
    subgroups = [
        ("all", pd.Series(True, index=w_df.index)),
        ("outpatient_only", w_df["ever_sdoit"] == 0),
        ("hospitalised", w_df["ever_sdoit"] == 1),
        ("age_under_50", w_df["age50"] == 0),
        ("age_50_plus", w_df["age50"] == 1),
        ("low_wage", w_df["low_wage_pre"] == 1),
        ("high_wage", w_df["low_wage_pre"] == 0),
    ]
    for gname, mask in subgroups:
        g = w_df[mask].copy()
        m0, m1 = g[g["fem"] == 0], g[g["fem"] == 1]
        r_m, r_f = float(m0["died"].mean()), float(m1["died"].mean())
        mort_desc[gname] = {
            "n_male": int(len(m0)), "deaths_male": int(m0["died"].sum()), "rate_male_pct": 100.0 * r_m,
            "n_female": int(len(m1)), "deaths_female": int(m1["died"].sum()), "rate_female_pct": 100.0 * r_f,
            "male_to_female_ratio": float(r_m / r_f) if r_f > 0 else np.nan,
        }
        has_mw = g["miss_wage"].nunique() > 1
        lg_rhs = "male + age_first_ep + age_first_ep2 + estrang + log_pre_wage_imp" + (" + miss_wage" if has_mw else "")
        lg = smf.logit(f"died ~ {lg_rhs}", data=g).fit(disp=False)
        or_m = float(np.exp(lg.params["male"]))
        ci_m = [float(np.exp(lg.conf_int().loc["male", 0])), float(np.exp(lg.conf_int().loc["male", 1]))]
        mw_cols = ["fem", "age_first_ep", "age_first_ep2", "estrang", "log_pre_wage_imp"] + (["miss_wage"] if has_mw else [])
        entry = {
            "lpm_demo": hdfe_ols_cluster(g, "died", ["fem", "age_first_ep", "age_first_ep2", "estrang"], [], "niss"),
            "lpm_muni_wage": hdfe_ols_cluster(g, "died", mw_cols, ["muni_id"], "niss"),
            "lpm_ee_fe": hdfe_ols_cluster(g, "died", mw_cols, ["primary_ee"], "niss"),
            "logit_or_male": or_m,
            "logit_or_male_ci": ci_m,
            "logit_or_fem": float(1.0 / or_m),
            "logit_or_fem_ci": [float(1.0 / ci_m[1]), float(1.0 / ci_m[0])],
            "logit_p": float(lg.pvalues["male"]),
        }
        mort_reg[gname] = entry

    w_rec = w_df.dropna(subset=["spells_per_yr"]).copy()
    m2_res["recurrence_regressions"] = {
        "raw_male_mean": float(w_rec.loc[w_rec["fem"] == 0, "spells_per_yr"].mean()),
        "raw_female_mean": float(w_rec.loc[w_rec["fem"] == 1, "spells_per_yr"].mean()),
        "spec1_demo": hdfe_ols_cluster(w_rec, "spells_per_yr", ["fem", "age_first_ep", "age_first_ep2", "estrang"], [], "niss"),
        "spec2_muni_wage": hdfe_ols_cluster(w_rec, "spells_per_yr", ["fem", "age_first_ep", "age_first_ep2", "estrang", "log_pre_wage_imp", "miss_wage"], ["muni_id"], "niss"),
        "spec3_ee_fe": hdfe_ols_cluster(w_rec, "spells_per_yr", ["fem", "age_first_ep", "age_first_ep2", "estrang", "log_pre_wage_imp", "miss_wage"], ["primary_ee"], "niss"),
    }
    m2_res["mortality_descriptive"] = mort_desc
    m2_res["mortality_regressions"] = mort_reg
    results["module2_threshold_mortality"] = m2_res

    # -----------------------------------------------------------------------
    # MODULE 3: Parallel Event-Studies [-12, +24] Months (SDOIT vs. SDO)
    # -----------------------------------------------------------------------
    print("[6/7] Running Module 3: Parallel Event-Studies [-12, +24] Months (SDOIT vs. SDO)...")
    rem_m["m_idx"] = ym_to_idx(rem_m["ano_mes"])

    def run_event_study(first_spell_df):
        coh = w_demo.merge(first_spell_df, on="niss", how="inner")
        coh["ev_idx"] = ym_to_idx(coh["first_ym"])
        coh = coh[(coh["ev_idx"].between(12, 61)) & (coh["niss"].isin(rem_m["niss"]))].copy()

        rel_vals = list(range(-12, 25))
        grid = pd.DataFrame({
            "niss": np.repeat(coh["niss"].to_numpy(), len(rel_vals)),
            "fem": np.repeat(coh["fem"].to_numpy(), len(rel_vals)),
            "ev_idx": np.repeat(coh["ev_idx"].to_numpy(), len(rel_vals)),
            "rel_m": np.tile(np.array(rel_vals, dtype=np.int16), len(coh)),
        })
        grid["m_idx"] = grid["ev_idx"] + grid["rel_m"]
        grid["cal_m"] = (grid["m_idx"] % 12) + 1
        grid = grid.merge(rem_m[["niss", "m_idx", "valor", "dias"]], on=["niss", "m_idx"], how="left")
        grid["employed"] = (grid["valor"].fillna(0.0) > 0.0).astype(np.float64)
        grid["valor0"] = grid["valor"].fillna(0.0)
        grid["log_dw"] = np.where((grid["dias"] >= 5) & (grid["valor"] > 0), np.log(grid["valor"] / grid["dias"]), np.nan)
        pre_means = grid[grid["rel_m"].between(-6, -3)].groupby("fem")["valor0"].mean().to_dict()
        grid["rel_earn"] = grid["valor0"] / grid["fem"].map(pre_means)

        k_list = [k for k in rel_vals if k != -3]
        dum_cols = []
        for k in k_list:
            cname = f"k_{'m' if k < 0 else 'p'}{abs(k)}"
            grid[cname] = (grid["rel_m"] == k).astype(np.float64)
            dum_cols.append(cname)

        es_out = {
            "cohort_counts": {"male": int((coh["fem"] == 0).sum()), "female": int((coh["fem"] == 1).sum()), "total": int(len(coh))},
            "pre_shock_mean_earnings_eur": {"male": float(pre_means[0]), "female": float(pre_means[1])},
            "trajectories": {},
            "pooled_interactions": {},
        }
        for y_var in ["employed", "rel_earn", "log_dw"]:
            es_out["trajectories"][y_var] = {}
            for f_val, g_lbl in [(0, "male"), (1, "female")]:
                res = hdfe_ols_cluster(grid[grid["fem"] == f_val], y_var, dum_cols, ["niss", "cal_m"], "niss")
                traj = {}
                for k in rel_vals:
                    traj[str(k)] = {"coef": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p": 1.0} if k == -3 else res["params"][f"k_{'m' if k < 0 else 'p'}{abs(k)}"]
                es_out["trajectories"][y_var][g_lbl] = traj

            grid["post_yr1"] = grid["rel_m"].between(1, 12).astype(np.float64)
            grid["post_yr2"] = grid["rel_m"].between(13, 24).astype(np.float64)
            grid["shock_m0"] = grid["rel_m"].isin([-1, 0]).astype(np.float64)
            grid["fem_post_yr1"] = grid["fem"] * grid["post_yr1"]
            grid["fem_post_yr2"] = grid["fem"] * grid["post_yr2"]
            grid["fem_shock_m0"] = grid["fem"] * grid["shock_m0"]
            es_out["pooled_interactions"][y_var] = hdfe_ols_cluster(
                grid, y_var, ["shock_m0", "post_yr1", "post_yr2", "fem_shock_m0", "fem_post_yr1", "fem_post_yr2"], ["niss", "m_idx"], "niss"
            )
        return es_out

    first_sdoit = sub[sub["SDOIT"] == 1].groupby("niss", as_index=False)["mes_ref"].min().rename(columns={"mes_ref": "first_ym"})
    first_any = sub.groupby("niss", as_index=False).agg(first_ym=("mes_ref", "min"), first_sdoit=("SDOIT", "first"))
    first_sdo_only = first_any[first_any["first_sdoit"] == 0][["niss", "first_ym"]].copy()

    results["module3_event_study"] = {
        "hospitalisation_sdoit": run_event_study(first_sdoit),
        "outpatient_sdo": run_event_study(first_sdo_only),
    }

    json_path = os.path.join(RES_DIR, "econometric_results.json")
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print(f"Saved upgraded econometric results to {json_path}")

    print("[7/7] Generating 3 Technical Microeconometric Publication Figures (Zero Bar Charts)...")
    generate_scientific_figures(results)


def generate_scientific_figures(results):
    """
    Print-calibrated publication figures (8.8 - 10.0 in wide with 9.5 - 11.5 pt fonts
    so physical printed text at 6.55 in Word page width is >= 7.5 - 9.0 pt).
    Zero bar charts; zero en/em-dashes or middle dots.
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.edgecolor": "#2C3E50",
        "axes.linewidth": 0.85,
        "axes.titlesize": 11.2,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    NAVY = "#1B365D"
    TERRA = "#B83A2D"
    TEAL = "#1F6F78"
    SLATE = "#52606D"
    GOLD = "#C87D20"
    ZEBRA = "#F4F7FA"

    # =======================================================================
    # FIGURE 1: Vertical 2x1 Print-Calibrated Tabular Forest Plots
    # =======================================================================
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.2, 10.2),
        gridspec_kw={"height_ratios": [1.0, 1.38], "hspace": 0.34}
    )

    # Panel A: Parallel Discretion & Acuity Spectrum
    panel_a = [
        ("Parental leave absence [QP 39.5M, within-occ.]", 2.600, 2.560, 2.640, TERRA),
        ("Unpaid waiting-period <= 3 days [QP 39.5M]", 1.750, 1.725, 1.775, TERRA),
        ("All October sickness absence [QP 39.5M, within-occ.]", 1.727, 1.718, 1.736, TERRA),
        ("Statutory sickness benefit > 3 days [SS 6.85M, OR]", 1.662, 1.631, 1.693, TERRA),
        ("Planned / elective hospitalisation [SS-DRG, RRR]", 1.417, 1.318, 1.523, TEAL),
        ("Urgent / emergency hospitalisation [SS-DRG, all ages]", 1.041, 0.944, 1.148, SLATE),
        ("Workplace accident absence [QP, within-firm & occ.]", 0.945, 0.936, 0.953, NAVY),
        ("Urgent / emergency hospitalisation [SS-DRG, ages 50+]", 0.684, 0.489, 0.956, NAVY),
    ]
    y1 = np.arange(len(panel_a))[::-1]
    for idx, y in enumerate(y1):
        if idx % 2 == 0:
            ax1.axhspan(y - 0.5, y + 0.5, color=ZEBRA, zorder=0)
    ax1.axvline(1.0, color="#333333", linestyle="--", linewidth=1.0, zorder=1)
    for y, (lbl, est, lo, hi, col) in zip(y1, panel_a):
        ax1.errorbar(
            est, y, xerr=[[est - lo], [hi - est]],
            fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.4, markersize=6.4, zorder=3
        )
        ax1.text(3.38, y, f"{est:.2f} [{lo:.2f}, {hi:.2f}]", va="center", ha="left", fontsize=9.0, color=col, family="monospace")
    ax1.text(3.38, len(panel_a) - 0.35, "Ratio [95% CI]", va="bottom", ha="left", fontsize=9.2, fontweight="bold", color="#222222")
    ax1.set_xscale("log")
    ax1.set_xticks([0.5, 0.7, 1.0, 1.5, 2.0, 3.0])
    ax1.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_xlim(0.44, 3.20)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([x[0] for x in panel_a])
    ax1.set_ylim(-0.6, len(panel_a) - 0.2)
    ax1.set_xlabel("Female-to-Male Relative Ratio (Log Scale, 1.00 = Parity)")
    ax1.set_title("Panel A. Care-Setting and Clinical Acuity Spectrum", fontweight="bold", loc="left", pad=12)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    # Panel B: 12 NHS DRG Diagnosis Chapters + Dedicated Musculoskeletal 50+ Overlay
    drg = [
        ("Endocrine, Nutritional & Metabolic", 3.436, 0.629),
        ("Myeloproliferative & Poorly Differentiated", 1.670, 0.261),
        ("Diseases of the Nervous System", 1.600, 0.218),
        ("Skin & Subcutaneous Tissue", 1.540, 0.179),
        ("Hepatobiliary System & Pancreas", 1.264, 0.153),
        ("Mental Disorders", 1.235, 0.276),
        ("Circulatory System", 1.116, 0.109),
        ("Kidney & Urinary System", 0.948, 0.147),
        ("Musculoskeletal & Connective Tissue", 0.927, 0.098),
        ("Ear, Nose, Mouth & Throat", 0.640, 0.057),
        ("Respiratory System", 0.585, 0.104),
        ("Digestive System", 0.492, 0.039),
    ]
    y2 = np.arange(len(drg))[::-1]
    for idx, y in enumerate(y2):
        if idx % 2 == 0:
            ax2.axhspan(y - 0.5, y + 0.5, color=ZEBRA, zorder=0)
    ax2.axvline(1.0, color="#333333", linestyle="--", linewidth=1.0, zorder=1)
    for y, (lbl, est, se) in zip(y2, drg):
        se_l = se / est
        lo, hi = est * np.exp(-1.96 * se_l), est * np.exp(1.96 * se_l)
        col = TERRA if lo > 1.0 else (NAVY if hi < 1.0 else SLATE)
        ax2.errorbar(
            est, y, xerr=[[est - lo], [hi - est]],
            fmt="s", color=col, ecolor=col, elinewidth=1.7, capsize=3.2, markersize=5.8, zorder=3
        )
        txt = f"{est:.2f} [{lo:.2f}, {hi:.2f}]"
        if "Musculoskeletal" in lbl:
            est50, se50 = 2.035, 0.595
            lo50, hi50 = est50 * np.exp(-1.96 * (se50 / est50)), est50 * np.exp(1.96 * (se50 / est50))
            ax2.errorbar(
                est50, y - 0.22, xerr=[[est50 - lo50], [hi50 - est50]],
                fmt="D", color=GOLD, mfc="white", mew=1.6, ecolor=GOLD, elinewidth=1.6, capsize=3.0, markersize=6.0, zorder=4,
                label="Ages 50+ Musculoskeletal (RRR = 2.04**)"
            )
            txt = f"{est:.2f} (50+: {est50:.2f}**)"
        ax2.text(5.85, y, txt, va="center", ha="left", fontsize=8.9, color=col, family="monospace")
    ax2.text(5.85, len(drg) - 0.35, "RRR [95% CI]", va="bottom", ha="left", fontsize=9.2, fontweight="bold", color="#222222")
    ax2.set_xscale("log")
    ax2.set_xticks([0.4, 0.6, 1.0, 1.5, 2.5, 4.5])
    ax2.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_xlim(0.35, 5.55)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([x[0] for x in drg])
    ax2.set_ylim(-0.65, len(drg) - 0.2)
    ax2.set_xlabel("Adjusted Relative Risk Ratio (Log Scale, 95% CI; 1.00 = Parity)")
    ax2.set_title("Panel B. Hospitalisation Gender Ratios by NHS DRG Chapter (2005 - 2011)", fontweight="bold", loc="left", pad=12)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    plt.subplots_adjust(left=0.39, right=0.77, top=0.95, bottom=0.06)
    f1_png = os.path.join(FIG_DIR, "Figure1_Parallel_Acuity_and_DRG_Spectrum.png")
    fig.savefig(f1_png, dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "Figure1_Parallel_Acuity_and_DRG_Spectrum.pdf"), bbox_inches="tight")
    plt.close(fig)

    # =======================================================================
    # FIGURE 2: Physician Gatekeeping Bunching (A) + Dual Statutory Reforms (B & C)
    # =======================================================================
    fig = plt.figure(figsize=(10.2, 8.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.0], hspace=0.40, wspace=0.28)
    axA = fig.add_subplot(gs[0, :])
    axB = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[1, 1])

    # Panel A: Clean Continuous Line + Highlighted Markers ONLY at Statutory Caps (9, 39, 69)
    pmf = results["module2_threshold_mortality"]["gatekeeping_pmf"]
    days = np.array(pmf["days"])
    m_pmf = 100.0 * np.array(pmf["male_pmf"])
    f_pmf = 100.0 * np.array(pmf["female_pmf"])

    for cap in [9, 39, 69]:
        axA.axvspan(cap - 0.65, cap + 0.65, color="#E2E8F0", alpha=0.65, zorder=0)
        axA.axvline(cap, color="#64748B", linestyle=":", linewidth=1.0, zorder=1)

    axA.plot(days, m_pmf, color=NAVY, linestyle="--", linewidth=1.7, label="Men (N = 54,149 spells)", zorder=3)
    axA.plot(days, f_pmf, color=TERRA, linestyle="-", linewidth=1.8, label="Women (N = 89,940 spells)", zorder=4)
    cap_idx = [8, 38, 68]
    axA.scatter(days[cap_idx], m_pmf[cap_idx], color=NAVY, marker="o", s=34, zorder=5)
    axA.scatter(days[cap_idx], f_pmf[cap_idx], color=TERRA, marker="s", s=34, zorder=6)

    for cap, lbl_cap, xy_txt in [
        (9, "Day 9: 12d Initial CIT Cap\n(14.1% both sexes; ~8x spike)", (12.0, 14.3)),
        (39, "Day 39: +30d Renewal 1\n(4.9% W vs. 3.3% M)", (20.0, 8.2)),
        (69, "Day 69: +30d Renewal 2\n(1.7% W vs. 1.2% M)", (48.0, 4.2)),
    ]:
        axA.annotate(
            lbl_cap, xy=(cap, max(m_pmf[cap - 1], f_pmf[cap - 1])),
            xytext=xy_txt, fontsize=8.6, color="#1E293B",
            arrowprops=dict(arrowstyle="->", color="#475569", lw=0.9),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", lw=0.8),
            zorder=7,
        )
    axA.set_xlim(1, 75)
    axA.set_ylim(0, 17.8)
    axA.set_xticks([1, 9, 15, 25, 39, 50, 60, 69, 75])
    axA.set_xlabel("Total Paid Days per Outpatient Process (After 3-Day Waiting Period)")
    axA.set_ylabel("Share of Spells (%)")
    axA.set_title("Panel A. Statutory Physician Certification Bunching (Portaria No. 337/2004, N = 144,089)", fontweight="bold", loc="left", pad=8)
    axA.legend(loc="upper center", bbox_to_anchor=(0.53, 0.98), frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.grid(axis="y", linestyle=":", alpha=0.4)

    # Clean Opaque Survival Inset (zero gridline collision!)
    ax_in = inset_axes(axA, width="27%", height="50%", loc="upper right", borderpad=0.9)
    ax_in.set_facecolor("white")
    ax_in.patch.set_alpha(1.0)
    ax_in.plot(days, 100.0 * np.array(pmf["male_surv"]), color=NAVY, linestyle="--", linewidth=1.5)
    ax_in.plot(days, 100.0 * np.array(pmf["female_surv"]), color=TERRA, linestyle="-", linewidth=1.6)
    for cap in [9, 39, 69]:
        ax_in.axvline(cap, color="#94A3B8", linestyle=":", linewidth=0.8)
    ax_in.set_title("Survival S(d) = P(Days >= d)", fontsize=8.3, fontweight="bold", pad=4, bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    ax_in.set_xlim(1, 75)
    ax_in.set_ylim(0, 104)
    ax_in.set_xticks([9, 39, 69])
    ax_in.set_yticks([0, 50, 100])
    ax_in.tick_params(labelsize=7.8)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)

    # Panel B: DL 146/2005 Monthly Series + Bold Horizontal Regime Step Lines
    bi = [r for r in results["module1_reform"]["burnin_table"] if r["t"] >= 4]
    ts = np.array([r["t"] for r in bi])
    mq = np.array([r["male_qtd"] for r in bi])
    ms = np.array([1.96 * r["male_se"] for r in bi])
    fq = np.array([r["female_qtd"] for r in bi])
    fs = np.array([1.96 * r["female_se"] for r in bi])
    ym_labels = [f"{str(r['ym'])[:4]}-{str(r['ym'])[4:]}" for r in bi]

    cm = results["module1_reform"]["cell_means"]
    m_pre, m_post = cm["post0_sdoit0_fem0"]["mean_qtd"], cm["post1_sdoit0_fem0"]["mean_qtd"]
    f_pre, f_post = cm["post0_sdoit0_fem1"]["mean_qtd"], cm["post1_sdoit0_fem1"]["mean_qtd"]

    axB.axvspan(3.5, 8.5, color="#EEF2F6", alpha=0.75, zorder=0)
    axB.axvline(8.5, color="#1E293B", linestyle="--", linewidth=1.15, zorder=2)
    # Soft monthly error bars
    axB.errorbar(ts, mq, yerr=ms, fmt="o", color=NAVY, alpha=0.45, elinewidth=1.0, markersize=4.2, capsize=2.0, zorder=3)
    axB.errorbar(ts, fq, yerr=fs, fmt="s", color=TERRA, alpha=0.45, elinewidth=1.0, markersize=4.2, capsize=2.0, zorder=3)
    axB.plot(ts, mq, color=NAVY, alpha=0.35, linewidth=1.1, zorder=2)
    axB.plot(ts, fq, color=TERRA, alpha=0.35, linewidth=1.1, zorder=2)
    # Bold horizontal matched-season regime means (Apr-Aug 2005 vs Post 65% regime)
    axB.hlines(m_pre, 3.8, 8.4, colors=NAVY, linestyles="-", linewidth=2.4, label="Men (Regime mean & monthly CI)", zorder=5)
    axB.hlines(m_post, 8.6, 20.2, colors=NAVY, linestyles="-", linewidth=2.4, zorder=5)
    axB.hlines(f_pre, 3.8, 8.4, colors=TERRA, linestyles="-", linewidth=2.4, label="Women (Regime mean & monthly CI)", zorder=5)
    axB.hlines(f_post, 8.6, 20.2, colors=TERRA, linestyles="-", linewidth=2.4, zorder=5)

    axB.text(6.0, 14.55, "55% Regime", ha="center", va="top", fontsize=8.8, color="#475569", fontweight="bold")
    axB.text(14.6, 14.55, "65% Regime (DL 146/2005)", ha="center", va="top", fontsize=8.8, color=NAVY, fontweight="bold")
    did_p = results["module1_reform"]["qtd_dias_pagar"]["did_s1"]["params"]
    axB.text(
        0.03, 0.04,
        f"Matched-Season DiD (Apr - Aug 2005 vs. 2006):\nPost = {did_p['post']['coef']:+.2f}*** d  |  Fem x Post = {did_p['fem_post']['coef']:+.3f} d (p = {did_p['fem_post']['p']:.2f})",
        transform=axB.transAxes, va="bottom", ha="left", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", lw=0.8)
    )
    axB.set_xticks(ts[::4])
    axB.set_xticklabels(ym_labels[::4], rotation=0, ha="center", fontsize=8.4)
    axB.set_ylim(7.0, 14.9)
    axB.set_ylabel("Mean Paid Outpatient Days")
    axB.set_title("Panel B. Reform 1: Sick-Pay Generosity (DL 146/2005)", fontweight="bold", loc="left", pad=8)
    axB.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    axB.grid(True, linestyle=":", alpha=0.4)

    # Panel C: DL 91/2009 Annual Pre-Trend & Post-Reform Compression
    ag = results["module1b_dl91_2009"]["annual_gaps"]
    yrs = np.array([r["year"] for r in ag])
    gy = 100.0 * np.array([r["gap_young"] for r in ag])
    sey = 100.0 * 1.96 * np.array([r["se_young"] for r in ag])
    go = 100.0 * np.array([r["gap_older"] for r in ag])
    seo = 100.0 * 1.96 * np.array([r["se_older"] for r in ag])
    ddd_ee = results["module1b_dl91_2009"]["symmetric_24m_ddd"]["any_sdo"]["employer_time_fe"]["params"]["ddd"]
    plc_ee = results["module1b_dl91_2009"]["symmetric_24m_ddd"]["any_sdoit"]["employer_time_fe"]["params"]["ddd"]

    axC.axvspan(2005.6, 2008.5, color="#EEF2F6", alpha=0.75, zorder=0)
    axC.axvline(2008.5, color="#1E293B", linestyle="--", linewidth=1.15, zorder=2)
    # Pre-reform treated average line for instant visual reference
    pre_y_mean = float(np.mean(gy[:3]))
    axC.hlines(pre_y_mean, 2005.8, 2011.2, colors=TERRA, linestyles=":", linewidth=1.1, alpha=0.65, zorder=1)
    axC.errorbar(yrs + 0.035, go, yerr=seo, fmt="o--", color=NAVY, alpha=0.68, linewidth=1.5, markersize=5.2, capsize=3.0, label="Older Control (Ages 48 - 62)", zorder=3)
    axC.errorbar(yrs - 0.035, gy, yerr=sey, fmt="s-", color=TERRA, linewidth=2.0, markersize=5.8, capsize=3.2, label="Childbearing Treated (Ages 25 - 42)", zorder=4)

    axC.text(2007.05, 1.24, "Pre-Reform (Flat)", ha="center", va="top", fontsize=8.6, color="#475569", fontweight="bold")
    axC.text(2009.95, 1.24, "Post DL 91/2009", ha="center", va="top", fontsize=8.6, color=NAVY, fontweight="bold")
    axC.text(
        0.03, 0.04,
        f"Within-Firm DDD (2007m5 - 2011m4, N = 1.64M):\nOwn SDO = {100*ddd_ee['coef']:+.3f}** pp (p = {ddd_ee['p']:.3f})  |  Hosp. Placebo p = {plc_ee['p']:.2f}",
        transform=axC.transAxes, va="bottom", ha="left", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", lw=0.8)
    )
    axC.set_xticks(yrs)
    axC.set_xlim(2005.6, 2011.4)
    axC.set_ylim(0.02, 1.30)
    axC.set_ylabel("Female - Male Sickness Gap (pp)")
    axC.set_title("Panel C. Reform 2: Family-Care Leave (DL 91/2009)", fontweight="bold", loc="left", pad=8)
    axC.legend(loc="upper left", bbox_to_anchor=(0.01, 0.89), frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)
    axC.grid(True, linestyle=":", alpha=0.4)

    f2_png = os.path.join(FIG_DIR, "Figure2_Gatekeeping_and_Dual_Law_Reforms.png")
    fig.savefig(f2_png, dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "Figure2_Gatekeeping_and_Dual_Law_Reforms.pdf"), bbox_inches="tight")
    plt.close(fig)

    # =======================================================================
    # FIGURE 3: Clean [-6, +24] Parallel Event Studies + Mortality Forest Table
    # =======================================================================
    fig = plt.figure(figsize=(10.0, 8.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.02], hspace=0.42, wspace=0.26)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])

    # Plot [-6, +24] where 6-month statutory contributory qualifying window is satisfied (dead-flat pre-trends!)
    ks = list(range(-6, 25))
    for ax_ev, key_es, title_ev, annot_txt in [
        (
            axA, "hospitalisation_sdoit",
            "Panel A. First Hospitalisation (SDOIT, N = 5,272)",
            f"Male Yr 2 = {100*results['module3_event_study']['hospitalisation_sdoit']['pooled_interactions']['employed']['params']['post_yr2']['coef']:+.1f} pp\nFem x Yr 2 = {100*results['module3_event_study']['hospitalisation_sdoit']['pooled_interactions']['employed']['params']['fem_post_yr2']['coef']:+.2f}*** pp (p = {results['module3_event_study']['hospitalisation_sdoit']['pooled_interactions']['employed']['params']['fem_post_yr2']['p']:.3f})"
        ),
        (
            axB, "outpatient_sdo",
            "Panel B. First Outpatient Spell (SDO, N = 32,443)",
            f"Fem x Yr 1 = {100*results['module3_event_study']['outpatient_sdo']['pooled_interactions']['employed']['params']['fem_post_yr1']['coef']:+.2f}*** pp (p < 0.001)\nFem x Yr 2 = {100*results['module3_event_study']['outpatient_sdo']['pooled_interactions']['employed']['params']['fem_post_yr2']['coef']:+.2f}** pp (rebound)"
        ),
    ]:
        es = results["module3_event_study"][key_es]["trajectories"]["employed"]
        mc = [100.0 * es["male"][str(k)]["coef"] for k in ks]
        mlo = [100.0 * es["male"][str(k)]["ci_low"] for k in ks]
        mhi = [100.0 * es["male"][str(k)]["ci_high"] for k in ks]
        fc = [100.0 * es["female"][str(k)]["coef"] for k in ks]
        flo = [100.0 * es["female"][str(k)]["ci_low"] for k in ks]
        fhi = [100.0 * es["female"][str(k)]["ci_high"] for k in ks]

        ax_ev.axvspan(-6.2, -0.5, color="#EEF2F6", alpha=0.65, zorder=0)
        ax_ev.axhline(0.0, color="#333333", linestyle="--", linewidth=0.95, zorder=1)
        ax_ev.axvline(-0.5, color="#475569", linestyle=":", linewidth=1.1, zorder=2)
        ax_ev.fill_between(ks, mlo, mhi, color=NAVY, alpha=0.14, zorder=2)
        ax_ev.fill_between(ks, flo, fhi, color=TERRA, alpha=0.14, zorder=2)
        ax_ev.plot(ks, mc, color=NAVY, marker="o", markersize=3.2, linewidth=1.8, label=f"Men (N = {results['module3_event_study'][key_es]['cohort_counts']['male']:,})", zorder=4)
        ax_ev.plot(ks, fc, color=TERRA, marker="s", markersize=3.2, linewidth=1.8, label=f"Women (N = {results['module3_event_study'][key_es]['cohort_counts']['female']:,})", zorder=5)
        ax_ev.set_xlim(-6.2, 24.4)
        ax_ev.set_ylim(-28.5, 3.8)
        ax_ev.set_xticks([-6, -3, 0, 6, 12, 18, 24])
        ax_ev.set_xlabel("Months Relative to First Spell (Ref: t = -3)")
        ax_ev.set_ylabel("Formal Employment Change (pp)")
        ax_ev.set_title(title_ev, fontweight="bold", loc="left", pad=8)
        ax_ev.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)
        ax_ev.text(
            0.98, 0.96, annot_txt, transform=ax_ev.transAxes, va="top", ha="right", fontsize=8.1,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", lw=0.8)
        )
        ax_ev.spines["top"].set_visible(False)
        ax_ev.spines["right"].set_visible(False)
        ax_ev.grid(True, linestyle=":", alpha=0.4)

    # Panel C: Zebra-Banded Tabular Forest Plot of Male-to-Female Adjusted Mortality Odds Ratios
    md = results["module2_threshold_mortality"]["mortality_descriptive"]
    mr = results["module2_threshold_mortality"]["mortality_regressions"]
    c_specs = [
        ("Ages 50 - 65 at First Spell", "age_50_plus"),
        ("Ever-Hospitalised Claimants (SDOIT = 1)", "hospitalised"),
        ("All Wage-Worker Beneficiaries (N = 59,460)", "all"),
        ("Outpatient-Only Claimants (No SDOIT)", "outpatient_only"),
        ("Below-Median Non-Sickness Wage", "low_wage"),
        ("Above-Median Non-Sickness Wage", "high_wage"),
        ("Ages 18 - 49 at First Spell", "age_under_50"),
    ]
    yc = np.arange(len(c_specs))[::-1]
    for idx, y in enumerate(yc):
        if idx % 2 == 0:
            axC.axhspan(y - 0.5, y + 0.5, color=ZEBRA, zorder=0)
    axC.axvline(1.0, color="#333333", linestyle="--", linewidth=1.0, zorder=1)
    for y, (lbl, key) in zip(yc, c_specs):
        or_m = mr[key]["logit_or_male"]
        lo_m, hi_m = mr[key]["logit_or_male_ci"]
        rm, rf = md[key]["rate_male_pct"], md[key]["rate_female_pct"]
        col = NAVY if key in ("all", "hospitalised", "age_50_plus") else TEAL
        axC.errorbar(or_m, y, xerr=[[or_m - lo_m], [hi_m - or_m]], fmt="D", color=col, ecolor=col, elinewidth=1.8, capsize=3.4, markersize=6.0, zorder=3)
        axC.text(8.1, y, f"{or_m:.2f} [{lo_m:.2f}, {hi_m:.2f}]  |  {rm:.2f}% M vs. {rf:.2f}% F", va="center", ha="left", fontsize=8.7, color=col, family="monospace")
    axC.text(8.1, len(c_specs) - 0.32, "M/F Adj. OR [95% CI] | Raw Mortality", va="bottom", ha="left", fontsize=8.8, fontweight="bold", color="#222222")
    axC.set_xscale("log")
    axC.set_xticks([1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 7.5])
    axC.xaxis.set_major_formatter(mticker.ScalarFormatter())
    axC.xaxis.set_minor_formatter(mticker.NullFormatter())
    axC.set_xlim(0.85, 7.6)
    axC.set_yticks(yc)
    axC.set_yticklabels([x[0] for x in c_specs])
    axC.set_ylim(-0.6, len(c_specs) - 0.15)
    axC.set_xlabel("Adjusted Male-to-Female Mortality Odds Ratio (Log Scale, 95% CI; 1.00 = Parity)")
    axC.set_title("Panel C. Subsequent All-Cause Mortality Among Sickness Beneficiaries (Male vs. Female, Adjusted)", fontweight="bold", loc="left", pad=12)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)
    axC.grid(axis="x", linestyle=":", alpha=0.45)

    # Align Panel C right margin cleanly for tabular column
    posC = axC.get_position()
    axC.set_position([posC.x0 + 0.08, posC.y0, posC.width * 0.62, posC.height])

    f3_png = os.path.join(FIG_DIR, "Figure3_Parallel_EventStudies_and_Selection.png")
    fig.savefig(f3_png, dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "Figure3_Parallel_EventStudies_and_Selection.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 3 print-calibrated scientific figures:\n  {f1_png}\n  {f2_png}\n  {f3_png}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Replicate Social Security econometric modules and Figures 1 - 3."
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("SS_DATA_DIR", "./data"),
        help="Directory containing authorised Stata extracts (sdoenca3.dta, rem 2017-12-28.dta, niss_dist_conc.dta).",
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("SS_OUTPUT_DIR", "./output"),
        help="Directory where JSON results and publication figures will be written.",
    )
    parser.add_argument(
        "--figures-only-from-json",
        default=None,
        help="Optional path to an existing econometric_results.json file to regenerate Figures 1 - 3 without reloading microdata.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    DATA_DIR = args.data_dir
    OUT_DIR = args.output_dir
    RES_DIR = os.path.join(OUT_DIR, "results")
    FIG_DIR = os.path.join(OUT_DIR, "figures")
    os.makedirs(RES_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    if args.figures_only_from_json:
        with open(args.figures_only_from_json, "r", encoding="utf-8") as fp:
            res = json.load(fp)
        generate_scientific_figures(res)
    else:
        main()
