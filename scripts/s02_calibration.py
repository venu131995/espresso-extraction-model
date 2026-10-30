"""Published data, reproduction of Cameron et al.'s model, and calibration of the
mass-consistent model on the homogeneous-flow grind settings (GS >= 1.7)."""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize_scalar

from common import C, DT, NR, NZ, FIGURES, pmap, save_json, style

from espresso_model import cases, data, simulate
from espresso_model.properties import kozeny_carman, kc_porosity_for_permeability, water_viscosity

GS = [1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3]
FIT_GS = [1.7, 1.9, 2.1, 2.3]  # regime 1 'standard flow' in Cameron et al. Fig. 4
EM_REF = 0.30


def _cam(args):
    gs, Dax = args
    return simulate(cases.cameron_case(gs, D_ax=Dax, Nz=NZ, Nr=NR, dt=DT))["EY_final"] * 100


def _cons(args):
    gs, Ds, em = args
    r = simulate(cases.consistent_case(gs, Ds, ey_max=em, Nz=NZ, Nr=NR, dt=DT))
    return {"EY": r["EY_final"] * 100, "TDS": r["TDS_final"] * 100, "mb": r["mass_balance_rel_err"],
            "EY_local_sd": r["EY_local_sd"] * 100, "t": r["t_shot"]}


def main():
    t0 = time.time()
    out = {}
    tab = data.load_tables()
    f4, f5 = data.cameron_fig4(), data.cameron_fig5()
    st = data.shot_table(tab)

    # --- data checks ----------------------------------------------------------------
    out["digitisation"] = {
        "fig4_shot_time_s": f4["t_shot_s"], "table_S3_shot_time_s": st["t_shot_s"],
        "shot_time_max_abs_diff_s": float(np.max(np.abs(f4["t_shot_s"] - st["t_shot_s"]))),
        "px_resolution_t_s": f4["px_resolution_t_s"], "px_resolution_EY_fig4": f4["px_resolution_EY_percent"],
        "px_resolution_EY_fig5": f5["px_resolution_EY_percent"],
        "fig4_EY": f4["EY_percent"], "fig4_EY_sd": f4["EY_sd_percent"], "fig4_EY_sd_upper_bound": f4["EY_sd_is_upper_bound"],
        "fig5_EY_exp": f5["EY_exp_percent"], "fig5_EY_model_homogeneous": f5["EY_model_homogeneous_percent"],
        "fig4_minus_fig5_EY": f4["EY_percent"] - f5["EY_exp_percent"],
        "q_check_max_rel_err": float(np.max(np.abs(tab["table_S1"]["M_out_kg"] / (np.pi * cases.R0**2 * 997 * st["t_shot_s"]) - st["q_m_s"]) / st["q_m_s"])),
    }
    hom = f5["EY_model_homogeneous_percent"]
    out["digitisation"]["deficit_check_percent"] = ((hom[:3] - f5["EY_exp_percent"][:3]) / hom[:3] * 100).tolist()
    out["digitisation"]["deficit_paper_percent"] = [13.1, 6.1, 2.6]

    # --- reproduction of the authors' homogeneous model ------------------------------------
    rep = {}
    for label, Dax in [("D_ax_negligible", 1e-9), ("D_ax_1e-6_author_code", 1e-6)]:
        ey = np.array(pmap(_cam, [(g, Dax) for g in GS]))
        rep[label] = {"EY": ey, "diff_vs_published_model": ey - hom,
                      "rms_vs_published_model": float(np.sqrt(np.mean((ey - hom) ** 2))),
                      "shape_max_dev": float(np.max(np.abs((ey - hom) - np.mean(ey - hom))))}
    s1 = tab["table_S1"]
    m_model = s1["rho_grounds_kg_m3"] * s1["phi_s"] * cases.AREA * cases.L_20G
    rep["authors_EY_denominator_g"] = m_model * 1e3
    rep["dose_g"] = s1["M_in_kg"] * 1e3
    rep["denominator_ratio"] = m_model / s1["M_in_kg"]
    rep["soluble_inventory_g"] = s1["c_s0_kg_m3"] * s1["phi_s"] * cases.AREA * cases.L_20G * 1e3
    rep["max_EY_vs_dose_percent"] = rep["soluble_inventory_g"] / rep["dose_g"] * 100
    rep["max_EY_authors_normalisation_percent"] = s1["c_s0_kg_m3"] / s1["rho_grounds_kg_m3"] * 100
    rep["L_from_Eq25_with_TableS1_m"] = s1["M_in_kg"] / (s1["rho_grounds_kg_m3"] * s1["phi_s"] * cases.AREA)
    rep["a1_implied_by_bet_um"] = cases.A1_FROM_BET * 1e6
    ey_dose = rep["D_ax_negligible"]["EY"] * rep["denominator_ratio"]
    rep["EY_same_run_dose_normalised"] = ey_dose
    out["reproduction"] = rep

    # --- calibration of the mass-consistent model ----------------------------------------
    y_fit = f5["EY_exp_percent"][3:]
    cache = {}

    def ey_at(Ds):
        key = round(np.log(Ds), 10)
        if key not in cache:
            cache[key] = np.array([x["EY"] for x in pmap(_cons, [(g, Ds, EM_REF) for g in FIT_GS])])
        return cache[key]

    def sse_free(lnD):
        e = ey_at(np.exp(lnD))
        s = np.sum(y_fit * e) / np.sum(e * e)
        return float(np.sum((s * e - y_fit) ** 2))

    def sse_fixed(lnD):
        e = ey_at(np.exp(lnD))
        return float(np.sum((e - y_fit) ** 2))

    b = (np.log(1e-10), np.log(2e-8))
    opt_free = minimize_scalar(sse_free, bounds=b, method="bounded", options={"xatol": 1e-3})
    opt_fix = minimize_scalar(sse_fixed, bounds=b, method="bounded", options={"xatol": 1e-3})
    Ds_free = float(np.exp(opt_free.x))
    e = ey_at(Ds_free)
    em_free = EM_REF * float(np.sum(y_fit * e) / np.sum(e * e))
    Ds_fix = float(np.exp(opt_fix.x))
    # direct runs at the fitted parameters, all grind settings
    run_free = pmap(_cons, [(g, Ds_free, em_free) for g in GS])
    run_fix = pmap(_cons, [(g, Ds_fix, EM_REF) for g in GS])
    ey_free = np.array([x["EY"] for x in run_free])
    ey_fix = np.array([x["EY"] for x in run_fix])
    exp = f5["EY_exp_percent"]
    cal = {
        "fit_points_GS": FIT_GS, "fit_target": "Cameron Fig. 5 experimental means (Fig. 4B agrees within 0.03 at these GS)",
        "free": {"Ds": Ds_free, "EY_max": em_free, "EY": ey_free,
                 "TDS": [x["TDS"] for x in run_free], "EY_local_sd": [x["EY_local_sd"] for x in run_free],
                 "rms_fit_points": float(np.sqrt(np.mean((ey_free[3:] - exp[3:]) ** 2))),
                 "linearity_check_max_abs": float(np.max(np.abs(ey_free[3:] - em_free / EM_REF * ey_at(Ds_free)))),
                 "residual_GS_lt_1p7": (ey_free[:3] - exp[:3]).tolist(),
                 "drop_1p7_to_2p3_model": float(ey_free[3] - ey_free[6]), "drop_1p7_to_2p3_exp": float(exp[3] - exp[6])},
        "EYmax_fixed_0p30": {"Ds": Ds_fix, "EY_max": EM_REF, "EY": ey_fix,
                             "rms_fit_points": float(np.sqrt(np.mean((ey_fix[3:] - exp[3:]) ** 2))),
                             "drop_1p7_to_2p3_model": float(ey_fix[3] - ey_fix[6])},
        "mass_balance_max_rel_err": max(x["mb"] for x in run_free + run_fix),
        "homogeneous_model_is_monotonic": bool(np.all(np.diff(ey_free) < 0)),
        "EY_max_literature": "about 30 % (Cameron et al. 2020 main text); 28-32 % at 90 C (Moroney et al. 2016, doi:10.1186/s13362-016-0024-6)",
    }
    out["calibration"] = cal

    # --- permeability: Darcy inversion of shot times vs Kozeny-Carman ------------------
    mu92 = float(water_viscosity(cases.T_EXP_C))
    perm = {"mu_92C": mu92, "mu_90C_vogel": float(water_viscosity(90.0)), "mu_90C_kestin_tableS1": tab["table_S1"]["mu_90C_Pa_s"],
            "dP_Pa": cases.P_EXP, "GS": GS, "k_eff": [], "k_KC_a1_12um": [], "k_KC_bet_table": [],
            "eps_KC_equivalent_a1_12um": []}
    for g in GS:
        _, q = cases.shot(g)
        k_eff = mu92 * q * cases.L_20G / cases.P_EXP
        gp = data.grind_properties(g, tab)
        S12 = (3 * gp["phi_fines"] / 12e-6 + 3 * gp["phi_boulders"] / gp["a_boulders_m"]) / cases.PHI_S
        Sbet = (gp["b_et1_table"] + gp["b_et2_table"]) / cases.PHI_S
        perm["k_eff"].append(k_eff)
        perm["k_KC_a1_12um"].append(float(kozeny_carman(cases.EPS0, S12)))
        perm["k_KC_bet_table"].append(float(kozeny_carman(cases.EPS0, Sbet)))
        perm["eps_KC_equivalent_a1_12um"].append(kc_porosity_for_permeability(k_eff, S12))
    perm["ratio_KC12_over_eff"] = (np.array(perm["k_KC_a1_12um"]) / np.array(perm["k_eff"])).tolist()
    perm["ratio_KCbet_over_eff"] = (np.array(perm["k_KC_bet_table"]) / np.array(perm["k_eff"])).tolist()
    perm["k_eff_ratio_coarsest_to_finest"] = perm["k_eff"][-1] / perm["k_eff"][0]
    perm["k_KC12_ratio_coarsest_to_finest"] = perm["k_KC_a1_12um"][-1] / perm["k_KC_a1_12um"][0]
    out["permeability"] = perm
    out["runtime_s"] = time.time() - t0
    save_json("calibration.json", out)
    figures(out, f4, f5)
    print(f"calibration done in {out['runtime_s']:.1f} s; Ds={Ds_free:.3e}, EYmax={em_free:.3f}")


def figures(out, f4, f5):
    plt = style()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    a = ax[0]
    g = np.array(GS)
    a.errorbar(g, f5["EY_exp_percent"], yerr=f4["EY_sd_percent"], fmt="o", color=C["black"], ms=7, capsize=3,
               label="experiment, Cameron et al. Fig. 5 (±1 s.d. from Fig. 4)", zorder=5)
    a.plot(g, f4["EY_percent"], "x", color=C["grey"], ms=7, label="experiment as plotted in Fig. 4B")
    a.plot(g, f5["EY_model_homogeneous_percent"], "s--", color=C["sky"], ms=6, label="authors' homogeneous model (digitised)")
    rep = out["reproduction"]["D_ax_negligible"]["EY"]
    a.plot(g, rep, "^-", color=C["blue"], ms=6, label="this solver, authors' parameters")
    cal = out["calibration"]["free"]
    a.plot(g, cal["EY"], "D-", color=C["orange"], ms=6,
           label=f"this solver, dose-consistent, fitted on GS ≥ 1.7")
    a.axvspan(1.0, 1.6, color=C["grey"], alpha=0.08)
    a.text(1.02, 20.55, "not used in the fit", fontsize=8, color=C["grey"])
    a.set_xlabel("EK43 grind setting (finer ←   → coarser)"); a.set_ylabel("extraction yield (%)")
    a.set_title("(a) Extraction yield vs grind: homogeneous-flow models"); a.legend(fontsize=7.5, loc="lower left")
    a = ax[1]
    p = out["permeability"]
    a.semilogy(g, p["k_eff"], "o-", color=C["black"], label="from measured shot time (Darcy, 6 bar)")
    a.semilogy(g, p["k_KC_a1_12um"], "s--", color=C["blue"], label="Kozeny-Carman, PSD with fines a = 12 µm")
    a.semilogy(g, p["k_KC_bet_table"], "^--", color=C["green"], label="Kozeny-Carman, tabulated BET areas")
    a.set_xlabel("EK43 grind setting"); a.set_ylabel("bed permeability (m²)")
    a.set_title("(b) Measured vs predicted bed permeability"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "fig2_reproduction_calibration.png"); plt.close(fig)


if __name__ == "__main__":
    main()
