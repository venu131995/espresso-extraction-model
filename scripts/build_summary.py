"""Collect the headline numbers of every study into results/summary.json."""

from __future__ import annotations

import numpy as np

from common import load_json, save_json


def r(x, n=3):
    return float(np.round(x, n))


def main():
    V, Cb, H, D, K = (load_json(f) for f in ["verification.json", "calibration.json", "heterogeneity.json",
                                              "design.json", "capsule.json"])
    try:
        A = load_json("animation.json")
    except FileNotFoundError:
        A = None
    s = {}
    gc, tc = V["grid_convergence"], V["time_convergence"]
    fb = {x["Nr"]: x for x in V["crank_finite_bath"]["runs"]}
    s["verification"] = {
        "crank_infinite_bath_max_err_N16": V["crank_infinite_bath"]["max_abs_error"][1],
        "crank_infinite_bath_observed_order": [r(x, 2) for x in V["crank_infinite_bath"]["observed_order"]],
        "crank_finite_bath_max_err_Nr16": fb[16]["max_abs_error"],
        "crank_finite_bath_observed_order": [r(x, 2) for x in V["crank_finite_bath"]["observed_order"]],
        "time_observed_order": [r(x, 2) for x in tc["observed_order"]],
        "time_err_production_dt_EYpts": tc["err_at_production_dt"],
        "grid_observed_order_joint": [r(x, 2) for x in gc["observed_order"]],
        "grid_observed_order_bed_only": [r(x, 2) for x in gc["bed_only"]["observed_order"]],
        "grid_observed_order_grain_only": [r(x, 2) for x in gc["grain_only"]["observed_order"]],
        "grid_err_production_EYpts": r(gc["err_production"], 3),
        "grid_err_scan_EYpts": r(gc["err_scan_grid_estimate"], 3),
        "darcy_series_rel_err": V["darcy"]["series_flux_rel_err"],
        "darcy_flux_continuity_rel_err": V["darcy"]["flux_continuity_rel_err"],
        "solver_two_path_pressure_rel_err": V["darcy"]["solver_two_path_dP_rel_err"],
        "solver_stop_volume_rel_err": V["darcy"]["solver_stop_volume_rel_err"],
        "ldf_minus_resolved_EYpts": {"GS1.1": r(V["ldf_vs_resolved"]["GS1.1"]["EY_ldf"] - V["ldf_vs_resolved"]["GS1.1"]["EY_resolved"], 2),
                                     "GS2.3": r(V["ldf_vs_resolved"]["GS2.3"]["EY_ldf"] - V["ldf_vs_resolved"]["GS2.3"]["EY_resolved"], 2),
                                     "max_during_shot_GS2.3": r(V["ldf_vs_resolved"]["GS2.3"]["max_abs_diff_during_shot"], 2)},
    }
    mb = [V["mass_balance_max_rel_err_convergence_runs"], V["mass_balance_two_path_feedback"],
          Cb["calibration"]["mass_balance_max_rel_err"], H["mass_balance_max_rel_err"],
          D["mass_balance_max_rel_err"], K["mass_balance_max_rel_err"]] + [x["mass_balance_rel_err"] for x in V["crank_finite_bath"]["runs"]]
    if A:
        mb.append(A["mass_balance_rel_err"])
    s["verification"]["solute_mass_balance_max_rel_err_all_runs"] = float(max(mb))

    dg, rp, cal, pm = Cb["digitisation"], Cb["reproduction"], Cb["calibration"], Cb["permeability"]
    s["data"] = {
        "shot_time_digitised_vs_table_max_s": r(dg["shot_time_max_abs_diff_s"], 2),
        "EY_pixel_resolution_pts": r(dg["px_resolution_EY_fig5"], 3),
        "fig4_minus_fig5_EY_at_GS1.3_1.5": [r(x, 2) for x in dg["fig4_minus_fig5_EY"][1:3]],
        "deficits_from_digitised_fig5_percent": [r(x, 1) for x in dg["deficit_check_percent"]],
        "experiment_EY_fig5": [r(x, 2) for x in dg["fig5_EY_exp"]],
        "experiment_peak_GS": H["experiment_peak"]["argmax_GS"],
    }
    s["reproduction_of_cameron_model"] = {
        "offset_EYpts_negligible_dispersion": [r(min(rp["D_ax_negligible"]["diff_vs_published_model"]), 2), r(max(rp["D_ax_negligible"]["diff_vs_published_model"]), 2)],
        "shape_max_dev_EYpts": r(rp["D_ax_negligible"]["shape_max_dev"], 2),
        "offset_EYpts_Deff_1e-6_author_code": [r(min(rp["D_ax_1e-6_author_code"]["diff_vs_published_model"]), 2), r(max(rp["D_ax_1e-6_author_code"]["diff_vs_published_model"]), 2)],
        "authors_EY_denominator_g": r(rp["authors_EY_denominator_g"], 2),
        "dose_g": rp["dose_g"],
        "denominator_ratio": r(rp["denominator_ratio"], 3),
        "max_EY_vs_dose_percent": r(rp["max_EY_vs_dose_percent"], 1),
        "max_EY_authors_normalisation_percent": r(rp["max_EY_authors_normalisation_percent"], 1),
        "a1_implied_by_tabulated_BET_um": r(rp["a1_implied_by_bet_um"], 1),
    }
    s["calibration_dose_consistent"] = {
        "Ds_m2_s": float(f"{cal['free']['Ds']:.3e}"), "Ds_cameron_m2_s": 6.25e-10,
        "EY_max_percent": r(cal["free"]["EY_max"] * 100, 1),
        "rms_fit_EYpts": r(cal["free"]["rms_fit_points"], 2),
        "drop_GS1.7_to_2.3_model_exp": [r(cal["free"]["drop_1p7_to_2p3_model"], 2), r(cal["free"]["drop_1p7_to_2p3_exp"], 2)],
        "overprediction_GS1.1_1.3_1.5_EYpts": [r(x, 2) for x in cal["free"]["residual_GS_lt_1p7"]],
        "EY_max_fixed_30_rms_EYpts": r(cal["EYmax_fixed_0p30"]["rms_fit_points"], 2),
        "EY_max_fixed_30_drop_EYpts": r(cal["EYmax_fixed_0p30"]["drop_1p7_to_2p3_model"], 2),
        "EY_max_fixed_30_Ds": float(f"{cal['EYmax_fixed_0p30']['Ds']:.2e}"),
        "homogeneous_model_monotonic": cal["homogeneous_model_is_monotonic"],
        "TDS_GS1.7_percent": r(cal["free"]["TDS"][3], 2),
        "EY_depth_sd_GS1.7_pts": r(cal["free"]["EY_local_sd"][3], 2),
    }
    s["permeability"] = {
        "k_eff_m2_range": [float(f"{min(pm['k_eff']):.3e}"), float(f"{max(pm['k_eff']):.3e}")],
        "KC_over_measured_a1_12um": [r(min(pm["ratio_KC12_over_eff"]), 0), r(max(pm["ratio_KC12_over_eff"]), 0)],
        "KC_over_measured_tabulated_BET": [r(min(pm["ratio_KCbet_over_eff"]), 0), r(max(pm["ratio_KCbet_over_eff"]), 0)],
        "KC_equivalent_porosity": [r(min(pm["eps_KC_equivalent_a1_12um"]), 3), r(max(pm["eps_KC_equivalent_a1_12um"]), 3)],
        "packing_porosity": r(1 - 0.8272, 4),
        "k_eff_ratio_coarsest_finest": r(pm["k_eff_ratio_coarsest_to_finest"], 2),
        "KC_ratio_coarsest_finest": r(pm["k_KC12_ratio_coarsest_to_finest"], 2),
        "viscosity_vogel_vs_kestin_90C_rel": r(pm["mu_90C_vogel"] / pm["mu_90C_kestin_tableS1"] - 1, 4),
    }
    het = {"n_model_curves": H["n_curves_tested"], "any_interior_peak": H["any_interior_peak"],
           "theta_lee_closure": r(H["theta_lee"], 2)}
    for name, sec, key in [("uniform", "A_static", "delta=0.0"), ("static_2path_d0.02", "A_static", "delta=0.02"),
                           ("feedback_rho1400_fixedP_d0.02", "B_feedback_pressure", "theta_true,delta=0.02"),
                           ("feedback_lee_fixedP_d0.02", "B_feedback_pressure", "theta_lee,delta=0.02"),
                           ("feedback_lee_fixedflow_d0.02", "C_feedback_flux", "theta_lee,delta=0.02")]:
        v = H[sec][key]
        het[name] = {"EY_GS1.1": r(v["EY"][0], 2), "EY_GS1.7": r(v["EY"][3], 2), "EY_GS2.3": r(v["EY"][6], 2),
                     "argmax_GS": v["peak"]["argmax_GS"]}
    het["flow_acceleration_end_over_start_rho1400"] = r(H["B_feedback_pressure"]["theta_true,delta=0.0"]["flow_ratio_end_start"][0], 2)
    het["flow_acceleration_end_over_start_lee"] = r(H["B_feedback_pressure"]["theta_lee,delta=0.0"]["flow_ratio_end_start"][0], 1)
    het["path_flux_ratio_start_end_lee_d0.02_GS1.1"] = [r(H["B_feedback_pressure"]["theta_lee,delta=0.02"]["path_flux_ratio_start"][0], 2),
                                                       r(H["B_feedback_pressure"]["theta_lee,delta=0.02"]["path_flux_ratio_end"][0], 2)]
    het["max_path_EY_lee_d0.02_GS1.1"] = r(max(H["B_feedback_pressure"]["theta_lee,delta=0.02"]["EY_paths"][0]), 1)
    het["bypass_fraction_needed_percent_fig5"] = [r(x * 100, 1) for x in H["E_bypass"]["f_needed_fig5"]]
    het["bypass_fraction_needed_percent_fig4"] = [r(x * 100, 1) for x in H["E_bypass"]["f_needed_fig4"]]
    het["bypass_active_region_EY_fig5"] = [r(x, 1) for x in H["E_bypass"]["EY_active_path_fig5"]]
    het["lognormal_EY_loss_GS1.7_pts"] = {cv: r(H["D_lognormal"][f"cov={cv}"]["EY_loss_vs_uniform"][3], 2) for cv in [0.1, 0.25, 0.5, 1.0]}
    s["heterogeneous_flow"] = het

    b = D["baseline_result"]
    sw = D["sweeps"]
    s["design_espresso"] = {
        "baseline": {"EY": r(b["EY"], 2), "TDS": r(b["TDS"], 2), "t_shot": r(b["t_shot"], 1), "EY_depth_sd": r(b["EY_depth_sd"], 2),
                     "EY_inlet": r(b["EY_inlet"], 1), "EY_outlet": r(b["EY_outlet"], 1)},
        "ranges": {lev: {"values": sw[lev]["values"], "EY": [r(x["EY"], 2) for x in sw[lev]["results"]],
                         "TDS": [r(x["TDS"], 2) for x in sw[lev]["results"]],
                         "t_shot": [r(x["t_shot"], 1) for x in sw[lev]["results"]]} for lev in sw},
        "sensitivity_at_baseline": {lev: {m: r(v[m], 3) for m in ["EY", "TDS", "t_shot"]} for lev, v in D["sensitivity_at_baseline"].items()},
    }
    ks = K["summary"]
    s["capsule"] = {
        "assumptions": K["assumptions"],
        "baseline": {m: r(ks["baseline"][m], 2) for m in ["EY", "TDS", "t_shot", "dP_bar", "EY_local_sd", "L_mm"]},
        "TDS_range_over_grind_1.1_to_2.3": [r(x, 2) for x in ks["TDS_range_over_grind_at_1p5ml_s"]],
        "TDS_range_over_flow_3_to_0.75_ml_s": [r(x, 2) for x in ks["TDS_range_over_flow_at_GS1p7"]],
        "EY_range_over_grind": [r(x, 2) for x in ks["EY_range_over_grind_at_1p5ml_s"]],
        "EY_range_over_flow": [r(x, 2) for x in ks["EY_range_over_flow_at_GS1p7"]],
        "dP_bar_over_grind": [r(x, 1) for x in ks["dP_bar_range_over_grind_at_1p5ml_s"]],
        "dP_bar_over_flow": [r(x, 1) for x in ks["dP_bar_range_over_flow_at_GS1p7"]],
        "diameter_mm": [x["value"] for x in K["diameter"]],
        "diameter_EY": [r(x["EY"], 2) for x in K["diameter"]],
        "diameter_EY_spread": [r(x["EY_local_max"] - x["EY_local_min"], 1) for x in K["diameter"]],
        "diameter_dP_bar": [r(x["dP_bar"], 1) for x in K["diameter"]],
        "dose_g": [x["value"] for x in K["dose"]], "dose_TDS": [r(x["TDS"], 2) for x in K["dose"]],
        "dose_EY": [r(x["EY"], 2) for x in K["dose"]],
        "cov": [x["value"] for x in K["cov"]], "cov_EY": [r(x["EY"], 2) for x in K["cov"]],
        "beverage_g": [x["value"] for x in K["beverage"]], "beverage_TDS": [r(x["TDS"], 2) for x in K["beverage"]],
        "beverage_EY": [r(x["EY"], 2) for x in K["beverage"]],
    }
    if A:
        s["animation"] = {"GS": A["GS"], "EY": r(A["EY"], 2), "EY_per_path": [r(x, 1) for x in A["EY_per_path"]],
                          "t_shot": r(A["t_shot"], 1)}
    save_json("summary.json", s)
    print("summary written")


if __name__ == "__main__":
    main()
