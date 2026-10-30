"""Can uneven flow explain the drop in extraction at fine grind (Cameron et al. Fig. 4)?

Mechanisms tested on the calibrated, dose-consistent model (parameters from s02):
  A  static two-path bed (paths with porosity eps0 +/- delta, fixed total flux = measured)
  B  two paths + dissolution-permeability feedback, pump at fixed pressure, permeability
     calibrated per grind so that the shot lasts the measured time
  C  as B but fixed total flux split between paths (the setting of Lee et al. 2023)
  D  N = 5 paths with log-normal permeability (static), EY loss vs coefficient of variation
  E  inverse problem: fraction of the puck that must be bypassed to match the data
"""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import brentq

from common import C, DT_SCAN, NR_SCAN, NZ_SCAN, FIGURES, load_json, pmap, save_json, style

from espresso_model import cases, data, simulate
from espresso_model.studies import (bypass_paths, calibrate_to_shot_time, k_eff_from_shot, lognormal_paths,
                                    pressure_shot, two_path)

GS = [1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3]
CAL = load_json("calibration.json")["calibration"]["free"]
DS, EM = CAL["Ds"], CAL["EY_max"]
RHO_APP = 0.020 / (cases.AREA * cases.L_20G) / cases.PHI_S  # grain apparent density (dose / grain volume)
THETA_TRUE = 1.0  # dissolved solid volume = mass / 1400 kg m^-3 becomes flow porosity
THETA_LEE = 1400.0 / RHO_APP  # porosity change per mass as in Lee et al. (rho_c = bed bulk density / phi_s)


def base(gs):
    return cases.consistent_case(gs, DS, ey_max=EM, Nz=NZ_SCAN, Nr=NR_SCAN, dt=DT_SCAN)


def run_static(args):
    gs, delta = args
    r = simulate(two_path(base(gs), delta, 0.0))
    return {"EY": r["EY_final"] * 100, "EY_paths": (r["EY_per_path"] * 100).tolist(), "t": r["t_shot"],
            "mb": r["mass_balance_rel_err"], "sd": r["EY_local_sd"] * 100}


def run_feedback_pressure(args):
    gs, delta, theta = args
    b = base(gs)
    t_shot, _ = cases.shot(gs)
    k0 = k_eff_from_shot(gs, b.mu)
    c = two_path(pressure_shot(b, cases.P_EXP, k0), delta, theta)
    r, k, it = calibrate_to_shot_time(c, t_shot, k0)
    q = np.asarray(r["q"])
    return {"EY": r["EY_final"] * 100, "EY_paths": (r["EY_per_path"] * 100).tolist(), "t": r["t_shot"], "k_ref": k,
            "calib_iters": it, "mb": r["mass_balance_rel_err"], "flow_ratio_end_start": float(np.sum(q[-1]) / np.sum(q[0])),
            "path_flux_ratio_end": float(q[-1][0] / q[-1][1]), "path_flux_ratio_start": float(q[0][0] / q[0][1]),
            "eps_final_paths": [float(np.mean(e)) for e in r["eps_final"]], "dP_err": float(np.max(np.abs(r["dP_paths"] - cases.P_EXP)) / cases.P_EXP)}


def run_feedback_flux(args):
    gs, delta, theta = args
    r = simulate(two_path(base(gs), delta, theta))
    q = np.asarray(r["q"])
    return {"EY": r["EY_final"] * 100, "EY_paths": (r["EY_per_path"] * 100).tolist(), "mb": r["mass_balance_rel_err"],
            "path_flux_ratio_end": float(q[-1][0] / q[-1][1]), "path_flux_ratio_start": float(q[0][0] / q[0][1])}


def run_lognormal(args):
    gs, cov = args
    r = simulate(lognormal_paths(base(gs), cov, 5))
    return {"EY": r["EY_final"] * 100, "sd": r["EY_local_sd"] * 100, "min": r["EY_local_min"] * 100,
            "max": r["EY_local_max"] * 100, "mb": r["mass_balance_rel_err"]}


def ey_bypass(gs, f):
    return simulate(bypass_paths(base(gs), f))["EY_final"] * 100


def solve_bypass(args):
    gs, target = args
    g = lambda f: ey_bypass(gs, f) - target
    if g(0.0) <= 0:
        return {"f": 0.0}
    f = brentq(g, 0.0, 0.6, xtol=2e-4)
    r = simulate(bypass_paths(base(gs), f))
    return {"f": f, "EY_active_path": float(r["EY_per_path"][0] * 100), "mb": r["mass_balance_rel_err"]}


def peak_stats(ey):
    ey = np.asarray(ey)
    i = int(np.argmax(ey))
    return {"argmax_GS": GS[i], "EY_max": float(ey[i]), "EY_GS1.1_minus_max": float(ey[0] - ey[i]),
            "interior_peak": bool(0 < i < len(GS) - 1)}


def main():
    t0 = time.time()
    f5, f4 = data.cameron_fig5(), data.cameron_fig4()
    exp = f5["EY_exp_percent"]
    out = {"Ds": DS, "EY_max": EM, "grid": [NZ_SCAN, NR_SCAN, DT_SCAN], "theta_true": THETA_TRUE,
           "theta_lee": THETA_LEE, "rho_grain_apparent": RHO_APP, "experiment": exp, "experiment_peak": peak_stats(exp)}

    deltas_static = [0.0, 0.01, 0.02, 0.03]
    A = pmap(run_static, [(g, d) for d in deltas_static for g in GS])
    out["A_static"] = {}
    for j, d in enumerate(deltas_static):
        rows = A[j * len(GS):(j + 1) * len(GS)]
        ey = [x["EY"] for x in rows]
        out["A_static"][f"delta={d}"] = {"EY": ey, "EY_paths": [x["EY_paths"] for x in rows],
                                         "peak": peak_stats(ey), "mb": max(x["mb"] for x in rows),
                                         "rms_vs_exp": float(np.sqrt(np.mean((np.array(ey) - exp) ** 2)))}
    hom = np.array(out["A_static"]["delta=0.0"]["EY"])

    deltas_dyn = [0.0, 0.01, 0.02]
    out["B_feedback_pressure"], out["C_feedback_flux"] = {}, {}
    for theta, tname in [(THETA_TRUE, "theta_true"), (THETA_LEE, "theta_lee")]:
        B = pmap(run_feedback_pressure, [(g, d, theta) for d in deltas_dyn for g in GS])
        Cc = pmap(run_feedback_flux, [(g, d, theta) for d in deltas_dyn for g in GS])
        for j, d in enumerate(deltas_dyn):
            rows = B[j * len(GS):(j + 1) * len(GS)]
            ey = [x["EY"] for x in rows]
            out["B_feedback_pressure"][f"{tname},delta={d}"] = {
                "EY": ey, "EY_paths": [x["EY_paths"] for x in rows], "peak": peak_stats(ey),
                "flow_ratio_end_start": [x["flow_ratio_end_start"] for x in rows],
                "path_flux_ratio_start": [x["path_flux_ratio_start"] for x in rows],
                "path_flux_ratio_end": [x["path_flux_ratio_end"] for x in rows],
                "k_ref": [x["k_ref"] for x in rows], "t_shot": [x["t"] for x in rows],
                "mb": max(x["mb"] for x in rows), "dP_err": max(x["dP_err"] for x in rows),
                "rms_vs_exp": float(np.sqrt(np.mean((np.array(ey) - exp) ** 2)))}
            rows = Cc[j * len(GS):(j + 1) * len(GS)]
            ey = [x["EY"] for x in rows]
            out["C_feedback_flux"][f"{tname},delta={d}"] = {
                "EY": ey, "EY_paths": [x["EY_paths"] for x in rows], "peak": peak_stats(ey),
                "path_flux_ratio_start": [x["path_flux_ratio_start"] for x in rows],
                "path_flux_ratio_end": [x["path_flux_ratio_end"] for x in rows], "mb": max(x["mb"] for x in rows)}

    covs = [0.0, 0.1, 0.25, 0.5, 1.0]
    D = pmap(run_lognormal, [(g, cv) for cv in covs for g in GS])
    out["D_lognormal"] = {}
    for j, cv in enumerate(covs):
        rows = D[j * len(GS):(j + 1) * len(GS)]
        ey = np.array([x["EY"] for x in rows])
        out["D_lognormal"][f"cov={cv}"] = {"EY": ey, "EY_loss_vs_uniform": (hom - ey) if cv > 0 else np.zeros(len(GS)),
                                           "EY_local_sd": [x["sd"] for x in rows], "EY_local_min": [x["min"] for x in rows],
                                           "EY_local_max": [x["max"] for x in rows], "mb": max(x["mb"] for x in rows),
                                           "peak": peak_stats(ey)}

    E = pmap(solve_bypass, [(g, exp[i]) for i, g in enumerate(GS[:3])] + [(g, f4["EY_percent"][i]) for i, g in enumerate(GS[:3])])
    out["E_bypass"] = {"GS": GS[:3], "f_needed_fig5": [x["f"] for x in E[:3]], "f_needed_fig4": [x["f"] for x in E[3:]],
                       "EY_active_path_fig5": [x.get("EY_active_path") for x in E[:3]],
                       "homogeneous_EY": hom[:3].tolist(), "experiment_fig5": exp[:3].tolist()}

    allmb = [v["mb"] for k in ["A_static", "B_feedback_pressure", "C_feedback_flux", "D_lognormal"] for v in out[k].values()]
    out["mass_balance_max_rel_err"] = max(allmb + [x.get("mb", 0) for x in E])
    peaks = [v["peak"]["interior_peak"] for k in ["A_static", "B_feedback_pressure", "C_feedback_flux", "D_lognormal"] for v in out[k].values()]
    out["any_interior_peak"] = bool(any(peaks))
    out["n_curves_tested"] = len(peaks)
    out["runtime_s"] = time.time() - t0
    save_json("heterogeneity.json", out)
    figures(out, f4, f5)
    print(f"heterogeneity done in {out['runtime_s']:.1f} s; interior peak in any curve: {out['any_interior_peak']}")


def figures(out, f4, f5):
    plt = style()
    g = np.array(GS)
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    a = ax[0, 0]
    a.errorbar(g, f5["EY_exp_percent"], yerr=f4["EY_sd_percent"], fmt="o", color=C["black"], ms=7, capsize=3,
               label="experiment (Cameron et al.)", zorder=5)
    a.plot(g, out["A_static"]["delta=0.0"]["EY"], "-", color=C["grey"], lw=2, label="uniform bed")
    a.plot(g, out["A_static"]["delta=0.02"]["EY"], "s--", color=C["blue"], label="2 paths, static, δ = 0.02")
    a.plot(g, out["B_feedback_pressure"]["theta_true,delta=0.02"]["EY"], "^-", color=C["orange"],
           label="2 paths + dissolution feedback (ρ = 1400), fixed P")
    a.plot(g, out["B_feedback_pressure"]["theta_lee,delta=0.02"]["EY"], "v-", color=C["red"],
           label="2 paths + feedback, Lee closure, fixed P")
    a.plot(g, out["C_feedback_flux"]["theta_lee,delta=0.02"]["EY"], "D:", color=C["purple"],
           label="2 paths + feedback, Lee closure, fixed flow")
    a.set_xlabel("EK43 grind setting"); a.set_ylabel("extraction yield (%)")
    a.set_title("(a) Mechanisms vs measured EY"); a.set_ylim(15, 25.5); a.legend(fontsize=7, loc="lower left", ncol=2)
    a = ax[0, 1]
    key = "theta_lee,delta=0.02"
    P = np.array(out["B_feedback_pressure"][key]["EY_paths"])
    a.plot(g, P[:, 0], "^-", color=C["orange"], label="more porous path: dissolved from grains")
    a.plot(g, P[:, 1], "v-", color=C["blue"], label="less porous path: dissolved from grains")
    a.plot(g, out["B_feedback_pressure"][key]["EY"], "k-", lw=2, label="reached the cup (rest still in pore water)")
    a.axhline(out["EY_max"] * 100, color=C["grey"], ls="--", lw=1)
    a.text(1.12, out["EY_max"] * 100 - 1.5, "soluble limit EY_max", fontsize=8, color=C["grey"])
    a.set_xlabel("EK43 grind setting"); a.set_ylabel("extraction yield of each path (%)")
    a.set_title("(b) Path extraction, feedback model (Lee closure, δ = 0.02)"); a.legend(fontsize=8)
    a = ax[1, 0]
    Eb = out["E_bypass"]
    a.bar(np.array(Eb["GS"]) - 0.03, np.array(Eb["f_needed_fig5"]) * 100, width=0.06, color=C["blue"], label="to match Fig. 5 means")
    a.bar(np.array(Eb["GS"]) + 0.03, np.array(Eb["f_needed_fig4"]) * 100, width=0.06, color=C["sky"], label="to match Fig. 4B means")
    for x, y in zip(Eb["GS"], Eb["f_needed_fig5"]):
        a.text(x - 0.03, y * 100 + 0.3, f"{y*100:.1f}", ha="center", fontsize=8)
    a.set_xticks(Eb["GS"]); a.set_xlabel("EK43 grind setting"); a.set_ylabel("puck area with no flow (%)")
    a.set_title("(c) Bypassed fraction needed to explain the data"); a.legend(fontsize=8)
    a = ax[1, 1]
    covs = [0.1, 0.25, 0.5, 1.0]
    for gi, col in [(0, C["blue"]), (3, C["green"]), (6, C["red"])]:
        a.plot(covs, [out["D_lognormal"][f"cov={cv}"]["EY_loss_vs_uniform"][gi] for cv in covs], "o-", color=col,
               label=f"GS {GS[gi]}")
    a.set_xlabel("coefficient of variation of local permeability"); a.set_ylabel("EY lost vs uniform bed (points)")
    a.set_title("(d) Cost of uneven puck permeability (5 paths)"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "fig3_heterogeneous_flow.png"); plt.close(fig)


if __name__ == "__main__":
    main()
