"""Verification: exact solutions, convergence, conservation, Darcy checks."""

from __future__ import annotations

import time

import numpy as np

from common import C, DT, NR, NZ, FIGURES, pmap, save_json, style

from espresso_model import cases, simulate
from espresso_model.flow import darcy_flux_series, pressure_profile_series, split_paths
from espresso_model.verification import finite_bath_case, observed_order, richardson, sphere_dirichlet_release

GS_REF, DS_REF, EYMAX_REF = 1.7, 7e-10, 0.36  # representative case for convergence (any fixed case works)


def _ey(kw):
    c = cases.consistent_case(GS_REF, DS_REF, ey_max=EYMAX_REF, **kw)
    r = simulate(c)
    return r["EY_final"] * 100, r["mass_balance_rel_err"]


def _ldf_pair(args):
    gs, model, Nr = args
    c = cases.consistent_case(gs, DS_REF, ey_max=EYMAX_REF, Nz=NZ, Nr=Nr, dt=DT, interface="linear",
                              h_lin=1.0, grain_model=model)
    r = simulate(c)
    return r["t"], r["EY"] * 100


def main():
    t0 = time.time()
    out = {}

    # 1. sphere vs Crank (surface held at zero) -----------------------------------
    taus = [0.02, 0.05, 0.1, 0.3]
    Ns = [8, 16, 32, 64, 128]
    errs = []
    for N in Ns:
        num, ex = sphere_dirichlet_release(N, taus)
        errs.append(np.max(np.abs(num - ex)))
    out["crank_infinite_bath"] = {"N": Ns, "max_abs_error": errs, "observed_order": observed_order_from_errors(errs),
                                  "taus": taus}

    # 2. finite well-stirred bath (full solver, 1 cell, no flow) vs Crank Eq. 6.30 ----
    alpha = cases.EPS0 / cases.PHI_S  # liquid/grain volume ratio of the espresso bed
    fb = []
    a_fb, D_fb = 100e-6, 6.25e-10
    taus_fb = np.array([0.02, 0.05, 0.1, 0.3, 1.0])
    for Nr in [4, 8, 16, 32, 64]:
        r = finite_bath_case(Nr, dt=0.005, t_end=20.0, alpha=alpha, a=a_fb, Ds=D_fb)
        idx = [int(np.argmin(np.abs(r["t"] - tau * a_fb**2 / D_fb))) for tau in taus_fb]
        fb.append({"Nr": Nr, "max_abs_error": float(np.max(np.abs(r["numeric"][idx] - r["exact"][idx]))),
                   "max_abs_error_all_times": float(np.max(np.abs(r["numeric"][1:] - r["exact"][1:]))),
                   "mass_balance_rel_err": r["mass_balance_rel_err"]})
        if Nr == 16:
            fb_curve = r
    out["crank_finite_bath"] = {"alpha": alpha, "runs": fb, "taus": taus_fb.tolist(),
                                "note": "error sampled at D t / a^2 = taus (as for the infinite bath); the "
                                        "all-times maximum is set by the first time steps, where the "
                                        "half-volume surface node releases its content at once (O(dr))",
                                "observed_order": observed_order_from_errors([x["max_abs_error"] for x in fb])}

    # 3. time-step convergence of the coupled espresso shot -----------------------
    dts = [0.4, 0.2, 0.1, 0.05, 0.025]
    res_t = pmap(_ey, [dict(Nz=NZ, Nr=NR, dt=d) for d in dts])
    ey_t = [x[0] for x in res_t]
    p_t = observed_order(ey_t)
    out["time_convergence"] = {"dt": dts, "EY": ey_t, "observed_order": p_t,
                               "err_at_production_dt": abs(ey_t[2] - richardson(ey_t[-1], ey_t[-2], 2.0))}

    # 4. grid convergence (joint, then bed-only and grain-only) --------------------
    grids = [(10, 4), (20, 8), (40, 16), (80, 32)]
    res_g = pmap(_ey, [dict(Nz=a, Nr=b, dt=0.025) for a, b in grids])
    ey_g = [x[0] for x in res_g]
    p_g = observed_order(ey_g)
    ext = richardson(ey_g[-1], ey_g[-2], float(p_g[-1]))
    res_z = pmap(_ey, [dict(Nz=a, Nr=32, dt=0.025) for a in [10, 20, 40, 80]])
    res_r = pmap(_ey, [dict(Nz=80, Nr=b, dt=0.025) for b in [4, 8, 16, 32]])
    out["grid_convergence"] = {
        "grids_Nz_Nr": grids, "EY": ey_g, "observed_order": p_g, "EY_extrapolated": ext,
        "err_production": abs(ey_g[2] - ext),
        "err_scan_grid_estimate": None,
        "bed_only": {"Nz": [10, 20, 40, 80], "EY": [x[0] for x in res_z], "observed_order": observed_order([x[0] for x in res_z])},
        "grain_only": {"Nr": [4, 8, 16, 32], "EY": [x[0] for x in res_r], "observed_order": observed_order([x[0] for x in res_r])},
    }
    scan = _ey(dict(Nz=24, Nr=10, dt=0.15))[0]
    out["grid_convergence"]["err_scan_grid_estimate"] = abs(scan - ext)
    out["grid_convergence"]["EY_scan_grid"] = scan
    out["mass_balance_max_rel_err_convergence_runs"] = max(x[1] for x in res_t + res_g + res_z + res_r)

    # 5. lumped (LDF) vs resolved grain diffusion ----------------------------------
    pairs = pmap(_ldf_pair, [(1.1, "resolved", NR), (1.1, "ldf", NR), (2.3, "resolved", NR), (2.3, "ldf", NR)])
    out["ldf_vs_resolved"] = {
        "GS1.1": {"EY_resolved": pairs[0][1][-1], "EY_ldf": pairs[1][1][-1]},
        "GS2.3": {"EY_resolved": pairs[2][1][-1], "EY_ldf": pairs[3][1][-1]},
        "note": "linear equilibrium interface in both; LDF = Glueckauf (1955) 15 D/a^2 rate, doi:10.1039/TF9555101540",
    }
    # max deviation during the shot
    for key, (i, j) in {"GS1.1": (0, 1), "GS2.3": (2, 3)}.items():
        out["ldf_vs_resolved"][key]["max_abs_diff_during_shot"] = float(np.max(np.abs(pairs[i][1] - pairs[j][1])))

    # 6. Darcy checks ----------------------------------------------------------------
    mu, dP, h = 3.0e-4, 6e5, 1e-3
    k_cells = np.array([5e-15] * 10 + [1e-15] * 5 + [5e-15] * 5)  # layered bed (fines layer)
    q = darcy_flux_series(dP, mu, k_cells, h)
    q_exact = dP / (mu * (15 * h / 5e-15 + 5 * h / 1e-15))
    p = pressure_profile_series(dP, k_cells, h)
    flux_from_p = -k_cells / mu * np.diff(p) / h
    qp = split_paths([0.5, 0.5], [0.02 / 4e-15, 0.02 / 6e-15], "pressure", dP, mu)
    qf = split_paths([0.5, 0.5], [0.02 / 4e-15, 0.02 / 6e-15], "flux", 5e-4, mu)
    out["darcy"] = {
        "series_flux_rel_err": abs(q - q_exact) / q_exact,
        "flux_continuity_rel_err": float(np.max(np.abs(flux_from_p - q)) / q),
        "parallel_pressure_mode_q": qp.tolist(),
        "parallel_flux_mode_area_avg_rel_err": abs(0.5 * qf.sum() - 5e-4) / 5e-4,
        "parallel_flux_mode_equal_dP_rel": abs(qf[0] * 0.02 / 4e-15 - qf[1] * 0.02 / 6e-15) / (qf[0] * 0.02 / 4e-15),
    }
    # solver-level flow balance for a pressure-driven two-path shot with feedback
    from espresso_model.studies import pressure_shot, two_path
    base = cases.consistent_case(1.3, DS_REF, ey_max=EYMAX_REF, Nz=NZ, Nr=NR, dt=DT)
    kref = 3.5e-15
    c2 = two_path(pressure_shot(base, cases.P_EXP, kref), 0.02, theta=1.0)
    r2 = simulate(c2)
    out["darcy"]["solver_two_path_dP_rel_err"] = float(np.max(np.abs(r2["dP_paths"] - cases.P_EXP)) / cases.P_EXP)
    out["darcy"]["solver_stop_volume_rel_err"] = abs(r2["V_out"] - c2.V_target) / c2.V_target
    out["mass_balance_two_path_feedback"] = r2["mass_balance_rel_err"]
    out["two_path_feedback_example"] = {"t": r2["t"], "M_liq": r2["M_liq"], "M_grain": r2["M_grain"], "E": r2["E"],
                                        "M0": r2["M0"]}
    out["runtime_s"] = time.time() - t0
    save_json("verification.json", out)
    figures(out, fb_curve, pairs, r2)
    print(f"verification done in {out['runtime_s']:.1f} s")


def observed_order_from_errors(errs):
    e = np.asarray(errs, float)
    return (np.log(e[:-1] / e[1:]) / np.log(2.0)).tolist()


def figures(out, fb, pairs, r2):
    plt = style()
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
    a = ax[0, 0]
    ci = out["crank_infinite_bath"]
    a.loglog(ci["N"], ci["max_abs_error"], "o-", color=C["blue"], label="sphere, surface at 0 (Crank 6.20)")
    cf = out["crank_finite_bath"]
    a.loglog([x["Nr"] for x in cf["runs"]], [x["max_abs_error"] for x in cf["runs"]], "s-", color=C["orange"],
             label="sphere in limited bath, full solver (Crank 6.30)")
    n = np.array([8, 128]); a.loglog(n, 0.5 * ci["max_abs_error"][0] * (n / 8.0) ** -2, "--", color=C["grey"], label="slope -2")
    a.set_xlabel("radial intervals per grain N"); a.set_ylabel("max |numeric - exact| (released fraction)")
    a.set_title("(a) grain diffusion vs exact solutions"); a.legend(fontsize=8)

    a = ax[0, 1]
    a.plot(fb["t"], fb["exact"], "-", color=C["black"], lw=2, label="exact (Crank 6.30)")
    a.plot(fb["t"][::40], fb["numeric"][::40], "o", ms=4, color=C["orange"], label="solver, Nr = 16")
    a.set_xlabel("time (s)"); a.set_ylabel("M(t) / M(inf)")
    a.set_title(f"(b) well-stirred bath, liquid/grain = {cf['alpha']:.3f}"); a.legend(fontsize=8)

    a = ax[1, 0]
    tc, gc = out["time_convergence"], out["grid_convergence"]
    et = np.abs(np.array(tc["EY"]) - richardson(tc["EY"][-1], tc["EY"][-2], 2.0))
    a.loglog(tc["dt"][:-1], et[:-1], "o-", color=C["blue"], label="time step (BDF2)")
    eg = np.abs(np.array(gc["EY"]) - gc["EY_extrapolated"])
    hz = 1.0 / np.array([g[0] for g in gc["grids_Nz_Nr"]])
    a.loglog(hz[:-1], eg[:-1], "s-", color=C["green"], label="grid h = 1/Nz (Nr = 0.4 Nz)")
    a.set_xlabel("dt (s)  or  1/Nz"); a.set_ylabel("|EY - extrapolated| (EY points)")
    a.set_title("(c) convergence of shot EY (GS 1.7)"); a.legend(fontsize=8)

    a = ax[1, 1]
    t = np.asarray(r2["t"])
    M0 = r2["M0"]
    a.stackplot(t, np.asarray(r2["M_grain"]) / M0, np.asarray(r2["M_liq"]) / M0, np.asarray(r2["E"]) / M0,
                colors=[C["sky"], C["green"], C["orange"]], labels=["in grains", "in bed liquid", "in cup"],
                edgecolor="white", linewidth=0.5)
    err = np.abs((np.asarray(r2["M_grain"]) + np.asarray(r2["M_liq"]) + np.asarray(r2["E"])) / M0 - 1).max()
    a.set_ylim(0, 1.05); a.set_xlabel("time (s)"); a.set_ylabel("fraction of initial solubles")
    a.set_title(f"(d) solute budget, two-path feedback shot\nmax closure error {err:.1e}")
    a.legend(loc="lower left", fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "fig1_verification.png"); plt.close(fig)

    fig, a = plt.subplots(figsize=(6, 4))
    for (i, j), gs, col in [((0, 1), 1.1, C["blue"]), ((2, 3), 2.3, C["red"])]:
        a.plot(pairs[i][0], pairs[i][1], "-", color=col, label=f"GS {gs}: resolved radial diffusion")
        a.plot(pairs[j][0], pairs[j][1], "--", color=col, label=f"GS {gs}: lumped (LDF)")
    a.set_xlabel("time (s)"); a.set_ylabel("extraction yield (%)")
    a.set_title("Lumped vs resolved grain diffusion"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "fig_ldf_vs_resolved.png"); plt.close(fig)


if __name__ == "__main__":
    main()
