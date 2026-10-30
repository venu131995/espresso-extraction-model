"""Espresso design levers: grind, pump pressure, water temperature, dose, beverage mass.

Calibrated dose-consistent model (s02), uniform bed, pump at fixed pressure. Bed
permeability for each grind comes from the measured shot times (Darcy inversion at
6 bar, 92 C); temperature acts through water viscosity (flow) and the Stokes-Einstein
scaling of the grain diffusivity; the soluble limit and kinetics are held fixed.
"""

from __future__ import annotations

import time

import numpy as np

from common import C, DT, NR, NZ, FIGURES, load_json, pmap, save_json, style

from espresso_model import cases, simulate
from espresso_model.properties import axial_dispersion, stokes_einstein_scale, water_viscosity
from espresso_model.studies import k_eff_from_shot, pressure_shot

CAL = load_json("calibration.json")["calibration"]["free"]
DS, EM = CAL["Ds"], CAL["EY_max"]
BASE = {"gs": 1.7, "P_bar": 6.0, "T_C": 92.0, "dose_g": 20.0, "bev_g": 40.0}
SWEEPS = {
    "gs": [1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3],
    "P_bar": [3.0, 4.5, 6.0, 7.5, 9.0],
    "T_C": [86.0, 89.0, 92.0, 95.0],
    "dose_g": [16.0, 18.0, 20.0, 22.0, 24.0],
    "bev_g": [30.0, 35.0, 40.0, 50.0, 60.0],
}
LABEL = {"gs": "grind setting (EK43)", "P_bar": "pump pressure (bar)", "T_C": "water temperature (°C)",
         "dose_g": "dose (g)", "bev_g": "beverage mass (g)"}


def run(p):
    mu = float(water_viscosity(p["T_C"]))
    Ds = DS * stokes_einstein_scale(p["T_C"], cases.T_EXP_C)
    c = cases.consistent_case(p["gs"], Ds, dose_kg=p["dose_g"] / 1e3, ey_max=EM, T_C=p["T_C"], Nz=NZ, Nr=NR, dt=DT)
    k = k_eff_from_shot(p["gs"], float(water_viscosity(cases.T_EXP_C)))  # property of the grind, inferred at 92 C
    c = pressure_shot(c, p["P_bar"] * 1e5, k, beverage_kg=p["bev_g"] / 1e3)
    c.mu = mu
    c.D_ax = axial_dispersion(k * c.dP / (mu * c.L), cases.EPS0, cases.sauter_diameter(c.classes))
    r = simulate(c)
    return {"EY": r["EY_final"] * 100, "TDS": r["TDS_final"] * 100, "t_shot": r["t_shot"],
            "EY_depth_sd": r["EY_local_sd"] * 100, "EY_inlet": r["EY_local"][0] * 100, "EY_outlet": r["EY_local"][-1] * 100,
            "brew_ratio": r["brew_ratio"], "mb": r["mass_balance_rel_err"], "q": float(np.asarray(r["q"])[-1][0]),
            "Ds": Ds, "mu": mu}


def main():
    t0 = time.time()
    jobs, keys = [], []
    for lever, vals in SWEEPS.items():
        for v in vals:
            p = dict(BASE); p[lever] = v
            jobs.append(p); keys.append((lever, v))
    # brewing control chart: dose x beverage mass at the baseline grind
    chart = [(d, b) for d in [16.0, 18.0, 20.0, 22.0, 24.0] for b in [30.0, 35.0, 40.0, 50.0, 60.0]]
    for d, b in chart:
        p = dict(BASE); p["dose_g"], p["bev_g"] = d, b
        jobs.append(p); keys.append(("chart", (d, b)))
    res = pmap(run, jobs)
    out = {"baseline": BASE, "Ds_92C": DS, "EY_max": EM, "sweeps": {}, "control_chart": []}
    for (lever, v), r in zip(keys, res):
        if lever == "chart":
            out["control_chart"].append({"dose_g": v[0], "bev_g": v[1], **r})
        else:
            out["sweeps"].setdefault(lever, {"values": [], "results": []})
            out["sweeps"][lever]["values"].append(v); out["sweeps"][lever]["results"].append(r)
    # local sensitivities at the baseline (central differences on the neighbouring sweep points)
    sens = {}
    for lever, d in out["sweeps"].items():
        vals = np.array(d["values"]); i = int(np.argmin(np.abs(vals - BASE[lever])))
        lo, hi = d["results"][i - 1], d["results"][i + 1]
        dx = vals[i + 1] - vals[i - 1]
        sens[lever] = {m: (hi[m] - lo[m]) / dx for m in ["EY", "TDS", "t_shot", "EY_depth_sd"]}
        sens[lever]["per"] = "per unit of " + LABEL[lever]
        sens[lever]["range_EY"] = [min(r["EY"] for r in d["results"]), max(r["EY"] for r in d["results"])]
        sens[lever]["range_TDS"] = [min(r["TDS"] for r in d["results"]), max(r["TDS"] for r in d["results"])]
        sens[lever]["range_t_shot"] = [min(r["t_shot"] for r in d["results"]), max(r["t_shot"] for r in d["results"])]
    out["sensitivity_at_baseline"] = sens
    b = out["sweeps"]["gs"]["results"][3]
    out["baseline_result"] = b
    out["mass_balance_max_rel_err"] = max(r["mb"] for r in res)
    out["runtime_s"] = time.time() - t0
    save_json("design.json", out)
    figures(out)
    print(f"design study done in {out['runtime_s']:.1f} s")


def figures(out):
    plt = style()
    levers = list(SWEEPS)
    fig, ax = plt.subplots(3, len(levers), figsize=(15, 8), sharey="row")
    metrics = [("EY", "extraction yield (%)", C["blue"]), ("TDS", "TDS (%)", C["orange"]), ("t_shot", "shot time (s)", C["green"])]
    for j, lever in enumerate(levers):
        d = out["sweeps"][lever]
        for i, (m, lab, col) in enumerate(metrics):
            a = ax[i, j]
            a.plot(d["values"], [r[m] for r in d["results"]], "o-", color=col, ms=5)
            a.axvline(BASE[lever], color=C["grey"], lw=1, ls=":")
            if j == 0:
                a.set_ylabel(lab)
            if i == 2:
                a.set_xlabel(LABEL[lever])
    fig.suptitle("Espresso design levers (one at a time around 20 g in / 40 g out, GS 1.7, 6 bar, 92 °C; dotted = baseline)")
    fig.tight_layout(); fig.savefig(FIGURES / "fig4_design_levers.png"); plt.close(fig)

    fig, a = plt.subplots(figsize=(6.5, 5))
    cc = out["control_chart"]
    for d, col in zip([16.0, 18.0, 20.0, 22.0, 24.0], [C["sky"], C["blue"], C["green"], C["orange"], C["red"]]):
        pts = [r for r in cc if r["dose_g"] == d]
        a.plot([r["EY"] for r in pts], [r["TDS"] for r in pts], "o-", color=col, label=f"{d:.0f} g dose")
        r40 = [r for r in pts if r["bev_g"] == 40.0][0]
        a.annotate("40 g", (r40["EY"], r40["TDS"]), textcoords="offset points", xytext=(5, 3), fontsize=7, color=C["grey"])
    a.set_xlabel("extraction yield (%)"); a.set_ylabel("TDS, strength (%)")
    a.set_title("Brewing control chart from the model\n(each line: beverage mass 30 → 60 g, GS 1.7, 6 bar)")
    a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "fig5_control_chart.png"); plt.close(fig)


if __name__ == "__main__":
    main()
