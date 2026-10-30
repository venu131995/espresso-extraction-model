"""Capsule-like variant: small fixed bed, fixed-flow pump. Which levers set strength
(TDS), extraction (EY), required pump pressure and extraction uniformity?

The geometry (5.5 g in a 30 mm diameter bed) and the flow rates are ASSUMED design
inputs for illustration, not specifications of any commercial capsule. Grind data,
packing density and transport parameters are those of the calibrated espresso model.
"""

from __future__ import annotations

import time

import numpy as np

from common import C, DT, NR, NZ, FIGURES, load_json, pmap, save_json, style

from espresso_model import cases, simulate
from espresso_model.studies import k_eff_from_shot, lognormal_paths
from espresso_model.properties import water_viscosity

CAL = load_json("calibration.json")["calibration"]["free"]
DS, EM = CAL["Ds"], CAL["EY_max"]
BASE = {"gs": 1.7, "dose_g": 5.5, "D_mm": 30.0, "Q_ml_s": 1.5, "bev_g": 40.0, "cov": 0.0}
GS_GRID = [1.1, 1.4, 1.7, 2.0, 2.3]
Q_GRID = [0.75, 1.0, 1.5, 2.0, 3.0]
MU92 = float(water_viscosity(cases.T_EXP_C))


def run(p):
    c = cases.capsule_case(p["gs"], DS, EM, p["dose_g"] / 1e3, p["D_mm"] / 1e3, p["Q_ml_s"], beverage_kg=p["bev_g"] / 1e3,
                           Nz=NZ, Nr=NR, dt=DT)
    k = k_eff_from_shot(p["gs"], MU92)
    c.k_ref = k
    if p["cov"] > 0:
        c = lognormal_paths(c, p["cov"], 5)
    r = simulate(c)
    dP = c.mu * c.q_total * c.L / k  # Darcy pressure drop of the uniform bed
    return {"EY": r["EY_final"] * 100, "TDS": r["TDS_final"] * 100, "t_shot": r["t_shot"], "dP_bar": dP / 1e5,
            "EY_local_sd": r["EY_local_sd"] * 100, "EY_local_min": r["EY_local_min"] * 100,
            "EY_local_max": r["EY_local_max"] * 100, "L_mm": c.L * 1e3, "mb": r["mass_balance_rel_err"]}


def main():
    t0 = time.time()
    jobs, keys = [], []
    for g in GS_GRID:
        for Q in Q_GRID:
            p = dict(BASE); p["gs"], p["Q_ml_s"] = g, Q
            jobs.append(p); keys.append(("map", (g, Q)))
    for D in [20.0, 25.0, 30.0, 40.0, 50.0]:
        p = dict(BASE); p["D_mm"] = D; jobs.append(p); keys.append(("diameter", D))
    for m in [4.5, 5.0, 5.5, 6.5, 7.5]:
        p = dict(BASE); p["dose_g"] = m; jobs.append(p); keys.append(("dose", m))
    for cv in [0.0, 0.1, 0.25, 0.5]:
        p = dict(BASE); p["cov"] = cv; jobs.append(p); keys.append(("cov", cv))
    for b in [25.0, 40.0, 80.0, 110.0]:
        p = dict(BASE); p["bev_g"] = b; jobs.append(p); keys.append(("beverage", b))
    res = pmap(run, jobs)
    out = {"assumptions": BASE, "Ds": DS, "EY_max": EM, "map": [], "diameter": [], "dose": [], "cov": [], "beverage": []}
    for (kind, v), r in zip(keys, res):
        if kind == "map":
            out["map"].append({"gs": v[0], "Q_ml_s": v[1], **r})
        else:
            out[kind].append({"value": v, **r})
    M = out["map"]

    def at(g, Q):
        return [r for r in M if r["gs"] == g and r["Q_ml_s"] == Q][0]

    out["summary"] = {
        "TDS_range_over_grind_at_1p5ml_s": [at(1.1, 1.5)["TDS"], at(2.3, 1.5)["TDS"]],
        "TDS_range_over_flow_at_GS1p7": [at(1.7, 3.0)["TDS"], at(1.7, 0.75)["TDS"]],
        "EY_range_over_grind_at_1p5ml_s": [at(1.1, 1.5)["EY"], at(2.3, 1.5)["EY"]],
        "EY_range_over_flow_at_GS1p7": [at(1.7, 3.0)["EY"], at(1.7, 0.75)["EY"]],
        "dP_bar_range_over_grind_at_1p5ml_s": [at(1.1, 1.5)["dP_bar"], at(2.3, 1.5)["dP_bar"]],
        "dP_bar_range_over_flow_at_GS1p7": [at(1.7, 0.75)["dP_bar"], at(1.7, 3.0)["dP_bar"]],
        "baseline": at(1.7, 1.5),
    }
    out["mass_balance_max_rel_err"] = max(r["mb"] for r in res)
    out["runtime_s"] = time.time() - t0
    save_json("capsule.json", out)
    figures(out)
    print(f"capsule study done in {out['runtime_s']:.1f} s")


def figures(out):
    plt = style()
    M = out["map"]
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    cols = [C["sky"], C["blue"], C["green"], C["orange"], C["red"]]
    for i, (m, lab) in enumerate([("TDS", "TDS (%)"), ("EY", "extraction yield (%)"), ("dP_bar", "required pump pressure (bar)")]):
        a = ax[0, i]
        for g, col in zip(GS_GRID, cols):
            pts = sorted([r for r in M if r["gs"] == g], key=lambda r: r["Q_ml_s"])
            a.plot([r["Q_ml_s"] for r in pts], [r[m] for r in pts], "o-", color=col, label=f"GS {g}")
        a.set_xlabel("pump flow rate (mL/s)"); a.set_ylabel(lab)
        if m == "dP_bar":
            a.set_yscale("log")
        a.legend(fontsize=7, title="grind", title_fontsize=7)
    ax[0, 0].set_title("(a) strength vs flow and grind"); ax[0, 1].set_title("(b) extraction vs flow and grind")
    ax[0, 2].set_title("(c) pressure the pump must deliver")
    a = ax[1, 0]
    d = out["diameter"]
    a.plot([r["value"] for r in d], [r["EY_local_max"] - r["EY_local_min"] for r in d], "o-", color=C["purple"],
           label="EY spread inlet→outlet (points)")
    a.plot([r["value"] for r in d], [r["EY"] for r in d], "s-", color=C["blue"], label="cup EY (%)")
    a.set_xlabel("bed diameter at fixed 5.5 g (mm)"); a.set_title("(d) bed shape: wide-shallow vs narrow-deep"); a.legend(fontsize=8)
    a = ax[1, 1]
    d = out["dose"]
    a.plot([r["value"] for r in d], [r["TDS"] for r in d], "o-", color=C["orange"], label="TDS (%)")
    a.plot([r["value"] for r in d], [r["EY"] for r in d], "s-", color=C["blue"], label="EY (%)")
    a.set_xlabel("dose (g), 30 mm bed, 40 g cup"); a.set_title("(e) dose"); a.legend(fontsize=8)
    a = ax[1, 2]
    d = out["cov"]
    a.plot([r["value"] for r in d], [r["EY"] for r in d], "s-", color=C["blue"], label="cup EY (%)")
    a.plot([r["value"] for r in d], [r["EY_local_max"] - r["EY_local_min"] for r in d], "o-", color=C["purple"],
           label="local EY spread (points)")
    a.set_xlabel("permeability coefficient of variation in the bed")
    a.set_title("(f) uneven water distribution / packing"); a.legend(fontsize=8)
    fig.suptitle("Capsule-like fixed-flow bed (assumed: 5.5 g, 30 mm diameter, 40 g cup, 92 °C)")
    fig.tight_layout(); fig.savefig(FIGURES / "fig6_capsule_levers.png"); plt.close(fig)


if __name__ == "__main__":
    main()
