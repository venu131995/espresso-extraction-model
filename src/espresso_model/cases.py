"""Builders for the parameter sets used in the study.

Two parameter sets are used, and the README states which one produced each number:

* 'cameron'    : the published parameter set of Cameron et al. (2020) (Tables S1-S3, fitted
                 D_s and k), including the authors' EY normalisation by
                 rho_grounds * phi_s * bed volume (13.7 g for the 20 g recipe; see their
                 public code). Used only to reproduce their published model curve.
* 'consistent' : the same physics with the actual dose as EY denominator, the bed depth of
                 their Table S4, and a soluble inventory set from the maximum extractable
                 mass fraction (EY_max). D_s is re-fitted (script 02) because the
                 normalisation changes.
"""

from __future__ import annotations

import numpy as np

from . import data
from .bed import BedConfig, GrainClass
from .properties import axial_dispersion, water_viscosity

TABLES = data.load_tables()
S1 = TABLES["table_S1"]
R0 = S1["R0_m"]
AREA = np.pi * R0**2
PHI_S = S1["phi_s"]
EPS0 = 1.0 - PHI_S
L_20G = 0.0187  # Table S4, 20 g dose
A1_CAPTION = 12e-6  # Table S2 caption
A1_FROM_BET = None  # filled below: radius implied by the tabulated fines BET area


def _a1_implied_by_bet():
    t = TABLES["table_S2"]
    return float(np.mean(3 * np.array(t["phi_s1_fines"]) / np.array(t["b_et1_per_m"])))


A1_FROM_BET = _a1_implied_by_bet()

EY_MAX = 0.30  # maximum extractable mass fraction: "approximately 30% by mass" (Cameron et al. 2020, main text)
T_EXP_C = 92.0  # brew temperature of the experiments
P_EXP = 6e5  # Pa, pump overpressure used in the experiments (main text)


def shot(gs: float) -> tuple[float, float]:
    """Measured shot time and Darcy flux (Table S3) at grind setting gs (exact table points
    or linear interpolation)."""
    t = data.shot_table(TABLES)
    return float(np.interp(gs, t["grind_setting"], t["t_shot_s"])), float(np.interp(gs, t["grind_setting"], t["q_m_s"]))


def grain_classes(gs: float, cs0: float, a1: float, phi_scale: float = 1.0) -> list:
    g = data.grind_properties(gs, TABLES)
    return [GrainClass(radius=a1, phi=g["phi_fines"] * phi_scale, cs0=cs0),
            GrainClass(radius=g["a_boulders_m"], phi=g["phi_boulders"] * phi_scale, cs0=cs0)]


def sauter_diameter(classes) -> float:
    phi = sum(c.phi for c in classes)
    surf = sum(3 * c.phi / c.radius for c in classes)
    return 6 * phi / surf


def cameron_case(gs: float, a1: float = A1_CAPTION, L: float = L_20G, D_ax: float = 1e-6,
                 normalisation: str = "authors", **kw) -> BedConfig:
    t_shot, q = shot(gs)
    rho_dry = S1["rho_grounds_kg_m3"] * PHI_S if normalisation == "authors" else S1["M_in_kg"] / (AREA * L)
    cfg = BedConfig(L=L, eps0=EPS0, classes=grain_classes(gs, S1["c_s0_kg_m3"], a1),
                    Ds=TABLES["main_text"]["D_s_fit_m2_s"], csat=S1["c_sat_kg_m3"], rho_dry_bed=rho_dry,
                    area=AREA, interface="cameron", k_kin=TABLES["main_text"]["k_fit_m7_kg2_s"],
                    D_ax=D_ax, flow_mode="flux", q_total=q, t_end=t_shot)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def consistent_case(gs: float, Ds: float, dose_kg: float = 0.020, beverage_kg: float = 0.040,
                    ey_max: float = EY_MAX, a1: float = A1_CAPTION, T_C: float = T_EXP_C,
                    **kw) -> BedConfig:
    """Mass-consistent espresso case: bed depth scales with dose as in Table S4
    (0.935 mm per g), EY normalised by the actual dose."""
    L = L_20G * dose_kg / 0.020
    rho_dry = dose_kg / (AREA * L)
    cs0 = ey_max * rho_dry / PHI_S
    t_shot, q = shot(gs)
    classes = grain_classes(gs, cs0, a1)
    d32 = sauter_diameter(classes)
    cfg = BedConfig(L=L, eps0=EPS0, classes=classes, Ds=Ds, csat=S1["c_sat_kg_m3"], rho_dry_bed=rho_dry,
                    area=AREA, interface="cameron", k_kin=TABLES["main_text"]["k_fit_m7_kg2_s"],
                    D_ax=axial_dispersion(q, EPS0, d32), flow_mode="flux", q_total=q,
                    t_end=t_shot, V_target=None, mu=float(water_viscosity(T_C)))
    if beverage_kg != 0.040:
        cfg.t_end = None
        cfg.V_target = beverage_kg / (cfg.rho_w * AREA)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


RHO_PACK = 0.020 / (AREA * L_20G)  # kg dry coffee per m^3 of bed in the 20 g basket (Table S4)


def capsule_case(gs: float, Ds: float, ey_max: float, dose_kg: float, diameter_m: float, flow_ml_s: float,
                 beverage_kg: float = 0.040, rho_pack: float = RHO_PACK, T_C: float = T_EXP_C, **kw) -> BedConfig:
    """Generic small cylindrical bed fed by a fixed-flow pump (capsule-like).

    Geometry, dose and flow are design inputs (assumed, not taken from any product);
    packing density, grind data and transport parameters are those of the espresso case.
    """
    area = np.pi * diameter_m**2 / 4
    L = dose_kg / (rho_pack * area)
    cs0 = ey_max * rho_pack / PHI_S
    classes = grain_classes(gs, cs0, A1_CAPTION)
    q = flow_ml_s * 1e-6 / area
    cfg = BedConfig(L=L, eps0=EPS0, classes=classes, Ds=Ds, csat=S1["c_sat_kg_m3"], rho_dry_bed=rho_pack,
                    area=area, interface="cameron", k_kin=TABLES["main_text"]["k_fit_m7_kg2_s"],
                    D_ax=axial_dispersion(q, EPS0, sauter_diameter(classes)), flow_mode="flux", q_total=q,
                    t_end=None, mu=float(water_viscosity(T_C)))
    cfg.V_target = beverage_kg / (cfg.rho_w * area)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg
