"""Fluid and transport property correlations."""

from __future__ import annotations

import numpy as np


def water_viscosity(T_celsius: float | np.ndarray) -> float | np.ndarray:
    """Dynamic viscosity of liquid water [Pa s], Vogel-type fit.

    mu = A * 10**(B / (T - C)), A = 2.414e-5 Pa s, B = 247.8 K, C = 140 K (T in K).
    Standard engineering fit, valid 0-100 C to about 1-2 %. Checked in the tests
    against the 90 C value quoted by Cameron et al. (2020, Table S1) from Kestin,
    Sokolov & Wakeham (1978), doi:10.1063/1.555581.
    """
    T = np.asarray(T_celsius, dtype=float) + 273.15
    return 2.414e-5 * 10.0 ** (247.8 / (T - 140.0))


def stokes_einstein_scale(T_celsius: float, T_ref_celsius: float) -> float:
    """Ratio D(T)/D(T_ref) for a solute in water, D ~ T / mu(T) (Stokes-Einstein,
    Einstein 1905, doi:10.1002/andp.19053220806). Used to move the fitted grain
    diffusivity between brew temperatures; the solute size is assumed constant."""
    T = T_celsius + 273.15
    Tr = T_ref_celsius + 273.15
    return float((T / Tr) * (water_viscosity(T_ref_celsius) / water_viscosity(T_celsius)))


def kozeny_carman(eps: float | np.ndarray, S_solid: float) -> float | np.ndarray:
    """Kozeny-Carman permeability [m^2] of a packed bed.

    k = eps^3 / (5 S^2 (1 - eps)^2), S = wetted surface per unit SOLID volume [1/m]
    (= 6/d for spheres of diameter d). Kozeny constant 5 (Carman 1937); this is the
    same law as the first (viscous) term of the Ergun/Gidaspow drag used by
    Moroney et al. (2019) doi:10.1371/journal.pone.0219906, Eq. 6, and in
    Corrochano et al. (2015) doi:10.1016/j.jfoodeng.2014.11.006 for coffee beds.
    """
    eps = np.asarray(eps, dtype=float)
    return eps**3 / (5.0 * S_solid**2 * (1.0 - eps) ** 2)


def kc_shape(eps: float | np.ndarray) -> float | np.ndarray:
    """Porosity part of Kozeny-Carman, eps^3/(1-eps)^2 (permeability ratios)."""
    eps = np.asarray(eps, dtype=float)
    return eps**3 / (1.0 - eps) ** 2


def kc_porosity_for_permeability(k_target: float, S_solid: float) -> float:
    """Porosity at which Kozeny-Carman gives permeability k_target (bisection)."""
    lo, hi = 1e-6, 0.999
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if kozeny_carman(mid, S_solid) < k_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def axial_dispersion(q: float, eps: float, d_p: float, D_m: float = 1e-9, tortuosity: float = 1.5) -> float:
    """Axial dispersion coefficient [m^2/s] in a packed bed of liquid flow.

    D_ax = D_m / tau + 0.5 d_p u, with u = q/eps the interstitial velocity, i.e. an
    axial particle Peclet number u d_p / D_ax ~ 2 in the mechanical-dispersion regime
    (Delgado 2006, Heat Mass Transfer 42:279-310, doi:10.1007/s00231-005-0019-0).
    """
    u = q / eps
    return D_m / tortuosity + 0.5 * d_p * u
