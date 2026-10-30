"""Darcy flow through the coffee bed (1-D, layered in depth, parallel paths)."""

from __future__ import annotations

import numpy as np


def darcy_flux_series(dP: float, mu: float, k_cells: np.ndarray, h: float) -> float:
    """Darcy flux [m/s] through layers in series (cells of thickness h, permeability
    k_cells) under total pressure drop dP: q = dP / (mu * sum(h / k))."""
    return dP / (mu * np.sum(h / np.asarray(k_cells)))


def pressure_profile_series(dP: float, k_cells: np.ndarray, h: float) -> np.ndarray:
    """Pressure at the cell faces (inlet first) for layers in series; the exact
    solution is piecewise linear with slope inversely proportional to k."""
    R = np.concatenate([[0.0], np.cumsum(h / np.asarray(k_cells))])
    return dP * (1.0 - R / R[-1])


def split_paths(weights, resistances, mode: str, value: float, mu: float) -> np.ndarray:
    """Darcy flux in each parallel path.

    resistances: R_p = integral dz / k_p(z)  [1/m]
    mode 'pressure': value = dP [Pa] common to all paths, q_p = dP / (mu R_p)
    mode 'flux'    : value = area-averaged flux q_tot [m/s], split in proportion to 1/R_p
    """
    w = np.asarray(weights, float)
    R = np.asarray(resistances, float)
    if mode == "pressure":
        return value / (mu * R)
    if mode == "flux":
        g = 1.0 / R
        return value * g / np.sum(w * g)
    raise ValueError(mode)


def effective_permeability_from_shot(q: float, mu: float, L: float, dP: float) -> float:
    """Inverse Darcy: permeability that gives flux q through depth L under dP."""
    return mu * q * L / dP
