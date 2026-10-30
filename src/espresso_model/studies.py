"""Reusable study helpers: pressure-driven shots, shot-time calibration, path layouts."""

from __future__ import annotations

import copy

import numpy as np

from . import cases
from .bed import BedConfig, simulate


def pressure_shot(cfg: BedConfig, dP: float, k_ref: float, beverage_kg: float = 0.040) -> BedConfig:
    """Turn a case into a pressure-driven shot that stops at a beverage mass."""
    c = copy.deepcopy(cfg)
    c.flow_mode = "pressure"
    c.dP = dP
    c.k_ref = k_ref
    c.t_end = None
    c.V_target = beverage_kg / (c.rho_w * c.area)
    return c


def k_eff_from_shot(gs: float, mu: float, L: float = cases.L_20G, dP: float = cases.P_EXP) -> float:
    """Effective (homogeneous) bed permeability that reproduces the measured shot time."""
    _, q = cases.shot(gs)
    return mu * q * L / dP


def calibrate_to_shot_time(cfg: BedConfig, t_target: float, k0: float, tol: float = 2e-4, max_it: int = 12):
    """Secant iteration on log(k_ref) so that a pressure-driven shot lasts t_target.
    Returns (result, k_ref, iterations)."""
    c = copy.deepcopy(cfg)

    def f(lk):
        c.k_ref = float(np.exp(lk))
        r = simulate(c)
        return np.log(r["t_shot"] / t_target), r

    x0 = np.log(k0)
    f0, r0 = f(x0)
    if abs(f0) < tol:
        return r0, float(np.exp(x0)), 1
    x1 = x0 + f0  # t_shot ~ 1/k for weak feedback
    for it in range(2, max_it + 1):
        f1, r1 = f(x1)
        if abs(f1) < tol:
            return r1, float(np.exp(x1)), it
        x0, f0, x1 = x1, f1, x1 - f1 * (x1 - x0) / (f1 - f0)
    raise RuntimeError("shot-time calibration did not converge")


def two_path(cfg: BedConfig, delta: float, theta: float = 0.0) -> BedConfig:
    """Two equal-area paths with porosities eps0 +/- delta (Lee et al. 2023 layout)."""
    c = copy.deepcopy(cfg)
    c.path_weights = (0.5, 0.5)
    c.path_deps = (delta, -delta)
    c.path_kmult = None
    c.theta = theta
    return c


def lognormal_paths(cfg: BedConfig, cov: float, n: int = 5) -> BedConfig:
    """n parallel paths whose permeability multipliers sample a log-normal distribution
    with coefficient of variation cov (Gauss-Hermite quadrature, mean multiplier 1)."""
    c = copy.deepcopy(cfg)
    if cov == 0:
        c.path_weights, c.path_deps, c.path_kmult = (1.0,), (0.0,), None
        return c
    s = np.sqrt(np.log(1 + cov**2))
    x, wts = np.polynomial.hermite_e.hermegauss(n)
    wts = wts / wts.sum()
    mult = np.exp(s * x - 0.5 * s**2)
    c.path_weights = tuple(wts)
    c.path_deps = (0.0,) * n
    c.path_kmult = tuple(mult)
    return c


def bypass_paths(cfg: BedConfig, f_dry: float) -> BedConfig:
    """A fraction f_dry of the bed area receives (practically) no flow; the measured
    total flux passes through the rest (Cameron et al.'s 'partially clogged' limit)."""
    c = copy.deepcopy(cfg)
    c.flow_mode = "flux"
    c.path_weights = (1.0 - f_dry, f_dry)
    c.path_deps = (0.0, 0.0)
    c.path_kmult = (1.0, 1e-9)
    c.theta = 0.0
    return c
