"""Verification problems with exact solutions (shared by tests and scripts)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .bed import BedConfig, GrainClass, simulate
from .grain import SphereFV, crank_sphere_finite_bath, crank_sphere_infinite_bath


def sphere_dirichlet_release(N: int, taus, dt: float = 1e-5, a: float = 1.0, D: float = 1.0):
    """Release fraction from the FV sphere (BDF2) with the surface held at zero,
    sampled at dimensionless times taus = D t / a^2. Returns (numeric, exact)."""
    taus = np.asarray(taus, float)
    fv = SphereFV(a, N)
    Ki = sp.csc_matrix(fv.operator(D)[:N, :N])  # surface node removed (Dirichlet 0)
    I = sp.identity(N, format="csc")
    lu1, lu2 = splu((I - dt * Ki).tocsc()), splu((1.5 * I - dt * Ki).tocsc())
    c, cm = np.ones(N), None
    targets = np.rint(taus * a**2 / D / dt).astype(int)
    out = []
    for s in range(1, targets.max() + 1):
        cn = lu1.solve(c) if cm is None else lu2.solve(2 * c - 0.5 * cm)
        cm, c = c, cn
        if s in targets:
            out.append(1.0 - (c @ fv.V[:N]) / fv.V_total)
    return np.array(out), crank_sphere_infinite_bath(taus, D, a)


def finite_bath_case(Nr: int, dt: float, t_end: float, alpha: float = 0.25, a: float = 100e-6,
                     Ds: float = 6.25e-10, h_lin: float = 1.0, scheme: str = "bdf2") -> dict:
    """Spheres releasing into a well-stirred bath of limited volume: the full bed solver
    with one cell, no flow and a linear interface (fast mass transfer, h_lin * a / D_s >> 1).
    alpha = liquid volume / grain volume. Compared with Crank Eq. 6.30."""
    phi = 1.0 / (1.0 + alpha)
    eps = 1.0 - phi
    cfg = BedConfig(L=1e-3, eps0=eps, classes=[GrainClass(a, phi, 100.0)], Ds=Ds, csat=1e9,
                    rho_dry_bed=1.0, interface="linear", h_lin=h_lin, D_ax=0.0, flow_mode="flux",
                    q_total=0.0, k_ref=1.0, t_end=t_end, Nz=1, Nr=Nr, dt=dt, scheme=scheme)
    r = simulate(cfg)
    M0 = r["M0"]
    Minf = M0 * alpha / (1 + alpha)
    num = r["M_liq"] / Minf
    ex = crank_sphere_finite_bath(r["t"], Ds, a, alpha)
    return {"t": r["t"], "numeric": num, "exact": ex, "mass_balance_rel_err": r["mass_balance_rel_err"]}


def observed_order(values, ratio: float = 2.0) -> np.ndarray:
    """Observed order from successive differences of a refinement sequence."""
    v = np.asarray(values, float)
    d = np.abs(np.diff(v))
    return np.log(d[:-1] / d[1:]) / np.log(ratio)


def richardson(fine: float, coarse: float, p: float, ratio: float = 2.0) -> float:
    return fine + (fine - coarse) / (ratio**p - 1.0)
