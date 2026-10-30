"""Radial diffusion inside a spherical grain: conservative vertex-centred finite volumes
and the exact series solutions of Crank (The Mathematics of Diffusion, 2nd ed., 1975,
Oxford Univ. Press, ISBN 0-19-853411-6, section 6.3, Eqs. 6.20 and 6.30)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq


class SphereFV:
    """Vertex-centred finite-volume discretisation of dc/dt = D r^-2 d/dr(r^2 dc/dr).

    Nodes r_k = k*dr, k = 0..N (node N on the surface). Control volume k spans
    [r_{k-1/2}, r_{k+1/2}] clipped to [0, a]. The surface node carries a half volume,
    so the flux boundary condition acts directly on the surface concentration and
    sum_k V_k c_k is conserved exactly by the discrete operator (as in the scheme
    of Zeng et al. 2013, doi:10.1149/2.102309jes, used by Cameron et al.).
    """

    def __init__(self, radius: float, n_intervals: int):
        if n_intervals < 1:
            raise ValueError("need at least one interval")
        self.a = radius
        self.N = n_intervals
        self.dr = radius / n_intervals
        k = np.arange(n_intervals + 1)
        self.r = k * self.dr
        rf = np.clip((k + 0.5) * self.dr, 0, radius)  # outer face radius of CV k
        rf_in = np.clip((k - 0.5) * self.dr, 0, radius)
        self.V = 4.0 / 3.0 * np.pi * (rf**3 - rf_in**3)
        self.A_out = 4.0 * np.pi * rf**2  # area of outer face of CV k (k < N)
        self.A_out[-1] = 0.0
        self.A_surf = 4.0 * np.pi * radius**2
        self.V_total = 4.0 / 3.0 * np.pi * radius**3

    def operator(self, D: float) -> sp.csr_matrix:
        """Matrix K so that dc/dt = K c (zero flux at the surface)."""
        n = self.N + 1
        g = D * self.A_out[:-1] / self.dr  # conductance of face between k and k+1
        main = np.zeros(n)
        main[:-1] -= g
        main[1:] -= g
        K = sp.diags([main, g, g], [0, 1, -1], shape=(n, n), format="lil")
        K = sp.diags(1.0 / self.V) @ K.tocsr()
        return K.tocsr()

    def mean(self, c: np.ndarray) -> np.ndarray:
        """Volume-averaged concentration over the last axis."""
        return (c @ self.V) / self.V_total


# ---------------------------------------------------------------------------
# Exact solutions
# ---------------------------------------------------------------------------

def crank_sphere_infinite_bath(t, D: float, a: float, n_terms: int = 4000):
    """Fraction released M_t/M_inf from a sphere (uniform initial concentration)
    whose surface is held at zero concentration (Crank Eq. 6.20)."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    n = np.arange(1, n_terms + 1)[:, None]
    tau = D * t[None, :] / a**2
    s = np.sum(np.exp(-(n**2) * np.pi**2 * tau) / n**2, axis=0)
    F = 1.0 - 6.0 / np.pi**2 * s
    # short-time asymptote is more accurate where the series is truncated
    small = tau[0] < 1e-3
    F[small] = 6.0 * np.sqrt(tau[0][small] / np.pi) - 3.0 * tau[0][small]
    return F


def crank_finite_bath_roots(alpha: float, n_roots: int = 200) -> np.ndarray:
    """Non-zero positive roots of tan q = 3q / (3 + alpha q^2)."""
    g = lambda q: (3.0 + alpha * q * q) * np.sin(q) - 3.0 * q * np.cos(q)
    roots = []
    for n in range(1, n_roots + 1):
        lo, hi = n * np.pi + 1e-12, n * np.pi + 0.5 * np.pi - 1e-12
        roots.append(brentq(g, lo, hi, xtol=1e-14))
    return np.array(roots)


def crank_sphere_finite_bath(t, D: float, a: float, alpha: float, n_roots: int = 200):
    """M_t/M_inf for a sphere releasing into a well-stirred bath of limited volume
    (Crank Eq. 6.30); alpha = V_liquid / (V_spheres * K), partition K = 1 here."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    q = crank_finite_bath_roots(alpha, n_roots)[:, None]
    terms = 6 * alpha * (1 + alpha) * np.exp(-D * q**2 * t[None, :] / a**2) / (9 + 9 * alpha + q**2 * alpha**2)
    return 1.0 - np.sum(terms, axis=0)
