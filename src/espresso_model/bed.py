"""Coupled bed-scale / grain-scale extraction solver.

Bed (per flow path p, depth z in [0, L], finite volumes of width h):
    d(eps c)/dt + d(q c)/dz = d/dz(D_ax dc/dz) + sum_i b_i G_i            (liquid solubles)
Grain class i (sphere radius a_i, at every bed cell):
    dc_s/dt = D_s r^-2 d/dr(r^2 dc_s/dr),  -D_s dc_s/dr|_a = G_i            (solid solubles)
Interface law (Cameron et al. 2020, Eq. 16):
    G = k c_s (c_s - c)(c_sat - c)      or linear  G = h_m (c_s - c)
Flow: Darcy flux q_p per path; either a fixed total flux split by path resistance
('flux' mode) or a fixed pressure drop ('pressure' mode). Path permeability follows
Kozeny-Carman relative to a reference permeability; with feedback theta > 0 the local
porosity grows as solids dissolve: eps = eps_p0 + theta * (m0 - m) / rho_true.

Time integration: BDF2 (first step backward Euler) with Newton on an analytic sparse
Jacobian; the path fluxes are converged by an outer fixed-point loop inside every
step, so the scheme is fully implicit. Cumulative outflow is integrated with the same
BDF2 weights, which makes the discrete solute balance exact to round-off.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .grain import SphereFV
from .properties import kc_shape


@dataclass
class GrainClass:
    radius: float  # m
    phi: float  # grain volume per bed volume at the reference porosity
    cs0: float  # initial soluble concentration in the grain, kg/m^3 of grain


@dataclass
class BedConfig:
    L: float
    eps0: float
    classes: list
    Ds: float
    csat: float
    rho_dry_bed: float  # dry coffee mass per bed volume used to normalise EY, kg/m^3
    area: float = np.pi * 0.0292**2
    interface: str = "cameron"  # 'cameron' | 'linear'
    k_kin: float = 6e-7
    h_lin: float = 1.0
    grain_model: str = "resolved"  # 'resolved' | 'ldf'
    D_ax: float = 1e-6
    flow_mode: str = "flux"  # 'flux' | 'pressure'
    q_total: float = 5e-4
    dP: float = 6e5
    mu: float = 3.1e-4
    k_ref: float = 1e-14
    path_weights: tuple = (1.0,)
    path_deps: tuple = (0.0,)
    path_kmult: tuple | None = None  # optional extra permeability multiplier per path
    theta: float = 0.0
    rho_true: float = 1400.0
    t_end: float | None = None
    V_target: float | None = None  # water volume out per unit bed area, m
    rho_w: float = 997.0
    Nz: int = 40
    Nr: int = 16
    dt: float = 0.05
    scheme: str = "bdf2"
    newton_tol: float = 1e-11
    max_steps: int = 200000
    store_fields_every: float | None = None  # seconds between stored snapshots
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# liquid transport operator
# ---------------------------------------------------------------------------

def liquid_operator(Nz: int, h: float, q: float, D: float):
    """Return (Lq, w_exit): (Lq c)_j = (F_{j-1/2} - F_{j+1/2}) / h and the exit face
    concentration c_exit = w_exit . c.

    Advection: second-order linear-upwind face values; first face uses the
    Danckwerts inlet value c_b = beta c_0, beta = (2D/h)/(q + 2D/h) (fresh water in).
    Diffusion: central; zero diffusive flux at the outlet (Danckwerts)."""
    F = np.zeros((Nz + 1, Nz))  # face flux weights (dense; Nz is small)
    for f in range(1, Nz + 1):
        up = f - 1  # upwind cell for q > 0
        cf = np.zeros(Nz)
        if up >= 1:
            cf[up] += 1.5
            cf[up - 1] -= 0.5
        else:
            beta = (2 * D / h) / (q + 2 * D / h) if (q + D) > 0 else 0.0
            cf[0] += 2.0 - beta
        F[f] += q * cf
        if f < Nz:
            F[f, f] -= D / h
            F[f, f - 1] += D / h
    Lq = (F[:-1] - F[1:]) / h
    w_exit = F[Nz] / q if q > 0 else np.zeros(Nz)
    return sp.csr_matrix(Lq), w_exit


def interface_flux(cs, c, cfg: BedConfig, a=None):
    """G and its partial derivatives dG/dcs, dG/dc."""
    if cfg.interface == "cameron":
        k, cst = cfg.k_kin, cfg.csat
        G = k * cs * (cs - c) * (cst - c)
        dGs = k * (2 * cs - c) * (cst - c)
        dGc = -k * cs * (cst + cs - 2 * c)
    elif cfg.interface == "linear":
        h = cfg.h_lin
        G = h * (cs - c)
        dGs = h * np.ones_like(cs)
        dGc = -h * np.ones_like(cs)
    else:
        raise ValueError(cfg.interface)
    return G, dGs, dGc


class _Path:
    """State and operators of one flow path."""

    def __init__(self, cfg: BedConfig, w: float, deps: float, kmult: float = 1.0):
        self.cfg = cfg
        self.w = w
        self.kmult = kmult
        self.eps_init = cfg.eps0 + deps
        self.s = (1.0 - self.eps_init) / (1.0 - cfg.eps0)  # solids scaling vs reference
        self.Nz = cfg.Nz
        self.h = cfg.L / cfg.Nz
        self.C = len(cfg.classes)
        self.Nn = 1 if cfg.grain_model == "ldf" else cfg.Nr + 1
        self.B = 1 + self.C * self.Nn
        self.n = self.Nz * self.B
        self.spheres, self.K, self.nden, self.bsurf, self.AoverV = [], [], [], [], []
        for gc in cfg.classes:
            if cfg.grain_model == "ldf":
                V = np.array([4 / 3 * np.pi * gc.radius**3])
                self.spheres.append(None)
                self.K.append(sp.csr_matrix((1, 1)))
                Vtot = V[0]
                self.AoverV.append(3.0 / gc.radius)
                self._Vnodes = None
            else:
                sph = SphereFV(gc.radius, cfg.Nr)
                self.spheres.append(sph)
                self.K.append(sph.operator(cfg.Ds))
                Vtot = sph.V_total
                self.AoverV.append(sph.A_surf / sph.V[-1])
            nd = gc.phi * self.s / Vtot
            self.nden.append(nd)
            self.bsurf.append(nd * 4 * np.pi * gc.radius**2)
        # node volumes (for grain inventory) per class
        self.Vn = []
        for gc, sph in zip(cfg.classes, self.spheres):
            self.Vn.append(np.array([4 / 3 * np.pi * gc.radius**3]) if sph is None else sph.V)
        # index maps
        base = np.arange(self.Nz) * self.B
        self.iL = base
        self.iG = [[base + 1 + i * self.Nn + k for k in range(self.Nn)] for i in range(self.C)]
        # initial state
        u = np.zeros(self.n)
        U = u.reshape(self.Nz, self.B)
        for i, gc in enumerate(cfg.classes):
            U[:, 1 + i * self.Nn: 1 + (i + 1) * self.Nn] = gc.cs0
        self.u0 = u.copy()
        self.m0 = self.grain_mass_density(u)  # kg solubles in grains per m^3 bed, per cell
        self.cs0_max = max(gc.cs0 for gc in cfg.classes)
        # static Jacobian pattern pieces for grains
        self._grain_pattern()

    # -- helpers ---------------------------------------------------------------
    def split(self, u):
        U = u.reshape(self.Nz, self.B)
        c = U[:, 0]
        cg = [U[:, 1 + i * self.Nn: 1 + (i + 1) * self.Nn] for i in range(self.C)]
        return c, cg

    def grain_mass_density(self, u):
        _, cg = self.split(u)
        m = np.zeros(self.Nz)
        for i in range(self.C):
            m += self.nden[i] * (cg[i] @ self.Vn[i])
        return m

    def eps(self, u):
        if self.cfg.theta == 0.0:
            return np.full(self.Nz, self.eps_init)
        return self.eps_init + self.cfg.theta * (self.m0 - self.grain_mass_density(u)) / self.cfg.rho_true

    def resistance(self, u):
        e = self.eps(u)
        k = self.cfg.k_ref * self.kmult * kc_shape(e) / kc_shape(self.cfg.eps0)
        return np.sum(self.h / k)

    def _grain_pattern(self):
        rows, cols, kidx = [], [], []
        for i in range(self.C):
            K = self.K[i].tocoo()
            for r, c_ in zip(K.row, K.col):
                rows.append(self.iG[i][r])
                cols.append(self.iG[i][c_])
            kidx.append(K.data)
        self._gr_rows = np.concatenate(rows) if rows else np.zeros(0, int)
        self._gr_cols = np.concatenate(cols) if cols else np.zeros(0, int)
        self._gr_vals = np.concatenate([np.repeat(d[None, :], self.Nz, axis=0).T.ravel() for d in kidx]) if kidx else np.zeros(0)

    def set_flow(self, q):
        self.q = q
        cfg = self.cfg
        self.Lq, self.w_exit = liquid_operator(self.Nz, self.h, q, cfg.D_ax)
        self._Lcoo = self.Lq.tocoo()

    def exit_conc(self, u):
        c, _ = self.split(u)
        return float(self.w_exit @ c)

    # -- residual and Jacobian ---------------------------------------------------
    def residual_jacobian(self, u, hist, a, dt, want_jac=True):
        cfg = self.cfg
        a0 = a[0]
        c, cg = self.split(u)
        e = self.eps(u)
        r = np.zeros(self.n)
        R = r.reshape(self.Nz, self.B)
        # history terms
        hl = np.zeros(self.Nz)
        hg = [np.zeros_like(cg[i]) for i in range(self.C)]
        for coef, (uh, eh) in zip(a[1:], hist):
            ch, cgh = self.split(uh)
            hl += coef * eh * ch
            for i in range(self.C):
                hg[i] += coef * cgh[i]
        src = self.Lq @ c
        rows, cols, vals = [], [], []
        diagL = a0 * e - 0.0
        for i, gc in enumerate(cfg.classes):
            cs = cg[i][:, -1]
            if cfg.grain_model == "ldf":
                res = gc.radius / (5 * cfg.Ds) + (1.0 / cfg.h_lin if cfg.interface == "linear" else 0.0)
                G = (cs - c) / res
                dGs = np.full(self.Nz, 1.0 / res)
                dGc = -dGs
            else:
                G, dGs, dGc = interface_flux(cs, c, cfg)
            src = src + self.bsurf[i] * G
            # grain residual
            diffusion = (self.K[i] @ cg[i].T).T
            Rg = a0 * cg[i] + hg[i] - dt * diffusion
            Rg[:, -1] += dt * self.AoverV[i] * G
            R[:, 1 + i * self.Nn: 1 + (i + 1) * self.Nn] = Rg
            if want_jac:
                diagL = diagL - dt * self.bsurf[i] * dGc
                isurf = self.iG[i][-1]
                rows += [self.iL, isurf, isurf]
                cols += [isurf, isurf, self.iL]
                vals += [-dt * self.bsurf[i] * dGs, dt * self.AoverV[i] * dGs, dt * self.AoverV[i] * dGc]
                if cfg.theta > 0:
                    for k in range(self.Nn):
                        rows.append(self.iL)
                        cols.append(self.iG[i][k])
                        vals.append(a0 * c * (-cfg.theta * self.nden[i] * self.Vn[i][k] / cfg.rho_true))
        R[:, 0] = a0 * e * c + hl - dt * src
        if not want_jac:
            return r, None
        # liquid-liquid
        Lc = self._Lcoo
        rows.append(self.iL[Lc.row]); cols.append(self.iL[Lc.col]); vals.append(-dt * Lc.data)
        rows.append(self.iL); cols.append(self.iL); vals.append(diagL)
        # grain diffusion + identity
        rows.append(self._gr_rows); cols.append(self._gr_cols); vals.append(-dt * self._gr_vals)
        allg = np.concatenate([np.concatenate(self.iG[i]) for i in range(self.C)])
        rows.append(allg); cols.append(allg); vals.append(np.full(allg.size, a0))
        J = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(self.n, self.n))
        return r, J

    def newton(self, u_guess, hist, a, dt):
        u = u_guess.copy()
        tol = self.cfg.newton_tol * self.cs0_max
        r, J = self.residual_jacobian(u, hist, a, dt)
        for it in range(60):
            du = splu(J).solve(-r)
            if np.max(np.abs(du)) < tol:
                return u + du, it + 1
            # backtracking on the residual norm (damped Newton) for the stiff first steps
            nr0, lam = np.linalg.norm(r), 1.0
            n_ls = 12 if np.max(np.abs(du)) > 1e-3 * self.cs0_max else 0  # near the root: plain Newton
            u_try = u + du
            if n_ls == 0:
                r_try, J_try = self.residual_jacobian(u_try, hist, a, dt)
            for _ in range(n_ls):
                u_try = u + lam * du
                r_try, J_try = self.residual_jacobian(u_try, hist, a, dt)
                if np.linalg.norm(r_try) <= (1 - 1e-4 * lam) * nr0 or lam < 1e-3:
                    break
                lam *= 0.5
            u, r, J = u_try, r_try, J_try
        raise RuntimeError("Newton did not converge")


def _coeffs(scheme, first):
    if scheme == "be" or first:
        return (1.0, -1.0)
    return (1.5, -2.0, 0.5)


def simulate(cfg: BedConfig) -> dict:
    """Run one shot. Returns time series, final metrics and balance checks."""
    w = np.asarray(cfg.path_weights, float)
    km = cfg.path_kmult if cfg.path_kmult is not None else (1.0,) * len(cfg.path_weights)
    paths = [_Path(cfg, wp, dp, kp) for wp, dp, kp in zip(cfg.path_weights, cfg.path_deps, km)]
    solids = sum(p.w * p.s for p in paths)
    if abs(solids - 1.0) > 1e-9:
        raise ValueError(f"path porosity offsets change the dose: sum w*s = {solids}")
    coupled = cfg.theta > 0

    def path_flux(states):
        Rs = [p.resistance(u) for p, u in zip(paths, states)]
        if cfg.flow_mode == "pressure":
            return np.array([cfg.dP / (cfg.mu * R) for R in Rs])
        g = 1.0 / np.array(Rs)
        return cfg.q_total * g / np.sum(w * g)

    def inventory(states):
        Ml = sum(p.w * p.h * np.sum(p.eps(u) * p.split(u)[0]) for p, u in zip(paths, states))
        Mg = sum(p.w * p.h * np.sum(p.grain_mass_density(u)) for p, u in zip(paths, states))
        return Ml, Mg

    states = [p.u0.copy() for p in paths]
    M0 = sum(inventory(states))
    Mdry = cfg.rho_dry_bed * cfg.L  # kg per m^2
    q = path_flux(states)
    for p, qp in zip(paths, q):
        p.set_flow(qp)

    hist_states = [[(s.copy(), p.eps(s))] for p, s in zip(paths, states)]  # newest first
    t, E, V = 0.0, 0.0, 0.0
    E_hist, V_hist = [0.0], [0.0]
    out = {k: [] for k in ["t", "EY", "q", "c_exit", "M_liq", "M_grain", "E", "V", "newton", "picard"]}

    def record(states, q, newton_its, picard_its):
        Ml, Mg = inventory(states)
        ce = np.array([p.exit_conc(u) for p, u in zip(paths, states)])
        out["t"].append(t); out["E"].append(E); out["V"].append(V)
        out["EY"].append(E / Mdry); out["q"].append(np.array(q)); out["c_exit"].append(ce)
        out["M_liq"].append(Ml); out["M_grain"].append(Mg)
        out["newton"].append(newton_its); out["picard"].append(picard_its)

    record(states, q, 0, 0)
    snaps = []
    next_snap = 0.0

    def snapshot():
        snap = {"t": t, "paths": []}
        for p, u in zip(paths, states):
            c, cg = p.split(u)
            snap["paths"].append({"c": c.copy(), "cg": [x.copy() for x in cg], "eps": p.eps(u).copy()})
        snaps.append(snap)

    if cfg.store_fields_every is not None:
        snapshot(); next_snap += cfg.store_fields_every

    if cfg.t_end is not None:
        nsteps = int(np.ceil(cfg.t_end / cfg.dt - 1e-9))
        dt_main = cfg.t_end / nsteps
    else:
        nsteps = cfg.max_steps
        dt_main = cfg.dt

    def take_step(dt, first, force_be=False):
        a = (1.0, -1.0) if force_be else _coeffs(cfg.scheme, first)
        guesses = [s.copy() for s in states]
        q_it = path_flux(guesses) if coupled else q
        tot_newton, pic = 0, 0
        for pic in range(1, 60):
            new = []
            for p, g, hs, qp in zip(paths, guesses, hist_states, q_it):
                if coupled:
                    p.set_flow(qp)
                hist = hs[: len(a) - 1]
                un, its = p.newton(g, hist, a, dt)
                tot_newton += its
                new.append(un)
            if not coupled:
                return new, q_it, a, tot_newton, pic
            q_new = path_flux(new)
            if np.max(np.abs(q_new - q_it) / np.max(q_it)) < 1e-10:
                return new, q_it, a, tot_newton, pic
            q_it = q_new
            guesses = new
        raise RuntimeError("flux fixed-point did not converge")

    step = 0
    finished = False
    pending = []  # backward-Euler sub-steps queued after a failed step
    restart = False
    n_fallback = 0
    while not finished and step < nsteps:
        first = step == 0 or restart
        if pending:
            dt, force = pending.pop(0), True
        else:
            dt, force = dt_main, False
        try:
            new, q_new, a, its, pic = take_step(dt, first, force_be=force)
        except RuntimeError:
            if dt < dt_main / 256:
                raise
            pending = [0.5 * dt, 0.5 * dt] + pending
            n_fallback += 1
            continue
        restart = force
        Qw = float(np.sum(w * q_new))
        if cfg.V_target is not None:
            V_pred = (-sum(ai * vi for ai, vi in zip(a[1:], V_hist[::-1][: len(a) - 1])) + dt * Qw) / a[0]
            if V_pred >= cfg.V_target:
                # final, shortened backward-Euler step that lands on the target volume
                dt = (cfg.V_target - V) / Qw
                for _ in range(8):
                    new, q_new, a, its, pic = take_step(dt, first, force_be=True)
                    Qw = float(np.sum(w * q_new))
                    dt_new = (cfg.V_target - V) / Qw
                    if abs(dt_new - dt) < 1e-12 * dt:
                        break
                    dt = dt_new
                finished = True
                pending = []
        F = sum(p.w * qp * p.exit_conc(u) for p, qp, u in zip(paths, q_new, new))
        prevE = E_hist[::-1][: len(a) - 1]
        prevV = V_hist[::-1][: len(a) - 1]
        E = (-sum(ai * ei for ai, ei in zip(a[1:], prevE)) + dt * F) / a[0]
        V = (-sum(ai * vi for ai, vi in zip(a[1:], prevV)) + dt * Qw) / a[0]
        E_hist.append(E); V_hist.append(V)
        states = new
        q = q_new
        for p, s, hs in zip(paths, states, hist_states):
            hs.insert(0, (s.copy(), p.eps(s)))
            del hs[2:]
        t += dt
        if not pending:
            step += 1
        record(states, q, its, pic)
        if cfg.store_fields_every is not None and t >= next_snap - 1e-9:
            snapshot(); next_snap += cfg.store_fields_every
        if cfg.t_end is not None and step >= nsteps and not pending:
            finished = True

    # ---- post-processing ---------------------------------------------------------
    res = {k: np.array(v) for k, v in out.items()}
    Ml, Mg, Eh = res["M_liq"], res["M_grain"], res["E"]
    res["mass_balance_rel_err"] = float(np.max(np.abs(Ml + Mg + Eh - M0)) / M0)
    res["n_step_fallbacks"] = n_fallback
    res["M0"] = M0
    res["Mdry"] = Mdry
    res["EY_final"] = float(res["EY"][-1])
    res["t_shot"] = float(res["t"][-1])
    V_out = float(res["V"][-1])
    res["V_out"] = V_out
    bev = cfg.rho_w * V_out  # beverage mass per area, Cameron convention (solutes not added)
    res["TDS_final"] = float(E / bev) if bev > 0 else float("nan")
    res["brew_ratio"] = float(bev / Mdry)
    # local extraction (per path, per cell) and uniformity
    loc, wts, per_path = [], [], []
    for p, u in zip(paths, states):
        dry = cfg.rho_dry_bed * p.s  # dry mass per bed volume in this path
        ey = (p.m0 - p.grain_mass_density(u)) / dry
        loc.append(ey); wts.append(np.full(p.Nz, p.w * p.s * p.h))
        per_path.append(float(np.sum(ey) / p.Nz))
    loc = np.concatenate(loc); wts = np.concatenate(wts)
    mean_loc = float(np.sum(loc * wts) / np.sum(wts))
    res["EY_local_mean"] = mean_loc
    res["EY_local_sd"] = float(np.sqrt(np.sum(wts * (loc - mean_loc) ** 2) / np.sum(wts)))
    res["EY_local_min"] = float(loc.min()); res["EY_local_max"] = float(loc.max())
    res["EY_local"] = loc
    res["EY_per_path"] = np.array(per_path)
    res["eps_final"] = [p.eps(u) for p, u in zip(paths, states)]
    res["final_states"] = states
    res["paths"] = paths
    res["snapshots"] = snaps
    # Darcy consistency: pressure drop implied by each path's flux
    dP_paths = np.array([cfg.mu * qp * p.resistance(u) for p, qp, u in zip(paths, q, states)])
    res["dP_paths"] = dP_paths
    res["dP_spread_rel"] = float(np.ptp(dP_paths) / np.mean(dP_paths)) if len(paths) > 1 else 0.0
    return res
