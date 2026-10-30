import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from espresso_model import cases, data, simulate  # noqa: E402
from espresso_model.bed import liquid_operator  # noqa: E402
from espresso_model.flow import darcy_flux_series, pressure_profile_series, split_paths  # noqa: E402
from espresso_model.grain import SphereFV, crank_sphere_finite_bath, crank_sphere_infinite_bath  # noqa: E402
from espresso_model.properties import kozeny_carman, kc_porosity_for_permeability, water_viscosity  # noqa: E402
from espresso_model.studies import bypass_paths, lognormal_paths, pressure_shot, two_path  # noqa: E402
from espresso_model.verification import finite_bath_case, sphere_dirichlet_release  # noqa: E402


# ---------------- grain scale ----------------------------------------------------------

def test_sphere_volumes_sum_to_sphere():
    fv = SphereFV(3e-4, 17)
    assert np.isclose(fv.V.sum(), fv.V_total, rtol=1e-14)


def test_sphere_operator_conserves_mass():
    fv = SphereFV(1.0, 12)
    K = fv.operator(2.0).toarray()
    # sum_k V_k (K c)_k = 0 for any c (no surface flux in the operator)
    c = np.random.default_rng(0).random(13)
    assert abs(fv.V @ (K @ c)) < 1e-12


def test_crank_infinite_bath_second_order():
    taus = [0.05, 0.1, 0.3]
    e = []
    for N in [16, 32]:
        num, ex = sphere_dirichlet_release(N, taus, dt=2e-5)
        e.append(np.max(np.abs(num - ex)))
    assert e[1] < 2e-3
    assert np.log2(e[0] / e[1]) > 1.8


def test_crank_series_limits():
    assert crank_sphere_infinite_bath([50.0], 1.0, 1.0)[0] == pytest.approx(1.0, abs=1e-12)
    assert crank_sphere_finite_bath([1e3], 1.0, 1.0, 0.5)[0] == pytest.approx(1.0, abs=1e-10)


def test_finite_bath_full_solver():
    a, D = 100e-6, 6.25e-10
    r = finite_bath_case(16, dt=0.01, t_end=8.0, alpha=0.209, a=a, Ds=D)
    idx = [int(np.argmin(np.abs(r["t"] - tau * a**2 / D))) for tau in (0.1, 0.3)]
    assert np.max(np.abs(r["numeric"][idx] - r["exact"][idx])) < 1e-3
    assert r["mass_balance_rel_err"] < 1e-12


# ---------------- bed scale and coupling ------------------------------------------------

def test_liquid_operator_telescopes_to_outflow():
    Nz, h, q, D = 20, 1e-3, 5e-4, 1e-7
    Lq, w = liquid_operator(Nz, h, q, D)
    c = np.random.default_rng(1).random(Nz)
    # integral of divergence = inflow (0) - outflow
    assert np.isclose(h * np.sum(Lq @ c), -q * (w @ c), rtol=1e-12)


def test_liquid_operator_exact_for_linear_profile():
    # with negligible dispersion a profile c = s z has exit value s L and zero inlet flux
    Nz, L, q = 10, 1.0, 1.0
    h = L / Nz
    Lq, w = liquid_operator(Nz, h, q, 0.0)
    z = (np.arange(Nz) + 0.5) * h
    assert np.isclose(w @ (2.0 * z), 2.0 * L)


@pytest.mark.parametrize("gs", [1.1, 2.3])
def test_global_mass_balance_homogeneous(gs):
    r = simulate(cases.cameron_case(gs, Nz=20, Nr=8, dt=0.2))
    assert r["mass_balance_rel_err"] < 1e-11
    assert 0 < r["EY_final"] < 0.36


def test_mass_balance_two_path_feedback_and_pressure_consistency():
    b = cases.consistent_case(1.3, 6e-10, ey_max=0.36, Nz=16, Nr=8, dt=0.2)
    c = two_path(pressure_shot(b, 6e5, 3.5e-15), 0.02, theta=2.0)
    r = simulate(c)
    assert r["mass_balance_rel_err"] < 1e-11
    assert np.max(np.abs(r["dP_paths"] - 6e5)) / 6e5 < 1e-9  # both paths see the pump pressure
    assert abs(r["V_out"] - c.V_target) / c.V_target < 1e-9  # shot stops at the beverage mass
    q = np.asarray(r["q"])
    assert q[-1].sum() > q[0].sum()  # dissolution opens the bed: flow accelerates


def test_flux_mode_water_balance_lognormal():
    c = lognormal_paths(cases.consistent_case(1.7, 6e-10, ey_max=0.36, Nz=16, Nr=8, dt=0.2), 0.5, 5)
    r = simulate(c)
    q = np.asarray(r["q"])
    assert np.allclose(q @ np.asarray(c.path_weights), c.q_total, rtol=1e-12)
    assert r["mass_balance_rel_err"] < 1e-11


def test_bypass_limit_dry_region_contributes_nothing():
    base = cases.consistent_case(1.5, 6e-10, ey_max=0.36, Nz=16, Nr=8, dt=0.2)
    r = simulate(bypass_paths(base, 0.3))
    q = np.asarray(r["q"])[-1]
    ce = np.asarray(r["c_exit"])[-1]
    # the no-flow region only leaches into its own stagnant pore water; nothing reaches the cup
    assert q[1] * ce[1] < 1e-6 * q[0] * ce[0]
    assert r["EY_per_path"][1] < r["EY_per_path"][0]
    assert np.isclose(0.7 * q[0] + 0.3 * q[1], base.q_total, rtol=1e-12)


def test_ey_tds_brew_ratio_identity():
    c = cases.consistent_case(1.9, 6e-10, ey_max=0.36, Nz=16, Nr=8, dt=0.2)
    r = simulate(c)
    assert np.isclose(r["EY_final"], r["TDS_final"] * r["brew_ratio"], rtol=1e-12)
    assert r["brew_ratio"] == pytest.approx(2.0, rel=2e-3)


def test_time_step_convergence_is_second_order():
    e = [simulate(cases.consistent_case(1.7, 6e-10, ey_max=0.36, Nz=12, Nr=6, dt=d))["EY_final"] for d in (0.4, 0.2, 0.1)]
    p = np.log2(abs(e[0] - e[1]) / abs(e[1] - e[2]))
    assert 1.7 < p < 2.3


# ---------------- flow --------------------------------------------------------------------

def test_darcy_series_and_parallel():
    k = np.array([4e-15, 1e-15, 4e-15])
    q = darcy_flux_series(6e5, 3e-4, k, 1e-3)
    assert np.isclose(q, 6e5 / (3e-4 * (1e-3 / 4e-15 * 2 + 1e-3 / 1e-15)))
    p = pressure_profile_series(6e5, k, 1e-3)
    assert p[0] == 6e5 and abs(p[-1]) < 1e-6
    assert np.allclose(-k / 3e-4 * np.diff(p) / 1e-3, q)
    qf = split_paths([0.5, 0.5], [1.0, 2.0], "flux", 1.0, 1.0)
    assert np.isclose(0.5 * qf.sum(), 1.0) and np.isclose(qf[0] / qf[1], 2.0)


def test_kozeny_carman_inverse():
    k = kozeny_carman(0.2, 5e4)
    assert kc_porosity_for_permeability(k, 5e4) == pytest.approx(0.2, rel=1e-9)


def test_viscosity_matches_kestin_value_at_90C():
    assert water_viscosity(90.0) == pytest.approx(data.load_tables()["table_S1"]["mu_90C_Pa_s"], rel=0.02)


# ---------------- data ----------------------------------------------------------------------

def test_digitised_shot_times_match_table_S3():
    f4 = data.cameron_fig4()
    st = data.shot_table()
    assert np.max(np.abs(f4["t_shot_s"] - st["t_shot_s"])) < 2 * f4["px_resolution_t_s"]


def test_darcy_flux_table_consistent_with_eq26():
    st = data.shot_table()
    q = 0.040 / (np.pi * cases.R0**2 * 997.0 * st["t_shot_s"])
    assert np.max(np.abs(q - st["q_m_s"]) / st["q_m_s"]) < 2e-3


def test_fig5_reproduces_quoted_deficits():
    f5 = data.cameron_fig5()
    h, e = f5["EY_model_homogeneous_percent"][:3], f5["EY_exp_percent"][:3]
    assert np.allclose((h - e) / h * 100, [13.1, 6.1, 2.6], atol=0.15)
