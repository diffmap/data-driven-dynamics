import numpy as np
import pysindy as ps
import pytest
from scipy.integrate import solve_ivp

from data_driven_dynamics.shared.silverbox import Record, rmse_mv
from data_driven_dynamics.sindy.sindy import (
    MAP_TERMS, SINDyODE, derivatives, duffing_parameters, fit_map, fit_ode, map_library, ode_library, simulate_ode,
    stlsq,
)

K, D, K3, B = 4.0e4, 20.0, 3.0e5, 4.0e4  # x'' = -K x - D x' - K3 x^3 + B u


def _duffing_record(n: int = 6000, dt: float = 1e-3) -> Record:
    rng = np.random.default_rng(3)
    t = np.arange(n) * dt
    freqs = rng.uniform(5, 60, size=12)
    phases = rng.uniform(0, 2 * np.pi, size=12)
    u_of = lambda s: 0.05 * np.sum(np.sin(2 * np.pi * freqs * s + phases)) / 3
    sol = solve_ivp(lambda s, q: [q[1], -K * q[0] - D * q[1] - K3 * q[0] ** 3 + B * u_of(s)],
                    (0, t[-1]), [0.0, 0.0], t_eval=t, rtol=1e-10, atol=1e-12, max_step=dt / 4)
    return Record("duffing", np.array([u_of(s) for s in t]), sol.y[0], dt)


def test_stlsq_drops_a_zero_term_and_recovers_the_others():
    rng = np.random.default_rng(0)
    theta = rng.normal(size=(500, 4))
    target = theta @ np.array([2.0, 0.0, -1.0, 0.5])

    xi = stlsq(theta, target, threshold=0.1)

    np.testing.assert_allclose(xi, [2.0, 0.0, -1.0, 0.5], atol=1e-10)


def test_stlsq_matches_pysindy_on_unit_variance_columns():
    rng = np.random.default_rng(1)
    theta = rng.normal(size=(800, 6))
    theta /= theta.std(axis=0)
    target = theta @ np.array([1.5, 0.0, 0.0, -0.8, 0.02, 0.0]) + 0.01 * rng.normal(size=800)

    ours = stlsq(theta, target, threshold=0.1)
    ref = ps.STLSQ(threshold=0.1, alpha=0.0).fit(theta, target.reshape(-1, 1)).coef_.ravel()

    np.testing.assert_allclose(ours, ref, atol=1e-6)


def test_five_point_stencil_is_exact_for_a_quartic():
    dt = 0.1
    t = np.arange(20) * dt
    sl, v, a = derivatives(t**4, dt, stencil=5)

    np.testing.assert_allclose(v, 4 * t[sl] ** 3, atol=1e-9)
    np.testing.assert_allclose(a, 12 * t[sl] ** 2, atol=1e-9)


def test_continuous_sindy_recovers_the_duffing_equation_from_simulated_data():
    rec = _duffing_record()

    model = fit_ode(rec, threshold=50.0)

    assert set(model.terms()) == {"x", "v", "u", "x^3"}
    params = duffing_parameters(model)
    assert params["natural frequency (Hz)"] == pytest.approx(np.sqrt(K) / (2 * np.pi), rel=0.01)
    assert params["damping ratio"] == pytest.approx(D / (2 * np.sqrt(K)), rel=0.05)
    assert params["k3 / k (1/V^2)"] == pytest.approx(K3 / K, rel=0.05)


def test_simulate_ode_with_the_true_coefficients_follows_the_data():
    rec = _duffing_record()
    coef = np.zeros(len(ode_library(np.zeros(1), np.zeros(1), np.zeros(1))[0]))
    coef[[1, 2, 3, 7]] = [-K, -D, B, -K3]

    y_sim = simulate_ode(SINDyODE(coef), rec)

    assert rmse_mv(rec.y, y_sim) < 0.05 * 1e3 * rec.y.std()


def test_map_library_has_the_constant_lags_squares_and_cubes():
    z = np.arange(1.0, 21.0)

    row = map_library(z)

    assert len(row) == len(MAP_TERMS) == 41
    assert row[0] == 1.0 and row[1] == 1.0 and row[11] == 11.0
    assert row[21] == 1.0 and row[22] == 4.0 and row[31] == 1.0 and row[32] == 8.0


def test_sindy_map_threshold_picks_the_sparse_recursion_among_collinear_lag_terms():
    rng = np.random.default_rng(2)
    u = rng.normal(size=3000)
    y = np.zeros(3000)
    for k in range(1, 2999):
        y[k + 1] = 0.6 * y[k] - 0.3 * y[k - 1] + 0.2 * u[k] + 0.05 * y[k] ** 3

    model = fit_map(Record("toy", u, y, 1.0), threshold=1e-3)

    assert model.terms() == pytest.approx({"y[k]": 0.6, "y[k-1]": -0.3, "u[k]": 0.2, "y[k]^3": 0.05}, abs=1e-8)
