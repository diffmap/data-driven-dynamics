import control as ct
import numpy as np
import pytest

from data_driven_dynamics.economic_policy_control import estimation as est
from data_driven_dynamics.economic_policy_control.lqg import H, kalman_gain
from data_driven_dynamics.economic_policy_control.mpc import MPC
from data_driven_dynamics.economic_policy_control.rs_model import (
    PUBLISHED, Weights, evaluate_rule, lqr_cost_matrices, optimal_rule, plant, simulate, taylor_rule,
)


def test_optimal_rule_reproduces_table_5_3_of_rudebusch_and_svensson_within_1_percent():
    pl = plant(PUBLISHED)
    w = Weights(lam=1.0, nu=0.5)

    perf = evaluate_rule(optimal_rule(pl, w), pl, w)

    # Table 5.3, "Optimal": Std[pibar] 2.15, Std[y] 2.24, Std[i - i_lag] 1.68, loss 11.08.
    # The published coefficients are rounded to 2 decimals.
    assert perf.loss == pytest.approx(11.08, rel=0.01)
    assert (perf.std_pibar, perf.std_y, perf.std_di) == pytest.approx((2.15, 2.24, 1.68), rel=0.02)


def test_optimal_rule_has_a_lower_loss_than_any_taylor_rule():
    pl = plant(PUBLISHED)
    w = Weights()
    best = evaluate_rule(optimal_rule(pl, w), pl, w).loss

    for g_pi, g_y in [(1.5, 0.5), (2.72, 1.57), (3.0, 1.0)]:
        assert evaluate_rule(taylor_rule(g_pi, g_y), pl, w).loss > best


def test_lqr_gain_matches_python_control():
    pl = plant(PUBLISHED)
    w = Weights()
    Q, R, N = lqr_cost_matrices(w)

    K, _, _ = ct.dlqr(pl.A, pl.B[:, None], Q, R, N)

    np.testing.assert_allclose(optimal_rule(pl, w), -K[0], atol=1e-8)


def test_kalman_gain_matches_python_control():
    pl = plant(PUBLISHED)
    sigma_m = 1.0
    R = np.diag([1e-9, sigma_m**2, 1e-9])
    Q = pl.shock_cov + 1e-9 * np.eye(9)

    L_ct, _, _ = ct.dlqe(pl.A, np.eye(9), H, Q, R)

    # python-control returns the gain of the one-step predictor, which is A times the gain of the update step.
    np.testing.assert_allclose(pl.A @ kalman_gain(pl, sigma_m), L_ct, atol=1e-6)


def test_mpc_without_a_binding_bound_equals_the_lqr_rule():
    pl = plant(PUBLISHED)
    w = Weights()
    x = np.zeros(9)
    x[4] = -1.0

    rate = MPC(pl, w, horizon=8, lower=-100.0)(x)

    assert rate == pytest.approx(float(optimal_rule(pl, w) @ x), abs=1e-5)


def test_mpc_respects_the_lower_bound():
    pl = plant(PUBLISHED)
    x = np.zeros(9)
    x[4] = -6.0
    mpc = MPC(pl, Weights(), horizon=12, lower=-2.5)

    _, rate = simulate(pl, lambda t, X: mpc(X), x, np.zeros((10, 9)))

    assert rate.min() >= -2.5 - 1e-6


def test_structured_ols_recovers_the_published_coefficients_from_a_long_simulated_sample():
    rng = np.random.default_rng(0)
    rule = optimal_rule(plant(PUBLISHED), Weights())
    data = est.simulate_data(PUBLISHED, rule, quarters=20000, rng=rng)

    p, _ = est.fit_structured(data)

    assert p.alpha_pi == pytest.approx(PUBLISHED.alpha_pi, abs=0.03)
    assert (p.alpha_y, p.beta_r) == pytest.approx((PUBLISHED.alpha_y, PUBLISHED.beta_r), abs=0.02)
    assert p.beta_y == pytest.approx(PUBLISHED.beta_y, abs=0.02)
