import numpy as np
import pytest

from data_driven_dynamics.economic_policy_control.nk_model import (
    N_K, PI_L, RN, U, Economy, Mandate, NoUniqueSolution, Rule, solve_rule, system,
)
from data_driven_dynamics.economic_policy_control.nk_policy import commitment, discretion, fit_dmdc, lqr_rule

HYBRID = Economy(gamma=0.4, mu=0.5, kappa=0.1, sigma=0.3, rho_u=0.3, rho_r=0.8, sd_u=0.8, sd_r=0.6, sd_m=0.3)
FORWARD = HYBRID.replace(gamma=1.0, mu=1.0)


def test_the_qz_solution_satisfies_the_model_in_expectation():
    rule = Rule.taylor(0.8, 1.5, 0.5)
    sol = solve_rule(HYBRID, rule)
    A0, A1, B1, _ = system(HYBRID)
    k = np.random.default_rng(0).standard_normal(N_K)
    z = np.concatenate([k, sol.obs[:2] @ k])
    k_next = sol.P @ k
    z_next = np.concatenate([k_next, sol.obs[:2] @ k_next])

    residual = A0 @ z_next - (A1 + np.outer(B1, rule.row())) @ z

    assert np.abs(residual).max() < 1e-10


@pytest.mark.parametrize("phi_pi, unique", [(0.9, False), (1.1, True)])
def test_the_taylor_principle_decides_uniqueness_in_the_forward_model(phi_pi, unique):
    if unique:
        solve_rule(FORWARD, Rule(phi_pi, 0.0, 0.0))
    else:
        with pytest.raises(NoUniqueSolution):
            solve_rule(FORWARD, Rule(phi_pi, 0.0, 0.0))


def test_discretion_in_the_forward_model_equals_the_closed_form():
    lam = 0.25
    sol = discretion(FORWARD, Mandate(lam_x=lam, nu=0.0))
    expected_pi = lam / (FORWARD.kappa**2 + lam * (1 - FORWARD.rho_u))

    assert sol.obs[0, U] == pytest.approx(expected_pi, rel=1e-8)
    assert sol.obs[1, U] == pytest.approx(-FORWARD.kappa / lam * expected_pi, rel=1e-8)
    assert abs(sol.obs[0, RN]) < 1e-10  # the rate fully offsets a natural-rate shock


def test_commitment_in_the_forward_model_satisfies_the_targeting_rule():
    # With E pi weighted by gamma and the loss discounted by beta: pi[t] + (lam/kappa)(x[t] - (gamma/beta) x[t-1]) = 0.
    # With gamma = beta, this is the rule of Gali (2015), Chapter 5.
    m = Mandate(lam_x=0.25, nu=0.0)
    sol = commitment(FORWARD, m)
    path = sol.simulate(200, np.random.default_rng(1))
    pi, x, x_lag = path[1:, 0], path[1:, 1], path[:-1, 1]

    np.testing.assert_allclose(pi + m.lam_x / FORWARD.kappa * (x - FORWARD.gamma / m.beta * x_lag), 0.0, atol=1e-8)


def test_commitment_has_a_lower_loss_than_discretion():
    m = Mandate(lam_x=0.25)
    assert commitment(HYBRID, m).loss(m) < discretion(HYBRID, m).loss(m)


def test_fit_dmdc_recovers_a_known_linear_system():
    rng = np.random.default_rng(2)
    A = np.array([[0.9, 0.1, 0.05], [-0.1, 0.8, -0.2]])
    b = np.array([0.1, -0.3])
    i = rng.standard_normal(5000)
    pi_x = np.zeros((5000, 2))
    for t in range(1, 4999):
        z = np.array([*pi_x[t], i[t - 1]])
        pi_x[t + 1] = A @ z + b * i[t] + 0.01 * rng.standard_normal(2)

    A_fit, B_fit = fit_dmdc(np.column_stack([pi_x, i]))

    np.testing.assert_allclose(A_fit[:2], A, atol=0.01)
    np.testing.assert_allclose(B_fit[:2, 0], b, atol=0.01)
    np.testing.assert_allclose(A_fit[2], 0.0)
    assert B_fit[2, 0] == 1.0
    assert np.isfinite(lqr_rule(A_fit, B_fit, Mandate(lam_x=0.25)).f_pi)


def test_the_qp_path_without_the_bound_equals_the_commitment_solution():
    from data_driven_dynamics.economic_policy_control.zlb import commitment_path

    m = Mandate(lam_x=0.25)
    path = commitment_path(HYBRID, m, u0=0.0, rn0=-2.0, lower=None)
    s0 = np.zeros(N_K + 2)
    s0[RN] = -2.0
    expected = commitment(HYBRID, m).impulse(s0, 40)

    np.testing.assert_allclose(path[:40], expected, atol=1e-5)


def test_the_qp_path_respects_the_bound_and_keeps_the_rate_there_longer():
    from data_driven_dynamics.economic_policy_control.zlb import commitment_path

    m = Mandate(lam_x=0.25)
    free = commitment_path(HYBRID, m, 0.0, -6.0, lower=None)
    bound = commitment_path(HYBRID, m, 0.0, -6.0, lower=-3.0)

    assert bound[:, 2].min() >= -3.0 - 1e-6
    assert free[:, 2].min() < -3.0
    assert np.sum(bound[:, 2] < -3.0 + 1e-4) > np.sum(free[:, 2] < -3.0)


def test_global_discretion_without_the_bound_equals_the_closed_form():
    from data_driven_dynamics.economic_policy_control.global_solution import discretion_zlb

    lam = 0.25
    pol = discretion_zlb(FORWARD, lam, lower=-1e6, n_grid=11)
    u = pol.nodes[:, 1]
    expected = lam / (FORWARD.kappa**2 + lam * (1 - FORWARD.rho_u)) * u

    np.testing.assert_allclose(pol.values[..., 0].ravel(), expected, atol=1e-8)


def test_global_rule_solution_without_the_bound_equals_the_linear_solution():
    from data_driven_dynamics.economic_policy_control.global_solution import rule_zlb
    from data_driven_dynamics.economic_policy_control.nk_model import I_L, PI_L, X_L

    rule = Rule.taylor(0.8, 1.5, 0.5)
    pol = rule_zlb(HYBRID, rule, lower=-1e6, n_grid=4)
    lin = solve_rule(HYBRID.replace(sd_m=0.0), rule)
    k = np.zeros((len(pol.nodes), N_K))
    k[:, [PI_L, X_L, I_L, RN, U]] = pol.nodes

    np.testing.assert_allclose(pol.values.reshape(-1, 3), k @ lin.obs.T, atol=1e-6)


def test_the_neural_solver_without_the_bound_learns_the_linear_rule_solution():
    from data_driven_dynamics.economic_policy_control.global_solution import state_box
    from data_driven_dynamics.economic_policy_control.neural_solver import Problem, evaluate, train
    from data_driven_dynamics.economic_policy_control.nk_model import I_L, PI_L, X_L

    rule = Rule.taylor(0.8, 1.5, 0.5)
    lo, hi = state_box(HYBRID, rule, 2.0)
    net, _ = train(Problem(HYBRID, -1e6, lo, hi, rule=rule), iterations=4000, batch=256, lr=1e-2, n_quad=3, device="cpu")
    states = np.random.default_rng(3).uniform(lo, hi, (500, 5))
    k = np.zeros((500, N_K))
    k[:, [PI_L, X_L, I_L, RN, U]] = states
    expected = k @ solve_rule(HYBRID.replace(sd_m=0.0), rule).obs[:2].T

    err = np.abs(evaluate(net, states) - expected)
    scale = np.abs(expected).max()
    assert np.median(err) < 0.01 * scale
    assert err.max() < 0.05 * scale  # the largest errors are at the corners of the box


def test_maximum_likelihood_recovers_known_parameters():
    from data_driven_dynamics.economic_policy_control import nk_estimation as ne

    truth = {"gamma": 0.5, "mu": 0.6, "kappa": 0.1, "sigma": 0.2, "rho_u": 0.3, "rho_r": 0.8, "rho_i": 0.7,
             "phi_pi": 1.5, "phi_x": 0.5, "sd_u": 0.8, "sd_r": 0.6, "sd_m": 0.3}
    data = solve_rule(*ne.build(truth)).simulate(500, np.random.default_rng(4))
    start = {k: v * 1.2 if k not in ne.UNIT else v * 0.9 for k, v in truth.items()}

    est = ne.estimate(data, [start])

    assert est.loglik >= ne.loglik(truth, data) - 1e-6  # the optimizer reaches at least the likelihood of the truth
    for name in ("gamma", "mu", "rho_i", "phi_pi"):
        assert est.values[name] == pytest.approx(truth[name], rel=0.25), name
    assert est.values["kappa"] == pytest.approx(truth["kappa"], rel=0.5)  # the largest sampling error at 500 quarters


def test_neural_time_iteration_without_the_bound_learns_the_linear_rule_solution():
    from data_driven_dynamics.economic_policy_control.global_solution import state_box
    from data_driven_dynamics.economic_policy_control.neural_solver import Problem, evaluate, train_time_iteration
    from data_driven_dynamics.economic_policy_control.nk_model import I_L, PI_L, X_L

    rule = Rule.taylor(0.8, 1.5, 0.5)
    lo, hi = state_box(HYBRID, rule, 2.0)
    net, changes = train_time_iteration(Problem(HYBRID, -1e6, lo, hi, rule=rule), outer=300, inner=5, batch=256,
                                        lr=3e-3, n_quad=3, device="cpu")
    states = np.random.default_rng(3).uniform(lo, hi, (500, 5))
    k = np.zeros((500, N_K))
    k[:, [PI_L, X_L, I_L, RN, U]] = states
    expected = k @ solve_rule(HYBRID.replace(sd_m=0.0), rule).obs[:2].T
    err = np.abs(evaluate(net, states) - expected)

    assert changes[-1] < changes[0]
    assert np.median(err) < 0.02 * np.abs(expected).max()
