"""Policy with a noisy output gap: the steady-state Kalman filter and certainty-equivalent LQG.

The central bank observes inflation and its own rate exactly, but it observes the output gap with noise:
z[t] = [pi[t], y[t] + w[t], i[t-1]] with w ~ N(0, sigma_m^2). The Kalman filter estimates the state, and the optimal rule
acts on the estimate (separation principle).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are

from data_driven_dynamics.economic_policy_control.rs_model import I_LAG, N_STATE, PI, Y, Plant, Weights, goal_matrices

H = np.zeros((3, N_STATE))
H[0, PI], H[1, Y], H[2, I_LAG] = 1.0, 1.0, 1.0
EXACT = 1e-9  # variance given to the exactly observed channels, so the filter equations stay regular


def kalman_gain(pl: Plant, sigma_m: float) -> np.ndarray:
    """Steady-state gain L of the filter x_hat[t] = x_pred[t] + L (z[t] - H x_pred[t])."""
    R = np.diag([EXACT, max(sigma_m**2, EXACT), EXACT])
    Q = pl.shock_cov + EXACT * np.eye(N_STATE)
    P = solve_discrete_are(pl.A.T, H.T, Q, R)  # covariance of the prediction error
    return P @ H.T @ np.linalg.inv(H @ P @ H.T + R)


def simulate_loss(pl: Plant, f: np.ndarray, w: Weights, sigma_m: float, policy: str, quarters: int,
                  rng: np.random.Generator) -> float:
    """Mean period loss of a long simulation. `policy` is 'true state', 'noisy gap', or 'kalman'."""
    Cx, Ci = goal_matrices()
    L = kalman_gain(pl, sigma_m) if policy == "kalman" else None
    chol = np.linalg.cholesky(pl.shock_cov[np.ix_([PI, Y], [PI, Y])])
    x = np.zeros(N_STATE)
    x_pred = np.zeros(N_STATE)
    total = 0.0
    for _ in range(quarters):
        z = H @ x + np.array([0.0, sigma_m * rng.standard_normal(), 0.0])
        if policy == "true state":
            x_used = x
        elif policy == "noisy gap":
            x_used = x.copy()
            x_used[Y] = z[1]
        else:
            x_used = x_pred + L @ (z - H @ x_pred)
        rate = float(f @ x_used)
        goals = Cx @ x + Ci * rate
        total += goals @ w.K @ goals
        x_pred = pl.A @ x_used + pl.B * rate
        shock = np.zeros(N_STATE)
        shock[[PI, Y]] = chol @ rng.standard_normal(2)
        x = pl.A @ x + pl.B * rate + shock
    return total / quarters
