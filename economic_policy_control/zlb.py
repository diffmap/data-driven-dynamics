"""Optimal commitment with the zero lower bound under perfect foresight, as one quadratic program.

After a shock at t = 0, the shocks decay at their AR(1) rates and no new shocks come. Expectations equal the path
(perfect foresight), so the model equations are linear constraints on the path of pi, x, and i. The central bank chooses
the full path once (commitment) subject to i[t] >= lower. Without the bound, the path equals the commitment solution of
`nk_policy.commitment`. With the bound, the path shows forward guidance: the rate stays at the bound after the shock
has passed, because the promise of a later boom raises expected inflation during the slump.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np

from data_driven_dynamics.economic_policy_control.nk_model import Economy, Mandate


def commitment_path(e: Economy, m: Mandate, u0: float, rn0: float, lower: float | None, quarters: int = 200,
                    lags: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    """Rows [pi, x, i] for t = 0..quarters-1. `lags` = (pi[-1], x[-1], i[-1]). pi and x are 0 after the horizon."""
    T = quarters
    pi, x, i = cp.Variable(T + 1), cp.Variable(T + 1), cp.Variable(T)
    t = np.arange(T)
    u, rn = u0 * e.rho_u**t, rn0 * e.rho_r**t
    pi_lag = cp.hstack([lags[0], pi[: T - 1]])
    x_lag = cp.hstack([lags[1], x[: T - 1]])
    i_lag = cp.hstack([lags[2], i[: T - 1]])
    cons = [
        pi[:T] == e.gamma * pi[1:] + (1 - e.gamma) * pi_lag + e.kappa * x[:T] + u,
        x[:T] == e.mu * x[1:] + (1 - e.mu) * x_lag - e.sigma * (i - pi[1:] - rn),
        pi[T] == 0, x[T] == 0,
    ]
    if lower is not None:
        cons.append(i >= lower)
    disc = m.beta**t
    cost = disc @ (cp.square(pi[:T]) + m.lam_x * cp.square(x[:T]) + m.nu * cp.square(i - i_lag))
    cp.Problem(cp.Minimize(cost), cons).solve(solver=cp.CLARABEL)
    return np.column_stack([pi.value[:T], x.value[:T], i.value])
