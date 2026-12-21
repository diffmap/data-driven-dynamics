"""Model predictive control (MPC) of the policy rate with the zero lower bound.

All variables are deviations from their means, so the bound i_level >= 0 is i >= -i_neutral, where i_neutral is the
neutral nominal rate. At each quarter, MPC solves a quadratic program over `horizon` quarters with the model, the bound,
and the LQR value function as the terminal cost. It applies the first rate and solves again the next quarter.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
from scipy.linalg import solve_discrete_are

from data_driven_dynamics.economic_policy_control.rs_model import N_STATE, Plant, Weights, goal_matrices, lqr_cost_matrices


class MPC:
    def __init__(self, pl: Plant, w: Weights, horizon: int, lower: float):
        Q, R, N = lqr_cost_matrices(w)
        P = solve_discrete_are(pl.A, pl.B[:, None], Q, R, s=N)
        Cx, Ci = goal_matrices()
        K_half = np.sqrt(w.K)
        self.x0 = cp.Parameter(N_STATE)
        X = cp.Variable((horizon + 1, N_STATE))
        rate = cp.Variable(horizon)
        cost = 0
        cons = [X[0] == self.x0, rate >= lower]
        for t in range(horizon):
            cost += cp.sum_squares(K_half @ (Cx @ X[t] + Ci * rate[t]))
            cons.append(X[t + 1] == pl.A @ X[t] + pl.B * rate[t])
        P_half = np.linalg.cholesky(P + 1e-12 * np.eye(N_STATE)).T
        cost += cp.sum_squares(P_half @ X[horizon])
        self.rate = rate
        self.problem = cp.Problem(cp.Minimize(cost), cons)

    def __call__(self, x: np.ndarray) -> float:
        self.x0.value = x
        self.problem.solve(solver=cp.CLARABEL)
        return float(self.rate.value[0])


def scenario_loss(X: np.ndarray, rate: np.ndarray, w: Weights) -> float:
    Cx, Ci = goal_matrices()
    goals = X[:-1] @ Cx.T + np.outer(rate, Ci)
    return float(np.einsum("ti,ij,tj->", goals, w.K, goals))
