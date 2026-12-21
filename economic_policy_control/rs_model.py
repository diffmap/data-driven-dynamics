"""The Rudebusch and Svensson (1999) model of US inflation and output, as a linear control system.

    pi[t+1] = a1 pi[t] + a2 pi[t-1] + a3 pi[t-2] + a4 pi[t-3] + a_y y[t] + eps[t+1]
    y[t+1]  = b1 y[t] + b2 y[t-1] - b_r (ibar[t] - pibar[t]) + eta[t+1]

pi is quarterly inflation (annual rate), y is the output gap (%), i is the federal funds rate (%), and the bars are
4-quarter averages. All variables are deviations from their means. The state (their equation 6) is

    X[t] = [pi[t], pi[t-1], pi[t-2], pi[t-3], y[t], y[t-1], i[t-1], i[t-2], i[t-3]]

and the policy rate i[t] is the control input. The period loss is pibar^2 + lam y^2 + nu (i[t] - i[t-1])^2, and the
central bank minimizes its unconditional mean (the discount factor tends to 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

N_STATE = 9
PI, Y, I_LAG = 0, 4, 6  # state index of pi[t], y[t], i[t-1]


@dataclass(frozen=True)
class RSParams:
    alpha_pi: tuple[float, float, float, float]
    alpha_y: float
    beta_y: tuple[float, float]
    beta_r: float
    sigma_pi: float
    sigma_y: float


# Rudebusch and Svensson (1999), p. 208: OLS on 1961:1 to 1996:2, inflation lags restricted to sum to 1.
PUBLISHED = RSParams(alpha_pi=(0.70, -0.10, 0.28, 0.12), alpha_y=0.14, beta_y=(1.16, -0.25), beta_r=0.10,
                     sigma_pi=1.009, sigma_y=0.819)


@dataclass(frozen=True)
class Weights:
    lam: float = 1.0
    nu: float = 0.5

    @property
    def K(self) -> np.ndarray:
        return np.diag([1.0, self.lam, self.nu])


@dataclass(frozen=True)
class Plant:
    """X[t+1] = A X[t] + B i[t] + v[t+1], with Cov(v) = shock_cov."""

    A: np.ndarray
    B: np.ndarray
    shock_cov: np.ndarray


def plant(p: RSParams) -> Plant:
    A, B = state_space(p)
    return Plant(A, B, shock_covariance(p))


def state_space(p: RSParams) -> tuple[np.ndarray, np.ndarray]:
    """A (9 x 9) and B (9,) of X[t+1] = A X[t] + B i[t] + v[t+1]."""
    A = np.zeros((N_STATE, N_STATE))
    B = np.zeros(N_STATE)
    A[0, 0:4] = p.alpha_pi
    A[0, Y] = p.alpha_y
    A[1, 0] = A[2, 1] = A[3, 2] = 1.0
    A[4, 0:4] = p.beta_r / 4
    A[4, Y], A[4, Y + 1] = p.beta_y
    A[4, 6:9] = -p.beta_r / 4
    B[4] = -p.beta_r / 4
    A[5, Y] = 1.0
    B[6] = 1.0
    A[7, 6] = A[8, 7] = 1.0
    return A, B


def shock_covariance(p: RSParams) -> np.ndarray:
    S = np.zeros((N_STATE, N_STATE))
    S[0, 0], S[4, 4] = p.sigma_pi**2, p.sigma_y**2
    return S


def goal_matrices() -> tuple[np.ndarray, np.ndarray]:
    """Y[t] = Cx X[t] + Ci i[t] with Y = [pibar, y, i - i_lag]."""
    Cx = np.zeros((3, N_STATE))
    Cx[0, 0:4] = 0.25
    Cx[1, Y] = 1.0
    Cx[2, I_LAG] = -1.0
    return Cx, np.array([0.0, 0.0, 1.0])


def lqr_cost_matrices(w: Weights) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Q, R, N of the period loss X'QX + 2 X'N i + i'R i, from Y'KY with Y = Cx X + Ci i."""
    Cx, Ci = goal_matrices()
    K = w.K
    return Cx.T @ K @ Cx, np.array([[Ci @ K @ Ci]]), (Cx.T @ K @ Ci)[:, None]


def optimal_rule(pl: Plant, w: Weights) -> np.ndarray:
    """The row vector f of the optimal rule i = f X (LQR with the cross term from the goal matrices)."""
    A, B = pl.A, pl.B
    Q, R, N = lqr_cost_matrices(w)
    Bm = B[:, None]
    P = solve_discrete_are(A, Bm, Q, R, s=N)
    F = np.linalg.solve(R + Bm.T @ P @ Bm, Bm.T @ P @ A + N.T)
    return -F[0]


def taylor_rule(g_pi: float, g_y: float) -> np.ndarray:
    """i = g_pi pibar + g_y y as a row vector f. The classic Taylor (1993) rule is g_pi = 1.5, g_y = 0.5."""
    Cx, _ = goal_matrices()
    return g_pi * Cx[0] + g_y * Cx[1]


@dataclass(frozen=True)
class Performance:
    std_pibar: float
    std_y: float
    std_di: float
    loss: float


def evaluate_rule(f: np.ndarray, pl: Plant, w: Weights) -> Performance:
    """Unconditional standard deviations and loss of the rule i = f X on the plant (inf if unstable)."""
    M = pl.A + np.outer(pl.B, f)
    if np.abs(np.linalg.eigvals(M)).max() >= 1.0:
        return Performance(np.inf, np.inf, np.inf, np.inf)
    Sx = solve_discrete_lyapunov(M, pl.shock_cov)
    Cx, Ci = goal_matrices()
    C = Cx + np.outer(Ci, f)
    Sy = C @ Sx @ C.T
    std = np.sqrt(np.diag(Sy))
    return Performance(std[0], std[1], std[2], float(np.trace(w.K @ Sy)))


def simulate(pl: Plant, policy, x0: np.ndarray, shocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Simulate len(shocks) quarters. `policy(t, X)` returns i[t]. shocks[t] is the vector v[t+1]."""
    X = np.zeros((len(shocks) + 1, N_STATE))
    X[0] = x0
    rate = np.zeros(len(shocks))
    for t in range(len(shocks)):
        rate[t] = policy(t, X[t])
        X[t + 1] = pl.A @ X[t] + pl.B * rate[t] + shocks[t]
    return X, rate
