"""The hybrid New Keynesian model: equations, the QZ solution, and the loss of a closed loop.

Quarterly model in deviations from the means. pi is annualized inflation, x is the output gap, i is the policy rate:

    pi[t] = beta_pc gamma E pi[t+1] + (1 - gamma) pi[t-1] + kappa x[t] + u[t]
    x[t]  = mu E x[t+1] + (1 - mu) x[t-1] - sigma (i[t] - E pi[t+1] - rn[t])

u (cost push), rn (natural rate), and m (policy) are AR(1) shocks. gamma = mu = 1 gives the textbook model.
beta_pc = 1 (the default) makes the inflation coefficients sum to 1, as in the estimation. beta_pc = 0.99 discounts
expected inflation, as in the structural hybrid curve of Gali and Gertler (1999).

The system has the form A0 E z[t+1] = A1 z[t] + B1 i[t] with z = [k; d]:
k = [pi[t-1], x[t-1], i[t-1], u[t], rn[t], m[t]] is predetermined, and d = [pi[t], x[t]] is forward-looking.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import ordqz, solve_discrete_lyapunov

PI_L, X_L, I_L, U, RN, M = range(6)
PI, X = 6, 7
N_K, N_Z = 6, 8
SHOCK_ROWS = (U, RN, M)


@dataclass(frozen=True)
class Economy:
    gamma: float
    mu: float
    kappa: float
    sigma: float
    rho_u: float
    rho_r: float
    sd_u: float
    sd_r: float
    sd_m: float
    rho_m: float = 0.0
    beta_pc: float = 1.0

    def replace(self, **kw) -> Economy:
        return Economy(**{**self.__dict__, **kw})


@dataclass(frozen=True)
class Rule:
    """i[t] = f_pi pi[t] + f_x x[t] + f_i i[t-1] + m[t]."""

    f_pi: float
    f_x: float
    f_i: float

    @classmethod
    def taylor(cls, rho: float, phi_pi: float, phi_x: float) -> Rule:
        """The smoothed rule i[t] = rho i[t-1] + (1 - rho)(phi_pi pi[t] + phi_x x[t]) + m[t]."""
        return cls((1 - rho) * phi_pi, (1 - rho) * phi_x, rho)

    def row(self) -> np.ndarray:
        r = np.zeros(N_Z)
        r[PI], r[X], r[I_L], r[M] = self.f_pi, self.f_x, self.f_i, 1.0
        return r


@dataclass(frozen=True)
class Mandate:
    """Period loss pi^2 + lam_x x^2 + nu (i[t] - i[t-1])^2, discount factor beta."""

    lam_x: float
    nu: float = 0.5
    beta: float = 0.99

    @property
    def W(self) -> np.ndarray:
        return np.diag([1.0, self.lam_x, self.nu])


class NoUniqueSolution(ValueError):
    """The Blanchard-Kahn count fails: no stable solution, or more than one."""


def system(e: Economy) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A0, A1, B1, and the shock loading C (N_Z x 3, standard deviations on the shock rows)."""
    A0, A1, B1 = np.zeros((N_Z, N_Z)), np.zeros((N_Z, N_Z)), np.zeros(N_Z)
    A0[PI_L, PI_L], A1[PI_L, PI] = 1.0, 1.0
    A0[X_L, X_L], A1[X_L, X] = 1.0, 1.0
    A0[I_L, I_L], B1[I_L] = 1.0, 1.0
    for row, rho in zip(SHOCK_ROWS, (e.rho_u, e.rho_r, e.rho_m)):
        A0[row, row], A1[row, row] = 1.0, rho
    A0[PI, PI] = e.beta_pc * e.gamma
    A1[PI, [PI, PI_L, X, U]] = 1.0, -(1 - e.gamma), -e.kappa, -1.0
    A0[X, [X, PI]] = e.mu, e.sigma
    A1[X, [X, X_L, RN]] = 1.0, -(1 - e.mu), -e.sigma
    B1[X] = e.sigma
    C = np.zeros((N_Z, 3))
    C[list(SHOCK_ROWS), [0, 1, 2]] = e.sd_u, e.sd_r, e.sd_m
    return A0, A1, B1, C


def klein(A: np.ndarray, B: np.ndarray, n_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Solve A E w[t+1] = B w[t], where the first n_k entries of w are predetermined (Klein 2000).

    Returns (P, F) with k[t+1] = P k[t] and d[t] = F k[t]. Raises NoUniqueSolution if the number of stable
    generalized eigenvalues is not n_k.
    """
    BB, AA, alpha, beta, _, Z = ordqz(B, A, sort=lambda a, b: np.abs(a) < np.abs(b), output="complex")
    n_stable = int(np.sum(np.abs(alpha) < np.abs(beta)))
    if n_stable != n_k:
        raise NoUniqueSolution(f"{n_stable} stable eigenvalues for {n_k} predetermined variables")
    Z11, Z21 = Z[:n_k, :n_k], Z[n_k:, :n_k]
    Z11_inv = np.linalg.inv(Z11)
    P = Z11 @ np.linalg.solve(AA[:n_k, :n_k], BB[:n_k, :n_k]) @ Z11_inv
    return P.real, (Z21 @ Z11_inv).real


@dataclass(frozen=True)
class ClosedLoop:
    """s[t+1] = P s[t] + E eps[t+1], and [pi, x, i] = obs s. Entry I_L of s is i[t-1]."""

    P: np.ndarray
    E: np.ndarray
    obs: np.ndarray

    @property
    def goals(self) -> np.ndarray:
        """The map from s to [pi, x, i - i[t-1]]."""
        G = self.obs.copy()
        G[2, I_L] -= 1.0
        return G

    def state_covariance(self) -> np.ndarray:
        return solve_discrete_lyapunov(self.P, self.E @ self.E.T)

    def loss(self, m: Mandate) -> float:
        """Unconditional expected period loss."""
        G = self.goals
        return float(np.trace(m.W @ G @ self.state_covariance() @ G.T))

    def std(self) -> np.ndarray:
        """Unconditional standard deviations of pi, x, and i."""
        return np.sqrt(np.diag(self.obs @ self.state_covariance() @ self.obs.T))

    def simulate(self, quarters: int, rng: np.random.Generator, s0: np.ndarray | None = None) -> np.ndarray:
        """Rows [pi, x, i] for `quarters` quarters."""
        s = np.zeros(len(self.P)) if s0 is None else s0.copy()
        out = np.empty((quarters, 3))
        for t in range(quarters):
            out[t] = self.obs @ s
            s = self.P @ s + self.E @ rng.standard_normal(self.E.shape[1])
        return out

    def impulse(self, s0: np.ndarray, quarters: int) -> np.ndarray:
        s, out = s0.copy(), np.empty((quarters, 3))
        for t in range(quarters):
            out[t] = self.obs @ s
            s = self.P @ s
        return out


def solve_rule(e: Economy, rule: Rule) -> ClosedLoop:
    """The unique stable solution under a policy rule. Raises NoUniqueSolution."""
    A0, A1, B1, C = system(e)
    P, F = klein(A0, A1 + np.outer(B1, rule.row()), N_K)
    full = np.vstack([np.eye(N_K), F])
    obs = np.vstack([F, rule.row() @ full])
    return ClosedLoop(P, C[:N_K], obs)


def rule_loss(e: Economy, rule: Rule, m: Mandate) -> float:
    try:
        return solve_rule(e, rule).loss(m)
    except NoUniqueSolution:
        return np.inf
