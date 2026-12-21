"""Optimal policy in the hybrid New Keynesian model: discretion, commitment, and rules designed on a fitted model.

- Discretion: the central bank re-optimizes each quarter and cannot promise future policy. Fixed-point iteration of
  Soderlind (1999). It needs gamma > 0 and mu > 0, so that E z[t+1] can be written explicitly.
- Commitment: the central bank chooses a plan once and keeps it. The first-order conditions are a linear rational
  expectations system. The multipliers of the forward-looking equations are predetermined (they start at 0), and QZ
  solves the system.
- Data-driven rule: fit z[t+1] = A z[t] + B i[t] with z = [pi, x, i[t-1]] (DMDc, full rank), design LQR on the fit,
  and use the gain as a rule in the true economy. With forward-looking expectations, the fit depends on the rule in the
  data, so the designed rule can be poor in the true economy (Lucas critique).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize

from data_driven_dynamics.economic_policy_control.nk_model import (
    I_L, N_K, N_Z, PI, X, ClosedLoop, Economy, Mandate, NoUniqueSolution, Rule, klein, rule_loss, system,
)


def explicit_form(e: Economy) -> tuple[np.ndarray, np.ndarray]:
    """A, B with E z[t+1] = A z[t] + B i[t]."""
    A0, A1, B1, _ = system(e)
    return np.linalg.solve(A0, A1), np.linalg.solve(A0, B1)[:, None]


def loss_matrices(m: Mandate) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Q, U, R of the period loss z'Qz + 2 z'U i + i'R i."""
    G = np.zeros((3, N_Z))
    G[0, PI], G[1, X], G[2, I_L] = 1.0, 1.0, -1.0
    g_i = np.array([0.0, 0.0, 1.0])
    return G.T @ m.W @ G, (G.T @ m.W @ g_i)[:, None], np.array([[g_i @ m.W @ g_i]])


def discretion(e: Economy, m: Mandate, tol: float = 1e-11, max_iter: int = 20000) -> ClosedLoop:
    A, B = explicit_form(e)
    Q, U, R = loss_matrices(m)
    k, b = slice(0, N_K), slice(N_K, N_Z)
    A11, A12, A21, A22 = A[k, k], A[k, b], A[b, k], A[b, b]
    B1, B2 = B[k], B[b]
    Q11, Q12, Q22 = Q[k, k], Q[k, b], Q[b, b]
    U1, U2 = U[k], U[b]
    N = np.zeros((N_Z - N_K, N_K))
    V = np.zeros((N_K, N_K))
    for _ in range(max_iter):
        H = A22 - N @ A12
        D = np.linalg.solve(H, N @ A11 - A21)
        G = np.linalg.solve(H, N @ B1 - B2)
        As, Bs = A11 + A12 @ D, B1 + A12 @ G
        Qs = Q11 + Q12 @ D + D.T @ Q12.T + D.T @ Q22 @ D
        Us = Q12 @ G + D.T @ Q22 @ G + U1 + D.T @ U2
        Rs = R + G.T @ Q22 @ G + G.T @ U2 + U2.T @ G
        F = np.linalg.solve(Rs + m.beta * Bs.T @ V @ Bs, Us.T + m.beta * Bs.T @ V @ As)
        Acl = As - Bs @ F
        V_new = Qs - Us @ F - F.T @ Us.T + F.T @ Rs @ F + m.beta * Acl.T @ V @ Acl
        N_new = D - G @ F
        done = max(np.abs(N_new - N).max(), np.abs(V_new - V).max()) < tol
        N, V = N_new, V_new
        if done:
            break
    else:
        raise RuntimeError("discretion iteration did not converge")
    _, _, _, C = system(e)
    obs = np.vstack([N, -F])
    return ClosedLoop(Acl, C[:N_K], obs)


def commitment(e: Economy, m: Mandate) -> ClosedLoop:
    """The state is s = [k; theta_d], where theta_d are the multipliers of the 2 forward-looking equations."""
    A, B = explicit_form(e)
    Q, U, R = loss_matrices(m)
    n = N_Z
    size = 2 * n + 1
    Ab, Bb = np.zeros((size, size)), np.zeros((size, size))
    z, th, i = slice(0, n), slice(n, 2 * n), 2 * n
    Ab[z, z], Bb[z, z], Bb[z, i] = np.eye(n), A, B[:, 0]
    Ab[th, th], Bb[th, th], Bb[th, z], Bb[th, i] = m.beta * A.T, np.eye(n), -Q, -U[:, 0]
    Ab[i, th], Bb[i, z], Bb[i, i] = m.beta * B[:, 0], -U[:, 0], -R[0, 0]
    pre = list(range(N_K)) + [n + PI, n + X]
    jump = [PI, X] + list(range(n, n + N_K)) + [i]
    order = pre + jump
    P, F = klein(Ab[np.ix_(order, order)], Bb[np.ix_(order, order)], len(pre))
    _, _, _, C = system(e)
    E = np.vstack([C[:N_K], np.zeros((2, C.shape[1]))])
    obs = np.vstack([F[0], F[1], F[-1]])
    return ClosedLoop(P, E, obs)


def fit_dmdc(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS fit of [pi, x][t+1] on z[t] = [pi, x, i[t-1]][t] and i[t]. Rows of `data` are [pi, x, i]."""
    pi, x, i = data.T
    Z = np.column_stack([pi[1:-1], x[1:-1], i[:-2], i[1:-1]])
    coef = np.linalg.lstsq(Z, np.column_stack([pi[2:], x[2:]]), rcond=None)[0].T
    A = np.vstack([coef[:, :3], [0.0, 0.0, 0.0]])
    B = np.append(coef[:, 3], 1.0)[:, None]
    return A, B


def lqr_rule(A: np.ndarray, B: np.ndarray, m: Mandate) -> Rule:
    """LQR on z[t+1] = A z[t] + B i[t] with the period loss pi^2 + lam_x x^2 + nu (i - i[t-1])^2."""
    Q = np.diag([1.0, m.lam_x, m.nu])
    S = np.array([[0.0], [0.0], [-m.nu]])
    R = np.array([[m.nu]])
    Ad, Bd = np.sqrt(m.beta) * A, np.sqrt(m.beta) * B
    P = solve_discrete_are(Ad, Bd, Q, R, s=S)
    F = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad + S.T)
    return Rule(*(-F[0]))


def best_simple_rule(e: Economy, m: Mandate, start: Rule) -> tuple[Rule, float]:
    """The rule i = f_pi pi + f_x x + f_i i[t-1] with the lowest loss in the true economy (Nelder-Mead)."""
    res = minimize(lambda f: rule_loss(e, Rule(*f), m), [start.f_pi, start.f_x, start.f_i], method="Nelder-Mead",
                   options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000})
    return Rule(*res.x), float(res.fun)


__all__ = ["NoUniqueSolution", "best_simple_rule", "commitment", "discretion", "fit_dmdc", "lqr_rule"]
