"""Exact dynamic mode decomposition with control (DMDc) on the Silverbox delay state.

The state is the output window x[k] = [y[k], ..., y[k-9]] and the input is the window v[k] = [u[k], ..., u[k-9]].
DMDc fits the linear map x[k+1] = A x[k] + B v[k] by least squares through a truncated SVD of the stacked data
Omega = [X; V] (Proctor, Brunton, and Kutz, 2016). The rank p of the truncation is the only choice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from data_driven_dynamics.shared.silverbox import NY, Record, regressors


@dataclass(frozen=True)
class DMDc:
    A: np.ndarray
    B: np.ndarray
    y_mean: float
    u_mean: float
    singular_values: np.ndarray

    def step(self, z: np.ndarray) -> float:
        x = z[:NY] - self.y_mean
        v = z[NY:] - self.u_mean
        return float(self.A[0] @ x + self.B[0] @ v) + self.y_mean

    @property
    def eigenvalues(self) -> np.ndarray:
        return np.linalg.eigvals(self.A)


def fit_dmdc(X: np.ndarray, X_next: np.ndarray, V: np.ndarray, rank: int | None = None) -> np.ndarray:
    """Return [A, B] from snapshot columns. X and X_next are (n, m), V is (q, m)."""
    omega = np.vstack([X, V])
    U, s, Wt = np.linalg.svd(omega, full_matrices=False)
    p = len(s) if rank is None else rank
    G = X_next @ Wt[:p].T @ np.diag(1.0 / s[:p]) @ U[:, :p].T
    return G, s


def fit(rec: Record, rank: int | None = None) -> DMDc:
    Z, y_next = regressors(rec)
    y_mean, u_mean = float(rec.y.mean()), float(rec.u.mean())
    X = (Z[:, :NY] - y_mean).T
    V = (Z[:, NY:] - u_mean).T
    X_next = np.vstack([y_next - y_mean, X[:-1]])
    G, s = fit_dmdc(X, X_next, V, rank)
    return DMDc(A=G[:, :NY], B=G[:, NY:], y_mean=y_mean, u_mean=u_mean, singular_values=s)


def continuous_modes(eigenvalues: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Frequency in Hz and damping ratio of each discrete eigenvalue, through s = log(lambda) / dt."""
    s = np.log(eigenvalues.astype(complex)) / dt
    return np.abs(s.imag) / (2 * np.pi), -s.real / np.abs(s)
