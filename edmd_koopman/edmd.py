"""Extended DMD with control (Koopman with inputs) on the Silverbox delay state.

The dictionary lifts the output window x = [y[k], ..., y[k-9]] to psi(x) = [1, x, Gaussian RBFs of x].
EDMD fits psi(x[k+1]) = A psi(x[k]) + B v[k] by least squares (Korda and Mezic, 2018). There are 2 ways to simulate:

- Linear predictor: lift the first window once, then step psi with A and B only. The model is linear in psi,
  which is what linear MPC needs. The output is the coordinate of psi that holds y.
- Re-lift: at each step, lift the simulated window again and keep only the predicted y. This is a nonlinear map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.cluster.vq import kmeans2

from data_driven_dynamics.shared.silverbox import DIVERGENCE_LIMIT, N_INIT, NY, Record, regressors

Y_INDEX = 1  # psi = [1, y[k], ..., y[k-9], rbf_1, ...]


@dataclass(frozen=True)
class RBFDictionary:
    centers: np.ndarray
    width: float

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        r2 = ((x[:, None, :] - self.centers[None]) ** 2).sum(axis=-1)
        return np.hstack([np.ones((len(x), 1)), x, np.exp(-r2 / self.width**2)])

    @property
    def size(self) -> int:
        return 1 + self.centers.shape[1] + len(self.centers)


def make_dictionary(X: np.ndarray, n_centers: int, seed: int = 0) -> RBFDictionary:
    """k-means centers on every 5th state; the width is the median distance from states to centers."""
    if n_centers == 0:
        return RBFDictionary(np.zeros((0, X.shape[1])), 1.0)
    centers, _ = kmeans2(X[::5], n_centers, seed=seed, minit="++")
    width = float(np.median(np.linalg.norm(X[::50, None, :] - centers[None], axis=-1)))
    return RBFDictionary(centers, width)


@dataclass(frozen=True)
class KoopmanModel:
    psi: RBFDictionary
    A: np.ndarray
    B: np.ndarray

    def step(self, z: np.ndarray) -> float:
        """Re-lift predictor: one step from the delay state z."""
        return float(self.A[Y_INDEX] @ self.psi(z[:NY])[0] + self.B[Y_INDEX] @ z[NY:])

    def simulate_linear(self, rec: Record, n_init: int = N_INIT) -> np.ndarray:
        """Linear predictor: lift the measured window at n_init - 1 once, then step psi linearly."""
        y_sim = np.full_like(rec.y, np.nan)
        y_sim[:n_init] = rec.y[:n_init]
        p = self.psi(rec.y[n_init - NY : n_init][::-1])[0]
        for k in range(n_init - 1, len(rec.y) - 1):
            p = self.A @ p + self.B @ rec.u[k - NY + 1 : k + 1][::-1]
            if not abs(p[Y_INDEX]) < DIVERGENCE_LIMIT:
                break
            y_sim[k + 1] = p[Y_INDEX]
        return y_sim

    @property
    def eigenvalues(self) -> np.ndarray:
        return np.linalg.eigvals(self.A)


def fit(rec: Record, n_centers: int, seed: int = 0) -> KoopmanModel:
    Z, y_next = regressors(rec)
    X, V = Z[:, :NY], Z[:, NY:]
    X_next = np.column_stack([y_next, X[:, :-1]])
    psi = make_dictionary(X, n_centers, seed)
    P, P_next = psi(X), psi(X_next)
    G = np.linalg.lstsq(np.hstack([P, V]), P_next, rcond=None)[0].T
    return KoopmanModel(psi, G[:, : psi.size], G[:, psi.size :])
