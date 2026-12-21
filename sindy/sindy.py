"""Sparse identification of nonlinear dynamics (SINDy) on Silverbox, in 2 forms.

1. A continuous-time model. Estimate x = y, v = dy/dt, and a = d2y/dt2 with finite differences, then find a sparse
   a = Theta(x, v, u) xi. The result is an equation in the Duffing form.
2. A discrete-time map on the shared delay state (SINDy for maps). The library is a constant, the 20 lags, and the
   square and cube of each output lag.

Both use sequentially thresholded least squares (STLSQ) on standardized library columns, so the threshold has the
units of the target and the same threshold means the same contribution for every term.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from data_driven_dynamics.shared.silverbox import N_INIT, NU, NY, Record, regressors

ODE_TERMS = ("1", "x", "v", "u", "x^2", "x v", "v^2", "x^3", "x^2 v", "x v^2", "v^3")


def stlsq(theta: np.ndarray, target: np.ndarray, threshold: float, n_iter: int = 10) -> np.ndarray:
    scale = theta.std(axis=0)
    scale[scale == 0] = 1.0
    theta_n = theta / scale
    xi = np.linalg.lstsq(theta_n, target, rcond=None)[0]
    for _ in range(n_iter):
        keep = np.abs(xi) >= threshold
        xi = np.zeros_like(xi)
        if keep.any():
            xi[keep] = np.linalg.lstsq(theta_n[:, keep], target, rcond=None)[0]
    return xi / scale


# --- continuous-time SINDy ---------------------------------------------------------------------

def derivatives(y: np.ndarray, dt: float, stencil: int = 5) -> tuple[slice, np.ndarray, np.ndarray]:
    """Central-difference estimates of dy/dt and d2y/dt2, and the slice of samples where they exist."""
    if stencil == 3:
        v = (y[2:] - y[:-2]) / (2 * dt)
        a = (y[2:] - 2 * y[1:-1] + y[:-2]) / dt**2
        return slice(1, -1), v, a
    if stencil == 5:
        v = (-y[4:] + 8 * y[3:-1] - 8 * y[1:-3] + y[:-4]) / (12 * dt)
        a = (-y[4:] + 16 * y[3:-1] - 30 * y[2:-2] + 16 * y[1:-3] - y[:-4]) / (12 * dt**2)
        return slice(2, -2), v, a
    raise ValueError(f"stencil must be 3 or 5, not {stencil}")


def ode_library(x: np.ndarray, v: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.stack([np.ones_like(x), x, v, u, x**2, x * v, v**2, x**3, x**2 * v, x * v**2, v**3], axis=-1)


@dataclass(frozen=True)
class SINDyODE:
    """d2y/dt2 = sum of coef[i] * ODE_TERMS[i]."""

    coef: np.ndarray

    def acceleration(self, x: float, v: float, u: float) -> float:
        c = self.coef
        return (c[0] + c[1] * x + c[2] * v + c[3] * u + c[4] * x * x + c[5] * x * v + c[6] * v * v
                + c[7] * x**3 + c[8] * x * x * v + c[9] * x * v * v + c[10] * v**3)

    def terms(self) -> dict[str, float]:
        return {name: float(c) for name, c in zip(ODE_TERMS, self.coef) if c != 0}


def fit_ode(rec: Record, threshold: float, stencil: int = 5) -> SINDyODE:
    sl, v, a = derivatives(rec.y, rec.dt, stencil)
    return SINDyODE(stlsq(ode_library(rec.y[sl], v, rec.u[sl]), a, threshold))


def simulate_ode(model: SINDyODE, rec: Record, n_init: int = N_INIT, substeps: int = 4,
                 limit: float = 10.0) -> np.ndarray:
    """RK4 with `substeps` steps per sample. The input is linear between samples.

    The start uses the last 2 measured outputs of the first `n_init` samples: x = y[n-1], v = (y[n-1] - y[n-2]) / dt.
    """
    y, u, dt = rec.y, rec.u, rec.dt
    y_sim = np.full_like(y, np.nan)
    y_sim[:n_init] = y[:n_init]
    x, v = y[n_init - 1], (y[n_init - 1] - y[n_init - 2]) / dt
    h = dt / substeps
    f = model.acceleration
    for k in range(n_init - 1, len(y) - 1):
        du = (u[k + 1] - u[k]) / substeps
        for j in range(substeps):
            u0, u1, u2 = u[k] + j * du, u[k] + (j + 0.5) * du, u[k] + (j + 1) * du
            a1 = f(x, v, u0)
            a2 = f(x + h / 2 * v, v + h / 2 * a1, u1)
            a3 = f(x + h / 2 * (v + h / 2 * a1), v + h / 2 * a2, u1)
            a4 = f(x + h * (v + h / 2 * a2), v + h * a3, u2)
            x, v = (x + h * v + h * h / 6 * (a1 + a2 + a3),
                    v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4))
        if not abs(x) < limit:
            break
        y_sim[k + 1] = x
    return y_sim


def duffing_parameters(model: SINDyODE) -> dict[str, float]:
    """Natural frequency, damping ratio, and cubic stiffness ratio of y'' = c0 + c1 y + c2 y' + c3 u + c7 y^3."""
    k = -model.coef[1]
    omega = np.sqrt(k)
    return {
        "natural frequency (Hz)": omega / (2 * np.pi),
        "damping ratio": -model.coef[2] / (2 * omega),
        "k3 / k (1/V^2)": -model.coef[7] / k,
    }


# --- SINDy for maps on the delay state ---------------------------------------------------------

def _map_terms() -> tuple[np.ndarray, tuple[str, ...]]:
    one = NY + NU
    lag_names = [f"y[k-{i}]" for i in range(NY)] + [f"u[k-{i}]" for i in range(NU)]
    lag_names = [n.replace("[k-0]", "[k]") for n in lag_names]
    idx = [(one, one, one)] + [(i, one, one) for i in range(NY + NU)]
    idx += [(i, i, one) for i in range(NY)] + [(i, i, i) for i in range(NY)]
    names = ["1"] + lag_names + [f"{lag_names[i]}^2" for i in range(NY)] + [f"{lag_names[i]}^3" for i in range(NY)]
    return np.array(idx), tuple(names)


MAP_INDEX, MAP_TERMS = _map_terms()


def map_library(z: np.ndarray) -> np.ndarray:
    """Library columns for one delay state (shape (20,)) or for a batch (shape (m, 20))."""
    zz = np.concatenate([z, np.ones(z.shape[:-1] + (1,))], axis=-1)
    return np.prod(zz[..., MAP_INDEX], axis=-1)


@dataclass(frozen=True)
class SINDyMap:
    coef: np.ndarray

    def step(self, z: np.ndarray) -> float:
        return float(map_library(z) @ self.coef)

    def terms(self) -> dict[str, float]:
        return {name: float(c) for name, c in zip(MAP_TERMS, self.coef) if c != 0}


def fit_map(rec: Record, threshold: float) -> SINDyMap:
    Z, y_next = regressors(rec)
    return SINDyMap(stlsq(map_library(Z), y_next, threshold))
