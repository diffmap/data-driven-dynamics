"""Maximum likelihood estimation of the hybrid New Keynesian model with the Kalman filter.

The 3 observables are pi, x, and i, and the 3 shocks are u, rn, and m. The policy rule in the data is the smoothed
Taylor rule i = rho_i i[t-1] + (1 - rho_i)(phi_pi pi + phi_x x) + m. Each likelihood evaluation solves the model with QZ
and runs the filter. A parameter set without a unique stable solution gets a very low likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize

from data_driven_dynamics.economic_policy_control.nk_model import Economy, NoUniqueSolution, Rule, solve_rule

NAMES = ("gamma", "mu", "kappa", "sigma", "rho_u", "rho_r", "rho_i", "phi_pi", "phi_x", "sd_u", "sd_r", "sd_m")
UNIT = ("gamma", "mu", "rho_u", "rho_r", "rho_i")  # in (0, 1): logistic transform; the others are positive: log
MEAS_VAR = 1e-8  # variance added to each observable, so the filter equations stay regular
BAD = 1e10


@dataclass(frozen=True)
class Estimate:
    economy: Economy
    rule: Rule
    values: dict[str, float]
    loglik: float


def quarterly_data() -> pd.DataFrame:
    """pi = 400 dlog(PCE price index), x = output gap (%), i = fed funds, u_gap = UNRATE - NROU. Quarterly means."""
    from qmcore.data.storage_layers import silver_dir

    wide = pd.read_parquet(silver_dir("fred") / "wide.parquet").set_index("date")
    q = lambda name: wide[name].dropna().resample("QS").mean()
    return pd.DataFrame({
        "pi": 400 * np.log(q("PCEPI")).diff(),
        "x": 100 * (q("GDPC1") - q("GDPPOT")) / q("GDPPOT"),
        "i": q("FEDFUNDS"),
        "u_gap": q("UNRATE") - q("NROU"),
    }).dropna()


def okun_coefficient(df: pd.DataFrame) -> float:
    """omega in u_gap = -omega x (OLS through the origin on demeaned data)."""
    x, u = (df[c] - df[c].mean() for c in ("x", "u_gap"))
    return float(-(x @ u) / (x @ x))


def to_params(theta: np.ndarray) -> dict[str, float]:
    return {n: float(1 / (1 + np.exp(-t)) if n in UNIT else np.exp(t)) for n, t in zip(NAMES, theta)}


def to_theta(values: dict[str, float]) -> np.ndarray:
    return np.array([np.log(values[n] / (1 - values[n])) if n in UNIT else np.log(values[n]) for n in NAMES])


def build(values: dict[str, float]) -> tuple[Economy, Rule]:
    v = values
    e = Economy(gamma=v["gamma"], mu=v["mu"], kappa=v["kappa"], sigma=v["sigma"], rho_u=v["rho_u"], rho_r=v["rho_r"],
                sd_u=v["sd_u"], sd_r=v["sd_r"], sd_m=v["sd_m"])
    return e, Rule.taylor(v["rho_i"], v["phi_pi"], v["phi_x"])


def loglik(values: dict[str, float], data: np.ndarray) -> float:
    """Gaussian log likelihood of the rows [pi, x, i] of `data` (demeaned)."""
    try:
        sol = solve_rule(*build(values))
    except NoUniqueSolution:
        return -BAD
    P, H = sol.P, sol.obs
    Qs = sol.E @ sol.E.T
    R = MEAS_VAR * np.eye(3)
    k = np.zeros(len(P))
    S = solve_discrete_lyapunov(P, Qs)
    ll = 0.0
    for y in data:
        v = y - H @ k
        F = H @ S @ H.T + R
        sign, logdet = np.linalg.slogdet(F)
        if sign <= 0:
            return -BAD
        K = S @ H.T @ np.linalg.inv(F)
        ll -= 0.5 * (logdet + v @ np.linalg.solve(F, v) + 3 * np.log(2 * np.pi))
        k = P @ (k + K @ v)
        S = P @ (S - K @ H @ S) @ P.T + Qs
    return float(ll)


def estimate(data: np.ndarray, starts: list[dict[str, float]], fixed: dict[str, float] | None = None) -> Estimate:
    """Maximize the likelihood from each start (L-BFGS-B, then Nelder-Mead). `fixed` holds parameters at given values."""
    fixed = fixed or {}
    free = [n for n in NAMES if n not in fixed]

    def values_of(theta_free):
        theta = to_theta({**{n: 0.5 for n in NAMES}, **fixed})
        theta[[NAMES.index(n) for n in free]] = theta_free
        return {**to_params(theta), **fixed}

    def objective(theta_free):
        if np.abs(theta_free).max() > 12:
            return BAD
        return -loglik(values_of(theta_free), data)

    best = None
    for start in starts:
        x0 = to_theta({**start, **fixed})[[NAMES.index(n) for n in free]]
        res = minimize(objective, x0, method="L-BFGS-B")
        res = minimize(objective, res.x, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
        if best is None or res.fun < best.fun:
            best = res
    values = values_of(best.x)
    return Estimate(*build(values), values, -float(best.fun))


def random_starts(n: int, rng: np.random.Generator) -> list[dict[str, float]]:
    """Starts spread over plausible ranges."""
    out = []
    for _ in range(n):
        u = rng.uniform
        out.append({"gamma": u(0.1, 0.9), "mu": u(0.1, 0.9), "kappa": u(0.02, 0.3), "sigma": u(0.05, 0.5),
                    "rho_u": u(0.1, 0.8), "rho_r": u(0.5, 0.95), "rho_i": u(0.5, 0.9), "phi_pi": u(1.2, 2.5),
                    "phi_x": u(0.1, 1.0), "sd_u": u(0.3, 1.5), "sd_r": u(0.3, 1.5), "sd_m": u(0.1, 0.6)})
    return out
