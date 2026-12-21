"""Estimate the inflation and output-gap equations from data with 3 methods, and return each fit as a Plant.

- Structured OLS: the 2 equations of Rudebusch and Svensson, with the 4 inflation lags restricted to sum to 1.
- DMDc: x[t+1] = A x[t] + B i[t] on the full 9-state with no restrictions (`../dmd`).
- SINDYc: STLSQ (`../sindy`) on a library of the 9 states, i[t], and the nonlinear terms y^2 and y^3. With nonlinear terms
  removed, the fit gives a linear Plant. The nonlinear coefficients are returned separately.

Only the inflation row and the output-gap row of A and B are estimated. The other 7 rows are the known lag shifts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data_driven_dynamics.economic_policy_control.rs_model import N_STATE, PI, Y, Plant, RSParams, plant, state_space
from data_driven_dynamics.dmd.dmd import fit_dmdc
from data_driven_dynamics.sindy.sindy import stlsq

SINDY_TERMS = ("pi[t]", "pi[t-1]", "pi[t-2]", "pi[t-3]", "y[t]", "y[t-1]", "i[t-1]", "i[t-2]", "i[t-3]", "i[t]",
               "y[t]^2", "y[t]^3")


def quarterly_data() -> pd.DataFrame:
    """pi = 400 dlog(GDP chain-type price index), y = 100 (GDPC1 - GDPPOT) / GDPPOT, i = quarterly mean fed funds."""
    from qmcore.data.storage_layers import silver_dir

    wide = pd.read_parquet(silver_dir("fred") / "wide.parquet").set_index("date")
    q = pd.DataFrame({
        "pi": 400 * np.log(wide["GDPCTPI"].dropna()).diff(),
        "y": 100 * (wide["GDPC1"] - wide["GDPPOT"]) / wide["GDPPOT"],
        "i": wide["FEDFUNDS"].dropna().resample("QS").mean(),
    })
    return q.dropna()


def state_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows X[t], the rate i[t], and X[t+1], for every quarter with 3 quarters of history and a next quarter."""
    pi, y, i = (df[c].to_numpy() for c in ("pi", "y", "i"))
    t = np.arange(3, len(df) - 1)
    X = np.column_stack([pi[t], pi[t - 1], pi[t - 2], pi[t - 3], y[t], y[t - 1], i[t - 1], i[t - 2], i[t - 3]])
    X_next = np.column_stack([pi[t + 1], pi[t], pi[t - 1], pi[t - 2], y[t + 1], y[t], i[t], i[t - 1], i[t - 2]])
    return X, i[t], X_next


def demean(df: pd.DataFrame) -> pd.DataFrame:
    return df - df.mean()


def _with_estimated_rows(rows: dict[int, np.ndarray], resid: dict[int, np.ndarray]) -> Plant:
    """A Plant with the known lag-shift rows and the estimated rows (each row: 9 state coefficients, then i[t])."""
    A, B = state_space(RSParams((0, 0, 0, 0), 0, (0, 0), 0, 0, 0))
    A[PI], A[Y], B[PI], B[Y] = 0.0, 0.0, 0.0, 0.0
    for r, coef in rows.items():
        A[r], B[r] = coef[:N_STATE], coef[N_STATE]
    S = np.zeros((N_STATE, N_STATE))
    S[np.ix_([PI, Y], [PI, Y])] = np.cov(np.vstack([resid[PI], resid[Y]]))
    return Plant(A, B, S)


def fit_structured(df: pd.DataFrame) -> tuple[RSParams, Plant]:
    """OLS of the 2 equations of Rudebusch and Svensson on demeaned data, with sum(alpha_pi) = 1."""
    X, i, X_next = state_matrix(demean(df))
    pi_next, y_next = X_next[:, PI], X_next[:, Y]
    # pi[t+1] - pi[t-3] = a1 (pi[t] - pi[t-3]) + a2 (pi[t-1] - pi[t-3]) + a3 (pi[t-2] - pi[t-3]) + a_y y[t]
    Zp = np.column_stack([X[:, 0] - X[:, 3], X[:, 1] - X[:, 3], X[:, 2] - X[:, 3], X[:, Y]])
    a = np.linalg.lstsq(Zp, pi_next - X[:, 3], rcond=None)[0]
    real_rate = (i + X[:, 6] + X[:, 7] + X[:, 8]) / 4 - X[:, 0:4].mean(axis=1)
    Zy = np.column_stack([X[:, Y], X[:, Y + 1], -real_rate])
    b = np.linalg.lstsq(Zy, y_next, rcond=None)[0]
    res_pi = pi_next - X[:, 3] - Zp @ a
    res_y = y_next - Zy @ b
    p = RSParams(alpha_pi=(a[0], a[1], a[2], 1 - a[0] - a[1] - a[2]), alpha_y=a[3], beta_y=(b[0], b[1]),
                 beta_r=b[2], sigma_pi=float(res_pi.std(ddof=4)), sigma_y=float(res_y.std(ddof=3)))
    return p, plant(p)


def fit_dmdc_plant(df: pd.DataFrame) -> Plant:
    X, i, X_next = state_matrix(demean(df))
    G, _ = fit_dmdc(X.T, X_next.T, i[None, :])
    Z = np.column_stack([X, i])
    rows = {r: G[r] for r in (PI, Y)}
    resid = {r: X_next[:, r] - Z @ G[r] for r in (PI, Y)}
    return _with_estimated_rows(rows, resid)


@dataclass(frozen=True)
class SINDYcFit:
    plant: Plant
    coef: dict[str, np.ndarray]  # equation name -> coefficients on SINDY_TERMS

    def nonlinear_terms(self) -> dict[str, dict[str, float]]:
        return {eq: {t: float(c) for t, c in zip(SINDY_TERMS[10:], coef[10:]) if c != 0}
                for eq, coef in self.coef.items()}


def sindy_library(X: np.ndarray, i: np.ndarray) -> np.ndarray:
    return np.column_stack([X, i, X[:, Y] ** 2, X[:, Y] ** 3])


def fit_sindyc(df: pd.DataFrame, threshold: float) -> SINDYcFit:
    X, i, X_next = state_matrix(demean(df))
    theta = sindy_library(X, i)
    coef = {name: stlsq(theta, X_next[:, r], threshold) for name, r in (("pi", PI), ("y", Y))}
    rows = {PI: coef["pi"][:10], Y: coef["y"][:10]}
    resid = {PI: X_next[:, PI] - theta @ coef["pi"], Y: X_next[:, Y] - theta @ coef["y"]}
    return SINDYcFit(_with_estimated_rows(rows, resid), coef)


def simulate_data(p: RSParams, rule: np.ndarray, quarters: int, rng: np.random.Generator, policy_noise: float = 0.0,
                  burn: int = 100) -> pd.DataFrame:
    """A sample of the model under the rule i = rule X + policy_noise * e, with Gaussian shocks.

    With policy_noise = 0, i[t] is an exact linear function of X[t], and an unrestricted fit cannot separate B from A.
    """
    pl = plant(p)
    X = np.zeros(N_STATE)
    rows = []
    for t in range(burn + quarters):
        rate = float(rule @ X) + policy_noise * rng.standard_normal()
        rows.append((X[PI], X[Y], rate))
        X = pl.A @ X + pl.B * rate
        X[PI] += p.sigma_pi * rng.standard_normal()
        X[Y] += p.sigma_y * rng.standard_normal()
    return pd.DataFrame(rows[burn:], columns=["pi", "y", "i"])


def forecast_errors(pl: Plant, fit_sample: pd.DataFrame, test: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Errors of `horizon`-quarter forecasts of pi and y over the test quarters, given the actual rate path.

    The model works in deviations from the means of the fit sample, so those means are added back.
    Each forecast starts from the measured state and uses only data up to its start quarter.
    """
    means = fit_sample.mean()
    full = pd.concat([fit_sample, test])
    full = full[~full.index.duplicated()]
    dev = full - means
    pi, y, i = (dev[c].to_numpy() for c in ("pi", "y", "i"))
    rows = []
    for t in np.where(full.index.isin(test.index))[0]:
        start = t - horizon
        if start < 3:
            continue
        x = np.array([pi[start], pi[start - 1], pi[start - 2], pi[start - 3], y[start], y[start - 1],
                      i[start - 1], i[start - 2], i[start - 3]])
        for h in range(horizon):
            x = pl.A @ x + pl.B * i[start + h]
        rows.append((full.index[t], x[PI] - pi[t], x[Y] - y[t]))
    return pd.DataFrame(rows, columns=["date", "pi", "y"]).set_index("date")
