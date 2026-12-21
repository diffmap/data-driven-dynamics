"""Silverbox data, the shared delay state, and the free-run simulation that all 5 methods use.

Silverbox is an electronic circuit that implements a Duffing oscillator. The input `u` and the output `y` are voltages.
Every method learns one map from the delay window to the next output:

    y[k+1] = f(y[k], ..., y[k-9], u[k], ..., u[k-9])

The test sets are named by their content, because `nonlinear_benchmarks` labels the full arrow set "test SB multisine".
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

NY = 10
NU = 10
N_INIT = 50
TRAIN_FRACTION = 0.8
DIVERGENCE_LIMIT = 10.0  # volts; the measured output stays below 0.31 V


@dataclass(frozen=True)
class Record:
    name: str
    u: np.ndarray
    y: np.ndarray
    dt: float


@dataclass(frozen=True)
class Silverbox:
    train: Record
    val: Record
    tests: dict[str, Record]


def load() -> Silverbox:
    import nonlinear_benchmarks as nb

    train_val, (multisine, arrow_full, arrow_no_extrapolation) = nb.Silverbox()
    split = int(TRAIN_FRACTION * len(train_val.y))
    dt = float(train_val.sampling_time)

    def record(name: str, data, sl: slice = slice(None)) -> Record:
        return Record(name, np.asarray(data.u[sl], float), np.asarray(data.y[sl], float), dt)

    return Silverbox(
        train=record("train", train_val, slice(0, split)),
        val=record("validation", train_val, slice(split, None)),
        tests={
            "multisine": record("multisine", multisine),
            "arrow full": record("arrow full", arrow_full),
            "arrow no extrapolation": record("arrow no extrapolation", arrow_no_extrapolation),
        },
    )


def window(u: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """The delay state at time k: [y[k], ..., y[k-NY+1], u[k], ..., u[k-NU+1]]."""
    return np.concatenate([y[k - NY + 1 : k + 1][::-1], u[k - NU + 1 : k + 1][::-1]])


def regressors(rec: Record) -> tuple[np.ndarray, np.ndarray]:
    """All delay states of a record (one per row) and the next output for each row."""
    p = max(NY, NU)
    n = len(rec.y)
    y_lags = [rec.y[p - 1 - i : n - 1 - i] for i in range(NY)]
    u_lags = [rec.u[p - 1 - i : n - 1 - i] for i in range(NU)]
    return np.column_stack(y_lags + u_lags), rec.y[p:]


def simulate(step: Callable[[np.ndarray], float], rec: Record, n_init: int = N_INIT) -> np.ndarray:
    """Free-run simulation. The model sees the first `n_init` measured outputs, then only its own outputs.

    If the output passes DIVERGENCE_LIMIT, the rest of the output is NaN.
    """
    y_sim = np.full_like(rec.y, np.nan)
    y_sim[:n_init] = rec.y[:n_init]
    for k in range(n_init - 1, len(rec.y) - 1):
        y_next = float(step(window(rec.u, y_sim, k)))
        if not abs(y_next) < DIVERGENCE_LIMIT:
            break
        y_sim[k + 1] = y_next
    return y_sim


def rmse_mv(y_true: np.ndarray, y_sim: np.ndarray, n_init: int = N_INIT) -> float:
    """Simulation RMSE in millivolts after the first `n_init` samples. A diverged simulation gives inf."""
    err = y_sim[n_init:] - y_true[n_init:]
    if not np.all(np.isfinite(err)):
        return float("inf")
    return 1e3 * float(np.sqrt(np.mean(err**2)))


def evaluate(step: Callable[[np.ndarray], float], records: dict[str, Record]) -> dict[str, float]:
    return {name: rmse_mv(rec.y, simulate(step, rec)) for name, rec in records.items()}


# Champneys et al. (2024), arXiv:2405.10779, Tables 3 and 4: simulation RMSE in mV.
REFERENCE_RMSE_MV = {
    "LTI ARX": {"multisine": 6.95, "arrow full": 14.2, "arrow no extrapolation": 6.59},
    "Polynomial NARX": {"multisine": 0.640, "arrow full": 2.25, "arrow no extrapolation": 0.571},
    "MLP NARX": {"multisine": 2.80, "arrow full": 5.18, "arrow no extrapolation": 2.40},
    "LSTM": {"multisine": 1.50, "arrow full": 2.68, "arrow no extrapolation": 0.960},
    "GP NARX": {"multisine": 0.301, "arrow full": 0.60, "arrow no extrapolation": 0.259},
    "DT SUBNET": {"multisine": 0.36, "arrow full": 1.4, "arrow no extrapolation": 0.32},
}
