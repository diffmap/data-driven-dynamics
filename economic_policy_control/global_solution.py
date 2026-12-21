"""Global solutions with the zero lower bound by time iteration on a grid.

A linear solution cannot represent the bound. A global solution finds the policy functions pi(s) and x(s) on a grid of
states s. Expectations use Gauss-Hermite quadrature over the next shocks and multilinear interpolation between grid
points (linear extrapolation outside the grid). Because the solution keeps the shock risk, it shows how the chance of a
future bound changes behavior today. The interpolation runs in PyTorch, on the GPU when one is available.

If the iteration diverges, no bounded equilibrium exists for these shocks (a deflation spiral), and the solvers raise
NoEquilibrium.

1. `discretion_zlb`: optimal discretion in the forward-looking model pi = beta E pi' + kappa x + u,
   x = E x' - sigma (i - E pi' - rn), as in Adam and Billi (2007). beta is e.gamma (use 0.99): with beta = 1 the
   iteration has a unit root. The state is s = (rn, u). The first-order condition is lam x + kappa pi = 0 when the
   bound does not bind.
2. `rule_zlb`: the hybrid model with the rule i = max(lower, f_pi pi + f_x x + f_i i[t-1]).
   The state is s = (pi[t-1], x[t-1], i[t-1], rn, u). The policy shock m is not included.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.polynomial.hermite_e import hermegauss

from data_driven_dynamics.economic_policy_control.nk_model import I_L, PI_L, RN, U, X_L, Economy, Rule, solve_rule


def quadrature(n: int, sds: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Nodes (n^d x d) and weights for independent N(0, sd^2) shocks."""
    z, w = hermegauss(n)
    w = w / w.sum()
    grids = np.meshgrid(*[z * sd for sd in sds], indexing="ij")
    weights = np.prod(np.meshgrid(*[w] * len(sds), indexing="ij"), axis=0)
    return np.stack([g.ravel() for g in grids], axis=1), weights.ravel()


DIVERGED = 1e4


class NoEquilibrium(RuntimeError):
    """The time iteration diverged: no bounded solution exists for these shocks."""


def interpolate(values: torch.Tensor, axes: list[torch.Tensor], points: torch.Tensor) -> torch.Tensor:
    """Multilinear interpolation on uniform grids. values: (n_1, ..., n_d, c), points: (N, d). Returns (N, c)."""
    d = len(axes)
    flat = values.reshape(-1, values.shape[-1])
    sizes = [len(a) for a in axes]
    strides = [int(np.prod(sizes[k + 1:])) for k in range(d)]
    base, frac = [], []
    for k, a in enumerate(axes):
        pos = (points[:, k] - a[0]) / (a[1] - a[0])
        i0 = torch.clamp(torch.floor(pos), 0, sizes[k] - 2)
        base.append(i0.long())
        frac.append(pos - i0)
    out = 0.0
    for corner in range(2**d):
        index, weight = 0, 1.0
        for k in range(d):
            bit = (corner >> k) & 1
            index = index + (base[k] + bit) * strides[k]
            weight = weight * (frac[k] if bit else 1 - frac[k])
        out = out + weight[:, None] * flat[index]
    return out


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class GlobalPolicy:
    """Policy functions on a grid. `values` has the shape (*grid, 3) with the last axis [pi, x, i]."""

    axes: tuple[np.ndarray, ...]
    values: np.ndarray
    iterations: int
    changes: list[float]

    def __call__(self, states: np.ndarray) -> np.ndarray:
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)
        return interpolate(t(self.values), [t(a) for a in self.axes], t(states)).numpy()

    @property
    def nodes(self) -> np.ndarray:
        return np.stack(np.meshgrid(*self.axes, indexing="ij"), axis=-1).reshape(-1, len(self.axes))


def _expect(axes, values, next_states, weights, n_nodes):
    return (interpolate(values, axes, next_states).reshape(n_nodes, len(weights), -1) * weights[None, :, None]).sum(1)


def _iterate(step, pol, tol, damping, max_iter):
    """Damped fixed-point iteration pol <- damping step(pol) + (1 - damping) pol, with a divergence check."""
    changes = []
    for it in range(1, max_iter + 1):
        new = step(pol)
        change = float((new - pol).abs().max())
        changes.append(change)
        if not change < DIVERGED or float(new.abs().max()) > DIVERGED:
            raise NoEquilibrium(f"diverged after {it} iterations")
        pol = damping * new + (1 - damping) * pol
        if change < tol:
            break
    return pol, it, changes


def discretion_zlb(e: Economy, lam_x: float, lower: float, n_grid: int = 41, n_quad: int = 7, width: float = 4.0,
                   shock_scale: float = 1.0, tol: float = 1e-9, damping: float = 1.0,
                   max_iter: int = 20000) -> GlobalPolicy:
    """`shock_scale` scales the shock standard deviations. The grid covers +- width unconditional sd of the
    estimated shocks, for every scale. `shock_scale` = 0 gives the perfect-foresight solution."""
    dev = _device()
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=dev)
    sd_rn = e.sd_r / np.sqrt(1 - e.rho_r**2)
    sd_u = max(e.sd_u / np.sqrt(1 - e.rho_u**2), 1e-6)
    axes_np = (np.linspace(-width * sd_rn, width * sd_rn, n_grid), np.linspace(-width * sd_u, width * sd_u, n_grid))
    axes = [T(a) for a in axes_np]
    nodes = T(np.stack(np.meshgrid(*axes_np, indexing="ij"), axis=-1).reshape(-1, 2))
    rn, u = nodes[:, 0], nodes[:, 1]
    eps_np, w_np = quadrature(n_quad, (shock_scale * e.sd_r, shock_scale * e.sd_u))
    eps, w = T(eps_np), T(w_np)
    nxt = torch.stack([e.rho_r * rn[:, None] + eps[None, :, 0], e.rho_u * u[:, None] + eps[None, :, 1]], -1).reshape(-1, 2)
    def step(pol):
        E_pi, E_x = _expect(axes, pol[:, :2].reshape(n_grid, n_grid, 2), nxt, w, len(nodes)).T
        return discretion_update(e, lam_x, lower, rn, u, E_pi, E_x)

    pol, it, changes = _iterate(step, torch.zeros(len(nodes), 3, dtype=torch.float64, device=dev), tol, damping, max_iter)
    return GlobalPolicy(axes_np, pol.cpu().numpy().reshape(n_grid, n_grid, 3), it, changes)


def discretion_update(e: Economy, lam_x: float, lower: float, rn, u, E_pi, E_x):
    """Current (pi, x, i) under optimal discretion, given the expectations. Works on torch tensors."""
    k, s, beta = e.kappa, e.sigma, e.gamma
    pi = (beta * E_pi + u) / (1 + k**2 / lam_x)
    x = -k / lam_x * pi
    i = E_pi + rn + (E_x - x) / s
    bind = i < lower
    i = torch.where(bind, torch.full_like(i, lower), i)
    x = torch.where(bind, E_x - s * (lower - E_pi - rn), x)
    pi = torch.where(bind, beta * E_pi + k * x + u, pi)
    return torch.stack([pi, x, i], dim=1)


def rule_update(e: Economy, rule: Rule, lower: float, pi_l, x_l, i_l, rn, u, E_pi, E_x):
    """Current (pi, x, i) in the hybrid model under the rule with the bound, given the expectations."""
    g, mu, k, s = e.beta_pc * e.gamma, e.mu, e.kappa, e.sigma
    det = (1 + s * rule.f_x) + k * s * rule.f_pi
    a = g * E_pi + (1 - e.gamma) * pi_l + u
    b = mu * E_x + (1 - mu) * x_l - s * rule.f_i * i_l + s * E_pi + s * rn
    x = (b - s * rule.f_pi * a) / det
    pi = a + k * x
    i = rule.f_pi * pi + rule.f_x * x + rule.f_i * i_l
    bind = i < lower
    x = torch.where(bind, mu * E_x + (1 - mu) * x_l - s * (lower - E_pi - rn), x)
    pi = torch.where(bind, a + k * x, pi)
    i = torch.where(bind, torch.full_like(i, lower), i)
    return torch.stack([pi, x, i], dim=1)


def state_box(e: Economy, rule: Rule, width: float) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper ends of (pi[t-1], x[t-1], i[t-1], rn, u): +- width unconditional sd of the linear solution."""
    sol = solve_rule(e.replace(sd_m=0.0), rule)
    sd = np.sqrt(np.diag(sol.state_covariance()))[[PI_L, X_L, I_L, RN, U]]
    return -width * sd, width * sd


def rule_zlb(e: Economy, rule: Rule, lower: float, n_grid: int = 9, n_quad: int = 5, width: float = 3.0,
             shock_scale: float = 1.0, tol: float = 1e-8, damping: float = 1.0, max_iter: int = 20000) -> GlobalPolicy:
    """`shock_scale` scales the shock standard deviations; the grid stays at the estimated size."""
    dev = _device()
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=dev)
    lo, hi = state_box(e, rule, width)
    lo[2] = max(lo[2], lower)
    axes_np = tuple(np.linspace(a, b, n_grid) for a, b in zip(lo, hi))
    axes = [T(a) for a in axes_np]
    nodes = T(np.stack(np.meshgrid(*axes_np, indexing="ij"), axis=-1).reshape(-1, 5))
    pi_l, x_l, i_l, rn, u = nodes.T
    eps_np, w_np = quadrature(n_quad, (shock_scale * e.sd_r, shock_scale * e.sd_u))
    eps, w = T(eps_np), T(w_np)
    n_q = len(w_np)
    rn_next = (e.rho_r * rn[:, None] + eps[None, :, 0]).reshape(-1)
    u_next = (e.rho_u * u[:, None] + eps[None, :, 1]).reshape(-1)
    shape = (n_grid,) * 5 + (2,)

    def step(pol):
        rep = lambda a: a.repeat_interleave(n_q)
        nxt = torch.stack([rep(pol[:, 0]), rep(pol[:, 1]), rep(pol[:, 2]), rn_next, u_next], dim=1)
        E_pi, E_x = _expect(axes, pol[:, :2].reshape(shape), nxt, w, len(nodes)).T
        return rule_update(e, rule, lower, pi_l, x_l, i_l, rn, u, E_pi, E_x)

    pol, it, changes = _iterate(step, torch.zeros(len(nodes), 3, dtype=torch.float64, device=dev), tol, damping, max_iter)
    return GlobalPolicy(axes_np, pol.cpu().numpy().reshape((n_grid,) * 5 + (3,)), it, changes)


def simulate(policy: GlobalPolicy, e: Economy, quarters: int, rng: np.random.Generator, hybrid: bool) -> np.ndarray:
    """Rows [pi, x, i]. For the forward model the state is (rn, u); for the hybrid model it adds the 3 lags."""
    rn = u = 0.0
    lags = np.zeros(3)
    out = np.empty((quarters, 3))
    for t in range(quarters):
        state = np.r_[lags, rn, u] if hybrid else np.r_[rn, u]
        out[t] = policy(state[None])[0]
        lags = out[t]
        rn = e.rho_r * rn + e.sd_r * rng.standard_normal()
        u = e.rho_u * u + e.sd_u * rng.standard_normal()
    return out
