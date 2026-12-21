"""A neural network solver for the same 2 problems as `global_solution.py` (a deep equilibrium net).

A network maps the state s to (pi, x). Training draws random states in the box of the grid. 2 training methods:

- `train` (residual minimization): minimize the squared residuals of the equilibrium conditions.
- `train_time_iteration`: fit the network to the time-iteration update of `global_solution.py`, with the expectations
  from a frozen copy of the network that is replaced every `inner` steps.

Residual minimization does not impose the stability condition that selects the unique solution of a forward-looking
model. When the explosive roots of the model are close to 1, an explosive solution is almost flat in the box and has
almost zero residuals, so the method can converge to it. Time iteration works backward from the future and selects the
stable solution, as on the grid. The expectations use the same network at the next states, with the same
Gauss-Hermite quadrature as time iteration. A grid grows as n^d with the state dimension d; the training sample does not,
which is why this method is used for models with many states.

For optimal discretion with the bound, the complementarity condition (i >= lower, lam x + kappa pi <= 0, and one of the
2 is an equality) uses the Fischer-Burmeister function a + b - sqrt(a^2 + b^2), which is 0 exactly when a >= 0, b >= 0,
and a b = 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

import copy

from data_driven_dynamics.economic_policy_control.global_solution import discretion_update, quadrature, rule_update
from data_driven_dynamics.economic_policy_control.nk_model import Economy, Rule


class PolicyNet(nn.Module):
    def __init__(self, lo: np.ndarray, hi: np.ndarray, hidden: int = 64):
        super().__init__()
        d = len(lo)
        self.register_buffer("lo", torch.tensor(lo, dtype=torch.float32))
        self.register_buffer("hi", torch.tensor(hi, dtype=torch.float32))
        self.linear = nn.Linear(d, 2)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        z = 2 * (s - self.lo) / (self.hi - self.lo) - 1
        return self.linear(z) + self.mlp(z)


@dataclass
class Problem:
    """Residuals of the equilibrium conditions for a batch of states."""

    e: Economy
    lower: float
    lo: np.ndarray
    hi: np.ndarray
    lam_x: float | None = None  # discretion problem when set
    rule: Rule | None = None  # rule problem when set

    def residuals(self, net: PolicyNet, s: torch.Tensor, eps: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        e = self.e
        out = net(s)
        pi, x = out[:, 0], out[:, 1]
        rn, u = s[:, -2], s[:, -1]
        rn_next = (e.rho_r * rn[:, None] + eps[None, :, 0]).reshape(-1)
        u_next = (e.rho_u * u[:, None] + eps[None, :, 1]).reshape(-1)
        n_q = len(w)
        if self.rule is None:
            nxt = torch.stack([rn_next, u_next], dim=1)
        else:
            r = self.rule
            i = torch.clamp(r.f_pi * pi + r.f_x * x + r.f_i * s[:, 2], min=self.lower)
            rep = lambda a: a.repeat_interleave(n_q)
            nxt = torch.stack([rep(pi), rep(x), rep(i), rn_next, u_next], dim=1)
        E = (net(nxt).reshape(len(s), n_q, 2) * w[None, :, None]).sum(dim=1)
        E_pi, E_x = E[:, 0], E[:, 1]
        if self.rule is None:
            phillips = pi - (e.gamma * E_pi + e.kappa * x + u)
            i = E_pi + rn + (E_x - x) / e.sigma
            a, b = i - self.lower, -(self.lam_x * x + e.kappa * pi)
            return torch.stack([phillips, a + b - torch.sqrt(a**2 + b**2 + 1e-12)], dim=1)
        pi_l, x_l = s[:, 0], s[:, 1]
        phillips = pi - (e.beta_pc * e.gamma * E_pi + (1 - e.gamma) * pi_l + e.kappa * x + u)
        is_curve = x - (e.mu * E_x + (1 - e.mu) * x_l - e.sigma * (i - E_pi - rn))
        return torch.stack([phillips, is_curve], dim=1)


def train(problem: Problem, iterations: int = 20000, batch: int = 1024, lr: float = 1e-3, n_quad: int = 5,
          seed: int = 0, device: str | None = None) -> tuple[PolicyNet, list[float]]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    net = PolicyNet(problem.lo, problem.hi).to(device)
    nodes, weights = quadrature(n_quad, (problem.e.sd_r, problem.e.sd_u))
    eps = torch.tensor(nodes, dtype=torch.float32, device=device)
    w = torch.tensor(weights, dtype=torch.float32, device=device)
    lo, span = (torch.tensor(a, dtype=torch.float32, device=device) for a in (problem.lo, problem.hi - problem.lo))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iterations)
    gen = torch.Generator(device=device).manual_seed(seed)
    history = []
    for _ in range(iterations):
        s = lo + span * torch.rand(batch, len(problem.lo), device=device, generator=gen)
        loss = (problem.residuals(net, s, eps, w) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        history.append(loss.detach())
    return net.cpu().eval(), torch.stack(history).cpu().tolist()


def _update_targets(problem: Problem, target: PolicyNet, s: torch.Tensor, eps: torch.Tensor, w: torch.Tensor):
    e = problem.e
    with torch.no_grad():
        cur = target(s)
        rn, u = s[:, -2], s[:, -1]
        rn_next = (e.rho_r * rn[:, None] + eps[None, :, 0]).reshape(-1)
        u_next = (e.rho_u * u[:, None] + eps[None, :, 1]).reshape(-1)
        n_q = len(w)
        if problem.rule is None:
            nxt = torch.stack([rn_next, u_next], dim=1)
        else:
            r = problem.rule
            i = torch.clamp(r.f_pi * cur[:, 0] + r.f_x * cur[:, 1] + r.f_i * s[:, 2], min=problem.lower)
            rep = lambda a: a.repeat_interleave(n_q)
            nxt = torch.stack([rep(cur[:, 0]), rep(cur[:, 1]), rep(i), rn_next, u_next], dim=1)
        E = (target(nxt).reshape(len(s), n_q, 2) * w[None, :, None]).sum(dim=1)
        if problem.rule is None:
            out = discretion_update(e, problem.lam_x, problem.lower, rn, u, E[:, 0], E[:, 1])
        else:
            out = rule_update(e, problem.rule, problem.lower, s[:, 0], s[:, 1], s[:, 2], rn, u, E[:, 0], E[:, 1])
    return out[:, :2]


def train_time_iteration(problem: Problem, outer: int = 2000, inner: int = 10, batch: int = 1024, lr: float = 1e-3,
                         n_quad: int = 5, tol: float = 1e-5, seed: int = 0, device: str | None = None):
    """Each outer step freezes a copy of the network, and `inner` Adam steps fit the network to the update.
    The learning rate falls linearly to 5% of `lr` over the outer steps, which reduces the noise of the random batches.
    Stops when the largest change of the frozen copy over 1 outer step, on a fixed batch, is below `tol`."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    net = PolicyNet(problem.lo, problem.hi).to(device)
    nodes, weights = quadrature(n_quad, (problem.e.sd_r, problem.e.sd_u))
    eps = torch.tensor(nodes, dtype=torch.float32, device=device)
    w = torch.tensor(weights, dtype=torch.float32, device=device)
    lo, span = (torch.tensor(a, dtype=torch.float32, device=device) for a in (problem.lo, problem.hi - problem.lo))
    gen = torch.Generator(device=device).manual_seed(seed)
    check = lo + span * torch.rand(4096, len(problem.lo), device=device, generator=gen)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    target = copy.deepcopy(net)
    changes = []
    for it in range(outer):
        for group in opt.param_groups:
            group["lr"] = lr * (1 - 0.95 * it / outer)
        for _ in range(inner):
            s = lo + span * torch.rand(batch, len(problem.lo), device=device, generator=gen)
            loss = ((net(s) - _update_targets(problem, target, s, eps, w)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            change = float((net(check) - target(check)).abs().max())
        changes.append(change)
        target.load_state_dict(net.state_dict())
        if change < tol:
            break
    return net.cpu().eval(), changes


def evaluate(net: PolicyNet, states: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return net(torch.tensor(states, dtype=torch.float32)).numpy()
