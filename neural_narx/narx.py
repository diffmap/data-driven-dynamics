"""A neural network one-step map (MLP NARX) on the Silverbox delay state, trained on one-step or multi-step error.

The network is y[k+1] = W z[k] + MLP(z[k]), where z is the normalized delay state. The linear term W z gives the
network the ARX model for free, so the MLP only has to learn the nonlinear part.

Training uses rollouts. From a random start k, the network predicts `horizon` steps. At each step it feeds its own
predictions back into the output lags, and it reads the measured inputs. With horizon 1 this is the usual one-step
(teacher forcing) loss. A longer horizon trains the network on the free-run simulation that the test measures.

`train` fits several members (random starts) at once as one batched network (`../shared/ensemble.py`) and returns one
plain NARXNet for each member.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from data_driven_dynamics.shared.ensemble import EnsembleLinear, ensemble_mlp, member_mlp
from data_driven_dynamics.shared.silverbox import NY, Record


@dataclass(frozen=True)
class Scaling:
    y_mean: float
    y_std: float
    u_mean: float
    u_std: float

    @classmethod
    def of(cls, rec: Record) -> Scaling:
        return cls(float(rec.y.mean()), float(rec.y.std()), float(rec.u.mean()), float(rec.u.std()))


class NARXNet(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.linear = nn.Linear(2 * NY, 1)
        self.mlp = nn.Sequential(nn.Linear(2 * NY, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return (self.linear(z) + self.mlp(z))[..., 0]


class NARXEnsemble(nn.Module):
    """`members` independent NARXNets. Input (members, batch, 20), output (members, batch)."""

    def __init__(self, members: int, hidden: int):
        super().__init__()
        self.linear = EnsembleLinear(members, 2 * NY, 1)
        self.mlp = ensemble_mlp(members, 2 * NY, 1, hidden)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return (self.linear(z) + self.mlp(z))[..., 0]

    def member(self, m: int, hidden: int) -> NARXNet:
        net = NARXNet(hidden)
        net.linear = self.linear.member(m)
        net.mlp = member_mlp(self.mlp, m)
        return net


@dataclass(frozen=True)
class TrainConfig:
    hidden: int = 64
    horizon: int = 32
    iterations: int = 8000
    batch: int = 256
    lr: float = 1e-3
    seed: int = 0


def rollout_loss(net: nn.Module, y: torch.Tensor, u: torch.Tensor, starts: torch.Tensor, horizon: int) -> torch.Tensor:
    """Mean squared error of `horizon`-step rollouts from each start k (the window ends at k).

    `starts` has the shape (members, batch), and `net` maps (members, batch, 20) to (members, batch).
    The result has one loss per member.
    """
    lags = torch.arange(NY, device=y.device)
    y_window = y[starts[..., None] - lags]
    preds = []
    for t in range(horizon):
        u_window = u[(starts + t)[..., None] - lags]
        y_next = net(torch.cat([y_window, u_window], dim=-1))
        preds.append(y_next)
        y_window = torch.cat([y_next[..., None], y_window[..., :-1]], dim=-1)
    targets = y[starts[..., None] + 1 + torch.arange(horizon, device=y.device)]
    return ((torch.stack(preds, dim=-1) - targets) ** 2).mean(dim=(-2, -1))


@dataclass
class NARXModel:
    net: NARXNet
    scaling: Scaling
    losses: list[float] = field(default_factory=list)

    def step(self, z: np.ndarray) -> float:
        s = self.scaling
        zn = np.concatenate([(z[:NY] - s.y_mean) / s.y_std, (z[NY:] - s.u_mean) / s.u_std])
        with torch.no_grad():
            out = self.net(torch.as_tensor(zn, dtype=torch.float32)[None])
        return float(out[0]) * s.y_std + s.y_mean


def train(rec: Record, cfg: TrainConfig, members: int = 1, device: str | None = None) -> list[NARXModel]:
    """Train `members` networks with different random starts and random batches. cfg.seed seeds all of them."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    s = Scaling.of(rec)
    y = torch.tensor((rec.y - s.y_mean) / s.y_std, dtype=torch.float32, device=device)
    u = torch.tensor((rec.u - s.u_mean) / s.u_std, dtype=torch.float32, device=device)
    net = NARXEnsemble(members, cfg.hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.iterations)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    history = []
    for _ in range(cfg.iterations):
        starts = torch.randint(NY - 1, len(y) - cfg.horizon - 1, (members, cfg.batch), device=device, generator=gen)
        losses = rollout_loss(net, y, u, starts, cfg.horizon)
        opt.zero_grad()
        losses.sum().backward()
        opt.step()
        sched.step()
        history.append(losses.detach())
    history = torch.stack(history).cpu().numpy()
    net = net.cpu()
    return [NARXModel(net.member(m, cfg.hidden).eval(), s, history[:, m].tolist()) for m in range(members)]
