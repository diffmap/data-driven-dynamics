"""An autoencoder that learns coordinates in which the Silverbox dynamics are linear (deep Koopman with inputs).

    g[k]   = E(x[k])                   encoder: output window (10 lags) -> latent state (m)
    g[k+1] = K g[k] + B v[k]            linear dynamics with the input window v[k]
    x[k]   = D(g[k])                   decoder: latent state -> output window

This is the method of Lusch, Kutz, and Brunton (2018) with an input term. The loss has 3 parts over a rollout of
`horizon` steps from a random start:

    reconstruction  |D(E(x[k])) - x[k]|^2
    prediction      mean over t of (D(g[k+t])[0] - y[k+t])^2, with g stepped linearly from E(x[k])
    linearity       mean over t of |g[k+t] - E(x[k+t])|^2

The simulation encodes the first window once and then steps the latent state linearly, so the model is a Koopman linear
predictor with a learned dictionary.

`train` fits several members (random starts) at once as one batched network (`../shared/ensemble.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from data_driven_dynamics.neural_narx.narx import Scaling
from data_driven_dynamics.shared.ensemble import EnsembleLinear, ensemble_mlp, member_mlp
from data_driven_dynamics.shared.silverbox import DIVERGENCE_LIMIT, N_INIT, NY, Record


def _mlp(n_in: int, n_out: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, n_out))


class DeepKoopman(nn.Module):
    def __init__(self, latent: int, hidden: int = 64):
        super().__init__()
        self.encoder = _mlp(NY, latent, hidden)
        self.decoder = _mlp(latent, NY, hidden)
        self.K = nn.Linear(latent, latent, bias=False)
        self.B = nn.Linear(NY, latent, bias=False)
        with torch.no_grad():
            self.K.weight.copy_(0.9 * torch.eye(latent))


class DeepKoopmanEnsemble(nn.Module):
    """`members` independent DeepKoopman networks. Inputs have the shape (members, batch, features)."""

    def __init__(self, members: int, latent: int, hidden: int = 64):
        super().__init__()
        self.hidden = hidden
        self.encoder = ensemble_mlp(members, NY, latent, hidden)
        self.decoder = ensemble_mlp(members, latent, NY, hidden)
        self.K = EnsembleLinear(members, latent, latent, bias=False)
        self.B = EnsembleLinear(members, NY, latent, bias=False)
        with torch.no_grad():
            self.K.weight.copy_(0.9 * torch.eye(latent).expand(members, latent, latent))

    def member(self, m: int) -> DeepKoopman:
        net = DeepKoopman(self.K.weight.shape[1], self.hidden)
        net.encoder, net.decoder = member_mlp(self.encoder, m), member_mlp(self.decoder, m)
        net.K, net.B = self.K.member(m), self.B.member(m)
        return net


@dataclass(frozen=True)
class TrainConfig:
    latent: int = 16
    horizon: int = 32
    iterations: int = 4000
    batch: int = 256
    lr: float = 1e-3
    linearity_weight: float = 0.1
    seed: int = 0


def koopman_losses(net: DeepKoopmanEnsemble, y: torch.Tensor, u: torch.Tensor, starts: torch.Tensor, horizon: int):
    """(reconstruction, prediction, linearity) losses of rollouts from each start k, one value per member.

    `starts` has the shape (members, batch); the window of each start ends at k.
    """
    lags = torch.arange(NY, device=y.device)
    window = lambda s, k: s[k[..., None] - lags]
    x0 = window(y, starts)
    g = net.encoder(x0)
    reconstruction = ((net.decoder(g) - x0) ** 2).mean(dim=(-2, -1))
    prediction = linearity = 0.0
    for t in range(horizon):
        g = net.K(g) + net.B(window(u, starts + t))
        x_true = window(y, starts + t + 1)
        prediction = prediction + ((net.decoder(g)[..., 0] - x_true[..., 0]) ** 2).mean(dim=-1)
        linearity = linearity + ((g - net.encoder(x_true)) ** 2).mean(dim=(-2, -1))
    return reconstruction, prediction / horizon, linearity / horizon


@dataclass
class DeepKoopmanModel:
    net: DeepKoopman
    scaling: Scaling
    losses: list[tuple[float, float, float]] = field(default_factory=list)

    def simulate(self, rec: Record, n_init: int = N_INIT) -> np.ndarray:
        s = self.scaling
        y_sim = np.full_like(rec.y, np.nan)
        y_sim[:n_init] = rec.y[:n_init]
        u = torch.as_tensor((rec.u - s.u_mean) / s.u_std, dtype=torch.float32)
        x0 = torch.as_tensor((rec.y[n_init - NY : n_init][::-1] - s.y_mean) / s.y_std, dtype=torch.float32)
        Kt, Bt = self.net.K.weight.T, self.net.B.weight.T
        with torch.no_grad():
            g = self.net.encoder(x0[None])
            for k in range(n_init - 1, len(rec.y) - 1):
                g = g @ Kt + torch.flip(u[k - NY + 1 : k + 1], [0])[None] @ Bt
                y_next = float(self.net.decoder(g)[0, 0]) * s.y_std + s.y_mean
                if not abs(y_next) < DIVERGENCE_LIMIT:
                    break
                y_sim[k + 1] = y_next
        return y_sim

    @property
    def eigenvalues(self) -> np.ndarray:
        return np.linalg.eigvals(self.net.K.weight.detach().numpy())


def train(rec: Record, cfg: TrainConfig, members: int = 1, device: str | None = None) -> list[DeepKoopmanModel]:
    """Train `members` networks with different random starts and random batches. cfg.seed seeds all of them."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    s = Scaling.of(rec)
    y = torch.tensor((rec.y - s.y_mean) / s.y_std, dtype=torch.float32, device=device)
    u = torch.tensor((rec.u - s.u_mean) / s.u_std, dtype=torch.float32, device=device)
    net = DeepKoopmanEnsemble(members, cfg.latent).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.iterations)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    history = []
    for _ in range(cfg.iterations):
        starts = torch.randint(NY - 1, len(y) - cfg.horizon - 1, (members, cfg.batch), device=device, generator=gen)
        rec_loss, pred_loss, lin_loss = koopman_losses(net, y, u, starts, cfg.horizon)
        loss = rec_loss + pred_loss + cfg.linearity_weight * lin_loss
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
        sched.step()
        history.append(torch.stack([rec_loss, pred_loss, lin_loss], dim=-1).detach())
    history = torch.stack(history).cpu().numpy()  # (iterations, members, 3)
    net = net.cpu()
    return [DeepKoopmanModel(net.member(m).eval(), s, [tuple(r) for r in history[:, m]]) for m in range(members)]
