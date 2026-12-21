"""A Koopman autoencoder on an autonomous system that has an exact 3-dimensional Koopman subspace.

    x[k+1] = 0.9 x[k]
    y[k+1] = 0.8 y[k] + 0.5 x[k]^2

The span of the observables psi = [x, y, x^2] is invariant under the Koopman operator. A left eigenvector w of the exact
K gives the eigenfunction phi = w . psi:

    eigenvalue 0.8    phi = y - 50 x^2
    eigenvalue 0.81   phi = x^2
    eigenvalue 0.9    phi = x

The state is a linear combination of the eigenfunctions: x = phi_0.9 and y = phi_0.8 + 50 phi_0.81. The coefficient
vectors (1, 0), (0, 1), and (0, 50) are the Koopman modes.

Identifiability. With a linear decoder and 3 latent coordinates, the latent span must be the smallest invariant subspace
that holds x and y. This subspace is span{x, y, x^2}, so K has the eigenvalues {0.8, 0.81, 0.9}. With a nonlinear decoder,
the eigenvalues are not unique: sign(phi) |phi|^p is an eigenfunction with the eigenvalue lambda^p, and the decoder can
invert the power.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from data_driven_dynamics.autoencoder_koopman.deep_koopman import _mlp
from data_driven_dynamics.shared.ensemble import EnsembleLinear, ensemble_mlp, member_mlp

TRUE_EIGENVALUES = np.array([0.8, 0.81, 0.9])
TRUE_MODES = np.array([[0.0, 0.0, 1.0], [1.0, 50.0, 0.0]])  # state = TRUE_MODES @ true_eigenfunctions


def step(s: np.ndarray) -> np.ndarray:
    x, y = s[..., 0], s[..., 1]
    return np.stack([0.9 * x, 0.8 * y + 0.5 * x**2], axis=-1)


def true_eigenfunctions(s: np.ndarray) -> np.ndarray:
    """The eigenfunctions in the order of TRUE_EIGENVALUES, with the shape (..., 3)."""
    x, y = s[..., 0], s[..., 1]
    return np.stack([y - 50 * x**2, x**2, x], axis=-1)


def trajectories(n: int, length: int, seed: int = 0, box: float = 2.0) -> np.ndarray:
    """n trajectories of `length` steps from initial states uniform on [-box, box]^2, with the shape (n, length + 1, 2)."""
    s = np.random.default_rng(seed).uniform(-box, box, size=(n, 2))
    out = [s]
    for _ in range(length):
        s = step(s)
        out.append(s)
    return np.stack(out, axis=1)


class KoopmanAutoencoder(nn.Module):
    def __init__(self, latent: int = 3, hidden: int = 64, linear_decoder: bool = True):
        super().__init__()
        self.encoder = _mlp(2, latent, hidden)
        self.decoder = nn.Linear(latent, 2, bias=False) if linear_decoder else _mlp(latent, 2, hidden)
        self.K = nn.Linear(latent, latent, bias=False)


class KoopmanAutoencoderEnsemble(nn.Module):
    """`members` independent KoopmanAutoencoder networks. Inputs have the shape (members, batch, features)."""

    def __init__(self, members: int, latent: int = 3, hidden: int = 64, linear_decoder: bool = True):
        super().__init__()
        self.hidden, self.linear_decoder = hidden, linear_decoder
        self.encoder = ensemble_mlp(members, 2, latent, hidden)
        self.decoder = (EnsembleLinear(members, latent, 2, bias=False) if linear_decoder
                        else ensemble_mlp(members, latent, 2, hidden))
        self.K = EnsembleLinear(members, latent, latent, bias=False)
        with torch.no_grad():
            self.K.weight.copy_(0.9 * torch.eye(latent).expand(members, latent, latent))

    def member(self, m: int) -> KoopmanAutoencoder:
        net = KoopmanAutoencoder(self.K.weight.shape[1], self.hidden, self.linear_decoder)
        net.encoder = member_mlp(self.encoder, m)
        net.decoder = self.decoder.member(m) if self.linear_decoder else member_mlp(self.decoder, m)
        net.K = self.K.member(m)
        return net


def koopman_losses(net: KoopmanAutoencoderEnsemble, traj: torch.Tensor):
    """(reconstruction, prediction, linearity) losses of rollouts from the first state of each trajectory.

    `traj` has the shape (members, batch, horizon + 1, 2). Each loss has one value per member.
    """
    members, batch, steps, _ = traj.shape
    z = net.encoder(traj.reshape(members, batch * steps, 2))
    reconstruction = ((net.decoder(z) - traj.reshape(members, batch * steps, 2)) ** 2).mean(dim=(-2, -1))
    z = z.reshape(members, batch, steps, -1)
    g = z[:, :, 0]
    prediction = linearity = 0.0
    for t in range(1, steps):
        g = net.K(g)
        prediction = prediction + ((net.decoder(g) - traj[:, :, t]) ** 2).mean(dim=(-2, -1))
        linearity = linearity + ((g - z[:, :, t]) ** 2).mean(dim=(-2, -1))
    return reconstruction, prediction / (steps - 1), linearity / (steps - 1)


@dataclass(frozen=True)
class TrainConfig:
    latent: int = 3
    hidden: int = 64
    linear_decoder: bool = True
    n_trajectories: int = 2000
    horizon: int = 20
    iterations: int = 10000
    batch: int = 256
    lr: float = 1e-3
    linearity_weight: float = 0.1
    seed: int = 0


@dataclass
class Spectrum:
    """The eigendecomposition K = V diag(eigenvalues) V^-1 of a trained model, sorted by eigenvalue."""

    net: KoopmanAutoencoder
    eigenvalues: np.ndarray
    V: np.ndarray

    @classmethod
    def of(cls, net: KoopmanAutoencoder) -> Spectrum:
        lam, V = np.linalg.eig(net.K.weight.detach().double().numpy())
        order = np.argsort(lam.real)
        return cls(net, lam[order], V[:, order])

    def eigenfunctions(self, s: np.ndarray) -> np.ndarray:
        """phi_j(s) = (V^-1 E(s))_j, with the shape (..., latent). The scale of each phi_j is arbitrary."""
        with torch.no_grad():
            z = self.net.encoder(torch.as_tensor(s, dtype=torch.float32)).double().numpy()
        return z @ np.linalg.inv(self.V).T

    @property
    def modes(self) -> np.ndarray:
        """C V for a linear decoder C, with the shape (2, latent): state = modes @ eigenfunctions."""
        if not isinstance(self.net.decoder, nn.Linear):
            raise ValueError("Koopman modes are defined here only for a linear decoder")
        return self.net.decoder.weight.detach().double().numpy() @ self.V


def align(learned: np.ndarray, true: np.ndarray) -> tuple[float, float]:
    """The least-squares factor c that scales `learned` onto `true`, and the relative L2 error of c * learned."""
    learned = learned.real
    c = float((learned * true).sum() / (learned * learned).sum())
    return c, float(np.linalg.norm(c * learned - true) / np.linalg.norm(true))


@dataclass
class ExactKoopmanModel:
    net: KoopmanAutoencoder
    losses: list[tuple[float, float, float]] = field(default_factory=list)

    @property
    def spectrum(self) -> Spectrum:
        return Spectrum.of(self.net)


def train(cfg: TrainConfig, members: int = 1, device: str | None = None) -> list[ExactKoopmanModel]:
    """Train `members` networks with different random starts and random batches on one data set. cfg.seed seeds all."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    data = torch.as_tensor(trajectories(cfg.n_trajectories, cfg.horizon, cfg.seed), dtype=torch.float32, device=device)
    net = KoopmanAutoencoderEnsemble(members, cfg.latent, cfg.hidden, cfg.linear_decoder).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.iterations)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    history = []
    for _ in range(cfg.iterations):
        batch = data[torch.randint(len(data), (members, cfg.batch), device=device, generator=gen)]
        rec, pred, lin = koopman_losses(net, batch)
        loss = rec + pred + cfg.linearity_weight * lin
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
        sched.step()
        history.append(torch.stack([rec, pred, lin], dim=-1).detach())
    history = torch.stack(history).cpu().numpy()  # (iterations, members, 3)
    net = net.cpu()
    return [ExactKoopmanModel(net.member(m).eval(), [tuple(r) for r in history[:, m]]) for m in range(members)]
