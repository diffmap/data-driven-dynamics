import numpy as np
import pytest
import torch

from data_driven_dynamics.neural_narx.narx import NARXEnsemble, NARXNet, TrainConfig, rollout_loss, train
from data_driven_dynamics.shared.silverbox import NY, Record, rmse_mv, simulate


def _arx_record(n: int = 4000) -> Record:
    rng = np.random.default_rng(5)
    u = rng.normal(size=n)
    y = np.zeros(n)
    for k in range(1, n - 1):
        y[k + 1] = 1.2 * y[k] - 0.5 * y[k - 1] + 0.3 * u[k]
    return Record("arx", u, y, 1.0)


class _TrueMap(torch.nn.Module):
    def forward(self, z):
        return 1.2 * z[..., 0] - 0.5 * z[..., 1] + 0.3 * z[..., NY]


def test_rollout_loss_is_zero_for_the_true_map_at_any_horizon():
    rec = _arx_record()
    y, u = torch.tensor(rec.y), torch.tensor(rec.u)
    starts = torch.tensor([[20, 500, 3000]])

    for horizon in (1, 16):
        assert float(rollout_loss(_TrueMap(), y, u, starts, horizon)[0]) == pytest.approx(0.0, abs=1e-20)


def test_horizon_one_equals_the_one_step_error():
    torch.manual_seed(0)
    net = NARXNet(hidden=8)
    y, u = torch.randn(200), torch.randn(200)
    starts = torch.tensor([15, 40, 90])
    lags = torch.arange(NY)

    z = torch.cat([y[starts[:, None] - lags], u[starts[:, None] - lags]], dim=1)
    one_step = ((net(z) - y[starts + 1]) ** 2).mean()

    assert float(rollout_loss(net, y, u, starts[None], 1)[0]) == pytest.approx(float(one_step))


def test_training_on_a_linear_system_gives_a_small_simulation_error():
    rec = _arx_record()

    models = train(rec, TrainConfig(hidden=8, horizon=8, iterations=2000, batch=64, lr=3e-3), members=2, device="cpu")

    for model in models:
        assert rmse_mv(rec.y, simulate(model.step, rec)) < 0.05 * 1e3 * rec.y.std()


def test_each_ensemble_member_matches_its_extracted_network():
    torch.manual_seed(0)
    ens = NARXEnsemble(members=3, hidden=6)
    z = torch.randn(3, 5, 2 * NY)

    out = ens(z)

    for m in range(3):
        torch.testing.assert_close(out[m], ens.member(m, hidden=6)(z[m]))
