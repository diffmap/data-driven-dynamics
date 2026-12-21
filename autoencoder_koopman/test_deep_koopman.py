import numpy as np
import torch

from data_driven_dynamics.autoencoder_koopman.deep_koopman import DeepKoopmanEnsemble, TrainConfig, train
from data_driven_dynamics.shared.silverbox import Record, rmse_mv


def _arx_record(n: int = 4000) -> Record:
    rng = np.random.default_rng(6)
    u = rng.normal(size=n)
    y = np.zeros(n)
    for k in range(1, n - 1):
        y[k + 1] = 1.2 * y[k] - 0.5 * y[k - 1] + 0.3 * u[k]
    return Record("arx", u, y, 1.0)


def test_training_on_a_linear_system_gives_a_small_simulation_error():
    rec = _arx_record()

    models = train(rec, TrainConfig(latent=4, horizon=8, iterations=1500, batch=64, lr=3e-3), members=2, device="cpu")

    for model in models:
        assert rmse_mv(rec.y, model.simulate(rec)) < 0.1 * 1e3 * rec.y.std()


def test_simulation_uses_only_the_first_window_and_the_input():
    rec = _arx_record(400)
    [model] = train(rec, TrainConfig(latent=4, horizon=4, iterations=20, batch=16), device="cpu")
    changed = Record("changed", rec.u, rec.y.copy(), 1.0)
    changed.y[100:] += 5.0

    np.testing.assert_allclose(model.simulate(changed)[100:], model.simulate(rec)[100:])


def test_eigenvalues_has_one_value_per_latent_coordinate():
    [model] = train(_arx_record(400), TrainConfig(latent=6, horizon=2, iterations=5, batch=8), device="cpu")

    assert model.eigenvalues.shape == (6,)


def test_each_ensemble_member_matches_its_extracted_network():
    torch.manual_seed(0)
    ens = DeepKoopmanEnsemble(members=2, latent=3, hidden=5)
    x = torch.randn(2, 4, 10)

    g = ens.K(ens.encoder(x))

    for m in range(2):
        net = ens.member(m)
        torch.testing.assert_close(g[m], net.K(net.encoder(x[m])))
