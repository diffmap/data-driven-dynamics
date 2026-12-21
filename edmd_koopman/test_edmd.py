import numpy as np
import pytest

from data_driven_dynamics.edmd_koopman.edmd import RBFDictionary, fit, make_dictionary
from data_driven_dynamics.shared.silverbox import Record, rmse_mv, simulate


def _arx_record(n: int = 3000) -> Record:
    rng = np.random.default_rng(4)
    u = rng.normal(size=n)
    y = np.zeros(n)
    for k in range(1, n - 1):
        y[k + 1] = 1.2 * y[k] - 0.5 * y[k - 1] + 0.3 * u[k]
    return Record("arx", u, y, 1.0)


def test_dictionary_holds_a_constant_the_state_and_one_at_each_center():
    centers = np.array([[0.0, 0.0], [1.0, 2.0]])
    psi = RBFDictionary(centers, width=1.0)

    row = psi(np.array([1.0, 2.0]))[0]

    np.testing.assert_allclose(row, [1.0, 1.0, 2.0, np.exp(-5.0), 1.0])
    assert psi.size == 5


def test_make_dictionary_places_the_requested_number_of_centers():
    X = np.random.default_rng(0).normal(size=(2000, 3))

    psi = make_dictionary(X, n_centers=7)

    assert psi.centers.shape == (7, 3) and psi.width > 0


def test_linear_predictor_is_exact_for_a_linear_system():
    rec = _arx_record()

    model = fit(rec, n_centers=5)

    assert rmse_mv(rec.y, model.simulate_linear(rec)) == pytest.approx(0.0, abs=1e-6)
    assert rmse_mv(rec.y, simulate(model.step, rec)) == pytest.approx(0.0, abs=1e-6)
