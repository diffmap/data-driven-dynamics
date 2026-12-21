import numpy as np
import pytest

from data_driven_dynamics.shared.silverbox import NY, Record, regressors, rmse_mv, simulate, window


def _toy_record(n: int = 200) -> Record:
    rng = np.random.default_rng(0)
    u = rng.normal(size=n)
    y = np.zeros(n)
    for k in range(n - 1):
        y[k + 1] = 0.5 * y[k] - 0.2 * y[k - 1] + 0.3 * u[k] if k >= 1 else 0.3 * u[k]
    return Record("toy", u, y, 1.0)


def test_window_orders_the_newest_sample_first():
    u = np.arange(100.0, 120.0)
    y = np.arange(20.0)

    z = window(u, y, 15)

    assert z[:3].tolist() == [15.0, 14.0, 13.0]
    assert z[NY : NY + 2].tolist() == [115.0, 114.0]


def test_regressors_row_matches_the_window_and_the_target_is_the_next_output():
    rec = _toy_record()

    x, target = regressors(rec)

    np.testing.assert_array_equal(x[0], window(rec.u, rec.y, 9))
    assert target[0] == rec.y[10]
    assert len(target) == len(rec.y) - 10


def test_simulate_with_the_true_map_reproduces_the_record():
    rec = _toy_record()

    y_sim = simulate(lambda z: 0.5 * z[0] - 0.2 * z[1] + 0.3 * z[NY], rec)

    assert rmse_mv(rec.y, y_sim) == pytest.approx(0.0, abs=1e-9)


def test_a_diverging_simulation_gives_infinite_rmse():
    rec = _toy_record()

    y_sim = simulate(lambda z: 3.0 * z[0] + 1.0, rec)

    assert rmse_mv(rec.y, y_sim) == float("inf")
