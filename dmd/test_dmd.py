import numpy as np
import pytest
from pydmd import DMDc as PyDMDc

from data_driven_dynamics.dmd.dmd import continuous_modes, fit_dmdc

A_TRUE = np.array([[0.9, -0.2], [0.1, 0.8]])
B_TRUE = np.array([[0.5], [0.0]])


def _linear_snapshots(n_steps: int = 400):
    rng = np.random.default_rng(1)
    u = rng.normal(size=(1, n_steps))
    x = np.zeros((2, n_steps + 1))
    x[:, 0] = [1.0, -1.0]
    for k in range(n_steps):
        x[:, k + 1] = A_TRUE @ x[:, k] + B_TRUE @ u[:, k]
    return x, u


def test_full_rank_dmdc_recovers_a_and_b_of_a_noise_free_linear_system():
    x, u = _linear_snapshots()

    G, _ = fit_dmdc(x[:, :-1], x[:, 1:], u)

    np.testing.assert_allclose(G[:, :2], A_TRUE, atol=1e-10)
    np.testing.assert_allclose(G[:, 2:], B_TRUE, atol=1e-10)


def test_eigenvalues_match_pydmd_dmdc():
    x, u = _linear_snapshots()
    G, _ = fit_dmdc(x[:, :-1], x[:, 1:], u)

    reference = PyDMDc(svd_rank=-1).fit(x, u).eigs

    np.testing.assert_allclose(np.sort_complex(np.linalg.eigvals(G[:, :2])), np.sort_complex(reference), atol=1e-8)


def test_continuous_modes_of_a_damped_oscillator():
    dt, freq_hz, zeta = 0.01, 5.0, 0.1
    wn = 2 * np.pi * freq_hz / np.sqrt(1 - zeta**2)
    s = -zeta * wn + 1j * 2 * np.pi * freq_hz

    freq, damping = continuous_modes(np.array([np.exp(s * dt)]), dt)

    assert freq[0] == pytest.approx(5.0)
    assert damping[0] == pytest.approx(0.1)
