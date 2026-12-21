import numpy as np
import torch

from data_driven_dynamics.autoencoder_koopman.exact_koopman import (
    TRUE_EIGENVALUES,
    TRUE_MODES,
    KoopmanAutoencoderEnsemble,
    TrainConfig,
    align,
    step,
    train,
    true_eigenfunctions,
)

STATES = np.random.default_rng(9).uniform(-2, 2, size=(2000, 2))


def test_analytic_eigenfunctions_and_modes_are_exact():
    phi = true_eigenfunctions(STATES)

    np.testing.assert_allclose(true_eigenfunctions(step(STATES)), phi * TRUE_EIGENVALUES, atol=1e-12)
    np.testing.assert_allclose(phi @ TRUE_MODES.T, STATES, atol=1e-12)


def test_linear_decoder_recovers_the_eigenvalues_and_eigenfunctions():
    """The tolerance 0.004 is less than half the gap between 0.8 and 0.81, so the 2 eigenvalues must separate.

    The L2 check of phi_0.8 = y - 50 x^2 is weak: the x^2 term dominates the norm, so the check does not see an error in
    the y coefficient (0.886 in place of 1 in the notebook run). The y-mode of lambda_0.81 is 0.5 / (lambda_0.81 -
    lambda_0.8). The eigenvalue check bounds the gap to [0.002, 0.018], so it bounds that mode only to [28, 250].
    """
    [model] = train(TrainConfig(), device="cpu")
    spectrum = model.spectrum

    np.testing.assert_allclose(spectrum.eigenvalues.imag, 0.0, atol=1e-9)
    np.testing.assert_allclose(spectrum.eigenvalues.real, TRUE_EIGENVALUES, atol=0.004)
    phi, true_phi = spectrum.eigenfunctions(STATES), true_eigenfunctions(STATES)
    for j in range(3):
        assert align(phi[:, j], true_phi[:, j])[1] < 0.01


def test_each_ensemble_member_matches_its_extracted_network():
    torch.manual_seed(0)
    ens = KoopmanAutoencoderEnsemble(members=2, latent=3, hidden=5)
    s = torch.randn(2, 4, 2)

    out = ens.decoder(ens.K(ens.encoder(s)))

    for m in range(2):
        net = ens.member(m)
        torch.testing.assert_close(out[m], net.decoder(net.K(net.encoder(s[m]))))
