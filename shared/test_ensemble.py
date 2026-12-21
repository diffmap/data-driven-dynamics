import torch

from data_driven_dynamics.shared.ensemble import ensemble_mlp, member_mlp


def test_each_member_gives_the_same_output_as_its_extracted_network():
    torch.manual_seed(0)
    ens = ensemble_mlp(members=3, n_in=5, n_out=2, hidden=7)
    x = torch.randn(3, 4, 5)

    out = ens(x)

    for m in range(3):
        torch.testing.assert_close(out[m], member_mlp(ens, m)(x[m]))


def test_the_gradient_of_one_member_loss_reaches_only_that_member():
    torch.manual_seed(0)
    ens = ensemble_mlp(members=2, n_in=3, n_out=1, hidden=4)

    ens(torch.randn(2, 6, 3))[0].sum().backward()

    first = ens[0].weight.grad
    assert first[0].abs().sum() > 0 and first[1].abs().sum() == 0
