"""Tests for the sbi wrapper in vbi.sbi_inference."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sbi")

from sbi.utils import BoxUniform


@pytest.mark.parametrize("method", ["SNPE", "SNLE", "SNRE"])
def test_train_returns_posterior(method):
    from vbi.sbi_inference import Inference

    torch.manual_seed(0)
    prior = BoxUniform(low=torch.zeros(1), high=torch.ones(1))
    theta = prior.sample((40,))
    x = theta + 0.1 * torch.randn_like(theta)

    posterior = Inference().train(theta, x, prior, method=method)

    log_prob = posterior.potential(theta[:1], x=x[:1])
    assert torch.isfinite(log_prob).all()
