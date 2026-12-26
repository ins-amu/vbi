"""Tests for the duplicates of the PyTorch reduced Wong-Wang model."""

import numpy as np
import pytest

# Try to import torch - skip tests if not available
try:
    import torch
    from vbi.models.pytorch.rww import RWW_sde
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

pytestmark = pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not available")

WEIGHTS = np.array([
    [0.0, 0.5, 0.2],
    [0.3, 0.0, 0.4],
    [0.1, 0.6, 0.0],
])


def simulate(G, n_dup, method):
    """Return S with shape (n_nodes, n_sim, n_dup, n_times)."""
    model = RWW_sde({
        "weights": WEIGHTS,
        "G": np.reshape(G, (1, -1)),
        "n_sim": len(G),
        "sigma": 0.005,
        "integration_method": method,
        "t_end": 1.0,
        "t_cut": 0.0,
        "tr": 0.5,
        "warmup_steps": 0,
        "seed": 1,
        "device": "cpu",
    })
    S = model.run(n_dup=n_dup, verbose=False, record_neural=True)["S"].numpy()
    return S.reshape(S.shape[0], len(G), n_dup, -1)


@pytest.mark.parametrize("method", ["euler", "heun"])
@pytest.mark.parametrize("n_sim, n_dup", [(1, 3), (2, 3), (3, 3), (4, 3), (6, 3)])
def test_duplicates_of_a_set_have_different_noise(method, n_sim, n_dup):
    """No two duplicates of a parameter set are the same simulation."""
    S = simulate(np.linspace(0.1, 1.0, n_sim), n_dup, method)
    for s in range(n_sim):
        assert len(np.unique(S[:, s, :, -1], axis=1).T) == n_dup


@pytest.mark.parametrize("method", ["euler", "heun"])
def test_batch_matches_separate_runs(method):
    """Each parameter set gives the same duplicates in a batch and alone."""
    G = [0.1, 0.5, 1.0]
    batch = simulate(G, 4, method)
    for s, value in enumerate(G):
        alone = simulate([value], 4, method)
        np.testing.assert_allclose(batch[:, s], alone[:, 0], rtol=1e-4)
