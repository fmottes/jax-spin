import jax
import jax.numpy as jnp
import pytest

from ising_lib.models.ising import IsingModel
from ising_lib.samplers.gibbs import gibbs_chain


@pytest.fixture
def ising_model():
    J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
    h = jnp.array([0.5, -0.5])
    return IsingModel(J=J, h=h)


def test_gibbs_chain_trajectory_shape(ising_model):
    n_steps = 100
    key = jax.random.PRNGKey(0)
    trajectory = gibbs_chain(ising_model, n_steps=n_steps, key=key)
    assert trajectory.shape == (n_steps, ising_model.n_spins)
