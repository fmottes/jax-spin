import jax
import jax.numpy as jnp
import pytest

from jax_spin import sampling as smp
from jax_spin.models import Ising


@pytest.fixture
def ising_model():
    J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
    h = jnp.array([0.5, -0.5])
    return Ising(J=J, h=h)


def test_evolve_trajectory_shape(ising_model):
    n_steps = 50
    key = jax.random.PRNGKey(0)
    initial = jnp.array([1, -1], dtype=jnp.int8)

    trajectory = smp.advance_chain(
        ising_model,
        n_steps=n_steps,
        initial_state=initial,
        return_trajectory=True,
        key=key,
        kernel=smp.GibbsKernel(),
    )
    final_state = smp.advance_chain(
        ising_model,
        n_steps=n_steps,
        initial_state=initial,
        key=key,
        kernel=smp.GibbsKernel(),
    )
    assert trajectory.shape == (n_steps + 1, ising_model.n_spins)
    assert final_state.shape == (ising_model.n_spins,)
    assert jnp.array_equal(trajectory[0], initial)
    assert jnp.array_equal(trajectory[-1], final_state)

    traj_site = smp.advance_chain(
        ising_model,
        n_steps=n_steps,
        initial_state=initial,
        return_trajectory=True,
        key=key,
        kernel=smp.GibbsKernel(sweep_units=False),
    )
    final_site = smp.advance_chain(
        ising_model,
        n_steps=n_steps,
        initial_state=initial,
        key=key,
        kernel=smp.GibbsKernel(sweep_units=False),
    )
    assert traj_site.shape == (n_steps + 1, ising_model.n_spins)
    assert final_site.shape == (ising_model.n_spins,)
    assert jnp.array_equal(traj_site[0], initial)
    assert jnp.array_equal(traj_site[-1], final_site)

    traj_zero = smp.advance_chain(
        ising_model,
        n_steps=0,
        initial_state=initial,
        return_trajectory=True,
        key=key,
        kernel=smp.GibbsKernel(),
    )
    assert traj_zero.shape == (1, ising_model.n_spins)
    assert jnp.array_equal(traj_zero[0], initial)
