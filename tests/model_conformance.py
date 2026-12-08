"""Shared conformance helpers for binary energy models."""

import equinox as eqx
import jax.numpy as jnp

from jax_spin.models import EnergyModel


class OracleIsingModel(EnergyModel):
    """Pairwise model intentionally relying on all default protocol methods."""

    J: jnp.ndarray
    h: jnp.ndarray

    @property
    def n_spins(self) -> int:
        return self.h.shape[0]

    def energy(self, state: jnp.ndarray) -> jnp.ndarray:
        return -0.5 * state @ self.J @ state - self.h @ state


@eqx.filter_jit
def _check_single_state(
    model: EnergyModel,
    state: jnp.ndarray,
    idxs: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    logits = model.conditional_logits(state)
    base_energy = model.energy(state)

    def _per_site(idx: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        scalar_logit = model.conditional_logit(state, idx)
        flipped = state.at[idx].set(-state[idx])
        brute_force = model.energy(flipped) - base_energy
        e_diff = model.energy_diff(state, idx)
        return scalar_logit, brute_force, e_diff

    scalar_logits, brute_forces, e_diffs = eqx.filter_vmap(_per_site)(idxs)
    return logits, scalar_logits, brute_forces, e_diffs


def assert_model_conforms(model: EnergyModel, states: jnp.ndarray) -> None:
    """Check the exact single-site protocol against brute-force energies."""
    idxs = jnp.arange(model.n_spins)
    batch_energies = model.batch_energy(states)
    vmap_energies = eqx.filter_vmap(model.energy)(states)
    assert batch_energies.shape == (states.shape[0],)
    assert jnp.allclose(batch_energies, vmap_energies, atol=1e-5)
    for state in states:
        logits, scalar_logits, brute_forces, e_diffs = _check_single_state(
            model, state, idxs
        )
        assert jnp.allclose(logits, scalar_logits, atol=1e-6)
        assert jnp.allclose(e_diffs, brute_forces, atol=1e-6)
        assert jnp.allclose(e_diffs, state * scalar_logits, atol=1e-6)
