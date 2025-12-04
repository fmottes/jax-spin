"""Metropolis-Hastings sampling for Ising models.

This module implements the Metropolis-Hastings algorithm for sampling
from Ising model distributions at finite temperature.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.models import IsingModel


@eqx.filter_jit
def metropolis_chain(
    model: IsingModel,
    n_steps: int = 1000,
    initial_state: jnp.ndarray | None = None,
    temperature: float = 1.0,
    *,
    key: jnp.ndarray,
    return_trajectory: bool = False,
) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
    """Run a Metropolis-Hastings sampling chain.

    Performs sequential single-spin flip proposals with Metropolis acceptance
    criterion based on energy differences.

    Args:
        model (IsingModel): The Ising model to sample from.
        n_steps (int, optional): Number of Metropolis-Hastings steps. Default is 1000.
        initial_state (jnp.ndarray, optional): Initial spin configuration of shape (n_spins,)
            with values in {-1, +1}. If None, random initialization is used.
        temperature (float, optional): Temperature T for the Boltzmann distribution.
            The acceptance probability uses β = 1/T. Default is 1.0.
        key (jnp.ndarray): JAX random key (required, keyword-only argument).
        return_trajectory (bool, optional): If True, return full trajectory of states.
            If False, return only final state. Default is False.

    Returns:
        jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]: When return_trajectory=False,
            returns final state after n_steps updates, shape (n_spins,).
            When return_trajectory=True, returns tuple of (final_state, trajectory) where
            final_state has shape (n_spins,) and trajectory has shape (n_steps, n_spins).

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from jax_spin.models import IsingModel
        >>> from jax_spin.sampling.metropolis import metropolis_chain
        >>>
        >>> # Create a model
        >>> J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        >>> h = jnp.zeros(2)
        >>> model = IsingModel(J=J, h=h)
        >>>
        >>> # Sample at different temperatures
        >>> key = jax.random.PRNGKey(42)
        >>>
        >>> # Low temperature (β = 10): samples concentrate at low energy
        >>> state_cold = metropolis_chain(model, n_steps=1000, temperature=0.1, key=key)
        >>>
        >>> # High temperature (β = 0.1): more exploration
        >>> state_hot = metropolis_chain(model, n_steps=1000, temperature=10.0, key=key)

    Notes:
        The Metropolis-Hastings algorithm:
        1. Propose flip of random spin: s_i -> -s_i
        2. Compute energy change: ΔE = E_new - E_old
        3. Accept with probability: min(1, exp(-β * ΔE))

        At temperature T -> 0, the algorithm samples from the ground state.
        At temperature T -> ∞, the algorithm performs a random walk.
    """
    if initial_state is None:
        key, subkey = jax.random.split(key)
        initial_state = 2 * jax.random.bernoulli(subkey, p=0.5, shape=(model.n_spins,)) - 1

    beta = 1.0 / temperature
    current_energy = model.energy(initial_state)

    def step(carry, args):
        """Single Metropolis-Hastings step."""
        state, energy = carry
        spin_idx, u_accept = args

        # Propose flip
        proposed_state = state.at[spin_idx].set(-state[spin_idx])
        proposed_energy = model.energy(proposed_state)

        # Metropolis acceptance criterion
        delta_E = proposed_energy - energy
        accept_prob = jnp.minimum(1.0, jnp.exp(-beta * delta_E))

        # Accept or reject
        accepted = u_accept < accept_prob
        new_state = jax.lax.select(accepted, proposed_state, state)
        new_energy = jax.lax.select(accepted, proposed_energy, energy)

        return (new_state, new_energy), new_state

    # Pre-generate random choices
    key_idx, key_accept = jax.random.split(key)
    spin_idxs = jax.random.choice(key_idx, model.n_spins, shape=(n_steps,), replace=True)
    u_accepts = jax.random.uniform(key_accept, shape=(n_steps,))

    # Run the chain
    (final_state, _), trajectory = jax.lax.scan(
        step, (initial_state, current_energy), (spin_idxs, u_accepts)
    )

    if return_trajectory:
        return final_state, trajectory
    else:
        return final_state


@eqx.filter_jit
def sample_chain_thinned(
    model: IsingModel,
    n_samples: int,
    burn_in: int = 1000,
    thinning: int = 10,
    initial_state: jnp.ndarray | None = None,
    temperature: float = 1.0,
    *,
    key: jnp.ndarray,
) -> jnp.ndarray:
    """Sample states from a single Markov chain with burn-in and thinning.

    Performs sequential sampling from a single chain, retaining every `thinning`-th
    state after an initial burn-in period. This provides better exploration than
    parallel sampling from a single thermalized state.

    Args:
        model (IsingModel): The Ising model to sample from.
        n_samples (int): Number of samples to retain.
        burn_in (int, optional): Number of burn-in steps before collecting samples.
            Default is 1000.
        thinning (int, optional): Number of steps between retained samples to reduce
            autocorrelation. Default is 10.
        initial_state (jnp.ndarray, optional): Initial spin configuration. If None,
            random initialization.
        temperature (float, optional): Sampling temperature. Default is 1.0.
        key (jnp.ndarray): JAX random key (required, keyword-only argument).

    Returns:
        jnp.ndarray: Array of samples with shape (n_samples, n_spins).

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from jax_spin.models import IsingModel
        >>> from jax_spin.sampling.metropolis import sample_chain_thinned
        >>>
        >>> # Create model
        >>> J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        >>> h = jnp.zeros(2)
        >>> model = IsingModel(J=J, h=h)
        >>>
        >>> # Generate samples at low temperature
        >>> key = jax.random.PRNGKey(42)
        >>> samples = sample_chain_thinned(
        ...     model, n_samples=100, temperature=0.5, key=key
        ... )

    Notes:
        Total number of MH steps = burn_in + n_samples * thinning

        This implementation uses sequential sampling from a single chain rather than
        parallel sampling from the same starting point, which provides better
        exploration of the state space and less biased estimates.
    """
    if initial_state is None:
        key, subkey = jax.random.split(key)
        initial_state = 2 * jax.random.bernoulli(subkey, p=0.5, shape=(model.n_spins,)) - 1

    # Burn-in phase
    key, key_burn = jax.random.split(key)
    state = metropolis_chain(
        model,
        n_steps=burn_in,
        initial_state=initial_state,
        temperature=temperature,
        key=key_burn,
        return_trajectory=False,
    )

    beta = 1.0 / temperature
    current_energy = model.energy(state)

    def step_fn(carry, key_i):
        """Run thinning steps and return the final state."""
        state, energy = carry

        # Pre-generate random choices for this thinning segment
        key_idx, key_accept = jax.random.split(key_i)
        spin_idxs = jax.random.choice(key_idx, model.n_spins, shape=(thinning,), replace=True)
        u_accepts = jax.random.uniform(key_accept, shape=(thinning,))

        def inner_step(carry_inner, args):
            """Single Metropolis-Hastings step."""
            state_inner, energy_inner = carry_inner
            spin_idx, u_accept = args

            # Propose flip
            proposed_state = state_inner.at[spin_idx].set(-state_inner[spin_idx])
            proposed_energy = model.energy(proposed_state)

            # Metropolis acceptance criterion
            delta_E = proposed_energy - energy_inner
            accept_prob = jnp.minimum(1.0, jnp.exp(-beta * delta_E))

            # Accept or reject
            accepted = u_accept < accept_prob
            new_state = jax.lax.select(accepted, proposed_state, state_inner)
            new_energy = jax.lax.select(accepted, proposed_energy, energy_inner)

            return (new_state, new_energy), None

        # Run thinning steps
        (new_state, new_energy), _ = jax.lax.scan(
            inner_step, (state, energy), (spin_idxs, u_accepts)
        )

        return (new_state, new_energy), new_state

    # Generate keys for each sampling segment
    keys = jax.random.split(key, n_samples)

    # Run the chain, collecting one sample per thinning interval
    _, samples = jax.lax.scan(step_fn, (state, current_energy), keys)

    return samples


# Backward compatibility alias (deprecated)
sample_ensemble = sample_chain_thinned


def compute_acceptance_rate(
    model: IsingModel,
    n_steps: int = 10000,
    temperature: float = 1.0,
    *,
    key: jnp.ndarray,
) -> float:
    """Compute the acceptance rate of Metropolis-Hastings sampling.

    This diagnostic tool helps tune the sampling parameters.

    Args:
        model (IsingModel): The Ising model.
        n_steps (int, optional): Number of steps to run. Default is 10000.
        temperature (float, optional): Sampling temperature. Default is 1.0.
        key (jnp.ndarray): JAX random key.

    Returns:
        float: Fraction of proposed moves that were accepted.

    Examples:
        >>> from jax_spin.sampling.metropolis import compute_acceptance_rate
        >>> acceptance = compute_acceptance_rate(model, temperature=1.0, key=key)
        >>> print(f"Acceptance rate: {acceptance:.2%}")

    Notes:
        Typical acceptance rates:
        - Too high (>90%): Temperature may be too high, consider lowering
        - Optimal (20-50%): Good exploration-exploitation balance
        - Too low (<10%): Temperature may be too low, or system is frustrated
    """
    key, subkey = jax.random.split(key)
    initial_state = 2 * jax.random.bernoulli(subkey, p=0.5, shape=(model.n_spins,)) - 1

    beta = 1.0 / temperature
    current_energy = model.energy(initial_state)

    def step(carry, args):
        state, energy, n_accepted = carry
        spin_idx, u_accept = args

        # Propose flip
        proposed_state = state.at[spin_idx].set(-state[spin_idx])
        proposed_energy = model.energy(proposed_state)

        # Acceptance probability
        delta_E = proposed_energy - energy
        accept_prob = jnp.minimum(1.0, jnp.exp(-beta * delta_E))

        # Accept or reject
        accepted = u_accept < accept_prob
        new_state = jax.lax.select(accepted, proposed_state, state)
        new_energy = jax.lax.select(accepted, proposed_energy, energy)
        new_n_accepted = n_accepted + accepted

        return (new_state, new_energy, new_n_accepted), None

    # Pre-generate random choices
    key_idx, key_accept = jax.random.split(key)
    spin_idxs = jax.random.choice(key_idx, model.n_spins, shape=(n_steps,), replace=True)
    u_accepts = jax.random.uniform(key_accept, shape=(n_steps,))

    # Run chain and count acceptances
    (_, _, n_accepted), _ = jax.lax.scan(
        step, (initial_state, current_energy, 0), (spin_idxs, u_accepts)
    )

    return n_accepted / n_steps
