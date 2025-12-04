"""Gibbs sampling (Glauber dynamics) for Ising models.

This module implements Gibbs sampling, also known as Glauber dynamics,
for sampling from Ising model distributions.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.models import IsingModel


@eqx.filter_jit
def gibbs_chain(
    model: IsingModel,
    n_steps: int = 1000,
    initial_state: jnp.ndarray | None = None,
    *,
    key: jnp.ndarray,
    clamp_spins: dict[int, int] | None = None,
    return_trajectory: bool = False,
) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
    """Run a Gibbs sampling chain using Glauber dynamics.

    Performs sequential single-spin flip updates according to the
    conditional probability P(s_i | s_{-i}).

    Args:
        model (IsingModel): The Ising model to sample from.
        n_steps (int, optional): Number of Gibbs update steps. Default is 1000.
        initial_state (jnp.ndarray, optional): Initial spin configuration of shape (n_spins,)
            with values in {-1, +1}. If None, random initialization is used.
        key (jnp.ndarray): JAX random key (required, keyword-only argument).
        clamp_spins (Dict[int, int], optional): Dictionary mapping spin indices to their
            clamped values. Clamped spins are held fixed and not updated.
            Example: {0: 1, 3: -1} clamps spin 0 to +1 and spin 3 to -1.
        return_trajectory (bool, optional): If True, return full trajectory of states
            after each update. If False, return only the final state. Default is False.

    Returns:
        jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]: When return_trajectory=False,
            returns final state after n_steps updates, shape (n_spins,).
            When return_trajectory=True, returns tuple of (final_state, trajectory) where
            final_state has shape (n_spins,) and trajectory has shape (n_steps, n_spins).

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from jax_spin.models import IsingModel
        >>> from jax_spin.sampling.gibbs import gibbs_chain
        >>>
        >>> # Create a simple model
        >>> J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        >>> h = jnp.zeros(2)
        >>> model = IsingModel(J=J, h=h)
        >>>
        >>> # Sample
        >>> key = jax.random.PRNGKey(42)
        >>> final_state = gibbs_chain(model, n_steps=1000, key=key)
        >>>
        >>> # With clamped spins
        >>> final_state = gibbs_chain(
        ...     model, n_steps=1000, key=key, clamp_spins={0: 1}
        ... )
        >>>
        >>> # Return full trajectory
        >>> final_state, trajectory = gibbs_chain(
        ...     model, n_steps=1000, key=key, return_trajectory=True
        ... )

    Notes:
        The conditional probability for a spin flip is:
        P(s_i = +1 | s_{-i}) = sigmoid(2 * h_loc(i))
        where h_loc(i) = h_i + sum_j J_ij * s_j
    """
    if initial_state is None:
        key, subkey = jax.random.split(key)
        initial_state = 2 * jax.random.bernoulli(subkey, p=0.5, shape=(model.n_spins,)) - 1

    # Apply clamping to initial state
    if clamp_spins is not None:
        for idx, val in clamp_spins.items():
            initial_state = initial_state.at[idx].set(val)

    def cond_prob_plus_one(state: jnp.ndarray, i: int) -> float:
        """Conditional probability P(s_i = +1 | s_{-i})."""
        h_loc = model.local_field(state, i)
        return jax.nn.sigmoid(2 * h_loc)

    # Create boolean mask for clamped spins
    if clamp_spins is not None:
        is_clamped = jnp.zeros(model.n_spins, dtype=bool)
        for idx in clamp_spins:
            is_clamped = is_clamped.at[idx].set(True)
    else:
        is_clamped = jnp.zeros(model.n_spins, dtype=bool)

    def step(state, args):
        """Single Gibbs update step."""
        spin_idx, u_flip = args

        # Only update if spin is not clamped
        should_update = ~is_clamped[spin_idx]

        p_plus = cond_prob_plus_one(state, spin_idx)
        new_spin = jax.lax.select(u_flip < p_plus, 1, -1)

        # Conditionally update: if clamped, keep old value; otherwise use new value
        state = jax.lax.select(
            should_update,
            state.at[spin_idx].set(new_spin),
            state,
        )

        return state, state

    # Pre-generate random choices for efficiency
    # Sample from all spins (clamped spins will just be skipped in the update)
    key_idx, key_uniform = jax.random.split(key)
    spin_idxs = jax.random.choice(key_idx, model.n_spins, shape=(n_steps,), replace=True)
    u_random = jax.random.uniform(key_uniform, shape=(n_steps,))

    # Run the chain
    final_state, trajectory = jax.lax.scan(step, initial_state, (spin_idxs, u_random))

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
    *,
    key: jnp.ndarray,
    clamp_spins: dict[int, int] | None = None,
) -> jnp.ndarray:
    """Sample states from a single Markov chain with burn-in and thinning.

    Performs sequential sampling from a single chain using Gibbs sampling,
    retaining every `thinning`-th state after an initial burn-in period.
    This provides better exploration than parallel sampling from a single
    thermalized state.

    Args:
        model (IsingModel): The Ising model to sample from.
        n_samples (int): Number of samples to retain.
        burn_in (int, optional): Number of burn-in steps to reach equilibrium
            before sampling. Default is 1000.
        thinning (int, optional): Number of steps between retained samples
            to reduce autocorrelation. Default is 10.
        initial_state (jnp.ndarray, optional): Initial spin configuration. If None,
            random initialization.
        key (jnp.ndarray): JAX random key (required, keyword-only argument).
        clamp_spins (Dict[int, int], optional): Dictionary of clamped spins {index: value}.

    Returns:
        jnp.ndarray: Array of samples with shape (n_samples, n_spins).

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from jax_spin.models import IsingModel
        >>> from jax_spin.sampling.gibbs import sample_chain_thinned
        >>>
        >>> # Create model
        >>> J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        >>> h = jnp.zeros(2)
        >>> model = IsingModel(J=J, h=h)
        >>>
        >>> # Generate samples
        >>> key = jax.random.PRNGKey(42)
        >>> samples = sample_chain_thinned(
        ...     model, n_samples=100, burn_in=1000, thinning=10, key=key
        ... )
        >>> print(samples.shape)  # (100, 2)

    Notes:
        Total number of Gibbs steps = burn_in + n_samples * thinning

        The samples are (approximately) independent draws from the Boltzmann
        distribution P(s) ∝ exp(-H(s)), assuming sufficient burn-in and thinning.

        This implementation uses sequential sampling from a single chain rather than
        parallel sampling from the same starting point, which provides better
        exploration of the state space and less biased estimates.
    """
    if initial_state is None:
        key, subkey = jax.random.split(key)
        initial_state = 2 * jax.random.bernoulli(subkey, p=0.5, shape=(model.n_spins,)) - 1

    # Apply clamping to initial state
    if clamp_spins is not None:
        for idx, val in clamp_spins.items():
            initial_state = initial_state.at[idx].set(val)

    # Burn-in phase
    key, key_burn = jax.random.split(key)
    state = gibbs_chain(
        model,
        n_steps=burn_in,
        initial_state=initial_state,
        key=key_burn,
        clamp_spins=clamp_spins,
        return_trajectory=False,
    )

    def cond_prob_plus_one(state_inner: jnp.ndarray, i: int) -> float:
        """Conditional probability P(s_i = +1 | s_{-i})."""
        h_loc = model.local_field(state_inner, i)
        return jax.nn.sigmoid(2 * h_loc)

    # Create boolean mask for clamped spins
    if clamp_spins is not None:
        is_clamped = jnp.zeros(model.n_spins, dtype=bool)
        for idx in clamp_spins:
            is_clamped = is_clamped.at[idx].set(True)
    else:
        is_clamped = jnp.zeros(model.n_spins, dtype=bool)

    def step_fn(state, key_i):
        """Run thinning steps and return the final state."""
        # Pre-generate random choices for this thinning segment
        key_idx, key_uniform = jax.random.split(key_i)
        spin_idxs = jax.random.choice(key_idx, model.n_spins, shape=(thinning,), replace=True)
        u_random = jax.random.uniform(key_uniform, shape=(thinning,))

        def inner_step(state_inner, args):
            """Single Gibbs update step."""
            spin_idx, u_flip = args

            # Only update if spin is not clamped
            should_update = ~is_clamped[spin_idx]

            p_plus = cond_prob_plus_one(state_inner, spin_idx)
            new_spin = jax.lax.select(u_flip < p_plus, 1, -1)

            # Conditionally update: if clamped, keep old value; otherwise use new value
            state_inner = jax.lax.select(
                should_update,
                state_inner.at[spin_idx].set(new_spin),
                state_inner,
            )

            return state_inner, None

        # Run thinning steps
        new_state, _ = jax.lax.scan(inner_step, state, (spin_idxs, u_random))

        return new_state, new_state

    # Generate keys for each sampling segment
    keys = jax.random.split(key, n_samples)

    # Run the chain, collecting one sample per thinning interval
    _, samples = jax.lax.scan(step_fn, state, keys)

    return samples


# Backward compatibility alias (deprecated)
sample_ensemble = sample_chain_thinned
