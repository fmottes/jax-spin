"""Base interfaces for equilibrium and kinetic binary spin models."""

from abc import ABC, abstractmethod
from typing import ClassVar, Self, cast

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.models._validation import (
    gibbs_plus_prob,
    pack_clamp_spins,
    validate_temperature,
)


def _kinetic_draw_next(
    model: 'KineticModel',
    state: jnp.ndarray,
    beta: jnp.ndarray,
    is_clamped: jnp.ndarray,
    clamped_values: jnp.ndarray,
    key: jnp.ndarray,
) -> jnp.ndarray:
    """Draw one synchronous next state from ``model`` with optional spin clamping."""
    raw_logits = model.conditional_logits(state)
    draws = jax.random.bernoulli(key, gibbs_plus_prob(raw_logits, beta))
    sampled = jnp.where(draws, jnp.int8(1), jnp.int8(-1))
    return jnp.where(is_clamped, clamped_values, sampled)


class SpinModel(eqx.Module, ABC):
    """Root abstract base class for all binary spin models over ``{-1, +1}^N``.

    Subclasses belong to one of two mathematical families:

    - :class:`EnergyModel`: equilibrium energy-based models defining
      ``P(s) = Z^{-1} exp(-H(s))``.
    - :class:`KineticModel`: discrete-time synchronous Markov chains defining
      normalized transition kernels ``P(s' | s) = prod_i sigma(s'_i * logit_i(s))``.
    """

    unpenalized_fields: ClassVar[tuple[str, ...]] = ('h',)
    symmetric_couplings: ClassVar[bool] = False

    @property
    @abstractmethod
    def n_spins(self) -> int:
        """Return the number of spins."""

    @abstractmethod
    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        """Compute per-site conditional log-odds ``log P(+1) - log P(-1)``.

        For :class:`EnergyModel`, ``state`` is a 1D configuration ``(N,)`` and the
        returned array has shape ``(N,)`` representing equilibrium conditionals
        ``log P(s_i=+1 | s_{-i}) - log P(s_i=-1 | s_{-i})``.
        For :class:`KineticModel`, ``state`` has shape ``(..., N)`` and the
        returned array has shape ``(..., N)`` representing one-step transition
        log-odds ``log P(s'_i=+1 | s) - log P(s'_i=-1 | s)``.
        """

    def project_invariants(self) -> Self:
        """Project model parameters back onto structural invariants."""
        return self

    def project_gradient(self, grad: Self) -> Self:
        """Project a parameter gradient onto the tangent space of structural invariants."""
        return grad


class EnergyModel(SpinModel, ABC):
    """Abstract base class for equilibrium binary energy-based models over ``{-1, +1}``."""

    @abstractmethod
    def energy(self, state: jnp.ndarray) -> jnp.ndarray:
        """Compute the energy of one spin configuration."""

    def exact_log_partition(self) -> jnp.ndarray | None:
        """Return a differentiable exact log normalizer when available."""
        return None

    def batch_energy(self, states: jnp.ndarray) -> jnp.ndarray:
        """Compute energies for a batch of spin configurations of shape ``(M, N)``.

        Defaults to ``eqx.filter_vmap(self.energy)(states)``; concrete models
        may override this with vectorized BLAS/gather implementations.
        """
        return cast(jnp.ndarray, eqx.filter_vmap(self.energy)(states))

    def conditional_logit(
        self, state: jnp.ndarray, idx: int | jnp.ndarray
    ) -> jnp.ndarray:
        """Compute ``log P(s_idx=+1|rest) - log P(s_idx=-1|rest)``.

        The generic implementation is an exact oracle requiring two energy
        evaluations. Concrete models should override it on sampler hot paths.
        """
        plus = state.at[idx].set(1)
        minus = state.at[idx].set(-1)
        return self.energy(minus) - self.energy(plus)

    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        """Compute the conditional logit at every site."""
        return cast(
            jnp.ndarray,
            eqx.filter_vmap(lambda idx: self.conditional_logit(state, idx))(
                jnp.arange(self.n_spins)
            ),
        )

    def energy_diff(self, state: jnp.ndarray, idx: int | jnp.ndarray) -> jnp.ndarray:
        """Compute the energy change caused by flipping one spin."""
        return state[idx] * self.conditional_logit(state, idx)

    def neg_log_pseudolikelihood(self, state: jnp.ndarray) -> jnp.ndarray:
        """Compute the summed negative log conditional probabilities."""
        return jnp.sum(jax.nn.softplus(-state * self.conditional_logits(state)))


class KineticModel(SpinModel, ABC):
    r"""Abstract base class for discrete-time synchronous kinetic spin Markov chains.

    Subclasses implement :attr:`n_spins` and :meth:`conditional_logits`, defining
    the factorized one-step transition distribution:

    .. math::
        P(s(t+1) \mid s(t)) = \prod_{i=1}^N \sigma\!\Big(
            s_i(t+1)\,\operatorname{logit}_i(s(t))
        \Big),

    where :math:`\operatorname{logit}_i(s) = \log P(s'_i = +1 \mid s) - \log P(s'_i = -1 \mid s)`.
    Use :func:`jax_spin.evolve` for trajectory rollouts, :func:`jax_spin.log_transition_prob`
    and :func:`jax_spin.transition_nll` for likelihood evaluation, and :func:`jax_spin.fit`
    (or :class:`~jax_spin.inference.KineticMLE`) for inference.
    """

    def _validate_state_dim(self, state: jnp.ndarray, name: str = 'state') -> None:
        if state.ndim < 1 or state.shape[-1] != self.n_spins:
            raise ValueError(
                f'{name} must have shape (..., {self.n_spins}), got {state.shape}'
            )

    def log_transition_prob(
        self,
        state_t: jnp.ndarray,
        state_next: jnp.ndarray,
    ) -> jnp.ndarray:
        r"""Compute exact log transition probability :math:`\log P(s(t+1) \mid s(t))`.

        Args:
            state_t: Current state(s) of shape ``(N,)`` or ``(..., N)``.
            state_next: Next state(s) of the same shape as ``state_t``.

        Returns:
            Log transition probability (in nats), scalar for 1D inputs or shape
            ``(...)`` for batched inputs.
        """
        state_t_arr = jnp.asarray(state_t)
        state_next_arr = jnp.asarray(state_next)
        self._validate_state_dim(state_t_arr, 'state_t')
        if state_t_arr.shape != state_next_arr.shape:
            raise ValueError(
                f'state_t and state_next must have the same shape, '
                f'got {state_t_arr.shape} and {state_next_arr.shape}'
            )
        logits = self.conditional_logits(state_t_arr)
        # A sum over many spins can overflow even when every logit is finite.
        dtype = jnp.result_type(logits, state_next_arr, jnp.float32)
        return -jnp.sum(
            jax.nn.softplus(-state_next_arr * logits.astype(dtype)), axis=-1
        )

    def step(
        self,
        state: jnp.ndarray,
        *,
        temperature: float = 1.0,
        clamp_spins: dict[int, int] | None = None,
        key: jnp.ndarray,
    ) -> jnp.ndarray:
        r"""Draw one exact synchronous next state :math:`s(t+1) \sim P(\cdot \mid s(t))`.

        Args:
            state: Current spin configuration(s) of shape ``(N,)`` or ``(..., N)``.
            temperature: Non-negative sampling temperature ``T >= 0`` scaling
                conditional logits by ``1 / T`` (``T = 0.0`` gives deterministic
                zero-temperature updates with unbiased 50/50 tie-breaking at zero
                field). Default is ``1.0``.
            clamp_spins: Optional mapping ``{spin_idx: -1 | +1}`` holding
                selected spins fixed in the input and sampled next state.
            key: JAX PRNG key.

        Returns:
            Sampled next spin configuration(s) in ``{-1, +1}`` with ``int8``
            dtype and the same shape as ``state``.
        """
        beta = validate_temperature(temperature)
        state_arr = jnp.asarray(state)
        self._validate_state_dim(state_arr)
        is_clamped, clamped_values = pack_clamp_spins(self.n_spins, clamp_spins)
        if clamp_spins is not None:
            state_arr = jnp.where(
                is_clamped, clamped_values.astype(state_arr.dtype), state_arr
            )
        return _kinetic_draw_next(
            self,
            state_arr,
            beta,
            is_clamped,
            clamped_values,
            key,
        )
