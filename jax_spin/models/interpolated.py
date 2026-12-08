"""Thermodynamic interpolation between two binary energy-based models."""

from typing import Any, Self, cast

import equinox as eqx
import jax.numpy as jnp

from jax_spin._io_registry import register_io_schema
from jax_spin.models._coloring import Coloring, model_coloring
from jax_spin.models._sampler import (
    conditional_logit_cached,
    init_sampler_cache,
    update_sampler_cache,
)
from jax_spin.models.base import EnergyModel
from jax_spin.models.independent import Independent


@register_io_schema({'model_a': 'node', 'model_b': 'node', 'beta': 'array'})
class Interpolated(EnergyModel):
    r"""Linearly interpolated binary energy-based model for tempering and AIS.

    Defines the thermodynamic bridge between two models over the same spin space:

    .. math::
        H_\beta(s) = (1 - \beta)\, H_a(s) + \beta\, H_b(s).

    Because single-site conditional logits are linear in energy differences,
    both scalar and vectorized conditionals compose identically:

    .. math::
        \operatorname{logit}_\beta(s, i)
            = (1 - \beta)\,\operatorname{logit}_a(s, i)
            + \beta\,\operatorname{logit}_b(s, i).

    Args:
        model_a: Base (``beta = 0``) binary energy model.
        model_b: Target (``beta = 1``) binary energy model.
        beta: Scalar interpolation weight. May be a traced JAX scalar inside
            ``jax.jit`` or ``jax.lax.scan``.

    Raises:
        ValueError: If ``model_a`` and ``model_b`` have different ``n_spins``,
            or if ``beta`` is not a scalar.
    """

    model_a: EnergyModel
    model_b: EnergyModel
    beta: jnp.ndarray

    def __init__(
        self, model_a: EnergyModel, model_b: EnergyModel, beta: float | jnp.ndarray
    ):
        if not isinstance(model_a, EnergyModel):
            raise TypeError(
                f'model_a must be an EnergyModel, got {type(model_a).__name__}'
            )
        if not isinstance(model_b, EnergyModel):
            raise TypeError(
                f'model_b must be an EnergyModel, got {type(model_b).__name__}'
            )
        if model_a.n_spins != model_b.n_spins:
            raise ValueError(
                f'model_a and model_b must have the same number of spins, '
                f'got {model_a.n_spins} and {model_b.n_spins}'
            )
        if isinstance(beta, bool):
            raise ValueError(f'beta must be a real scalar, got {beta!r}')
        beta_arr = jnp.asarray(beta)
        if beta_arr.ndim != 0:
            raise ValueError(f'beta must be a scalar, got shape {beta_arr.shape}')
        if jnp.issubdtype(beta_arr.dtype, jnp.bool_) or jnp.issubdtype(
            beta_arr.dtype, jnp.complexfloating
        ):
            raise ValueError(f'beta must have real numeric dtype, got {beta_arr.dtype}')
        self.model_a = model_a
        self.model_b = model_b
        self.beta = beta_arr

    @property
    def n_spins(self) -> int:
        return self.model_a.n_spins

    def project_invariants(self) -> Self:
        return cast(
            Self,
            eqx.tree_at(
                lambda m: (m.model_a, m.model_b),
                self,
                (self.model_a.project_invariants(), self.model_b.project_invariants()),
            ),
        )

    def project_gradient(self, grad: Self) -> Self:
        return cast(
            Self,
            eqx.tree_at(
                lambda g: (g.model_a, g.model_b),
                grad,
                (
                    self.model_a.project_gradient(grad.model_a),
                    self.model_b.project_gradient(grad.model_b),
                ),
            ),
        )

    def energy(self, state: jnp.ndarray) -> jnp.ndarray:
        return (1.0 - self.beta) * self.model_a.energy(
            state
        ) + self.beta * self.model_b.energy(state)

    def batch_energy(self, states: jnp.ndarray) -> jnp.ndarray:
        return (1.0 - self.beta) * self.model_a.batch_energy(
            states
        ) + self.beta * self.model_b.batch_energy(states)

    def _block_coloring(self) -> Coloring | None:
        if isinstance(self.model_a, Independent):
            return model_coloring(self.model_b)
        if isinstance(self.model_b, Independent):
            return model_coloring(self.model_a)
        return None

    def conditional_logit(
        self, state: jnp.ndarray, idx: int | jnp.ndarray
    ) -> jnp.ndarray:
        return (1.0 - self.beta) * self.model_a.conditional_logit(
            state, idx
        ) + self.beta * self.model_b.conditional_logit(state, idx)

    def init_sampler_cache(self, state: jnp.ndarray) -> tuple[Any, Any]:
        """Forward sampler-cache initialization to ``model_a`` and ``model_b``."""
        return (
            init_sampler_cache(self.model_a, state),
            init_sampler_cache(self.model_b, state),
        )

    def conditional_logit_cached(
        self,
        state: jnp.ndarray,
        cache: Any,
        idx: int | jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute interpolated conditional logit using forwarded caches."""
        cache_a, cache_b = cache
        return (1.0 - self.beta) * conditional_logit_cached(
            self.model_a, state, cache_a, idx
        ) + self.beta * conditional_logit_cached(self.model_b, state, cache_b, idx)

    def update_sampler_cache(
        self,
        cache: Any,
        idx: int | jnp.ndarray,
        delta_spin: jnp.ndarray,
    ) -> tuple[Any, Any]:
        """Forward incremental cache update to ``model_a`` and ``model_b``."""
        cache_a, cache_b = cache
        return (
            update_sampler_cache(self.model_a, cache_a, idx, delta_spin),
            update_sampler_cache(self.model_b, cache_b, idx, delta_spin),
        )

    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        return (1.0 - self.beta) * self.model_a.conditional_logits(
            state
        ) + self.beta * self.model_b.conditional_logits(state)

    def __repr__(self) -> str:
        if not (
            isinstance(self.model_a, EnergyModel)
            and isinstance(self.model_b, EnergyModel)
        ):
            return super().__repr__()
        try:
            n_spins_val = self.n_spins
        except Exception:
            return super().__repr__()
        return (
            f'Interpolated(n_spins={n_spins_val}, '
            f'model_a={type(self.model_a).__name__}, '
            f'model_b={type(self.model_b).__name__}, '
            f'beta={self.beta})'
        )
