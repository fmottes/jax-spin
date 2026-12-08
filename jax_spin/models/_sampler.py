"""Optional incremental sampler operations and their energy-model fallbacks."""

from typing import Any, Protocol, runtime_checkable

import jax.numpy as jnp

from jax_spin.models.base import EnergyModel


@runtime_checkable
class _SamplerCache(Protocol):
    def init_sampler_cache(self, state: jnp.ndarray) -> Any: ...

    def conditional_logit_cached(
        self, state: jnp.ndarray, cache: Any, idx: int | jnp.ndarray
    ) -> jnp.ndarray: ...

    def update_sampler_cache(
        self, cache: Any, idx: int | jnp.ndarray, delta_spin: jnp.ndarray
    ) -> Any: ...


def init_sampler_cache(model: EnergyModel, state: jnp.ndarray) -> Any:
    if isinstance(model, _SamplerCache):
        return model.init_sampler_cache(state)
    return None


def conditional_logit_cached(
    model: EnergyModel, state: jnp.ndarray, cache: Any, idx: int | jnp.ndarray
) -> jnp.ndarray:
    if isinstance(model, _SamplerCache):
        return model.conditional_logit_cached(state, cache, idx)
    return model.conditional_logit(state, idx)


def update_sampler_cache(
    model: EnergyModel, cache: Any, idx: int | jnp.ndarray, delta_spin: jnp.ndarray
) -> Any:
    if isinstance(model, _SamplerCache):
        return model.update_sampler_cache(cache, idx, delta_spin)
    return cache
