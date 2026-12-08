"""Structural protocols for estimation helpers."""

from typing import Protocol, runtime_checkable

import jax.numpy as jnp


@runtime_checkable
class HasLogZ(Protocol):
    """Structural protocol for result objects exposing a scalar ``log_z``."""

    @property
    def log_z(self) -> float | jnp.ndarray: ...
