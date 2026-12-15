"""Differentiable scalar potentials for local-field energy models."""

from abc import ABC, abstractmethod
from typing import ClassVar, Self, cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from jax_spin._io_registry import register_io_schema
from jax_spin.models._validation import (
    is_traced,
    resolve_float_dtype,
    validate_pos_finite,
    validate_positive_int,
)


class Potential(eqx.Module, ABC):
    """Abstract base class for differentiable scalar potentials in :class:`NonlinearIsing`."""

    @abstractmethod
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Evaluate the potential on local-field array ``x``."""


@register_io_schema({})
class IdentityPotential(Potential):
    """The parameter-free identity potential ``V(x) = x``."""

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return x

    def __repr__(self) -> str:
        return 'IdentityPotential()'


@register_io_schema({'knots': 'array', 'values': 'array'})
class PiecewiseLinearPotential(Potential):
    """Anchored piecewise-linear scalar potential with clamped extrapolation.

    Supplied values are raw interpolation ordinates. Evaluation subtracts the
    interpolated value at zero, ensuring ``V(0) == 0`` even when zero is not
    a knot. Knot locations are frozen by the default training filter.
    """

    knots: jnp.ndarray
    values: jnp.ndarray
    frozen_fields: ClassVar[tuple[str, ...]] = ('knots',)

    def __init__(self, knots: jnp.ndarray, values: jnp.ndarray):
        knots = jnp.asarray(knots)
        values = jnp.asarray(values)
        if knots.ndim != 1 or values.ndim != 1 or knots.shape != values.shape:
            raise ValueError(
                'knots and values must be one-dimensional arrays of equal shape'
            )
        if not jnp.issubdtype(knots.dtype, jnp.floating):
            raise ValueError(f'knots must have floating dtype, got {knots.dtype}')
        if not jnp.issubdtype(values.dtype, jnp.floating):
            raise ValueError(f'values must have floating dtype, got {values.dtype}')
        if knots.shape[0] < 2:
            raise ValueError('at least two knots are required')
        if not is_traced(knots):
            with jax.ensure_compile_time_eval():
                if not bool(jnp.all(jnp.isfinite(knots))):
                    raise ValueError('knots must be finite')
                if not bool(jnp.all(jnp.diff(knots) > 0)):
                    raise ValueError('knots must be strictly increasing')
        self.knots = knots
        self.values = values

    @classmethod
    def uniform(
        cls,
        n_segments: int,
        h_max: float,
        *,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Create a zero-initialized potential on ``[-h_max, h_max]``.

        For row-normalized couplings with at most ``k`` neighbors,
        ``h_max=sqrt(k)`` covers the full reachable local-field range.
        """
        n_seg = validate_positive_int(n_segments, 'n_segments')
        bound = validate_pos_finite(h_max, 'h_max')
        resolved_dtype = resolve_float_dtype(dtype)
        knots = jnp.linspace(-bound, bound, n_seg + 1, dtype=resolved_dtype)
        return cls(knots=knots, values=jnp.zeros_like(knots))

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        anchor = jnp.interp(
            jnp.asarray(0, dtype=self.values.dtype), self.knots, self.values
        )
        return jnp.interp(x, self.knots, self.values) - anchor

    def __repr__(self) -> str:
        if not hasattr(self.knots, 'shape'):
            return super().__repr__()
        return f'PiecewiseLinearPotential(n_knots={self.knots.shape[0]})'


@register_io_schema({'knots': 'array', 'values': 'array'})
class PerSitePotential(Potential):
    """Site-indexed anchored piecewise-linear potentials.

    Inputs have shape ``(n_spins, ...)``; the leading axis selects the
    corresponding row of ``knots`` and ``values``.
    """

    knots: jnp.ndarray
    values: jnp.ndarray
    frozen_fields: ClassVar[tuple[str, ...]] = ('knots',)

    def __init__(self, knots: jnp.ndarray, values: jnp.ndarray):
        knots = jnp.asarray(knots)
        values = jnp.asarray(values)
        if knots.ndim != 2 or values.ndim != 2 or knots.shape != values.shape:
            raise ValueError(
                'knots and values must have equal shape (n_spins, n_knots)'
            )
        if not jnp.issubdtype(knots.dtype, jnp.floating):
            raise ValueError(f'knots must have floating dtype, got {knots.dtype}')
        if not jnp.issubdtype(values.dtype, jnp.floating):
            raise ValueError(f'values must have floating dtype, got {values.dtype}')
        if knots.shape[0] < 1:
            raise ValueError('at least one spin is required')
        if knots.shape[1] < 2:
            raise ValueError('at least two knots per site are required')
        if not is_traced(knots):
            with jax.ensure_compile_time_eval():
                if not bool(jnp.all(jnp.isfinite(knots))):
                    raise ValueError('knots must be finite')
                if not bool(jnp.all(jnp.diff(knots, axis=1) > 0)):
                    raise ValueError('knots must be strictly increasing along each row')
        self.knots = knots
        self.values = values

    @classmethod
    def uniform(
        cls,
        n_spins: int,
        n_segments: int,
        h_max: float,
        *,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Create zero-initialized per-site potentials on ``[-h_max, h_max]``."""
        n = validate_positive_int(n_spins, 'n_spins')
        n_seg = validate_positive_int(n_segments, 'n_segments')
        bound = validate_pos_finite(h_max, 'h_max')
        resolved_dtype = resolve_float_dtype(dtype)
        row = jnp.linspace(-bound, bound, n_seg + 1, dtype=resolved_dtype)
        knots = jnp.tile(row, (n, 1))
        return cls(knots=knots, values=jnp.zeros_like(knots))

    @property
    def n_spins(self) -> int:
        return self.knots.shape[0]

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        if x.ndim < 1 or x.shape[0] != self.n_spins:
            raise ValueError(
                f'x must have leading dimension {self.n_spins}, got shape {x.shape}'
            )

        def evaluate(
            x_i: jnp.ndarray, knots_i: jnp.ndarray, values_i: jnp.ndarray
        ) -> jnp.ndarray:
            anchor = jnp.interp(jnp.asarray(0, dtype=values_i.dtype), knots_i, values_i)
            return jnp.interp(x_i, knots_i, values_i) - anchor

        return cast(jnp.ndarray, eqx.filter_vmap(evaluate)(x, self.knots, self.values))

    def __repr__(self) -> str:
        if not hasattr(self.knots, 'shape'):
            return super().__repr__()
        return (
            f'PerSitePotential(n_spins={self.n_spins}, n_knots={self.knots.shape[1]})'
        )


def _validate_potential(potential: object, n_spins: int) -> None:
    if not callable(potential):
        raise TypeError('potential must be callable')
    if isinstance(potential, PerSitePotential) and potential.n_spins != n_spins:
        raise ValueError(
            f'PerSitePotential has {potential.n_spins} spins, '
            f'expected {n_spins} to match J/h'
        )
