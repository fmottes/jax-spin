"""Discrete-time synchronous kinetic Ising model."""

from collections.abc import Callable
from typing import Self

import equinox as eqx
import jax.numpy as jnp
from jax.typing import DTypeLike

from jax_spin._io_registry import register_io_schema
from jax_spin.models._dense import (
    apply_dense_mask,
    clip_dense_couplings,
    normalize_dense_rows,
    random_dense_params,
    validate_dense_params,
    zeros_dense_params,
)
from jax_spin.models.base import KineticModel
from jax_spin.models.potentials import _validate_potential


def _kinetic_logits(fields: jnp.ndarray) -> jnp.ndarray:
    """Double fields in at least float32 so finite float16 fields stay finite."""
    return 2 * fields.astype(jnp.result_type(fields, jnp.float32))


class _DenseKineticModel(KineticModel):
    """Common directed dense field calculation and coupling projections."""

    J: jnp.ndarray
    h: jnp.ndarray

    @property
    def n_spins(self) -> int:
        """Number of spins in the model."""
        return int(self.h.shape[0])

    def _apply_coupling_mask(
        self,
        mask: jnp.ndarray,
        *,
        is_symmetric: bool | None = None,
    ) -> Self:
        return apply_dense_mask(self, mask, symmetric=False, is_symmetric=is_symmetric)

    def _clip_couplings(
        self,
        min_val: float | None,
        max_val: float | None,
    ) -> Self:
        return clip_dense_couplings(self, min_val, max_val, zero_diag=False)

    def _normalize_coupling_rows(self, eps: float) -> Self:
        return normalize_dense_rows(self, eps)

    def _interaction_fields(self, state: jnp.ndarray) -> jnp.ndarray:
        state_arr = jnp.asarray(state)
        self._validate_state_dim(state_arr)
        s_in = (
            state_arr
            if jnp.issubdtype(state_arr.dtype, jnp.floating)
            else state_arr.astype(self.J.dtype)
        )
        return s_in @ self.J.T


@register_io_schema({'J': 'array', 'h': 'array'})
class KineticIsing(_DenseKineticModel):
    r"""Discrete-time synchronous kinetic Ising Markov chain over spins in ``{-1, +1}``.

    At each discrete time step, all spins update synchronously and conditionally
    independently given the previous configuration :math:`s(t) \in \{-1, +1\}^N`:

    .. math::
        P(s(t+1) \mid s(t)) = \prod_{i=1}^N \sigma\!\Big(
            2\, s_i(t+1)\,\big(h_i + \sum_{j=1}^N J_{ij}\, s_j(t)\big)
        \Big),

    where :math:`\sigma(x) = (1 + e^{-x})^{-1}`. Unlike the equilibrium
    :class:`~jax_spin.models.Ising`, the directed coupling matrix ``J`` is
    unconstrained: it may be **asymmetric** (:math:`J_{ij} \neq J_{ji}`) and may
    have a **nonzero diagonal** (:math:`J_{ii}` encodes temporal persistence).

    Attributes:
        J: Directed coupling matrix of shape ``(N, N)``.
        h: External bias fields of shape ``(N,)``.
    """

    def __init__(self, J: jnp.ndarray, h: jnp.ndarray) -> None:
        self.J, self.h = validate_dense_params(J, h, symmetric=False, zero_diag=False)

    @classmethod
    def zeros(cls, n_spins: int, *, dtype: DTypeLike | None = None) -> Self:
        """Construct a zero-initialized kinetic Ising model with ``n_spins`` spins."""
        J, h = zeros_dense_params(n_spins, dtype=dtype)
        return cls(J=J, h=h)

    @classmethod
    def random(
        cls,
        n_spins: int,
        *,
        coupling_scale: float | None = None,
        field_scale: float = 0.3,
        dtype: DTypeLike | None = None,
        key: jnp.ndarray,
    ) -> Self:
        """Construct a random directed kinetic Ising model.

        Entries of ``J`` (including the diagonal self-couplings) are drawn i.i.d.
        from ``Normal(0, coupling_scale**2)`` (default ``1 / sqrt(n_spins)``) and
        fields ``h`` from ``Normal(0, field_scale**2)``.
        """
        J, h = random_dense_params(
            n_spins,
            coupling_scale=coupling_scale,
            field_scale=field_scale,
            symmetric=False,
            zero_diag=False,
            dtype=dtype,
            key=key,
        )
        return cls(J=J, h=h)

    def effective_fields(self, state: jnp.ndarray) -> jnp.ndarray:
        r"""Compute effective fields :math:`\theta(s) = J s + h`."""
        return self._interaction_fields(state) + self.h

    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        r"""Compute conditional log-odds :math:`\log P(s'_i = +1 \mid s) - \log P(s'_i = -1 \mid s)`."""
        return _kinetic_logits(self.effective_fields(state))

    def __repr__(self) -> str:
        if not (hasattr(self.J, 'shape') and hasattr(self.h, 'shape')):
            return super().__repr__()
        return (
            f'KineticIsing(n_spins={self.n_spins}, '
            f'J_shape={self.J.shape}, h_shape={self.h.shape})'
        )


@register_io_schema({'J': 'array', 'h': 'array', 'potential': 'callable_node'})
class NonlinearKineticIsing(_DenseKineticModel):
    """Directed dynamics with one-step logits 2 * (potential(J @ state) + h).

    The potential acts on a vector of N interaction fields per state.
    IdentityPotential reproduces KineticIsing, including self-couplings.
    """

    potential: Callable[[jnp.ndarray], jnp.ndarray]

    def __init__(
        self,
        J: jnp.ndarray,
        h: jnp.ndarray,
        potential: Callable[[jnp.ndarray], jnp.ndarray],
    ):
        self.J, self.h = validate_dense_params(J, h)
        _validate_potential(potential, self.n_spins)
        self.potential = potential

    @classmethod
    def zeros(
        cls,
        n_spins: int,
        potential: Callable[[jnp.ndarray], jnp.ndarray],
        *,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Initialize J and h to zero, keeping the supplied potential."""
        return cls(*zeros_dense_params(n_spins, dtype=dtype), potential)

    @classmethod
    def random(
        cls,
        n_spins: int,
        potential: Callable[[jnp.ndarray], jnp.ndarray],
        *,
        coupling_scale: float | None = None,
        field_scale: float = 0.3,
        dtype: DTypeLike | None = None,
        key: jnp.ndarray,
    ) -> Self:
        """Draw directed Gaussian couplings and fields as in KineticIsing.random."""
        J, h = random_dense_params(
            n_spins,
            coupling_scale=coupling_scale,
            field_scale=field_scale,
            dtype=dtype,
            key=key,
        )
        return cls(J, h, potential)

    def effective_fields(self, state: jnp.ndarray) -> jnp.ndarray:
        fields = self._interaction_fields(state)

        def apply(x: jnp.ndarray) -> jnp.ndarray:
            values = jnp.asarray(self.potential(x))
            if values.shape != x.shape:
                raise ValueError(
                    f'potential must return shape {x.shape}, got {values.shape}'
                )
            return values

        if fields.ndim == 1:
            return apply(fields) + self.h
        values: jnp.ndarray = eqx.filter_vmap(apply)(fields.reshape(-1, self.n_spins))
        return values.reshape(fields.shape) + self.h

    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        return _kinetic_logits(self.effective_fields(state))

    def __repr__(self) -> str:
        if not (hasattr(self.J, 'shape') and hasattr(self.h, 'shape')):
            return super().__repr__()
        return (
            f'{type(self).__name__}(n_spins={self.n_spins}, J_shape={self.J.shape}, '
            f'h_shape={self.h.shape}, potential={type(self.potential).__name__})'
        )
