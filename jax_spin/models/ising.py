"""Pairwise Ising model."""

from typing import ClassVar, Self, cast

import equinox as eqx
import jax.numpy as jnp
from jax.typing import DTypeLike

from jax_spin._io_registry import register_io_schema
from jax_spin.models._dense import (
    apply_dense_mask,
    clip_dense_couplings,
    random_dense_params,
    validate_dense_params,
    zeros_dense_params,
)
from jax_spin.models.base import EnergyModel


@register_io_schema({'J': 'array', 'h': 'array'})
class Ising(EnergyModel):
    r"""Standard pairwise Ising model.

    .. math::
        H(s) = -\frac{1}{2}s^T J s - h^T s.

    ``J`` is required to be symmetric with exactly zero diagonal. Use
    :meth:`from_asymmetric` to construct a model from an unconstrained matrix.
    """

    J: jnp.ndarray
    h: jnp.ndarray
    symmetric_couplings: ClassVar[bool] = True

    def __init__(self, J: jnp.ndarray, h: jnp.ndarray):
        self.J, self.h = validate_dense_params(J, h, symmetric=True, zero_diag=True)

    @classmethod
    def zeros(cls, n_spins: int, *, dtype: DTypeLike | None = None) -> Self:
        """Construct a zero-initialized Ising model with ``n_spins`` spins."""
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
        """Construct a random symmetric zero-diagonal Ising model.

        Off-diagonal couplings are drawn i.i.d. from
        ``Normal(0, coupling_scale**2)`` (default ``1 / sqrt(n_spins)``) and
        fields from ``Normal(0, field_scale**2)``.
        """
        J, h = random_dense_params(
            n_spins,
            coupling_scale=coupling_scale,
            field_scale=field_scale,
            symmetric=True,
            zero_diag=True,
            dtype=dtype,
            key=key,
        )
        return cls(J=J, h=h)

    @classmethod
    def from_asymmetric(cls, J: jnp.ndarray, h: jnp.ndarray) -> Self:
        """Canonicalize a raw coupling matrix (symmetrize + zero diagonal) and construct a model."""
        J = jnp.asarray(J)
        h = jnp.asarray(h)
        if J.ndim != 2 or J.shape[0] != J.shape[1]:
            raise ValueError(f'J must be a square matrix, got shape {J.shape}')
        if jnp.issubdtype(J.dtype, jnp.bool_) or jnp.issubdtype(
            J.dtype, jnp.complexfloating
        ):
            raise ValueError(f'J must have real numeric dtype, got {J.dtype}')
        if jnp.issubdtype(h.dtype, jnp.bool_) or jnp.issubdtype(
            h.dtype, jnp.complexfloating
        ):
            raise ValueError(f'h must have real numeric dtype, got {h.dtype}')
        J = 0.5 * (J + J.T)
        J = J.at[jnp.diag_indices_from(J)].set(0)
        if not jnp.issubdtype(h.dtype, jnp.floating):
            h = h.astype(J.dtype)
        return cls(J=J, h=h)

    def symmetrize(self) -> Self:
        """Return a copy with exact symmetric, zero-diagonal ``J``."""
        J = 0.5 * (self.J + self.J.T)
        J = J.at[jnp.diag_indices_from(J)].set(0)
        return cast(Self, eqx.tree_at(lambda m: m.J, self, J))

    def project_invariants(self) -> Self:
        return self.symmetrize()

    def project_gradient(self, grad: Self) -> Self:
        if grad.J is None:
            return grad
        J_sym = 0.5 * (grad.J + grad.J.T)
        J_sym = J_sym.at[jnp.diag_indices_from(J_sym)].set(0)
        return cast(Self, eqx.tree_at(lambda m: m.J, grad, J_sym))

    def _apply_coupling_mask(
        self,
        mask: jnp.ndarray,
        *,
        is_symmetric: bool | None = None,
    ) -> Self:
        return apply_dense_mask(self, mask, symmetric=True, is_symmetric=is_symmetric)

    def _clip_couplings(
        self,
        min_val: float | None,
        max_val: float | None,
    ) -> Self:
        return clip_dense_couplings(self, min_val, max_val, zero_diag=True)

    @property
    def n_spins(self) -> int:
        return self.h.shape[0]

    def energy(self, state: jnp.ndarray) -> jnp.ndarray:
        interact = jnp.einsum('ij,i,j->', self.J, state, state)
        return -0.5 * interact - jnp.dot(self.h, state)

    def batch_energy(self, states: jnp.ndarray) -> jnp.ndarray:
        S = (
            states
            if jnp.issubdtype(states.dtype, jnp.floating)
            else states.astype(self.J.dtype)
        )
        interact = jnp.sum((S @ self.J) * S, axis=-1)
        return -0.5 * interact - S @ self.h

    def local_field(self, state: jnp.ndarray, idx: int | jnp.ndarray) -> jnp.ndarray:
        """Compute ``h_i + sum_j J_ij s_j``."""
        return self.h[idx] + jnp.dot(self.J[idx], state)

    def conditional_logit(
        self, state: jnp.ndarray, idx: int | jnp.ndarray
    ) -> jnp.ndarray:
        return 2.0 * self.local_field(state, idx)

    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        return 2.0 * (state @ self.J + self.h)

    def __repr__(self) -> str:
        if not (hasattr(self.J, 'shape') and hasattr(self.h, 'shape')):
            return super().__repr__()
        return (
            f'Ising(n_spins={self.n_spins}, J_shape={self.J.shape}, '
            f'h_shape={self.h.shape})'
        )
