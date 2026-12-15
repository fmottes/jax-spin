"""Directed sparse couplings and synchronous kinetic dynamics."""

import math
from typing import ClassVar, Self, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike

from jax_spin._io_registry import register_io_schema
from jax_spin.models._dense import normalize_rows
from jax_spin.models._sparse import (
    _SPARSE_BATCH_TARGET_BYTES,
    _pack_edges,
    _sparse_fields,
    _sparse_matvec,
    _sparse_to_dense_matrix,
    _sparse_weight_dtype,
    _validate_h,
    _validate_sparse_arrays,
)
from jax_spin.models._validation import (
    validate_nonneg_finite,
)
from jax_spin.models.base import KineticModel
from jax_spin.models.kinetic import KineticIsing, _kinetic_logits


@register_io_schema({'neighbors': 'array', 'weights': 'array', 'mask': 'array'})
class DirectedSparseCouplings(eqx.Module):
    """Padded incoming edges. Slot (i, k) represents J[i, neighbors[i, k]]."""

    neighbors: jnp.ndarray
    weights: jnp.ndarray
    mask: jnp.ndarray
    frozen_fields: ClassVar[tuple[str, ...]] = ('neighbors', 'mask')

    def __init__(self, neighbors: jnp.ndarray, weights: jnp.ndarray, mask: jnp.ndarray):
        self.neighbors = jnp.asarray(neighbors)
        self.weights = jnp.asarray(weights)
        self.mask = jnp.asarray(mask)
        _validate_sparse_arrays(self.neighbors, self.weights, self.mask)

    @property
    def n_spins(self) -> int:
        return int(self.neighbors.shape[0])

    @property
    def max_degree(self) -> int:
        return int(self.neighbors.shape[1])

    @classmethod
    def from_edges(
        cls,
        n_spins: int,
        edges: jnp.ndarray | np.ndarray,
        edge_weights: jnp.ndarray | np.ndarray | None = None,
        *,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Build from (target, source) pairs, including self-loops. Missing weights start at zero."""
        neighbors, w, mask, _ = _pack_edges(
            n_spins, edges, edge_weights, dtype, directed=True
        )
        return cls(neighbors, w, mask)

    @classmethod
    def from_dense(cls, J: jnp.ndarray, *, mask: jnp.ndarray | None = None) -> Self:
        """Use an explicit topology or the nonzero entries of J."""
        matrix = np.asarray(J)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError('J must be a square matrix')
        active = matrix != 0 if mask is None else np.asarray(mask)
        if active.shape != matrix.shape or active.dtype != np.bool_:
            raise ValueError('mask must be boolean with the same shape as J')
        return cls.from_edges(matrix.shape[0], np.argwhere(active), matrix[active])

    def _masked_weights(self, weights: jnp.ndarray) -> jnp.ndarray:
        return jnp.where(self.mask, weights, 0)

    def project_gradient(self, grad: Self) -> Self:
        """Mask padded slots using the original topology, even for filtered gradients."""
        if grad.weights is None:
            return grad
        return cast(
            Self,
            eqx.tree_at(lambda c: c.weights, grad, self._masked_weights(grad.weights)),
        )

    def __repr__(self) -> str:
        if not hasattr(self.neighbors, 'shape'):
            return super().__repr__()
        return f'{type(self).__name__}(n_spins={self.n_spins}, max_degree={self.max_degree})'

    def matvec(self, state: jnp.ndarray) -> jnp.ndarray:
        """Apply the directed matrix to one or more states without densifying."""

        if state.ndim < 1 or state.shape[-1] != self.n_spins:
            raise ValueError(
                f'state must have shape (..., {self.n_spins}), got {state.shape}'
            )

        def apply(x: jnp.ndarray) -> jnp.ndarray:
            return _sparse_matvec(self.neighbors, self.weights, self.mask, x)

        # Bound the temporary (..., N, k) gather, including during differentiation.
        itemsize = jnp.result_type(self.weights, state).itemsize
        batch = max(
            1, _SPARSE_BATCH_TARGET_BYTES // max(1, self.weights.size * itemsize)
        )
        if state.size <= batch * self.n_spins:
            return apply(state)
        flat = state.reshape(-1, self.n_spins)
        fields = jax.lax.map(jax.checkpoint(apply), flat, batch_size=batch)
        return cast(jnp.ndarray, fields.reshape(state.shape))

    def to_dense(self) -> jnp.ndarray:
        return _sparse_to_dense_matrix(self.neighbors, self.weights, self.mask)


@register_io_schema({'couplings': 'node', 'h': 'array'})
class SparseKineticIsing(KineticModel):
    """Synchronous kinetic Ising model with a fixed incoming neighborhood per spin."""

    couplings: DirectedSparseCouplings
    h: jnp.ndarray

    def __init__(self, couplings: DirectedSparseCouplings, h: jnp.ndarray):
        if not isinstance(couplings, DirectedSparseCouplings):
            raise TypeError('couplings must be DirectedSparseCouplings')
        self.couplings = couplings
        self.h = jnp.asarray(h)
        _validate_h(self.h, couplings.n_spins)

    @classmethod
    def from_edges(
        cls,
        n_spins: int,
        edges: jnp.ndarray | np.ndarray,
        edge_weights: jnp.ndarray | np.ndarray | None = None,
        h: jnp.ndarray | None = None,
        *,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Construct directly from (target, source) pairs, without a dense mask."""
        inferred_dtype = _sparse_weight_dtype(h, edge_weights is not None, dtype)
        c = DirectedSparseCouplings.from_edges(
            n_spins, edges, edge_weights, dtype=inferred_dtype
        )
        return cls(c, _sparse_fields(c.weights, h, dtype))

    @classmethod
    def from_dense(
        cls, J: jnp.ndarray, h: jnp.ndarray, *, mask: jnp.ndarray | None = None
    ) -> Self:
        """Keep entries selected by mask, defaulting to nonzero entries of J."""
        c = DirectedSparseCouplings.from_dense(J, mask=mask)
        return cls(c, _sparse_fields(c.weights, jnp.asarray(h)))

    @classmethod
    def random_from_edges(
        cls,
        n_spins: int,
        edges: jnp.ndarray | np.ndarray,
        *,
        coupling_scale: float | None = None,
        field_scale: float = 0.3,
        dtype: DTypeLike | None = None,
        key: jnp.ndarray,
    ) -> Self:
        """Draw Gaussian weights scaled by the mean in-degree and Gaussian fields."""
        model = cls.from_edges(n_spins, edges, dtype=dtype)
        c = model.couplings
        scale = (
            1 / math.sqrt(max(1, len(edges) / n_spins))
            if coupling_scale is None
            else validate_nonneg_finite(coupling_scale, 'coupling_scale')
        )
        kw, kh = jax.random.split(key)
        weights = scale * jax.random.normal(kw, c.weights.shape, dtype=c.weights.dtype)
        h = validate_nonneg_finite(field_scale, 'field_scale') * jax.random.normal(
            kh, (n_spins,), dtype=model.h.dtype
        )
        return cast(Self, eqx.tree_at(lambda m: m.h, model._with_weights(weights), h))

    @property
    def n_spins(self) -> int:
        return self.couplings.n_spins

    def _with_weights(self, weights: jnp.ndarray) -> Self:
        return cast(
            Self,
            eqx.tree_at(
                lambda m: m.couplings.weights,
                self,
                self.couplings._masked_weights(weights),
            ),
        )

    def project_invariants(self) -> Self:
        """Keep padding zero after custom updates and projections."""
        return self._with_weights(self.couplings.weights)

    def project_gradient(self, grad: Self) -> Self:
        if grad.couplings is None:
            return grad
        projected = self.couplings.project_gradient(grad.couplings)
        return cast(Self, eqx.tree_at(lambda m: m.couplings, grad, projected))

    def _clip_couplings(self, min_val: float | None, max_val: float | None) -> Self:
        return self._with_weights(jnp.clip(self.couplings.weights, min_val, max_val))

    def _normalize_coupling_rows(self, eps: float) -> Self:
        weights = self.couplings._masked_weights(self.couplings.weights)
        return self._with_weights(normalize_rows(weights, eps))

    def effective_fields(self, state: jnp.ndarray) -> jnp.ndarray:
        state = jnp.asarray(state)
        return self.couplings.matvec(state) + self.h

    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        return _kinetic_logits(self.effective_fields(state))

    def to_dense(self) -> KineticIsing:
        return KineticIsing(self.couplings.to_dense(), self.h)

    def __repr__(self) -> str:
        if (
            not isinstance(self.couplings, DirectedSparseCouplings)
            or not hasattr(self.couplings.neighbors, 'shape')
            or not hasattr(self.h, 'shape')
        ):
            return super().__repr__()
        return (
            f'{type(self).__name__}(n_spins={self.n_spins}, '
            f'max_degree={self.couplings.max_degree}, h_shape={self.h.shape})'
        )
