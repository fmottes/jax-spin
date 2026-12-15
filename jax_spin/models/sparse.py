"""Sparse neighbor-list pairwise Ising model and reusable sparse couplings."""

import math
from typing import ClassVar, Self, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike

from jax_spin._io_registry import register_io_schema
from jax_spin.models._coloring import Coloring, color_sparse_graph, pack_colors
from jax_spin.models._sparse import (
    _SPARSE_BATCH_TARGET_BYTES,
    _build_neighbor_list_from_edges,
    _sparse_fields,
    _sparse_from_adjacency_mask,
    _sparse_from_dense_arrays,
    _sparse_matvec,
    _sparse_site_field,
    _sparse_to_dense_matrix,
    _sparse_weight_dtype,
    _symmetrize_sparse_weights,
    _validate_h,
    _validate_sparse_arrays,
)
from jax_spin.models._validation import (
    is_traced,
    resolve_float_dtype,
    validate_nonneg_finite,
    validate_positive_int,
)
from jax_spin.models.base import EnergyModel
from jax_spin.models.ising import Ising


@register_io_schema(
    {
        'neighbors': 'array',
        'weights': 'array',
        'mask': 'array',
        'rev_slot': 'array',
    }
)
class SparseCouplings(eqx.Module):
    """Reusable sparse symmetric zero-diagonal pairwise couplings in padded neighbor-list format.

    Stores an undirected sparse coupling matrix :math:`J` with maximum degree ``k`` in
    :math:`O(N k)` memory. Structural indexing arrays ``neighbors``, ``mask``, and
    ``rev_slot`` are declared in ``frozen_fields`` so :func:`jax_spin.models.default_filter_spec`
    trains only ``weights``.
    """

    neighbors: jnp.ndarray
    weights: jnp.ndarray
    mask: jnp.ndarray
    rev_slot: jnp.ndarray
    frozen_fields: ClassVar[tuple[str, ...]] = ('neighbors', 'mask', 'rev_slot')

    def __init__(
        self,
        neighbors: jnp.ndarray,
        weights: jnp.ndarray,
        mask: jnp.ndarray,
        rev_slot: jnp.ndarray,
    ):
        neighbors = jnp.asarray(neighbors)
        weights = jnp.asarray(weights)
        mask = jnp.asarray(mask)
        rev_slot = jnp.asarray(rev_slot)
        _validate_sparse_arrays(neighbors, weights, mask, rev_slot)
        self.neighbors = neighbors
        self.weights = weights
        self.mask = mask
        self.rev_slot = rev_slot

    @property
    def n_spins(self) -> int:
        return int(self.neighbors.shape[0])

    @property
    def max_degree(self) -> int:
        return int(self.neighbors.shape[1])

    @classmethod
    def from_dense(
        cls,
        J: jnp.ndarray,
        *,
        mask: jnp.ndarray | None = None,
    ) -> Self:
        """Construct sparse couplings from a symmetric zero-diagonal dense matrix ``J``."""
        J_arr = jnp.asarray(J)
        mask_arr = None if mask is None else jnp.asarray(mask)
        neighbors, weights, slot_mask, rev_slot = _sparse_from_dense_arrays(
            J_arr, mask=mask_arr
        )
        return cls(
            neighbors=neighbors, weights=weights, mask=slot_mask, rev_slot=rev_slot
        )

    @classmethod
    def from_adjacency_mask(
        cls,
        mask: jnp.ndarray,
        weights: jnp.ndarray | None = None,
        *,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Construct sparse couplings from a symmetric zero-diagonal boolean adjacency mask."""
        mask_arr = jnp.asarray(mask)
        weights_arr = None if weights is None else jnp.asarray(weights)
        explicit_dtype = None if dtype is None else resolve_float_dtype(dtype)
        default_dtype = resolve_float_dtype(None)
        neighbors, w_arr, slot_mask, rev_slot = _sparse_from_adjacency_mask(
            mask_arr, weights_arr, explicit_dtype, default_dtype
        )
        return cls(
            neighbors=neighbors, weights=w_arr, mask=slot_mask, rev_slot=rev_slot
        )

    @classmethod
    def from_edges(
        cls,
        n_spins: int,
        edges: jnp.ndarray | np.ndarray,
        edge_weights: jnp.ndarray | np.ndarray | None = None,
        *,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Construct sparse couplings directly from an undirected ``(E, 2)`` edge list."""
        neighbors, weights, slot_mask, rev_slot = _build_neighbor_list_from_edges(
            n_spins, edges, edge_weights, dtype
        )
        return cls(
            neighbors=neighbors, weights=weights, mask=slot_mask, rev_slot=rev_slot
        )

    @classmethod
    def random_from_edges(
        cls,
        n_spins: int,
        edges: jnp.ndarray | np.ndarray,
        *,
        coupling_scale: float | None = None,
        dtype: DTypeLike | None = None,
        key: jnp.ndarray,
    ) -> Self:
        """Construct sparse couplings with i.i.d. Gaussian weights on undirected ``edges``.

        Default ``coupling_scale`` is ``1 / sqrt(max(mean_degree, 1))`` (or ``1.0``
        when ``edges`` is empty).
        """
        n_spins = validate_positive_int(n_spins, 'n_spins')
        resolved_dtype = resolve_float_dtype(dtype)
        edges_np = np.asarray(edges)
        if edges_np.ndim != 2 or edges_np.shape[1] != 2:
            raise ValueError(f'edges must have shape (E, 2), got {edges_np.shape}')
        n_edges = int(edges_np.shape[0])
        if coupling_scale is None:
            mean_deg = (2.0 * n_edges / max(1, n_spins)) if n_edges > 0 else 1.0
            scale = 1.0 / math.sqrt(max(mean_deg, 1.0))
        else:
            scale = validate_nonneg_finite(coupling_scale, 'coupling_scale')
        edge_weights = jnp.asarray(scale, dtype=resolved_dtype) * jax.random.normal(
            key, (n_edges,), dtype=resolved_dtype
        )
        return cls.from_edges(n_spins, edges_np, edge_weights, dtype=resolved_dtype)

    def symmetrize(self) -> Self:
        """Return a copy with exact undirected edge symmetry and zeroed padding."""
        new_weights = _symmetrize_sparse_weights(
            self.neighbors, self.weights, self.mask, self.rev_slot
        )
        return cast(Self, eqx.tree_at(lambda c: c.weights, self, new_weights))

    def project_gradient(self, grad: Self) -> Self:
        """Symmetrize and mask a gradient PyTree for ``SparseCouplings``."""
        if grad.weights is None:
            return grad
        sym_weights = _symmetrize_sparse_weights(
            self.neighbors, grad.weights, self.mask, self.rev_slot
        )
        return cast(Self, eqx.tree_at(lambda c: c.weights, grad, sym_weights))

    def matvec(self, state: jnp.ndarray) -> jnp.ndarray:
        """Compute ``J @ state`` in ``O(N k)`` time."""
        return _sparse_matvec(self.neighbors, self.weights, self.mask, state)

    def site_field(self, state: jnp.ndarray, idx: int | jnp.ndarray) -> jnp.ndarray:
        """Compute ``(J @ state)[idx]`` in ``O(k)`` time."""
        return _sparse_site_field(self.neighbors, self.weights, self.mask, state, idx)

    def quadratic_form(self, state: jnp.ndarray) -> jnp.ndarray:
        """Compute ``state @ J @ state`` in ``O(N k)`` time."""
        return jnp.sum(state * self.matvec(state))

    def batch_quadratic_form(self, states: jnp.ndarray) -> jnp.ndarray:
        """Compute ``s @ J @ s`` for a batch ``states`` of shape ``(M, N)`` in ``O(M N k)``.

        Microbatches large batches along the sample axis so peak working memory
        for the ``(chunk, N, k)`` gather stays bounded (~32 MiB) in both forward
        and reverse-mode differentiation.
        """
        n_samples = states.shape[0]
        if self.max_degree == 0 or n_samples == 0:
            return jnp.zeros((n_samples,), dtype=self.weights.dtype)
        dtype = self.weights.dtype
        masked_w = jnp.where(self.mask, self.weights, jnp.asarray(0.0, dtype=dtype))
        neighbors = self.neighbors

        def _eval_chunk(chunk_states: jnp.ndarray) -> jnp.ndarray:
            S = (
                chunk_states
                if jnp.issubdtype(chunk_states.dtype, jnp.floating)
                else chunk_states.astype(dtype)
            )
            nbr_spins = S[:, neighbors]
            fields = jnp.sum(nbr_spins * masked_w[None, :, :], axis=-1)
            return jnp.sum(S * fields, axis=-1)

        itemsize = max(1, jnp.dtype(dtype).itemsize)
        chunk_size = max(
            1,
            _SPARSE_BATCH_TARGET_BYTES
            // max(1, self.n_spins * self.max_degree * itemsize),
        )
        if n_samples <= chunk_size:
            return _eval_chunk(states)

        n_full = n_samples // chunk_size
        full_count = n_full * chunk_size
        chunks = states[:full_count].reshape(n_full, chunk_size, self.n_spins)

        @jax.checkpoint
        def _scan_body(
            carry: None, chunk_states: jnp.ndarray
        ) -> tuple[None, jnp.ndarray]:
            return carry, _eval_chunk(chunk_states)

        _, full_vals = jax.lax.scan(_scan_body, None, chunks)
        result = cast(jnp.ndarray, full_vals.reshape(full_count))
        if full_count < n_samples:
            result = jnp.concatenate([result, _eval_chunk(states[full_count:])], axis=0)
        return result

    def to_dense(self) -> jnp.ndarray:
        """Materialize the ``(N, N)`` dense coupling matrix."""
        return _sparse_to_dense_matrix(self.neighbors, self.weights, self.mask)

    def __repr__(self) -> str:
        if not hasattr(self.neighbors, 'shape'):
            return super().__repr__()
        return f'SparseCouplings(n_spins={self.n_spins}, max_degree={self.max_degree})'


@register_io_schema({'couplings': 'node', 'h': 'array'})
class SparseIsing(EnergyModel):
    r"""Pairwise Ising model on a sparse undirected graph using padded neighbor lists.

    .. math::
        H(s) = -\frac{1}{2} \sum_{i=1}^N \sum_{j \in \mathcal{N}(i)} J_{ij} s_i s_j - \sum_{i=1}^N h_i s_i.

    Stores couplings in :class:`SparseCouplings` (:math:`O(N k)` memory for maximum
    degree :math:`k`), giving :math:`O(k)` single-site ``conditional_logit`` and
    :math:`O(N k)` ``energy`` / ``conditional_logits`` without ever materializing
    an ``(N, N)`` matrix.
    """

    couplings: SparseCouplings
    h: jnp.ndarray
    symmetric_couplings: ClassVar[bool] = True

    def __init__(
        self,
        couplings: SparseCouplings,
        h: jnp.ndarray,
    ):
        if not isinstance(couplings, SparseCouplings):
            raise TypeError(
                f'couplings must be a SparseCouplings instance, got {type(couplings).__name__}'
            )
        h = jnp.asarray(h)
        _validate_h(h, couplings.n_spins)
        self.couplings = couplings
        self.h = h

    @classmethod
    def from_dense(
        cls,
        J: jnp.ndarray,
        h: jnp.ndarray,
        *,
        mask: jnp.ndarray | None = None,
    ) -> Self:
        """Construct a sparse model from a symmetric zero-diagonal coupling matrix ``J``."""
        J_arr = jnp.asarray(J)
        h_arr = jnp.asarray(h)
        if J_arr.ndim != 2 or J_arr.shape[0] != J_arr.shape[1]:
            raise ValueError(f'J must be a square 2D matrix, got shape {J_arr.shape}')
        if h_arr.ndim != 1 or h_arr.shape[0] != J_arr.shape[0]:
            raise ValueError(
                f'J and h dimensions incompatible: J has shape {J_arr.shape}, h has shape {h_arr.shape}'
            )
        couplings = SparseCouplings.from_dense(J_arr, mask=mask)
        return cls(couplings=couplings, h=_sparse_fields(couplings.weights, h_arr))

    @classmethod
    def from_adjacency_mask(
        cls,
        mask: jnp.ndarray,
        weights: jnp.ndarray | None = None,
        h: jnp.ndarray | None = None,
        *,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Construct a sparse model from a symmetric zero-diagonal boolean adjacency mask."""
        inferred_dtype = _sparse_weight_dtype(h, weights is not None, dtype)
        couplings = SparseCouplings.from_adjacency_mask(
            mask, weights, dtype=inferred_dtype
        )
        return cls(
            couplings=couplings,
            h=_sparse_fields(couplings.weights, h, dtype),
        )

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
        """Construct a sparse model directly from an undirected edge list without an ``(N, N)`` matrix."""
        inferred_dtype = _sparse_weight_dtype(h, edge_weights is not None, dtype)
        couplings = SparseCouplings.from_edges(
            n_spins, edges, edge_weights, dtype=inferred_dtype
        )
        return cls(
            couplings=couplings,
            h=_sparse_fields(couplings.weights, h, dtype),
        )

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
        """Construct a random sparse Ising model on undirected ``edges``."""
        f_scale = validate_nonneg_finite(field_scale, 'field_scale')
        resolved_dtype = resolve_float_dtype(dtype)
        k_w, k_h = jax.random.split(key)
        couplings = SparseCouplings.random_from_edges(
            n_spins,
            edges,
            coupling_scale=coupling_scale,
            dtype=resolved_dtype,
            key=k_w,
        )
        h = jnp.asarray(f_scale, dtype=resolved_dtype) * jax.random.normal(
            k_h, (couplings.n_spins,), dtype=resolved_dtype
        )
        return cls(couplings=couplings, h=h)

    @property
    def neighbors(self) -> jnp.ndarray:
        return self.couplings.neighbors

    @property
    def weights(self) -> jnp.ndarray:
        return self.couplings.weights

    @property
    def mask(self) -> jnp.ndarray:
        return self.couplings.mask

    @property
    def rev_slot(self) -> jnp.ndarray:
        return self.couplings.rev_slot

    @property
    def n_spins(self) -> int:
        return int(self.h.shape[0])

    @property
    def max_degree(self) -> int:
        return self.couplings.max_degree

    def symmetrize(self) -> Self:
        """Return a copy with exact undirected edge symmetry and zeroed padded slots."""
        return cast(
            Self, eqx.tree_at(lambda m: m.couplings, self, self.couplings.symmetrize())
        )

    def project_invariants(self) -> Self:
        return self.symmetrize()

    def project_gradient(self, grad: Self) -> Self:
        if grad.couplings is None:
            return grad
        new_couplings = self.couplings.project_gradient(grad.couplings)
        return cast(Self, eqx.tree_at(lambda m: m.couplings, grad, new_couplings))

    def _clip_couplings(
        self,
        min_val: float | None,
        max_val: float | None,
    ) -> Self:
        clipped = jnp.clip(self.couplings.weights, min=min_val, max=max_val)
        clipped = jnp.where(
            self.couplings.mask,
            clipped,
            jnp.asarray(0.0, dtype=clipped.dtype),
        )
        return cast(Self, eqx.tree_at(lambda m: m.couplings.weights, self, clipped))

    def _block_coloring(self) -> Coloring | None:
        if is_traced(self.neighbors) or is_traced(self.mask):
            return None
        nbrs_np = np.asarray(self.neighbors, dtype=np.int32)
        mask_np = np.asarray(self.mask, dtype=bool)
        colors, n_colors = color_sparse_graph(nbrs_np, mask_np)
        return pack_colors(colors, n_colors)

    def energy(self, state: jnp.ndarray) -> jnp.ndarray:
        return -0.5 * self.couplings.quadratic_form(state) - jnp.dot(self.h, state)

    def batch_energy(self, states: jnp.ndarray) -> jnp.ndarray:
        S = (
            states
            if jnp.issubdtype(states.dtype, jnp.floating)
            else states.astype(self.h.dtype)
        )
        return -0.5 * self.couplings.batch_quadratic_form(S) - S @ self.h

    def local_field(self, state: jnp.ndarray, idx: int | jnp.ndarray) -> jnp.ndarray:
        """Compute ``h_idx + sum_{j in N(idx)} J_{idx, j} s_j`` in ``O(k)`` time."""
        return self.h[idx] + self.couplings.site_field(state, idx)

    def conditional_logit(
        self, state: jnp.ndarray, idx: int | jnp.ndarray
    ) -> jnp.ndarray:
        return 2.0 * self.local_field(state, idx)

    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        return 2.0 * (self.h + self.couplings.matvec(state))

    def _replace_params(self, weights: jnp.ndarray, h: jnp.ndarray) -> Self:
        """Return a copy of this model (or trainable partition) with replaced ``(weights, h)``."""
        return cast(
            Self,
            eqx.tree_at(lambda m: (m.couplings.weights, m.h), self, (weights, h)),
        )

    def to_dense(self) -> Ising:
        """Convert to an equivalent dense :class:`~jax_spin.models.Ising`."""
        return Ising(J=self.couplings.to_dense(), h=self.h)

    def __repr__(self) -> str:
        if not (
            isinstance(self.couplings, SparseCouplings) and hasattr(self.h, 'shape')
        ) or not (hasattr(self.couplings.neighbors, 'shape')):
            return super().__repr__()
        return (
            f'SparseIsing(n_spins={self.n_spins}, max_degree={self.max_degree}, '
            f'h_shape={self.h.shape})'
        )
