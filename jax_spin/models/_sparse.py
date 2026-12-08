"""Low-level padded neighbor-list validation, construction, and kernels for sparse couplings."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jax_spin.models._validation import is_traced


def _validate_sparse_arrays(
    neighbors: jnp.ndarray,
    weights: jnp.ndarray,
    mask: jnp.ndarray,
    rev_slot: jnp.ndarray,
) -> None:
    """Validate shapes, dtypes, and undirected structural invariants in O(N k log k)."""
    if neighbors.ndim != 2:
        raise ValueError(f'neighbors must be a 2D array, got shape {neighbors.shape}')
    if weights.shape != neighbors.shape:
        raise ValueError(
            f'weights shape {weights.shape} must match neighbors shape {neighbors.shape}'
        )
    if mask.shape != neighbors.shape:
        raise ValueError(
            f'mask shape {mask.shape} must match neighbors shape {neighbors.shape}'
        )
    if rev_slot.shape != neighbors.shape:
        raise ValueError(
            f'rev_slot shape {rev_slot.shape} must match neighbors shape {neighbors.shape}'
        )
    n_spins, max_deg = neighbors.shape
    if n_spins < 1:
        raise ValueError(f'n_spins must be positive, got {n_spins}')
    if not jnp.issubdtype(neighbors.dtype, jnp.integer):
        raise ValueError(f'neighbors must have integer dtype, got {neighbors.dtype}')
    if not jnp.issubdtype(rev_slot.dtype, jnp.integer):
        raise ValueError(f'rev_slot must have integer dtype, got {rev_slot.dtype}')
    if not jnp.issubdtype(mask.dtype, jnp.bool_):
        raise ValueError(f'mask must have boolean dtype, got {mask.dtype}')
    if not jnp.issubdtype(weights.dtype, jnp.floating):
        raise ValueError(f'weights must have floating dtype, got {weights.dtype}')

    if max_deg == 0:
        return

    if not (is_traced(neighbors) or is_traced(mask) or is_traced(rev_slot)):
        nbrs_raw = np.asarray(neighbors)
        rev_raw = np.asarray(rev_slot)
        mask_np = np.asarray(mask, dtype=bool)
        if not np.all((nbrs_raw >= 0) & (nbrs_raw < n_spins)):
            raise ValueError(f'neighbors indices must be in [0, {n_spins - 1}]')
        if not np.all((rev_raw >= 0) & (rev_raw < max_deg)):
            raise ValueError(f'rev_slot indices must be in [0, {max_deg - 1}]')
        nbrs_i32 = nbrs_raw.astype(np.int32)
        rev_i32 = rev_raw.astype(np.int32)

        rows = np.arange(n_spins, dtype=np.int32)[:, None]
        if not np.all((~mask_np) | (nbrs_i32 != rows)):
            raise ValueError('Sparse graph cannot contain self-loops')

        if max_deg > 1:
            sorted_nbrs = np.sort(np.where(mask_np, nbrs_i32, n_spins), axis=1)
            no_dups = (sorted_nbrs[:, 1:] != sorted_nbrs[:, :-1]) | (
                sorted_nbrs[:, 1:] == n_spins
            )
            if not np.all(no_dups):
                raise ValueError(
                    'Sparse neighbor list contains duplicate neighbors in a row'
                )

        slots = np.broadcast_to(
            np.arange(max_deg, dtype=np.int32)[None, :], (n_spins, max_deg)
        )
        rev_valid = mask_np[nbrs_i32, rev_i32]
        rev_points_back = nbrs_i32[nbrs_i32, rev_i32] == rows
        rev_slot_bijection = rev_i32[nbrs_i32, rev_i32] == slots
        if not np.all((~mask_np) | (rev_valid & rev_points_back & rev_slot_bijection)):
            raise ValueError(
                'rev_slot must define a valid undirected bijection over masked edges'
            )

        if not is_traced(weights):
            weights_np = np.asarray(weights)
            if not np.all(weights_np[~mask_np] == 0):
                raise ValueError('padded (unmasked) weights must be zero')
            rev_weights = weights_np[nbrs_i32, rev_i32]
            if not np.all((~mask_np) | (weights_np == rev_weights)):
                raise ValueError('weights must be symmetric across undirected edges')


def _validate_h(h: jnp.ndarray, n_spins: int) -> None:
    if h.ndim != 1:
        raise ValueError(f'h must be a 1D array, got shape {h.shape}')
    if not jnp.issubdtype(h.dtype, jnp.floating):
        raise ValueError(f'h must have floating dtype, got {h.dtype}')
    if h.shape[0] != n_spins:
        raise ValueError(
            f'neighbors and h dimensions incompatible: neighbors has {n_spins} rows, '
            f'h has length {h.shape[0]}'
        )


def _resolve_np_float_dtype(np_dtype: np.dtype[Any]) -> jnp.dtype:
    """Resolve a NumPy floating dtype respecting ``jax_enable_x64``."""
    if np_dtype == np.float64 and not bool(jax.config.jax_enable_x64):
        return jnp.dtype(jnp.float32)
    return jnp.dtype(np_dtype)


def _build_neighbor_list_from_edges(
    n_spins: int,
    edges: np.ndarray,
    edge_weights: np.ndarray | None,
    weight_dtype: jnp.dtype,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Build canonical padded neighbor-list arrays from undirected edge pairs in O(N + E log k)."""
    if n_spins < 1:
        raise ValueError(f'n_spins must be positive, got {n_spins}')
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError(f'edges must have shape (E, 2), got {edges.shape}')
    if not np.issubdtype(edges.dtype, np.integer):
        raise ValueError(f'edges must have integer dtype, got {edges.dtype}')

    n_edges = edges.shape[0]
    if edge_weights is not None:
        if edge_weights.ndim != 1 or edge_weights.shape[0] != n_edges:
            raise ValueError(
                f'edge_weights must have shape ({n_edges},), got {edge_weights.shape}'
            )
    else:
        edge_weights = np.zeros(n_edges, dtype=np.dtype(weight_dtype))

    if n_edges == 0:
        return (
            jnp.zeros((n_spins, 0), dtype=jnp.int32),
            jnp.zeros((n_spins, 0), dtype=weight_dtype),
            jnp.zeros((n_spins, 0), dtype=jnp.bool_),
            jnp.zeros((n_spins, 0), dtype=jnp.int32),
        )

    u = edges[:, 0].astype(np.int64, copy=False)
    v = edges[:, 1].astype(np.int64, copy=False)
    if np.any((u < 0) | (u >= n_spins) | (v < 0) | (v >= n_spins)):
        raise ValueError(f'edge endpoints must be in [0, {n_spins - 1}]')
    if np.any(u == v):
        raise ValueError('edges cannot contain self-loops')

    w_arr = np.asarray(edge_weights, dtype=np.dtype(weight_dtype))
    src = np.concatenate([u, v])
    dst = np.concatenate([v, u])
    w_dir = np.concatenate([w_arr, w_arr])

    dir_key = src * np.int64(n_spins) + dst
    order = np.argsort(dir_key)
    dir_key_sorted = dir_key[order]
    if dir_key_sorted.size > 1:
        dup_mask = dir_key_sorted[1:] == dir_key_sorted[:-1]
        if np.any(dup_mask):
            dup_idx = int(np.nonzero(dup_mask)[0][0])
            du, dv = divmod(int(dir_key_sorted[dup_idx]), n_spins)
            pair = (du, dv) if du < dv else (dv, du)
            raise ValueError(f'Duplicate undirected edge {pair}')

    src_sorted = src[order].astype(np.int32, copy=False)
    dst_sorted = dst[order].astype(np.int32, copy=False)
    w_sorted = w_dir[order]

    degrees = np.bincount(src_sorted, minlength=n_spins)
    max_deg = int(degrees.max())

    offsets = np.empty(n_spins, dtype=np.int64)
    offsets[0] = 0
    if n_spins > 1:
        np.cumsum(degrees[:-1], out=offsets[1:])

    n_dir = src_sorted.size
    slots = (np.arange(n_dir, dtype=np.int64) - offsets[src_sorted]).astype(np.int32)

    inv_order = np.empty(n_dir, dtype=np.int64)
    inv_order[order] = np.arange(n_dir, dtype=np.int64)
    rev_orig = np.where(order < n_edges, order + n_edges, order - n_edges)
    rev_slots = slots[inv_order[rev_orig]]

    neighbors_np = np.zeros((n_spins, max_deg), dtype=np.int32)
    weights_np = np.zeros((n_spins, max_deg), dtype=np.dtype(weight_dtype))
    mask_np = np.zeros((n_spins, max_deg), dtype=bool)
    rev_slot_np = np.zeros((n_spins, max_deg), dtype=np.int32)

    neighbors_np[src_sorted, slots] = dst_sorted
    weights_np[src_sorted, slots] = w_sorted
    mask_np[src_sorted, slots] = True
    rev_slot_np[src_sorted, slots] = rev_slots

    return (
        jnp.asarray(neighbors_np, dtype=jnp.int32),
        jnp.asarray(weights_np, dtype=weight_dtype),
        jnp.asarray(mask_np, dtype=jnp.bool_),
        jnp.asarray(rev_slot_np, dtype=jnp.int32),
    )


def _validate_dense_adjacency_mask(mask: jnp.ndarray) -> np.ndarray:
    if mask.ndim != 2 or mask.shape[0] != mask.shape[1]:
        raise ValueError(f'mask must be a square 2D array, got shape {mask.shape}')
    if mask.shape[0] < 1:
        raise ValueError(f'mask must be non-empty, got shape {mask.shape}')
    if not jnp.issubdtype(mask.dtype, jnp.bool_):
        raise ValueError(f'mask must have boolean dtype, got {mask.dtype}')
    mask_np = np.asarray(mask, dtype=bool)
    if not np.array_equal(mask_np, mask_np.T):
        raise ValueError('mask must be symmetric')
    if np.any(np.diag(mask_np)):
        raise ValueError('mask must have a zero diagonal (no self-loops)')
    return mask_np


def _sparse_from_dense_arrays(
    J: jnp.ndarray,
    *,
    mask: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    if J.ndim != 2 or J.shape[0] != J.shape[1]:
        raise ValueError(f'J must be a square matrix, got shape {J.shape}')
    if J.shape[0] < 1:
        raise ValueError(f'J must be non-empty, got shape {J.shape}')
    if jnp.issubdtype(J.dtype, jnp.integer):
        J = J.astype(jnp.zeros(()).dtype)
    elif not jnp.issubdtype(J.dtype, jnp.floating):
        raise ValueError(f'J must have a real numeric dtype, got {J.dtype}')
    J_np = np.asarray(J)
    if not np.array_equal(J_np, J_np.T):
        raise ValueError('J must be symmetric')
    if not np.all(np.diag(J_np) == 0):
        raise ValueError('J must have a zero diagonal')

    n_spins = int(J.shape[0])
    if mask is None:
        mask_np = J_np != 0
    else:
        mask_np = _validate_dense_adjacency_mask(mask)
        if mask.shape != J.shape:
            raise ValueError(f'mask shape {mask.shape} must match J shape {J.shape}')

    u, v = np.nonzero(np.triu(mask_np, k=1))
    edges = np.stack([u, v], axis=1) if u.size > 0 else np.zeros((0, 2), dtype=np.int32)
    edge_weights = J_np[u, v] if u.size > 0 else np.zeros((0,), dtype=J_np.dtype)
    return _build_neighbor_list_from_edges(n_spins, edges, edge_weights, J.dtype)


def _sparse_from_adjacency_mask(
    mask: jnp.ndarray,
    weights: jnp.ndarray | None,
    explicit_dtype: jnp.dtype | None,
    default_dtype: jnp.dtype,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    mask_np = _validate_dense_adjacency_mask(mask)
    n_spins = int(mask.shape[0])
    u, v = np.nonzero(np.triu(mask_np, k=1))
    edges = np.stack([u, v], axis=1) if u.size > 0 else np.zeros((0, 2), dtype=np.int32)

    if weights is None:
        target_dtype = default_dtype if explicit_dtype is None else explicit_dtype
        return _build_neighbor_list_from_edges(n_spins, edges, None, target_dtype)

    if not jnp.issubdtype(weights.dtype, jnp.floating):
        raise ValueError(f'weights must have floating dtype, got {weights.dtype}')

    target_dtype = weights.dtype if explicit_dtype is None else explicit_dtype
    if weights.shape == (n_spins, n_spins):
        w_np = np.asarray(weights)
        if not np.array_equal(w_np, w_np.T):
            raise ValueError('dense weights must be symmetric')
        if not np.all(np.diag(w_np) == 0):
            raise ValueError('dense weights must have a zero diagonal')
        edge_weights = w_np[u, v] if u.size > 0 else np.zeros((0,), dtype=w_np.dtype)
        return _build_neighbor_list_from_edges(
            n_spins, edges, edge_weights, target_dtype
        )

    neighbors, _, slot_mask, rev_slot = _build_neighbor_list_from_edges(
        n_spins, edges, None, target_dtype
    )
    if weights.shape != neighbors.shape:
        raise ValueError(
            f'weights shape {weights.shape} must match neighbor list shape {neighbors.shape} '
            f'or dense shape {(n_spins, n_spins)}'
        )
    weights_cast = weights.astype(target_dtype)
    masked_weights = jnp.where(
        slot_mask, weights_cast, jnp.asarray(0.0, dtype=target_dtype)
    )
    if not is_traced(weights) and neighbors.shape[1] > 0:
        w_np = np.asarray(masked_weights)
        nbrs_np = np.asarray(neighbors, dtype=np.int32)
        rev_np = np.asarray(rev_slot, dtype=np.int32)
        smask_np = np.asarray(slot_mask, dtype=bool)
        if not np.all((~smask_np) | (w_np == w_np[nbrs_np, rev_np])):
            raise ValueError('weights must be symmetric across undirected edges')
    return neighbors, masked_weights, slot_mask, rev_slot


def _symmetrize_sparse_weights(
    neighbors: jnp.ndarray,
    weights: jnp.ndarray,
    mask: jnp.ndarray,
    rev_slot: jnp.ndarray,
) -> jnp.ndarray:
    zero = jnp.asarray(0.0, dtype=weights.dtype)
    half = jnp.asarray(0.5, dtype=weights.dtype)
    if weights.shape[1] == 0:
        return weights
    return jnp.where(mask, half * (weights + weights[neighbors, rev_slot]), zero)


def _sparse_matvec(
    neighbors: jnp.ndarray,
    weights: jnp.ndarray,
    mask: jnp.ndarray,
    state: jnp.ndarray,
) -> jnp.ndarray:
    zero = jnp.asarray(0.0, dtype=weights.dtype)
    masked_w = jnp.where(mask, weights, zero)
    return jnp.sum(masked_w * state[neighbors], axis=1)


def _sparse_site_field(
    neighbors: jnp.ndarray,
    weights: jnp.ndarray,
    mask: jnp.ndarray,
    state: jnp.ndarray,
    idx: int | jnp.ndarray,
) -> jnp.ndarray:
    zero = jnp.asarray(0.0, dtype=weights.dtype)
    masked_w = jnp.where(mask[idx], weights[idx], zero)
    return jnp.sum(masked_w * state[neighbors[idx]])


def _sparse_to_dense_matrix(
    neighbors: jnp.ndarray,
    weights: jnp.ndarray,
    mask: jnp.ndarray,
) -> jnp.ndarray:
    n_spins, max_deg = neighbors.shape
    J = jnp.zeros((n_spins, n_spins), dtype=weights.dtype)
    if max_deg == 0:
        return J
    zero = jnp.asarray(0.0, dtype=weights.dtype)
    rows = jnp.broadcast_to(jnp.arange(n_spins)[:, None], neighbors.shape)
    masked_w = jnp.where(mask, weights, zero)
    return J.at[rows, neighbors].add(masked_w)
