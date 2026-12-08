"""Deterministic topology-mask and sparse edge-list construction."""

import math
import numbers

import jax
import jax.numpy as jnp
import numpy as np

from jax_spin.models._validation import is_traced, validate_positive_int

__all__ = [
    'edges_to_mask',
    'grid_knn_edges',
    'grid_knn_mask',
    'grid_lattice_edges',
    'grid_lattice_mask',
    'mask_to_edges',
]


def _validate_grid_dims(height: int, width: int) -> None:
    if (
        isinstance(height, bool)
        or isinstance(width, bool)
        or not isinstance(height, numbers.Integral)
        or not isinstance(width, numbers.Integral)
        or height < 1
        or width < 1
    ):
        raise ValueError(
            f'height and width must be positive integers, got {height}x{width}'
        )


def _validate_knn_k(k: int, n_sites: int) -> int:
    if (
        isinstance(k, bool)
        or not isinstance(k, numbers.Integral)
        or k < 0
        or k >= n_sites
    ):
        raise ValueError(f'k must satisfy 0 <= k < {n_sites}, got {k!r}')
    return int(k)


def _grid_2d_shell_offsets(radius: int) -> tuple[tuple[int, int], ...]:
    """Return unique half-space 2D neighbor offsets for the first ``radius`` distance shells."""
    r = validate_positive_int(radius, 'radius')
    shells: dict[int, list[tuple[int, int]]] = {}
    for dr in range(0, r + 1):
        for dc in range(-r, r + 1):
            if dr == 0 and dc <= 0:
                continue
            d2 = dr * dr + dc * dc
            shells.setdefault(d2, []).append((dr, dc))
    ordered_d2 = sorted(shells)[:r]
    offsets: list[tuple[int, int]] = []
    for d2 in ordered_d2:
        shell_offsets = sorted(shells[d2], key=lambda pair: (pair[0], -pair[1]))
        offsets.extend(shell_offsets)
    return tuple(offsets)


def _deduplicate_undirected_edges(
    u: np.ndarray,
    v: np.ndarray,
    n_sites: int,
) -> jnp.ndarray:
    """Return sorted unique canonical undirected edges ``(u < v)`` as int32 ``(E, 2)``."""
    if u.size == 0:
        return jnp.zeros((0, 2), dtype=jnp.int32)
    lo = np.minimum(u, v).astype(np.int64)
    hi = np.maximum(u, v).astype(np.int64)
    uniq = np.unique(lo * n_sites + hi)
    edges = np.stack([uniq // n_sites, uniq % n_sites], axis=1).astype(np.int32)
    return jnp.asarray(edges, dtype=jnp.int32)


def edges_to_mask(
    n_spins: int,
    edges: jnp.ndarray,
    *,
    symmetric: bool = True,
) -> jnp.ndarray:
    """Convert an ``(E, 2)`` integer edge list into a boolean ``(N, N)`` adjacency mask.

    Args:
        n_spins: Number of spins ``N >= 1``.
        edges: Integer edge array of shape ``(E, 2)`` with indices in ``[0, N)``.
        symmetric: If ``True`` (default), symmetrize the mask (``mask | mask.T``)
            for undirected graphs. If ``False``, set only directed entries
            ``(u, v)``.

    Returns:
        Boolean mask of shape ``(n_spins, n_spins)``.
    """
    n = validate_positive_int(n_spins, 'n_spins')
    if not isinstance(symmetric, bool):
        raise TypeError(f'symmetric must be a bool, got {type(symmetric).__name__}')
    edges_arr = jnp.asarray(edges)
    if edges_arr.ndim != 2 or edges_arr.shape[1] != 2:
        raise ValueError(f'edges must have shape (E, 2), got {edges_arr.shape}')
    if jnp.issubdtype(edges_arr.dtype, jnp.bool_) or not jnp.issubdtype(
        edges_arr.dtype, jnp.integer
    ):
        raise ValueError(f'edges must have an integer dtype, got {edges_arr.dtype}')
    if edges_arr.shape[0] > 0 and not is_traced(edges_arr):
        with jax.ensure_compile_time_eval():
            if bool(jnp.any((edges_arr < 0) | (edges_arr >= n))):
                raise ValueError(f'edge indices must lie in [0, {n})')
            if symmetric and bool(jnp.any(edges_arr[:, 0] == edges_arr[:, 1])):
                raise ValueError(
                    'edges cannot contain self-loops when symmetric=True; '
                    'pass symmetric=False to preserve self-loops.'
                )

    mask = jnp.zeros((n, n), dtype=jnp.bool_)
    if edges_arr.shape[0] == 0:
        return mask
    mask = mask.at[edges_arr[:, 0], edges_arr[:, 1]].set(True)
    if symmetric:
        mask = mask | mask.T
    return mask


def mask_to_edges(
    mask: jnp.ndarray,
    *,
    symmetric: bool = True,
) -> jnp.ndarray:
    """Convert a square boolean ``(N, N)`` adjacency mask into an ``(E, 2)`` edge list.

    Args:
        mask: Square 2D boolean adjacency mask of shape ``(N, N)``.
        symmetric: If ``True`` (default), validate that ``mask`` is symmetric
            with zero diagonal and return canonical sorted undirected edges
            ``(u < v)``. If ``False``, return all directed pairs ``(u, v)``
            where ``mask[u, v]`` is ``True``.

    Returns:
        Sorted ``int32`` edge array of shape ``(E, 2)``.
    """
    if not isinstance(symmetric, bool):
        raise TypeError(f'symmetric must be a bool, got {type(symmetric).__name__}')
    mask_arr = jnp.asarray(mask)
    if mask_arr.ndim != 2 or mask_arr.shape[0] != mask_arr.shape[1]:
        raise ValueError(f'mask must be a square 2D array, got shape {mask_arr.shape}')
    if not jnp.issubdtype(mask_arr.dtype, jnp.bool_):
        raise ValueError(f'mask must have boolean dtype, got {mask_arr.dtype}')

    mask_np = np.asarray(mask_arr, dtype=bool)
    if symmetric:
        if not np.array_equal(mask_np, mask_np.T):
            raise ValueError(
                'mask must be symmetric when symmetric=True; pass symmetric=False '
                'for directed graphs.'
            )
        if np.any(np.diag(mask_np)):
            raise ValueError(
                'mask must have zero diagonal when symmetric=True; pass '
                'symmetric=False to preserve self-loops.'
            )
        u, v = np.nonzero(np.triu(mask_np, k=1))
    else:
        u, v = np.nonzero(mask_np)
    if u.size == 0:
        return jnp.zeros((0, 2), dtype=jnp.int32)
    return jnp.asarray(np.stack([u, v], axis=1), dtype=jnp.int32)


def grid_knn_mask(
    height: int,
    width: int,
    k: int,
    *,
    periodic: bool = True,
    symmetrize: bool = True,
) -> jnp.ndarray:
    """Return a k-nearest-neighbor adjacency mask on a rectangular grid.

    Distances are Euclidean, optionally on the periodic torus. Ties are
    resolved by flattened row-major site index. By default (``symmetrize=True``),
    returns the undirected union of the directed k-NN graph with its transpose,
    matching :func:`grid_knn_edges`. Pass ``symmetrize=False`` for the directed
    out-degree-``k`` mask.

    Args:
        height (int): Positive grid height.
        width (int): Positive grid width.
        k (int): Number of nearest neighbors per site, from zero to ``N-1``.
        periodic (bool, optional): Use wrapped distances. Default is True.
        symmetrize (bool, optional): Union the mask with its transpose for an
            undirected graph. Default is True.

    Returns:
        jnp.ndarray: Boolean mask of shape ``(height * width, height * width)``.
    """
    _validate_grid_dims(height, width)
    if not isinstance(periodic, bool):
        raise TypeError(f'periodic must be a bool, got {type(periodic).__name__}')
    if not isinstance(symmetrize, bool):
        raise TypeError(f'symmetrize must be a bool, got {type(symmetrize).__name__}')
    h_int, w_int = int(height), int(width)
    n_sites = h_int * w_int
    k_int = _validate_knn_k(k, n_sites)
    if k_int == 0:
        return jnp.zeros((n_sites, n_sites), dtype=jnp.bool_)

    nbrs = _grid_knn_neighbors(h_int, w_int, k_int, periodic=periodic)
    mask = np.zeros((n_sites, n_sites), dtype=bool)
    mask[np.arange(n_sites, dtype=np.int32)[:, None], nbrs] = True
    if symmetrize:
        mask |= mask.T
    return jnp.asarray(mask, dtype=jnp.bool_)


def grid_lattice_edges(
    height: int,
    width: int,
    *,
    radius: int = 1,
    periodic: bool = True,
) -> jnp.ndarray:
    """Return undirected edge pairs for a 2D lattice up to distance shell ``radius``.

    Constructs the edge list in :math:`O(N k)` time and memory without allocating
    a dense ``(N, N)`` adjacency matrix. ``radius=1`` gives 4-neighbor nearest
    couplings; ``radius=2`` adds diagonal next-nearest neighbors; higher values
    include successive Euclidean distance shells (matching
    :meth:`~jax_spin.models.LatticeIsing.grid_2d`).

    Args:
        height (int): Positive grid height.
        width (int): Positive grid width.
        radius (int, optional): Number of Euclidean neighbor shells (``>= 1``).
            Default is 1.
        periodic (bool, optional): Use periodic torus wrap-around. Default is True.

    Returns:
        jnp.ndarray: Canonical sorted undirected edges of shape ``(E, 2)`` and
        dtype ``int32`` with ``u < v`` and no duplicates or self-loops.
    """
    _validate_grid_dims(height, width)
    if not isinstance(periodic, bool):
        raise TypeError(f'periodic must be a bool, got {type(periodic).__name__}')
    h_int, w_int = int(height), int(width)
    offsets = _grid_2d_shell_offsets(radius)
    n_sites = h_int * w_int
    src = np.arange(n_sites, dtype=np.int32)
    rows = src // w_int
    cols = src % w_int

    u_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    for dr, dc in offsets:
        if periodic:
            r2 = (rows + dr) % h_int
            c2 = (cols + dc) % w_int
            dst = r2 * w_int + c2
            keep = dst != src
            if np.any(keep):
                u_parts.append(src[keep])
                v_parts.append(dst[keep])
        else:
            r2 = rows + dr
            c2 = cols + dc
            keep = (r2 >= 0) & (r2 < h_int) & (c2 >= 0) & (c2 < w_int)
            if np.any(keep):
                u_parts.append(src[keep])
                v_parts.append(r2[keep] * w_int + c2[keep])

    if not u_parts:
        return jnp.zeros((0, 2), dtype=jnp.int32)
    return _deduplicate_undirected_edges(
        np.concatenate(u_parts),
        np.concatenate(v_parts),
        n_sites,
    )


def grid_lattice_mask(
    height: int,
    width: int,
    *,
    radius: int = 1,
    periodic: bool = True,
) -> jnp.ndarray:
    """Return a symmetric boolean ``(N, N)`` adjacency mask for a 2D lattice.

    Matches :func:`grid_lattice_edges` and :meth:`~jax_spin.models.LatticeIsing.grid_2d`
    with zero diagonal.

    Args:
        height: Positive grid height.
        width: Positive grid width.
        radius: Number of Euclidean neighbor shells (``>= 1``). Default is 1.
        periodic: Use periodic torus wrap-around. Default is True.

    Returns:
        Symmetric boolean mask of shape ``(height * width, height * width)``.
    """
    edges = grid_lattice_edges(height, width, radius=radius, periodic=periodic)
    return edges_to_mask(int(height) * int(width), edges, symmetric=True)


def _grid_knn_neighbors(
    h_int: int,
    w_int: int,
    k_int: int,
    *,
    periodic: bool,
) -> np.ndarray:
    """Compute directed ``(N, k)`` nearest-neighbor indices in ``O(N k)`` memory."""
    n_sites = h_int * w_int
    if periodic:
        max_r = max(1, int(math.ceil(math.hypot(h_int // 2, w_int // 2))))
        r_bound = max(1, int(math.ceil(math.sqrt(k_int))))
        while True:
            r_cur = min(r_bound, max_r)
            dr_vals = np.arange(
                -min(r_cur, (h_int - 1) // 2), min(r_cur, h_int // 2) + 1
            )
            dc_vals = np.arange(
                -min(r_cur, (w_int - 1) // 2), min(r_cur, w_int // 2) + 1
            )
            dr_grid, dc_grid = np.meshgrid(dr_vals, dc_vals, indexing='ij')
            dr_flat = dr_grid.ravel()
            dc_flat = dc_grid.ravel()
            d2 = dr_flat * dr_flat + dc_flat * dc_flat
            keep = (d2 > 0) & (d2 <= r_cur * r_cur)
            d2_cand = d2[keep]
            if d2_cand.size >= k_int or r_cur >= max_r:
                cutoff = int(np.partition(d2_cand, k_int - 1)[k_int - 1])
                sel = keep & (d2 <= cutoff)
                cand_dr = dr_flat[sel].astype(np.int32)
                cand_dc = dc_flat[sel].astype(np.int32)
                cand_d2 = d2[sel].astype(np.int64)
                break
            r_bound = max(r_bound + 1, int(r_bound * 1.5))
    else:
        max_r = max(1, int(math.ceil(math.hypot(h_int - 1, w_int - 1))))
        r_bound = max(1, int(math.ceil(math.sqrt(k_int))))
        while True:
            r_cur = min(r_bound, max_r)
            dr_pos = np.arange(0, min(r_cur, h_int - 1) + 1)
            dc_pos = np.arange(0, min(r_cur, w_int - 1) + 1)
            dr_g, dc_g = np.meshgrid(dr_pos, dc_pos, indexing='ij')
            d2_corner = (dr_g * dr_g + dc_g * dc_g).ravel()
            d2_corner = d2_corner[(d2_corner > 0) & (d2_corner <= r_cur * r_cur)]
            if d2_corner.size >= k_int or r_cur >= max_r:
                cutoff = int(np.partition(d2_corner, k_int - 1)[k_int - 1])
                r_max = math.isqrt(cutoff)
                dr_vals = np.arange(-min(r_max, h_int - 1), min(r_max, h_int - 1) + 1)
                dc_vals = np.arange(-min(r_max, w_int - 1), min(r_max, w_int - 1) + 1)
                dr_grid, dc_grid = np.meshgrid(dr_vals, dc_vals, indexing='ij')
                dr_flat = dr_grid.ravel()
                dc_flat = dc_grid.ravel()
                d2 = dr_flat * dr_flat + dc_flat * dc_flat
                sel = (d2 > 0) & (d2 <= cutoff)
                cand_dr = dr_flat[sel].astype(np.int32)
                cand_dc = dc_flat[sel].astype(np.int32)
                cand_d2 = d2[sel].astype(np.int64)
                break
            r_bound = max(r_bound + 1, int(r_bound * 1.5))

    sites = np.arange(n_sites, dtype=np.int32)
    rows = sites // w_int
    cols = sites % w_int
    r2 = rows[:, None] + cand_dr[None, :]
    c2 = cols[:, None] + cand_dc[None, :]

    if periodic:
        dst = (r2 % h_int) * w_int + (c2 % w_int)
        keys = cand_d2[None, :] * (n_sites + 1) + dst.astype(np.int64)
    else:
        valid = (r2 >= 0) & (r2 < h_int) & (c2 >= 0) & (c2 < w_int)
        dst = np.where(valid, r2 * w_int + c2, n_sites)
        keys = np.where(
            valid,
            cand_d2[None, :] * (n_sites + 1) + dst.astype(np.int64),
            np.iinfo(np.int64).max,
        )

    topk_idx = np.argpartition(keys, k_int - 1, axis=1)[:, :k_int]
    return np.take_along_axis(dst, topk_idx, axis=1).astype(np.int32)


def grid_knn_edges(
    height: int,
    width: int,
    k: int,
    *,
    periodic: bool = True,
) -> jnp.ndarray:
    """Return undirected symmetrized k-nearest-neighbor edges on a 2D grid.

    Computes the exact undirected union of the directed kNN graph in :math:`O(N k)`
    memory without materializing a dense ``(N, N)`` distance matrix, matching
    ``grid_knn_mask(height, width, k, periodic=periodic, symmetrize=True)``.

    Args:
        height (int): Positive grid height.
        width (int): Positive grid width.
        k (int): Number of nearest neighbors per site, ``0 <= k < height * width``.
        periodic (bool, optional): Use wrapped torus distances. Default is True.

    Returns:
        jnp.ndarray: Canonical sorted undirected edges of shape ``(E, 2)`` and
        dtype ``int32`` with ``u < v`` and no duplicates or self-loops.
    """
    _validate_grid_dims(height, width)
    if not isinstance(periodic, bool):
        raise TypeError(f'periodic must be a bool, got {type(periodic).__name__}')
    h_int, w_int = int(height), int(width)
    n_sites = h_int * w_int
    k_int = _validate_knn_k(k, n_sites)
    if k_int == 0:
        return jnp.zeros((0, 2), dtype=jnp.int32)

    nbrs = _grid_knn_neighbors(h_int, w_int, k_int, periodic=periodic)
    src = np.repeat(np.arange(n_sites, dtype=np.int32), k_int)
    return _deduplicate_undirected_edges(src, nbrs.ravel(), n_sites)
