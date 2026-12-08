"""Host-side independent-set graph coloring primitives for block Gibbs sampling."""

from typing import NamedTuple, Protocol, runtime_checkable

import jax.numpy as jnp
import numpy as np


class Coloring(NamedTuple):
    """Padded independent-set block coloring of a spin graph.

    Attributes:
        block_indices: Spin indices per color block, shape ``(n_colors, max_block_size)``,
            dtype ``int32``. Padded invalid entries hold ``n_spins`` (out-of-bounds
            sentinel for safe ``mode="drop"`` scatter updates).
        block_mask: Boolean validity mask matching ``block_indices`` shape.
    """

    block_indices: jnp.ndarray
    block_mask: jnp.ndarray


def pack_colors(colors: np.ndarray, n_colors: int) -> Coloring:
    """Pack a 1D per-spin color array into padded ``(n_colors, max_block_size)`` arrays."""
    n_spins = int(colors.shape[0])
    counts = np.bincount(colors, minlength=n_colors)
    nonempty = counts > 0
    if not np.all(nonempty):
        remap = np.empty(n_colors, dtype=np.int32)
        remap[nonempty] = np.arange(int(np.sum(nonempty)), dtype=np.int32)
        colors = remap[colors]
        counts = counts[nonempty]
        n_colors = int(counts.shape[0])

    max_block = int(counts.max())
    order = np.argsort(colors, kind='stable')
    sorted_colors = colors[order]
    offsets = np.cumsum(counts) - counts
    pos_in_color = np.arange(n_spins, dtype=np.int64) - offsets[sorted_colors]

    block_indices = np.full((n_colors, max_block), n_spins, dtype=np.int32)
    block_mask = np.zeros((n_colors, max_block), dtype=bool)
    block_indices[sorted_colors, pos_in_color] = order.astype(np.int32)
    block_mask[sorted_colors, pos_in_color] = True
    return Coloring(
        block_indices=jnp.asarray(block_indices, dtype=jnp.int32),
        block_mask=jnp.asarray(block_mask, dtype=jnp.bool_),
    )


def color_sparse_graph(
    neighbors: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, int]:
    """Compute a valid vertex coloring via vectorized parallel MIS extraction in NumPy."""
    n_spins, max_deg = neighbors.shape
    if max_deg == 0 or not np.any(mask):
        return np.zeros(n_spins, dtype=np.int32), 1

    rng = np.random.default_rng(0)
    priority = rng.permutation(n_spins).astype(np.int32)
    colors = np.full(n_spins, -1, dtype=np.int32)
    uncolored = np.ones(n_spins, dtype=bool)
    color_id = 0

    while np.any(uncolored):
        cand = uncolored.copy()
        in_mis = np.zeros(n_spins, dtype=bool)
        while np.any(cand):
            nbr_cand = mask & cand[neighbors]
            nbr_prio = np.where(nbr_cand, priority[neighbors], -1)
            is_peak = cand & (priority > nbr_prio.max(axis=1))
            in_mis |= is_peak
            has_peak_nbr = np.any(mask & is_peak[neighbors], axis=1)
            cand &= ~(is_peak | has_peak_nbr)
        colors[in_mis] = color_id
        uncolored &= ~in_mis
        color_id += 1

    return colors, color_id


def color_1d_axis(
    length: int, max_d: int, periodic: bool
) -> tuple[np.ndarray, int] | None:
    """Analytical coloring for a 1D axis with maximum interaction distance ``max_d``."""
    if max_d == 0:
        return np.zeros(length, dtype=np.int32), 1
    stride = max_d + 1
    coords = np.arange(length, dtype=np.int32)
    if not periodic or length % stride == 0:
        colors = coords % stride
        return colors, min(stride, length)
    if length >= 2 * max_d + 1:
        rem = length % stride
        cutoff = length - rem
        colors = np.where(coords < cutoff, coords % stride, stride + (coords - cutoff))
        return colors.astype(np.int32), stride + rem
    return None


@runtime_checkable
class _Colorable(Protocol):
    def _block_coloring(self) -> Coloring | None: ...


def model_coloring(model: object) -> Coloring | None:
    """Return a model-provided coloring when available."""
    return model._block_coloring() if isinstance(model, _Colorable) else None
