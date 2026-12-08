"""Translation-invariant 1D and 2D lattice Ising model with weight-shared offsets."""

import math
import numbers
from typing import ClassVar, Self, cast

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike

from jax_spin._io_registry import register_io_schema
from jax_spin.graphs import _grid_2d_shell_offsets
from jax_spin.models._coloring import (
    Coloring,
    color_1d_axis,
    color_sparse_graph,
    pack_colors,
)
from jax_spin.models._validation import (
    resolve_float_dtype,
    resolve_lattice_field,
    resolve_scalar_or_array,
    validate_positive_int,
)
from jax_spin.models.base import EnergyModel
from jax_spin.models.ising import Ising


def _open_bc_slices(
    grid_shape: tuple[int, ...],
    offset: tuple[int, ...],
) -> tuple[tuple[slice, ...], tuple[slice, ...]] | None:
    """Return ``(src_slices, dst_slices)`` pairing ``x`` with ``x + offset`` under open BCs."""
    src_slices: list[slice] = []
    dst_slices: list[slice] = []
    for size, delta in zip(grid_shape, offset, strict=True):
        if abs(delta) >= size:
            return None
        if delta >= 0:
            src_slices.append(slice(0, size - delta))
            dst_slices.append(slice(delta, size))
        else:
            src_slices.append(slice(-delta, size))
            dst_slices.append(slice(0, size + delta))
    return tuple(src_slices), tuple(dst_slices)


def _resolve_grid_weights_and_field(
    n_offsets: int,
    *,
    weights: jnp.ndarray | float | None,
    h: jnp.ndarray | float | None,
    dtype: DTypeLike | None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Resolve ``(weights, h)`` dtypes consistently for ``grid_1d`` / ``grid_2d``."""
    resolved_dtype = resolve_float_dtype(dtype)
    default_w_dtype = resolved_dtype
    if (
        dtype is None
        and (
            weights is None
            or (isinstance(weights, (int, float)) and not isinstance(weights, bool))
        )
        and h is not None
        and not isinstance(h, (int, float, bool))
    ):
        h_probe = jnp.asarray(h)
        if jnp.issubdtype(h_probe.dtype, jnp.floating):
            default_w_dtype = h_probe.dtype
    w = resolve_scalar_or_array(weights, (n_offsets,), default_w_dtype, name='weights')
    if dtype is not None:
        w = w.astype(resolved_dtype)
    h_arr = resolve_lattice_field(h, w.dtype)
    if dtype is not None:
        h_arr = h_arr.astype(resolved_dtype)
    return w, h_arr


@register_io_schema(
    {
        'grid_shape': 'int_tuple',
        'offsets': 'int_tuple_list',
        'weights': 'array',
        'h': 'array',
        'periodic': 'bool',
    }
)
class LatticeIsing(EnergyModel):
    r"""Translation-invariant Ising model on a 1D or 2D lattice with weight-shared offsets.

    Each offset :math:`o \in \text{offsets}` is paired automatically with :math:`-o`
    under shared weight :math:`w_o`, guaranteeing coupling symmetry by construction:

    .. math::
        H(s) = -\sum_{o \in \text{offsets}} w_o \sum_{x} s_x s_{x + o} - \sum_x h_x s_x,

    where the inner sum wraps modulo ``grid_shape`` when ``periodic=True`` and is
    restricted to in-bounds pairs :math:`x, x + o \in \Lambda` when ``periodic=False``.
    Spins are flattened in row-major order to length ``N = prod(grid_shape)``.
    """

    grid_shape: tuple[int, ...] = eqx.field(static=True)
    offsets: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    weights: jnp.ndarray
    h: jnp.ndarray
    periodic: bool = eqx.field(static=True)
    symmetric_couplings: ClassVar[bool] = True

    def __init__(
        self,
        grid_shape: tuple[int, ...],
        offsets: tuple[tuple[int, ...], ...],
        weights: jnp.ndarray,
        h: jnp.ndarray,
        periodic: bool = True,
    ):
        if not isinstance(grid_shape, tuple) or len(grid_shape) not in (1, 2):
            raise ValueError(
                f'grid_shape must be a 1D or 2D tuple of positive ints, got {grid_shape!r}'
            )
        if any(
            isinstance(s, (bool, np.bool_))
            or not isinstance(s, numbers.Integral)
            or int(s) < 1
            for s in grid_shape
        ):
            raise ValueError(
                f'grid_shape entries must be positive ints, got {grid_shape!r}'
            )
        grid_shape = tuple(int(s) for s in grid_shape)
        if not isinstance(periodic, bool):
            raise TypeError(f'periodic must be a bool, got {type(periodic).__name__}')

        ndim = len(grid_shape)
        if not isinstance(offsets, tuple):
            raise ValueError(
                f'offsets must be a tuple of offset tuples, got {type(offsets).__name__}'
            )

        norm_offsets: list[tuple[int, ...]] = []
        seen: set[tuple[int, ...]] = set()
        for offset in offsets:
            if not isinstance(offset, tuple) or len(offset) != ndim:
                raise ValueError(
                    f'Each offset must be a tuple of length {ndim}, got {offset!r}'
                )
            if any(
                isinstance(d, (bool, np.bool_)) or not isinstance(d, numbers.Integral)
                for d in offset
            ):
                raise ValueError(f'Offset entries must be ints, got {offset!r}')
            offset_int = tuple(int(d) for d in offset)
            if all(d == 0 for d in offset_int):
                raise ValueError('Offset cannot be the zero vector (self-loop)')
            neg_offset = tuple(-d for d in offset_int)
            if offset_int in seen or neg_offset in seen:
                raise ValueError(
                    f'Offset {offset_int!r} duplicates or negates an existing half-space offset'
                )
            if periodic and all(
                d % s == 0 for d, s in zip(offset_int, grid_shape, strict=True)
            ):
                raise ValueError(
                    f'Periodic offset {offset_int!r} wraps to a self-loop on grid_shape {grid_shape!r}'
                )
            seen.add(offset_int)
            norm_offsets.append(offset_int)
        offsets = tuple(norm_offsets)

        weights = jnp.asarray(weights)
        h = jnp.asarray(h)
        if weights.ndim != 1 or weights.shape[0] != len(offsets):
            raise ValueError(
                f'weights must be 1D of length {len(offsets)}, got shape {weights.shape}'
            )
        if not jnp.issubdtype(weights.dtype, jnp.floating):
            raise ValueError(f'weights must have floating dtype, got {weights.dtype}')

        n_spins = math.prod(grid_shape)
        if h.shape not in ((), (1,), (n_spins,)):
            raise ValueError(
                f'h must have shape (), (1,), or ({n_spins},), got shape {h.shape}'
            )
        if not jnp.issubdtype(h.dtype, jnp.floating):
            raise ValueError(f'h must have floating dtype, got {h.dtype}')

        self.grid_shape = grid_shape
        self.offsets = offsets
        self.weights = weights
        self.h = h
        self.periodic = periodic

    @classmethod
    def grid_1d(
        cls,
        length: int,
        *,
        radius: int = 1,
        periodic: bool = True,
        weights: jnp.ndarray | float | None = None,
        h: jnp.ndarray | float | None = None,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Construct a 1D translation-invariant Ising chain/ring up to interaction range ``radius``."""
        r = validate_positive_int(radius, 'radius')
        offsets = tuple((d,) for d in range(1, r + 1))
        w, h_arr = _resolve_grid_weights_and_field(
            len(offsets), weights=weights, h=h, dtype=dtype
        )
        return cls(
            grid_shape=(length,),
            offsets=offsets,
            weights=w,
            h=h_arr,
            periodic=periodic,
        )

    @classmethod
    def grid_2d(
        cls,
        height: int,
        width: int,
        *,
        radius: int = 1,
        periodic: bool = True,
        weights: jnp.ndarray | float | None = None,
        h: jnp.ndarray | float | None = None,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Construct a 2D translation-invariant Ising lattice.

        ``radius=1`` uses nearest neighbors ``((0, 1), (1, 0))``; ``radius=2`` adds
        next-nearest diagonal neighbors ``((0, 1), (1, 0), (1, 1), (1, -1))``; higher
        values include successive Euclidean distance shells.
        """
        offsets = _grid_2d_shell_offsets(radius)
        w, h_arr = _resolve_grid_weights_and_field(
            len(offsets), weights=weights, h=h, dtype=dtype
        )
        return cls(
            grid_shape=(height, width),
            offsets=offsets,
            weights=w,
            h=h_arr,
            periodic=periodic,
        )

    @property
    def n_spins(self) -> int:
        return math.prod(self.grid_shape)

    def _compute_dtype(self) -> jnp.dtype:
        return jnp.result_type(self.weights.dtype, self.h.dtype)

    def _uniform_h(self) -> jnp.ndarray | None:
        if self.h.ndim == 0:
            return self.h
        if self.h.shape == (1,):
            return self.h[0]
        return None

    def _site_h(self, idx: int | jnp.ndarray) -> jnp.ndarray:
        h_scalar = self._uniform_h()
        return self.h[idx] if h_scalar is None else h_scalar

    def _all_h(self) -> jnp.ndarray:
        h_scalar = self._uniform_h()
        return (
            self.h if h_scalar is None else jnp.broadcast_to(h_scalar, (self.n_spins,))
        )

    def _clip_couplings(
        self,
        min_val: float | None,
        max_val: float | None,
    ) -> Self:
        clipped = jnp.clip(self.weights, min=min_val, max=max_val)
        return cast(Self, eqx.tree_at(lambda m: m.weights, self, clipped))

    def _shift_indices_jnp(
        self, idx: int | jnp.ndarray, deltas: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Shift flat site index/indices ``idx`` by offset(s) ``deltas`` -> ``(dst, valid)``."""
        if len(self.grid_shape) == 1:
            length = self.grid_shape[0]
            raw = idx + deltas
            if self.periodic:
                return raw % length, jnp.ones_like(raw, dtype=jnp.bool_)
            valid = (raw >= 0) & (raw < length)
            return jnp.clip(raw, 0, length - 1), valid
        height, width = self.grid_shape
        row, col = jnp.divmod(idx, width)
        r_raw = row + deltas[..., 0]
        c_raw = col + deltas[..., 1]
        if self.periodic:
            dst = (r_raw % height) * width + (c_raw % width)
            return dst, jnp.ones_like(dst, dtype=jnp.bool_)
        valid = (r_raw >= 0) & (r_raw < height) & (c_raw >= 0) & (c_raw < width)
        dst = jnp.clip(r_raw, 0, height - 1) * width + jnp.clip(c_raw, 0, width - 1)
        return dst, valid

    def _lattice_neighbor_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Build padded ``(N, 2 * n_offsets)`` neighbor arrays for fallback coloring."""
        n_spins = self.n_spins
        n_off = len(self.offsets)
        if n_off == 0:
            return np.zeros((n_spins, 0), dtype=np.int32), np.zeros(
                (n_spins, 0), dtype=bool
            )
        nbrs = np.zeros((n_spins, 2 * n_off), dtype=np.int32)
        mask = np.zeros((n_spins, 2 * n_off), dtype=bool)
        sites = np.arange(n_spins, dtype=np.int32)
        is_1d = len(self.grid_shape) == 1
        rows = sites if is_1d else sites // self.grid_shape[1]
        cols = sites if is_1d else sites % self.grid_shape[1]

        for k, offset in enumerate(self.offsets):
            neg_offset = tuple(-d for d in offset)
            for slot, step in ((2 * k, offset), (2 * k + 1, neg_offset)):
                if is_1d:
                    length = self.grid_shape[0]
                    raw = sites + step[0]
                    if self.periodic:
                        dst = raw % length
                        valid = dst != sites
                    else:
                        valid = (raw >= 0) & (raw < length)
                        dst = np.clip(raw, 0, length - 1)
                else:
                    height, width = self.grid_shape
                    r2, c2 = rows + step[0], cols + step[1]
                    if self.periodic:
                        dst = (r2 % height) * width + (c2 % width)
                        valid = dst != sites
                    else:
                        valid = (r2 >= 0) & (r2 < height) & (c2 >= 0) & (c2 < width)
                        dst = np.clip(r2, 0, height - 1) * width + np.clip(
                            c2, 0, width - 1
                        )
                nbrs[:, slot] = dst
                mask[:, slot] = valid
        return nbrs, mask

    def _block_coloring(self) -> Coloring:
        """Compute an exact independent-set coloring for this 1D or 2D lattice."""
        n_spins = self.n_spins
        if len(self.offsets) == 0:
            return pack_colors(np.zeros(n_spins, dtype=np.int32), 1)

        if len(self.grid_shape) == 1:
            length = self.grid_shape[0]
            max_d = max(abs(o[0]) for o in self.offsets)
            res_1d = color_1d_axis(length, max_d, self.periodic)
            if res_1d is not None:
                return pack_colors(*res_1d)
            nbrs, mask = self._lattice_neighbor_arrays()
            return pack_colors(*color_sparse_graph(nbrs, mask))

        height, width = self.grid_shape
        nn_set = {(0, 1), (1, 0), (0, -1), (-1, 0)}
        if set(self.offsets).issubset(nn_set):
            can_checkerboard = (not self.periodic) or (
                (height == 1 or height % 2 == 0) and (width == 1 or width % 2 == 0)
            )
            if can_checkerboard:
                rows = np.arange(height, dtype=np.int32)[:, None]
                cols = np.arange(width, dtype=np.int32)[None, :]
                colors = ((rows + cols) % 2).reshape(-1)
                return pack_colors(colors, 2)

        max_dr = max(abs(o[0]) for o in self.offsets)
        max_dc = max(abs(o[1]) for o in self.offsets)
        res_r = color_1d_axis(height, max_dr, self.periodic)
        res_c = color_1d_axis(width, max_dc, self.periodic)
        if res_r is not None and res_c is not None:
            cr, n_cr = res_r
            cc, n_cc = res_c
            colors = (cr[:, None] * n_cc + cc[None, :]).reshape(-1)
            return pack_colors(colors, n_cr * n_cc)

        nbrs, mask = self._lattice_neighbor_arrays()
        return pack_colors(*color_sparse_graph(nbrs, mask))

    def _field_energy(self, states: jnp.ndarray) -> jnp.ndarray:
        h_scalar = self._uniform_h()
        if h_scalar is not None:
            return h_scalar * jnp.sum(states, axis=-1)
        return states @ self.h

    def _interaction_energy(self, grids: jnp.ndarray, *, batched: bool) -> jnp.ndarray:
        dtype = grids.dtype
        grid_axes = tuple(
            range(1 if batched else 0, (1 if batched else 0) + len(self.grid_shape))
        )
        interaction = jnp.zeros((grids.shape[0],) if batched else (), dtype=dtype)
        prefix = (slice(None),) if batched else ()

        if self.periodic:
            for k, offset in enumerate(self.offsets):
                shifted = jnp.roll(
                    grids, shift=tuple(-d for d in offset), axis=grid_axes
                )
                interaction = interaction + self.weights[k] * jnp.sum(
                    grids * shifted, axis=grid_axes
                )
        else:
            for k, offset in enumerate(self.offsets):
                slices = _open_bc_slices(self.grid_shape, offset)
                if slices is not None:
                    src_slices, dst_slices = slices
                    interaction = interaction + self.weights[k] * jnp.sum(
                        grids[(*prefix, *src_slices)] * grids[(*prefix, *dst_slices)],
                        axis=grid_axes,
                    )
        return interaction

    def energy(self, state: jnp.ndarray) -> jnp.ndarray:
        dtype = self._compute_dtype()
        s_f = state.astype(dtype)
        interaction = self._interaction_energy(
            s_f.reshape(self.grid_shape), batched=False
        )
        return -interaction - self._field_energy(s_f)

    def batch_energy(self, states: jnp.ndarray) -> jnp.ndarray:
        dtype = self._compute_dtype()
        S = states.astype(dtype)
        interaction = self._interaction_energy(
            S.reshape((S.shape[0], *self.grid_shape)), batched=True
        )
        return -interaction - self._field_energy(S)

    def local_field(self, state: jnp.ndarray, idx: int | jnp.ndarray) -> jnp.ndarray:
        """Compute ``h_idx + sum_o w_o (s_{idx + o} + s_{idx - o})`` in ``O(|offsets|)``."""
        dtype = self._compute_dtype()
        zero = jnp.asarray(0.0, dtype=dtype)

        if len(self.offsets) == 0:
            return self._site_h(idx).astype(dtype)

        deltas = (
            jnp.asarray([o[0] for o in self.offsets], dtype=jnp.int32)
            if len(self.grid_shape) == 1
            else jnp.asarray(self.offsets, dtype=jnp.int32)
        )
        idx_plus, valid_plus = self._shift_indices_jnp(idx, deltas)
        idx_minus, valid_minus = self._shift_indices_jnp(idx, -deltas)
        s_plus = (
            state[idx_plus].astype(dtype)
            if self.periodic
            else jnp.where(valid_plus, state[idx_plus].astype(dtype), zero)
        )
        s_minus = (
            state[idx_minus].astype(dtype)
            if self.periodic
            else jnp.where(valid_minus, state[idx_minus].astype(dtype), zero)
        )
        interaction = jnp.sum(self.weights.astype(dtype) * (s_plus + s_minus))
        return self._site_h(idx).astype(dtype) + interaction

    def conditional_logit(
        self, state: jnp.ndarray, idx: int | jnp.ndarray
    ) -> jnp.ndarray:
        return 2.0 * self.local_field(state, idx)

    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        dtype = self._compute_dtype()
        grid = state.reshape(self.grid_shape).astype(dtype)
        fields = jnp.zeros(self.grid_shape, dtype=dtype)
        axes = tuple(range(len(self.grid_shape)))

        if self.periodic:
            for k, offset in enumerate(self.offsets):
                shifted_plus = jnp.roll(
                    grid, shift=tuple(-d for d in offset), axis=axes
                )
                shifted_minus = jnp.roll(grid, shift=offset, axis=axes)
                fields = fields + self.weights[k] * (shifted_plus + shifted_minus)
        else:
            for k, offset in enumerate(self.offsets):
                slices = _open_bc_slices(self.grid_shape, offset)
                if slices is not None:
                    src_slices, dst_slices = slices
                    w = self.weights[k]
                    fields = fields.at[src_slices].add(w * grid[dst_slices])
                    fields = fields.at[dst_slices].add(w * grid[src_slices])

        return 2.0 * (fields.reshape(-1) + self._all_h().astype(dtype))

    def to_dense(self) -> Ising:
        """Materialize the equivalent dense :class:`~jax_spin.models.Ising`."""
        dtype = self._compute_dtype()
        n_spins = self.n_spins
        J = jnp.zeros((n_spins, n_spins), dtype=dtype)
        src = jnp.arange(n_spins, dtype=jnp.int32)
        zero = jnp.asarray(0.0, dtype=dtype)
        is_1d = len(self.grid_shape) == 1

        for k, offset in enumerate(self.offsets):
            w = self.weights[k].astype(dtype)
            delta = jnp.asarray(offset[0] if is_1d else offset, dtype=jnp.int32)
            dst, valid = self._shift_indices_jnp(src, delta)
            contrib = w if self.periodic else jnp.where(valid, w, zero)
            J = J.at[src, dst].add(contrib)
            J = J.at[dst, src].add(contrib)

        h_vec = self._all_h().astype(dtype)
        return Ising(J=J, h=h_vec)

    def __repr__(self) -> str:
        if not hasattr(self.h, 'shape'):
            return super().__repr__()
        return (
            f'LatticeIsing(grid_shape={self.grid_shape}, '
            f'n_offsets={len(self.offsets)}, periodic={self.periodic}, h_shape={self.h.shape})'
        )
