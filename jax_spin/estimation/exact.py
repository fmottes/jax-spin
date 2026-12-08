"""Exact computations for small binary energy models by exhaustive enumeration.

These utilities enumerate all ``2**N`` spin configurations to compute exact
partition functions and moments. Cost grows as ``O(2**N)`` in time and
``O(chunk_size)`` in memory.
"""

from collections.abc import Callable
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.models import EnergyModel, Independent
from jax_spin.models._validation import is_traced, validate_positive_int

_MAX_ENUM_SPINS = 24


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class ExactLogZResult:
    """Exact scalar log-partition function in nats."""

    log_z: jnp.ndarray

    def __repr__(self) -> str:
        if self.log_z.ndim:
            return f'ExactLogZResult(batch_shape={self.log_z.shape})'
        if is_traced(self.log_z):
            return 'ExactLogZResult(log_z=<traced>)'
        return f'ExactLogZResult(log_z={float(self.log_z):.4f})'


@dataclass(frozen=True)
class Exact:
    """Configuration for exact partition-function computation.

    Uses a model-provided exact normalizer when available, including the
    :math:`O(N)` closed form for :class:`~jax_spin.models.Independent`
    and chunked exhaustive enumeration over all :math:`2^N` states (for ``N <= 24``)
    for general equilibrium :class:`~jax_spin.models.EnergyModel` instances.

    Attributes:
        chunk_size: Number of states processed per ``lax.scan`` chunk.
    """

    chunk_size: int = 2**14

    def __post_init__(self) -> None:
        validate_positive_int(self.chunk_size, 'chunk_size')


def _validate_n_spins(n_spins: int) -> None:
    n_spins_int = validate_positive_int(n_spins, 'n_spins')
    if n_spins_int > _MAX_ENUM_SPINS:
        raise ValueError(
            f'Refusing to enumerate 2^{n_spins_int} states for {n_spins_int} spins '
            f'(limit is {_MAX_ENUM_SPINS}). Use log_partition(model, AIS(...), key=key) '
            'or ParallelTempering(...) instead.'
        )


def _states_chunk(start: int | jnp.ndarray, size: int, n_spins: int) -> jnp.ndarray:
    """States for integer codes [start, start+size), shape (size, n_spins), values ±1."""
    codes = start + jnp.arange(size, dtype=jnp.uint32)
    bits = (codes[:, None] >> jnp.arange(n_spins, dtype=jnp.uint32)[None, :]) & 1
    dtype = jnp.float64 if bool(jax.config.jax_enable_x64) else jnp.float32
    return 2.0 * bits.astype(dtype) - 1.0


def _logits_for_states(model: EnergyModel, S: jnp.ndarray) -> jnp.ndarray:
    """Compute ``-E(s)`` for a batch of states ``S``."""
    return -model.batch_energy(S)


def _scan_chunks[AccT](
    chunk_fn: Callable[[jnp.ndarray, int], AccT],
    merge_fn: Callable[[AccT, AccT], AccT],
    size: int,
    n_full: int,
    rem: int,
) -> AccT:
    """Reduce ``chunk_fn`` over ``n_full`` full chunks and an optional ``rem`` tail."""
    acc = chunk_fn(jnp.asarray(0, dtype=jnp.uint32), size)
    if n_full > 1:
        starts = jnp.arange(1, n_full, dtype=jnp.uint32) * jnp.asarray(
            size, dtype=jnp.uint32
        )

        def step(carry: AccT, start: jnp.ndarray) -> tuple[AccT, None]:
            return merge_fn(carry, chunk_fn(start, size)), None

        acc, _ = jax.lax.scan(step, acc, starts)
    if rem > 0:
        tail_start = jnp.asarray(n_full * size, dtype=jnp.uint32)
        acc = merge_fn(acc, chunk_fn(tail_start, rem))
    return acc


type _LogMass = tuple[jnp.ndarray, jnp.ndarray]


def _normalize_chunk(logits: jnp.ndarray) -> tuple[_LogMass, jnp.ndarray]:
    offset = jax.lax.stop_gradient(jnp.max(logits))
    shifted = logits - offset
    log_mass = jnp.log(jnp.sum(jnp.exp(shifted)))
    return (offset, log_mass), shifted - log_mass


def _merge_log_masses(
    a: _LogMass, b: _LogMass
) -> tuple[_LogMass, jnp.ndarray, jnp.ndarray]:
    # Keep the offset separate, so rounding never erases mass from ties.
    offset = jnp.maximum(a[0], b[0])
    log_a = (a[0] - offset) + a[1]
    log_b = (b[0] - offset) + b[1]
    log_mass = jnp.logaddexp(log_a, log_b)
    return (
        (offset, log_mass),
        jax.nn.log_sigmoid(log_a - log_b),
        jax.nn.log_sigmoid(log_b - log_a),
    )


def _probability_weighted(log_weight: jnp.ndarray, value: jnp.ndarray) -> jnp.ndarray:
    weight = jnp.exp(log_weight)
    return jnp.where(weight > 0.0, weight * value, 0.0)


@eqx.filter_jit
def _scan_log_mass(model: EnergyModel, size: int, n_full: int, rem: int) -> _LogMass:
    def chunk_mass(start: jnp.ndarray, n: int) -> _LogMass:
        logits = _logits_for_states(model, _states_chunk(start, n, model.n_spins))
        return _normalize_chunk(logits)[0]

    return _scan_chunks(
        chunk_mass, lambda a, b: _merge_log_masses(a, b)[0], size, n_full, rem
    )


@eqx.filter_jit
def _scan_moments(
    model: EnergyModel, size: int, n_full: int, rem: int
) -> tuple[jnp.ndarray, jnp.ndarray]:
    def chunk_fn(
        start: jnp.ndarray, n: int
    ) -> tuple[_LogMass, tuple[jnp.ndarray, jnp.ndarray]]:
        S = _states_chunk(start, n, model.n_spins)
        logits = _logits_for_states(model, S)
        mass, _ = _normalize_chunk(logits)
        # Use the same probability normalization as the logsumexp gradient.
        p = jax.nn.softmax(logits)
        return mass, (p @ S, S.T @ (S * p[:, None]))

    def merge(
        a: tuple[_LogMass, tuple[jnp.ndarray, jnp.ndarray]],
        b: tuple[_LogMass, tuple[jnp.ndarray, jnp.ndarray]],
    ) -> tuple[_LogMass, tuple[jnp.ndarray, jnp.ndarray]]:
        mass, log_a, log_b = _merge_log_masses(a[0], b[0])
        wa, wb = jnp.exp(log_a), jnp.exp(log_b)
        return mass, (wa * a[1][0] + wb * b[1][0], wa * a[1][1] + wb * b[1][1])

    _, (m, corr) = _scan_chunks(chunk_fn, merge, size, n_full, rem)
    corr = corr.at[jnp.diag_indices(model.n_spins)].set(1.0)
    return m, corr


def _validate_chunk_size(chunk_size: int) -> int:
    return validate_positive_int(chunk_size, 'chunk_size')


def _chunk_geometry(n_spins: int, chunk_size: int) -> tuple[int, int, int]:
    cs = _validate_chunk_size(chunk_size)
    n_states = 2 ** int(n_spins)
    size = min(cs, n_states)
    n_full, rem = divmod(n_states, size)
    return size, n_full, rem


def _exact_log_mass(model: EnergyModel, *, chunk_size: int = 2**14) -> _LogMass:
    """Return the logit offset and log mass relative to that offset."""
    _validate_chunk_size(chunk_size)
    log_z = model.exact_log_partition()
    if log_z is not None:
        return jnp.zeros_like(log_z), log_z
    _validate_n_spins(model.n_spins)
    size, n_full, rem = _chunk_geometry(model.n_spins, chunk_size)
    return _scan_log_mass(model, size, n_full, rem)


def _exact_log_partition(model: EnergyModel, *, chunk_size: int = 2**14) -> jnp.ndarray:
    """Return the absolute log normalizer."""
    offset, log_mass = _exact_log_mass(model, chunk_size=chunk_size)
    return offset + log_mass


@eqx.filter_jit
def _scan_entropy(model: EnergyModel, size: int, n_full: int, rem: int) -> jnp.ndarray:
    def chunk_fn(start: jnp.ndarray, n: int) -> tuple[_LogMass, jnp.ndarray]:
        logits = _logits_for_states(model, _states_chunk(start, n, model.n_spins))
        mass, log_p = _normalize_chunk(logits)
        return mass, -jnp.sum(_probability_weighted(log_p, log_p))

    def merge_entropy(
        a: tuple[_LogMass, jnp.ndarray],
        b: tuple[_LogMass, jnp.ndarray],
    ) -> tuple[_LogMass, jnp.ndarray]:
        mass, log_a, log_b = _merge_log_masses(a[0], b[0])
        return mass, _probability_weighted(log_a, a[1] - log_a) + _probability_weighted(
            log_b, b[1] - log_b
        )

    _, entropy_val = _scan_chunks(
        chunk_fn,
        merge_entropy,
        size,
        n_full,
        rem,
    )
    return jnp.maximum(entropy_val, jnp.asarray(0.0, dtype=entropy_val.dtype))


@eqx.filter_jit
def _scan_kl_divergence(
    p_model: EnergyModel,
    q_model: EnergyModel,
    size: int,
    n_full: int,
    rem: int,
) -> jnp.ndarray:
    def chunk_fn(start: jnp.ndarray, n: int) -> tuple[_LogMass, _LogMass, jnp.ndarray]:
        S = _states_chunk(start, n, p_model.n_spins)
        mass_p, log_p = _normalize_chunk(_logits_for_states(p_model, S))
        mass_q, log_q = _normalize_chunk(_logits_for_states(q_model, S))
        return mass_p, mass_q, jnp.sum(_probability_weighted(log_p, log_p - log_q))

    def merge_fn(
        a: tuple[_LogMass, _LogMass, jnp.ndarray],
        b: tuple[_LogMass, _LogMass, jnp.ndarray],
    ) -> tuple[_LogMass, _LogMass, jnp.ndarray]:
        mass_p, log_pa, log_pb = _merge_log_masses(a[0], b[0])
        mass_q, log_qa, log_qb = _merge_log_masses(a[1], b[1])
        # The KL chain rule combines conditional KL with the binary split's KL.
        kl = _probability_weighted(log_pa, a[2] + (log_pa - log_qa))
        kl += _probability_weighted(log_pb, b[2] + (log_pb - log_qb))
        return mass_p, mass_q, kl

    _, _, kl = _scan_chunks(chunk_fn, merge_fn, size, n_full, rem)
    return jnp.maximum(kl, 0.0)


def moments(
    model: EnergyModel, *, chunk_size: int = 2**14
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute exact first and second moments via closed form or exhaustive enumeration.

    Uses the :math:`O(N^2)` exact closed form for :class:`~jax_spin.models.Independent`
    (supporting arbitrary ``N``). For general equilibrium models with ``N <= 24``,
    enumerates all ``2**n_spins`` configurations in a single pass inside
    ``jax.lax.scan`` with online ``logaddexp`` rescaling to bound peak memory.

    Args:
        model: Binary energy model to evaluate.
        chunk_size: Number of states to process per chunk. Default is ``2**14``.

    Returns:
        ``(m, corr)`` where ``m`` has shape ``(n_spins,)`` and ``corr`` has
        shape ``(n_spins, n_spins)`` with diagonal exactly ``1.0``.
    """
    if not isinstance(model, EnergyModel):
        raise TypeError(
            f'model must be an EnergyModel instance, got {type(model).__name__}'
        )
    _validate_chunk_size(chunk_size)
    if type(model) is Independent:
        m = jnp.tanh(model.h)
        corr = jnp.outer(m, m).at[jnp.diag_indices(model.n_spins)].set(1.0)
        return m, corr
    _validate_n_spins(model.n_spins)
    size, n_full, rem = _chunk_geometry(model.n_spins, chunk_size)
    return _scan_moments(model, size, n_full, rem)


def entropy(model: EnergyModel, *, chunk_size: int = 2**14) -> jnp.ndarray:
    r"""Compute the exact Shannon entropy :math:`H(P) = -\sum_s P(s)\log P(s)` in nats.

    Uses an :math:`O(N)` closed form for :class:`~jax_spin.models.Independent`
    and single-pass chunked exhaustive enumeration (``N <= 24``) for general
    :class:`~jax_spin.models.EnergyModel` instances.

    Args:
        model: Binary equilibrium energy model.
        chunk_size: Number of states to process per scan chunk. Default is ``2**14``.

    Returns:
        Scalar non-negative Shannon entropy in nats.

    Raises:
        TypeError: If ``model`` is not an :class:`~jax_spin.models.EnergyModel`.
        ValueError: If ``chunk_size < 1`` or ``model.n_spins > 24`` (for non-``Independent`` models).
    """
    if not isinstance(model, EnergyModel):
        raise TypeError(
            f'model must be an EnergyModel instance, got {type(model).__name__}'
        )
    _validate_chunk_size(chunk_size)
    if type(model) is Independent:
        abs_2h = 2.0 * jnp.abs(model.h)
        return jnp.sum(jax.nn.softplus(-abs_2h) + abs_2h * jax.nn.sigmoid(-abs_2h))
    _validate_n_spins(model.n_spins)
    size, n_full, rem = _chunk_geometry(model.n_spins, chunk_size)
    return _scan_entropy(model, size, n_full, rem)


def kl_divergence(
    p: EnergyModel,
    q: EnergyModel,
    *,
    chunk_size: int = 2**14,
) -> jnp.ndarray:
    r"""Compute the exact KL divergence :math:`D_{\mathrm{KL}}(P \| Q)` in nats.

    Evaluates :math:`\sum_s P(s) \log \frac{P(s)}{Q(s)} = (\log Z_Q - \log Z_P)
    + \mathbb{E}_P[H_Q(s) - H_P(s)]`. Uses an :math:`O(N)` closed form when
    both models are :class:`~jax_spin.models.Independent`, and single-pass
    chunked enumeration (``N <= 24``) otherwise.

    Args:
        p: Reference equilibrium :class:`~jax_spin.models.EnergyModel`.
        q: Target equilibrium :class:`~jax_spin.models.EnergyModel` with the same ``n_spins``.
        chunk_size: Number of states to process per scan chunk. Default is ``2**14``.

    Returns:
        Scalar non-negative KL divergence in nats.

    Raises:
        TypeError: If ``p`` or ``q`` is not an :class:`~jax_spin.models.EnergyModel`.
        ValueError: If ``p.n_spins != q.n_spins``, ``chunk_size < 1``, or ``n_spins > 24``
            (when either model is not :class:`~jax_spin.models.Independent`).
    """
    if not isinstance(p, EnergyModel):
        raise TypeError(f'p must be an EnergyModel instance, got {type(p).__name__}')
    if not isinstance(q, EnergyModel):
        raise TypeError(f'q must be an EnergyModel instance, got {type(q).__name__}')
    if p.n_spins != q.n_spins:
        raise ValueError(
            f'p and q must have the same number of spins, got {p.n_spins} and {q.n_spins}'
        )
    _validate_chunk_size(chunk_size)
    if type(p) is Independent and type(q) is Independent:
        dh = p.h - q.h
        kl = jnp.sum(
            dh * jnp.tanh(p.h) + jnp.logaddexp(q.h, -q.h) - jnp.logaddexp(p.h, -p.h)
        )
        return jnp.maximum(kl, jnp.asarray(0.0, dtype=kl.dtype))
    _validate_n_spins(p.n_spins)
    size, n_full, rem = _chunk_geometry(p.n_spins, chunk_size)
    return _scan_kl_divergence(p, q, size, n_full, rem)


def all_states(n_spins: int) -> jnp.ndarray:
    """Enumerate all ``2**n_spins`` spin configurations in ``{-1, +1}``.

    Args:
        n_spins: Number of spins (``1 <= n_spins <= 24``).

    Returns:
        Array of shape ``(2**n_spins, n_spins)`` with values in ``{-1.0, +1.0}``.
    """
    _validate_n_spins(n_spins)
    n = int(n_spins)
    return _states_chunk(0, 2**n, n)
