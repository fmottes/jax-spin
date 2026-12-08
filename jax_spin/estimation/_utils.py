"""Shared numerical precision and chunked bootstrap helpers for estimation."""

import functools
import os
import warnings
from typing import cast

import jax
import jax.numpy as jnp

_N_BOOTSTRAP = 1000
_BOOTSTRAP_MAX_ELEMS = 2_000_000


def _warn_if_float32(estimator_name: str) -> None:
    """Emit a ``UserWarning`` when 64-bit JAX precision is disabled."""
    if not bool(jax.config.jax_enable_x64):
        warnings.warn(
            f'jax_enable_x64 is False; accumulating {estimator_name} log-partition '
            'estimates in float32. Float32 logsumexp and reductions can introduce '
            'numerical bias. Enable 64-bit precision with '
            'jax.config.update("jax_enable_x64", True).',
            UserWarning,
            stacklevel=2,
            skip_file_prefixes=(os.path.dirname(os.path.dirname(__file__)) + os.sep,),
        )


def _choose_bootstrap_chunk(max_elems: int, unit_elems: int) -> tuple[int, int]:
    """Pick the largest divisor of ``_N_BOOTSTRAP`` keeping chunk memory bounded."""
    target = max(1, max_elems // max(1, unit_elems))
    chunk_size = 1
    for divisor in (1000, 500, 250, 200, 100, 50, 25, 20, 10, 5, 1):
        if divisor <= target:
            chunk_size = divisor
            break
    return chunk_size, _N_BOOTSTRAP // chunk_size


@functools.partial(jax.jit, static_argnames=('chunk_size', 'n_chunks'))
def _bootstrap_lse_scan(
    log_weights: jnp.ndarray,
    lse_w: jnp.ndarray,
    key: jnp.ndarray,
    *,
    chunk_size: int,
    n_chunks: int,
) -> jnp.ndarray:
    """JIT-compiled chunked bootstrap standard deviation for log-mean-exp weights."""
    n_chains = log_weights.shape[0]
    chunk_keys = jax.random.split(key, n_chunks)

    def _scan_body(_carry: None, subkey: jnp.ndarray) -> tuple[None, jnp.ndarray]:
        idx = jax.random.randint(
            subkey, shape=(chunk_size, n_chains), minval=0, maxval=n_chains
        )
        boot_lse = jax.scipy.special.logsumexp(log_weights[idx], axis=1)
        return None, boot_lse - lse_w

    _, diffs = jax.lax.scan(_scan_body, None, chunk_keys)
    return jnp.std(diffs.reshape(-1))


def _bootstrap_lse_std(
    log_weights: jnp.ndarray,
    lse_w: jnp.ndarray,
    key: jnp.ndarray,
) -> jnp.ndarray:
    """Compute memory-bounded bootstrap standard deviation of ``logsumexp(log_weights)``."""
    n_chains = int(log_weights.shape[0])
    chunk_size, n_chunks = _choose_bootstrap_chunk(_BOOTSTRAP_MAX_ELEMS, n_chains)
    return cast(
        jnp.ndarray,
        _bootstrap_lse_scan(
            log_weights, lse_w, key, chunk_size=chunk_size, n_chunks=n_chunks
        ),
    )
