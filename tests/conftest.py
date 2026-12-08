"""Pytest configuration for fast CPU XLA compilation during unit tests."""

import gc
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

# Skip expensive LLVM -O3 backend passes during unit tests (where compiled
# kernels run for milliseconds) while still exercising full JAX/XLA tracing,
# HLO lowering, and JIT execution.
_existing_flags = os.environ.get('XLA_FLAGS', '')
if '--xla_backend_optimization_level' not in _existing_flags:
    os.environ['XLA_FLAGS'] = (
        f'{_existing_flags} --xla_backend_optimization_level=0'.strip()
    )

# Persist compiled XLA kernels across pytest invocations inside .pytest_cache
# (gitignored) so repeat local runs skip recompilation. Opt out by setting
# JAX_ENABLE_COMPILATION_CACHE=0 or override JAX_COMPILATION_CACHE_DIR.
if (
    os.environ.get('JAX_ENABLE_COMPILATION_CACHE', '1') != '0'
    and 'JAX_COMPILATION_CACHE_DIR' not in os.environ
):
    _cache_dir = Path(__file__).resolve().parent.parent / '.pytest_cache' / 'jax_cache'
    os.environ['JAX_COMPILATION_CACHE_DIR'] = str(_cache_dir)
    os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS', '0')


@pytest.fixture(scope='module', autouse=True)
def _release_jax_jit_mmaps_after_module() -> Iterator[None]:
    """Release in-memory XLA/LLVM JIT mappings between test modules.

    Prevents full-suite single-process CPU runs from exhausting Linux's default
    ``vm.max_map_count`` (65,530) while preserving intra-module JIT reuse and
    the on-disk compilation cache.
    """
    yield
    import jax

    jax.clear_caches()
    gc.collect()
