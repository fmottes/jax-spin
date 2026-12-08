"""Tests for topology-mask and sparse edge-list construction."""

import jax.numpy as jnp
import pytest

import jax_spin.graphs as graphs_mod
from jax_spin.graphs import (
    edges_to_mask,
    grid_knn_edges,
    grid_knn_mask,
    grid_lattice_edges,
    grid_lattice_mask,
    mask_to_edges,
)
from jax_spin.models import LatticeIsing, SparseIsing


def test_open_grid_has_deterministic_k_neighbors():
    mask = grid_knn_mask(2, 3, 2, periodic=False, symmetrize=False)
    assert mask.dtype == jnp.bool_
    assert jnp.array_equal(jnp.sum(mask, axis=1), jnp.full(6, 2))
    assert not jnp.any(jnp.diag(mask))
    # Corner 0 ties between sites 1 and 3; flattened index breaks the tie.
    assert jnp.array_equal(jnp.where(mask[0])[0], jnp.array([1, 3]))


def test_directed_and_symmetrized_behavior():
    directed = grid_knn_mask(1, 4, 1, periodic=False, symmetrize=False)
    assert not jnp.array_equal(directed, directed.T)
    # Undirected (symmetrize=True) is the default matching grid_knn_edges
    symmetric = grid_knn_mask(1, 4, 1, periodic=False)
    assert jnp.array_equal(symmetric, symmetric.T)
    assert jnp.array_equal(symmetric, directed | directed.T)


def test_periodic_distance_wraps_edges():
    default_mask = grid_knn_mask(1, 5, 2)
    open_mask = grid_knn_mask(1, 5, 2, periodic=False)
    periodic_mask = grid_knn_mask(1, 5, 2, periodic=True)
    assert jnp.array_equal(default_mask, periodic_mask)
    assert not open_mask[0, 4]
    assert periodic_mask[0, 4]


@pytest.mark.parametrize(
    'args', [(0, 2, 1), (2, 2, -1), (2, 2, 4), (2, 2, True), (2, 2, 1.5)]
)
def test_invalid_arguments(args):
    with pytest.raises(ValueError):
        grid_knn_mask(*args)


@pytest.mark.parametrize('periodic', [True, False])
@pytest.mark.parametrize('radius', [1, 2])
def test_grid_lattice_edges_and_mask_match_conv_lattice_support(radius, periodic):
    h, w = 4, 5
    edges = grid_lattice_edges(h, w, radius=radius, periodic=periodic)
    assert edges.dtype == jnp.int32
    assert edges.ndim == 2 and edges.shape[1] == 2
    assert jnp.all(edges[:, 0] < edges[:, 1])

    conv = LatticeIsing.grid_2d(h, w, radius=radius, periodic=periodic, weights=1.0)
    expected_mask = conv.to_dense().J != 0
    assert jnp.array_equal(edges_to_mask(h * w, edges), expected_mask)
    assert jnp.array_equal(
        grid_lattice_mask(h, w, radius=radius, periodic=periodic), expected_mask
    )
    assert jnp.array_equal(mask_to_edges(expected_mask), edges)

    # Directly usable in SparseIsing.from_edges
    sparse = SparseIsing.from_edges(h * w, edges)
    assert sparse.n_spins == h * w


def test_grid_lattice_edges_edge_cases_and_validation():
    empty = grid_lattice_edges(1, 1, radius=1, periodic=True)
    assert empty.shape == (0, 2) and empty.dtype == jnp.int32
    assert jnp.array_equal(grid_lattice_mask(1, 1), jnp.zeros((1, 1), dtype=bool))

    # Small periodic grid wraps cleanly without duplicates or self-loops
    small_p = grid_lattice_edges(2, 2, radius=1, periodic=True)
    assert small_p.shape == (4, 2)
    assert jnp.all(small_p[:, 0] < small_p[:, 1])

    with pytest.raises(ValueError):
        grid_lattice_edges(0, 3)
    with pytest.raises(ValueError):
        grid_lattice_edges(3, 3, radius=0)


@pytest.mark.parametrize('periodic', [True, False])
@pytest.mark.parametrize(
    ('h', 'w', 'k'),
    [(1, 5, 2), (2, 3, 2), (3, 4, 4), (4, 4, 7), (3, 3, 8), (3, 3, 0)],
)
def test_grid_knn_edges_matches_symmetrized_mask(h, w, k, periodic):
    edges = grid_knn_edges(h, w, k, periodic=periodic)
    assert edges.dtype == jnp.int32
    assert edges.ndim == 2 and edges.shape[1] == 2
    if edges.shape[0] > 0:
        assert jnp.all(edges[:, 0] < edges[:, 1])
    expected = grid_knn_mask(h, w, k, periodic=periodic)
    assert jnp.array_equal(edges_to_mask(h * w, edges), expected)
    assert jnp.array_equal(mask_to_edges(expected), edges)


def test_edges_to_mask_and_mask_to_edges_roundtrip_and_validation():
    directed_edges = jnp.array([[0, 1], [1, 2], [2, 2]], dtype=jnp.int32)
    dir_mask = edges_to_mask(3, directed_edges, symmetric=False)
    assert dir_mask[0, 1] and not dir_mask[1, 0] and dir_mask[2, 2]
    assert jnp.array_equal(mask_to_edges(dir_mask, symmetric=False), directed_edges)

    # Empty edges and empty mask roundtrip
    empty_e = jnp.zeros((0, 2), dtype=jnp.int32)
    empty_m = edges_to_mask(4, empty_e)
    assert empty_m.shape == (4, 4) and not jnp.any(empty_m)
    assert mask_to_edges(empty_m).shape == (0, 2)

    # Validation errors
    with pytest.raises(ValueError, match='symmetric'):
        mask_to_edges(dir_mask, symmetric=True)
    with pytest.raises(ValueError, match='diagonal'):
        mask_to_edges(jnp.eye(3, dtype=bool), symmetric=True)
    with pytest.raises(ValueError, match='boolean'):
        mask_to_edges(jnp.zeros((3, 3), dtype=jnp.int32))
    with pytest.raises(ValueError, match='out of range|indices'):
        edges_to_mask(3, jnp.array([[0, 3]], dtype=jnp.int32))
    with pytest.raises(ValueError, match='integer'):
        edges_to_mask(3, jnp.array([[0.0, 1.0]]))


def test_grid_edges_large_scale_and_exports():
    # O(Nk) smoke test on N=2500 without dense allocation
    lat = grid_lattice_edges(50, 50, radius=1, periodic=True)
    assert lat.shape == (5000, 2)
    knn = grid_knn_edges(50, 50, k=4, periodic=True)
    assert knn.shape == (5000, 2)
    assert set(graphs_mod.__all__) == {
        'edges_to_mask',
        'grid_knn_edges',
        'grid_knn_mask',
        'grid_lattice_edges',
        'grid_lattice_mask',
        'mask_to_edges',
    }
    with pytest.raises(ValueError):
        grid_knn_edges(2, 2, 4)
    with pytest.raises(ValueError):
        grid_knn_edges(2, 2, -1)
    with pytest.raises(ValueError):
        grid_knn_edges(2, 2, True)


@pytest.mark.parametrize('periodic', [True, False])
@pytest.mark.parametrize('symmetrize', [True, False])
@pytest.mark.parametrize(('h', 'w', 'k'), [(2, 3, 2), (3, 4, 5), (4, 4, 15)])
def test_grid_knn_mask_matches_brute_force_distances(h, w, k, periodic, symmetrize):
    n_sites = h * w
    rows, cols = jnp.divmod(jnp.arange(n_sites), w)
    dr = jnp.abs(rows[:, None] - rows[None, :])
    dc = jnp.abs(cols[:, None] - cols[None, :])
    if periodic:
        dr = jnp.minimum(dr, h - dr)
        dc = jnp.minimum(dc, w - dc)
    d2 = (dr**2 + dc**2).at[jnp.diag_indices(n_sites)].set(jnp.iinfo(jnp.int32).max)
    nbrs = jnp.argsort(d2, axis=1, stable=True)[:, :k]
    ref = jnp.zeros((n_sites, n_sites), dtype=jnp.bool_)
    ref = ref.at[jnp.arange(n_sites)[:, None], nbrs].set(True)
    if symmetrize:
        ref = ref | ref.T
    got = grid_knn_mask(h, w, k, periodic=periodic, symmetrize=symmetrize)
    assert jnp.array_equal(got, ref)
