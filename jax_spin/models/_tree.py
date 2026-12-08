"""Equinox PyTree parameter-filter and counting utilities for spin models."""

from typing import Any, cast

import equinox as eqx
import jax


def _descend(value: Any, key: Any) -> Any:
    if isinstance(key, jax.tree_util.GetAttrKey):
        return getattr(value, key.name)
    if isinstance(key, jax.tree_util.SequenceKey):
        return value[key.idx]
    if isinstance(key, jax.tree_util.DictKey):
        return value[key.key]
    if isinstance(key, jax.tree_util.FlattenedIndexKey):
        children, _ = jax.tree_util.tree_flatten(
            value, is_leaf=lambda x: x is not value
        )
        return children[key.key]
    raise TypeError(f'Unsupported PyTree path key {key!r}')


def _path_has_attr_flag(root: Any, path: tuple[Any, ...], flag_attr: str) -> bool:
    """Return ``True`` if any module along ``path`` lists the traversed attr in ``flag_attr``."""
    current: Any = root
    for key in path:
        if isinstance(key, jax.tree_util.GetAttrKey):
            flagged = getattr(type(current), flag_attr, ())
            if key.name in flagged:
                return True
        current = _descend(current, key)
    return False


def default_filter_spec[ModelT](model: ModelT) -> ModelT:
    """Select trainable inexact arrays except module-declared ``frozen_fields``."""
    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(model)
    selected = [
        eqx.is_inexact_array(leaf)
        and not _path_has_attr_flag(model, path, 'frozen_fields')
        for path, leaf in path_leaves
    ]
    return cast(ModelT, jax.tree_util.tree_unflatten(treedef, selected))


def resolve_filter_spec[ModelT](model: ModelT, filter_spec: Any = None) -> ModelT:
    """Resolve ``filter_spec`` into an explicit full-leaf boolean PyTree matching ``model``."""
    if filter_spec is None:
        return default_filter_spec(model)
    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(model)
    trainable, _ = eqx.partition(model, filter_spec)
    selected: list[bool] = []
    for path, _leaf in path_leaves:
        cur: Any = trainable
        for key in path:
            if cur is None:
                break
            cur = _descend(cur, key)
        selected.append(cur is not None)
    return cast(ModelT, jax.tree_util.tree_unflatten(treedef, selected))


def default_penalty_filter_spec[ModelT](
    model: ModelT,
    *,
    filter_spec: Any = None,
    penalize_fields: bool = False,
) -> ModelT:
    """Select parameter leaves subject to L1/L2 regularization.

    Starts from ``filter_spec`` (or :func:`default_filter_spec` when ``None``) and,
    unless ``penalize_fields=True``, excludes any attribute declared in a module's
    ``unpenalized_fields`` class attribute (by default ``("h",)`` on
    :class:`~jax_spin.models.SpinModel`).
    """
    base_spec = resolve_filter_spec(model, filter_spec)
    if penalize_fields:
        return base_spec

    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(model)
    base_bools = [bool(v) for v in jax.tree_util.tree_leaves(base_spec)]
    selected = [
        is_trainable and not _path_has_attr_flag(model, path, 'unpenalized_fields')
        for (path, _leaf), is_trainable in zip(path_leaves, base_bools, strict=True)
    ]
    return cast(ModelT, jax.tree_util.tree_unflatten(treedef, selected))


def count_parameters(model: Any, filter_spec: Any = None) -> int:
    """Count scalar parameters selected by the training filter."""
    if filter_spec is None:
        filter_spec = default_filter_spec(model)
    trainable, _ = eqx.partition(model, filter_spec)
    return sum(
        leaf.size for leaf in jax.tree_util.tree_leaves(trainable) if eqx.is_array(leaf)
    )
