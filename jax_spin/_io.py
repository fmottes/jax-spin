"""Unified pickle-free serialization for ``jax_spin`` models."""

from __future__ import annotations

import io
import json
import math
import os
import stat
import tempfile
import zipfile
from typing import IO, Any, overload

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from jax_spin._io_registry import _IO_SCHEMAS, _IO_TYPES, FieldKind
from jax_spin._version import __version__

_FORMAT_NAME = 'jax-spin'
_FORMAT_VERSION = 1
_METADATA_FILENAME = 'metadata.json'


def _ensure_builtins_registered() -> None:
    """Import ``jax_spin.models`` so all built-in IO schemas are populated."""
    import jax_spin.models  # noqa: F401


def _add_array(
    arr: Any,
    array_entries: list[tuple[str, np.ndarray]],
) -> dict[str, Any]:
    np_arr = np.asarray(arr)
    if np_arr.dtype.kind == 'O':
        raise TypeError('Cannot serialize object-dtype arrays without pickle')
    if np_arr.dtype.kind == 'V' and np_arr.dtype.itemsize not in (1, 2, 4, 8):
        raise TypeError(f'Unsupported opaque array dtype: {np_arr.dtype}')
    arcname = f'arrays/a{len(array_entries):04d}.npy'
    array_entries.append((arcname, np_arr))
    return {
        'array': arcname,
        'shape': list(np_arr.shape),
        'dtype': str(np_arr.dtype),
    }


def _array_to_npy_bytes(np_arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    if np_arr.dtype.kind == 'V':
        # Serialize custom fixed-width dtypes (e.g. ml_dtypes.bfloat16) via
        # unsigned integers of equal itemsize so allow_pickle=False works
        # losslessly across all shapes, including 0-D scalars.
        c_arr = np.asarray(np_arr, order='C')
        raw = c_arr.view(np.dtype(f'u{np_arr.dtype.itemsize}'))
        np.save(buf, raw, allow_pickle=False)
    else:
        np.save(buf, np_arr, allow_pickle=False)
    return buf.getvalue()


def _read_array_numpy(zf: zipfile.ZipFile, spec: Any) -> np.ndarray:
    if not isinstance(spec, dict) or not isinstance(spec.get('array'), str):
        raise ValueError(f'Invalid array specification in metadata: {spec!r}')
    arcname = spec['array']
    parts = arcname.split('/')
    if (
        len(parts) != 2
        or parts[0] != 'arrays'
        or not parts[1]
        or parts[1] in ('.', '..')
        or '\\' in arcname
    ):
        raise ValueError(f'Invalid archive array path: {arcname!r}')
    try:
        data = zf.read(arcname)
    except KeyError as exc:
        raise ValueError(f'Missing array entry {arcname!r} in archive') from exc
    try:
        raw = np.load(io.BytesIO(data), allow_pickle=False)
    except Exception as exc:
        raise ValueError(f'Failed to decode array entry {arcname!r}: {exc}') from exc
    if not isinstance(raw, np.ndarray):
        raise ValueError(f'Expected ndarray in {arcname!r}, got {type(raw).__name__}')
    dtype_str = spec.get('dtype')
    if isinstance(dtype_str, str) and str(raw.dtype) != dtype_str:
        try:
            target_dtype = jnp.dtype(dtype_str)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f'Unsupported dtype {dtype_str!r} for {arcname!r}'
            ) from exc
        if target_dtype.kind == 'V' and raw.dtype == np.dtype(
            f'u{target_dtype.itemsize}'
        ):
            raw = raw.view(target_dtype)
        elif np.dtype(raw.dtype) != np.dtype(target_dtype):
            raise ValueError(
                f'Dtype mismatch for {arcname!r}: metadata says {dtype_str!r}, '
                f'array has {str(raw.dtype)!r}'
            )
    expected_shape = spec.get('shape')
    if expected_shape is not None and list(raw.shape) != expected_shape:
        raise ValueError(
            f'Shape mismatch for {arcname!r}: metadata says {expected_shape}, '
            f'array has {list(raw.shape)}'
        )
    return raw


def _read_array(zf: zipfile.ZipFile, spec: Any) -> jnp.ndarray:
    return jnp.asarray(_read_array_numpy(zf, spec))


def _encode_field(
    value: Any,
    kind: FieldKind,
    array_entries: list[tuple[str, np.ndarray]],
) -> Any:
    if kind == 'array':
        return _add_array(value, array_entries)
    if kind == 'node':
        return _encode_node(value, array_entries)
    if kind == 'optional_node':
        return None if value is None else _encode_node(value, array_entries)
    if kind == 'callable_node':
        return _encode_node(value, array_entries, allow_callable=True)
    if kind == 'int_tuple':
        return list(value)
    if kind == 'int_tuple_list':
        return [list(item) for item in value]
    if kind == 'bool':
        return bool(value)
    if kind == 'float':
        val = float(value)
        if not math.isfinite(val):
            raise ValueError(f'Cannot serialize non-finite float: {value!r}')
        return val
    if kind == 'optional_float':
        return None if value is None else _encode_field(value, 'float', array_entries)
    raise ValueError(f'Unsupported field kind {kind!r}')


def _decode_field(
    zf: zipfile.ZipFile,
    raw: Any,
    kind: FieldKind,
    *,
    like: Any,
    context: str,
) -> Any:
    if kind == 'array':
        return _read_array(zf, raw)
    if kind == 'node':
        return _decode_node(zf, raw, like=like, context=context)
    if kind == 'optional_node':
        return (
            None if raw is None else _decode_node(zf, raw, like=like, context=context)
        )
    if kind == 'callable_node':
        return _decode_node(zf, raw, like=like, context=context)
    if kind == 'int_tuple':
        if not isinstance(raw, list) or any(
            not isinstance(s, int) or isinstance(s, bool) for s in raw
        ):
            raise ValueError(f'Invalid {context} metadata: {raw!r}')
        return tuple(raw)
    if kind == 'int_tuple_list':
        if not isinstance(raw, list) or any(
            not isinstance(o, list)
            or any(not isinstance(d, int) or isinstance(d, bool) for d in o)
            for o in raw
        ):
            raise ValueError(f'Invalid {context} metadata: {raw!r}')
        return tuple(tuple(o) for o in raw)
    if kind == 'bool':
        if not isinstance(raw, bool):
            raise ValueError(f'Invalid {context} metadata: {raw!r}')
        return raw
    if kind == 'float':
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not math.isfinite(raw)
        ):
            raise ValueError(f'Invalid {context} metadata: {raw!r}')
        return float(raw)
    if kind == 'optional_float':
        return (
            None
            if raw is None
            else _decode_field(zf, raw, 'float', like=like, context=context)
        )
    raise ValueError(f'Unsupported field kind {kind!r}')


def _encode_custom_pytree(
    obj: Any,
    array_entries: list[tuple[str, np.ndarray]],
) -> dict[str, Any]:
    dynamic, _ = eqx.partition(obj, eqx.is_array)
    leaves = jax.tree_util.tree_leaves(dynamic)
    return {
        'kind': 'custom_pytree',
        'type': type(obj).__name__,
        'qualname': type(obj).__qualname__,
        'module': type(obj).__module__,
        'is_module': isinstance(obj, eqx.Module),
        'leaves': [_add_array(leaf, array_entries) for leaf in leaves],
    }


def _encode_node(
    obj: Any,
    array_entries: list[tuple[str, np.ndarray]],
    *,
    allow_callable: bool = False,
) -> dict[str, Any]:
    obj_cls = type(obj)
    schema = _IO_SCHEMAS.get(obj_cls)
    if schema is not None:
        return {
            'kind': 'builtin',
            'type': obj_cls.__name__,
            'params': {
                name: _encode_field(getattr(obj, name), kind, array_entries)
                for name, kind in schema.items()
            },
        }

    if isinstance(obj, eqx.Module) or (allow_callable and callable(obj)):
        return _encode_custom_pytree(obj, array_entries)

    extra = (
        ' If you passed a FitResult or NCEResult, save `result.model` instead.'
        if hasattr(obj, 'model')
        else ''
    )
    raise TypeError(
        f'save() expects a jax_spin model (eqx.Module), got {type(obj).__name__}.{extra}'
    )


def _decode_custom_pytree(
    zf: zipfile.ZipFile,
    node: dict[str, Any],
    *,
    like: Any,
    context: str,
) -> Any:
    saved_type = node.get('type', '<unknown>')
    saved_qualname = node.get('qualname')
    saved_module = node.get('module', '<unknown>')
    is_module = bool(node.get('is_module', True))
    leaf_specs = node.get('leaves')
    if not isinstance(leaf_specs, list):
        raise ValueError(f'Invalid custom_pytree leaf specification for {context}')

    if like is None:
        raise ValueError(
            f'Cannot reconstruct custom {context} ({saved_module}.{saved_type}) '
            'without a template. Pass `like=<template>` to jax_spin.load(path, like=...).'
        )

    if is_module:
        if not isinstance(like, eqx.Module):
            raise TypeError(
                f'Expected an eqx.Module template matching {saved_type!r} for {context}, '
                f'got {type(like).__name__!r}'
            )
        like_cls = type(like)
        if like_cls.__name__ != saved_type:
            raise TypeError(
                f'Template type mismatch for {context}: archive contains '
                f'{saved_type!r}, got {like_cls.__name__!r}'
            )
        if (
            isinstance(saved_qualname, str)
            and '<locals>' not in saved_qualname
            and '<locals>' not in like_cls.__qualname__
            and isinstance(saved_module, str)
            and saved_module != '<unknown>'
            and (like_cls.__module__, like_cls.__qualname__)
            != (saved_module, saved_qualname)
        ):
            raise TypeError(
                f'Template type mismatch for {context}: archive contains '
                f'{saved_module}.{saved_qualname}, got '
                f'{like_cls.__module__}.{like_cls.__qualname__}'
            )
    elif isinstance(like, eqx.Module) or not callable(like):
        raise TypeError(
            f'Expected a callable (non-Module) template for {context}, '
            f'got {type(like).__name__!r}'
        )

    like_dyn, like_static = eqx.partition(like, eqx.is_array)
    like_leaves, treedef = jax.tree_util.tree_flatten(like_dyn)
    if len(like_leaves) != len(leaf_specs):
        raise ValueError(
            f'Array leaf count mismatch for {context} ({saved_type}): '
            f'archive has {len(leaf_specs)} leaves, template has {len(like_leaves)}'
        )

    restored_leaves: list[Any] = []
    for idx, (spec, like_leaf) in enumerate(zip(leaf_specs, like_leaves, strict=True)):
        np_arr = _read_array_numpy(zf, spec)
        if np_arr.shape != like_leaf.shape:
            raise ValueError(
                f'Leaf {idx} shape mismatch for {context} ({saved_type}): '
                f'archive has shape {np_arr.shape}, template has shape {like_leaf.shape}'
            )
        if isinstance(like_leaf, np.ndarray):
            restored_leaves.append(np_arr)
        else:
            restored_leaves.append(jnp.asarray(np_arr))

    restored_dyn = jax.tree_util.tree_unflatten(treedef, restored_leaves)
    return eqx.combine(restored_dyn, like_static)


def _decode_node(
    zf: zipfile.ZipFile,
    node: Any,
    *,
    like: Any = None,
    context: str = 'model',
) -> Any:
    if not isinstance(node, dict):
        raise ValueError(f'Invalid serialized node for {context}: expected dict')

    kind = node.get('kind')
    if kind == 'custom_pytree':
        return _decode_custom_pytree(zf, node, like=like, context=context)

    if kind != 'builtin':
        raise ValueError(f'Unsupported serialized node kind {kind!r} for {context}')

    model_type = node.get('type')
    params = node.get('params')
    if not isinstance(model_type, str) or model_type not in _IO_TYPES:
        raise ValueError(f'Unknown built-in model type {model_type!r}')
    if not isinstance(params, dict):
        raise ValueError(f'Invalid params for {model_type!r}: expected dict')

    expected_cls = _IO_TYPES[model_type]
    if like is not None and type(like) is not expected_cls:
        raise TypeError(
            f'Template type mismatch for {context}: archive contains '
            f'{model_type!r}, got {type(like).__name__!r}'
        )

    schema = _IO_SCHEMAS[expected_cls]
    kwargs: dict[str, Any] = {}
    for name, field_kind in schema.items():
        raw = params.get(name) if field_kind == 'optional_node' else params[name]
        child_like = getattr(like, name) if like is not None else None
        kwargs[name] = _decode_field(
            zf,
            raw,
            field_kind,
            like=child_like,
            context=f'{model_type}.{name}',
        )
    return expected_cls(**kwargs)


def _write_archive(
    dest: str | os.PathLike[str] | IO[bytes],
    metadata_bytes: bytes,
    array_entries: list[tuple[str, np.ndarray]],
    compression: int,
) -> None:
    with zipfile.ZipFile(dest, mode='w', compression=compression) as zf:
        zf.writestr(_METADATA_FILENAME, metadata_bytes)
        for arcname, np_arr in array_entries:
            zf.writestr(arcname, _array_to_npy_bytes(np_arr))


def save(
    path: str | os.PathLike[str] | IO[bytes],
    model: eqx.Module,
    *,
    compressed: bool = False,
) -> None:
    """Save a ``jax_spin`` model to a self-contained, pickle-free archive.

    The output file is a standard ZIP archive containing UTF-8 JSON metadata
    (``metadata.json``) and NumPy ``.npy`` array payloads. Any filename or
    extension (for example ``"model.jxs"``) is preserved verbatim without
    silently appending a suffix. Writes to filesystem paths are atomic via a
    temporary file in the target directory and ``os.replace``.

    All built-in models—including :class:`~jax_spin.models.Ising`,
    :class:`~jax_spin.models.Independent`,
    :class:`~jax_spin.models.SparseIsing`,
    :class:`~jax_spin.models.LowRankSparseIsing`,
    :class:`~jax_spin.models.LatticeIsing`,
    :class:`~jax_spin.models.KineticIsing`,
    :class:`~jax_spin.models.SparseKineticIsing`,
    :class:`~jax_spin.models.LowRankSparseKineticIsing`,
    :class:`~jax_spin.models.NonlinearKineticIsing` with built-in potentials,
    :class:`~jax_spin.models.Interpolated`,
    :class:`~jax_spin.models.NonlinearIsing` with built-in potentials, and
    :class:`~jax_spin.models.DenseAssociativeMemory` with built-in interactions—can
    be reloaded directly with ``jxs.load(path)``. Custom :class:`~jax_spin.models.SpinModel`
    subclasses and ``NonlinearIsing`` / ``DenseAssociativeMemory`` instances with
    arbitrary callable or Equinox module potentials/interactions are also saved
    and can be reloaded by passing a template via ``jxs.load(path, like=template)``.

    Args:
        path: Destination file path or writable binary file-like object.
        model: A ``jax_spin`` model (or Equinox module) to serialize.
        compressed: If ``True``, deflate-compress archive entries. Defaults to
            ``False`` (uncompressed storage for fast I/O).

    Raises:
        TypeError: If ``model`` is not an :class:`equinox.Module`.
    """
    _ensure_builtins_registered()

    if not isinstance(model, eqx.Module):
        extra = (
            ' If you passed a FitResult or NCEResult, save `result.model` instead.'
            if hasattr(model, 'model')
            else ''
        )
        raise TypeError(
            f'save() expects a jax_spin model (eqx.Module), got {type(model).__name__}.{extra}'
        )

    array_entries: list[tuple[str, np.ndarray]] = []
    root_node = _encode_node(model, array_entries)
    metadata = {
        'format': _FORMAT_NAME,
        'format_version': _FORMAT_VERSION,
        'jax_spin_version': __version__,
        'root': root_node,
    }
    metadata_bytes = json.dumps(metadata, indent=2).encode('utf-8')
    compression = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED

    if isinstance(path, (str, os.PathLike)):
        target = os.fspath(path)
        parent = os.path.dirname(os.path.abspath(target)) or '.'
        try:
            file_mode = stat.S_IMODE(os.stat(target).st_mode)
        except FileNotFoundError:
            file_mode = None
        with tempfile.TemporaryDirectory(prefix='.jxs_tmp_', dir=parent) as staging_dir:
            # Creation applies the process umask without reading or changing it.
            tmp_path = os.path.join(staging_dir, 'model.jxs')
            _write_archive(tmp_path, metadata_bytes, array_entries, compression)
            if file_mode is not None:
                os.chmod(tmp_path, file_mode)
            os.replace(tmp_path, target)
    else:
        _write_archive(path, metadata_bytes, array_entries, compression)


@overload
def load(
    path: str | os.PathLike[str] | IO[bytes],
    *,
    like: None = None,
) -> Any: ...


@overload
def load[T: eqx.Module](
    path: str | os.PathLike[str] | IO[bytes],
    *,
    like: T,
) -> T: ...


def load(
    path: str | os.PathLike[str] | IO[bytes],
    *,
    like: eqx.Module | None = None,
) -> Any:
    """Load a ``jax_spin`` model previously written by :func:`save`.

    Args:
        path: Path or readable binary file-like object for an archive created by
            :func:`save`.
        like: Optional template model. Not needed for built-in models (including
            :class:`~jax_spin.models.NonlinearIsing` with built-in potentials and
            :class:`~jax_spin.models.DenseAssociativeMemory` with built-in
            interactions). Required when reloading custom
            :class:`~jax_spin.models.SpinModel` subclasses or ``NonlinearIsing`` /
            ``DenseAssociativeMemory`` instances with arbitrary callable or
            Equinox module potentials/interactions.

    Returns:
        The reconstructed model instance.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the archive is invalid, has an unsupported format
            version, or requires ``like=...`` to reconstruct a custom type.
        TypeError: If ``like`` does not match the archived model type.
    """
    _ensure_builtins_registered()

    try:
        zf = zipfile.ZipFile(path, mode='r')
    except zipfile.BadZipFile as exc:
        raise ValueError(f'{path!r} is not a valid jax-spin model archive') from exc

    with zf:
        try:
            raw_meta = zf.read(_METADATA_FILENAME)
        except KeyError as exc:
            raise ValueError(
                f'{path!r} is missing {_METADATA_FILENAME!r} and is not a valid jax-spin archive'
            ) from exc

        try:
            metadata = json.loads(raw_meta.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f'Corrupted {_METADATA_FILENAME!r} in {path!r}: {exc}'
            ) from exc

        if not isinstance(metadata, dict) or metadata.get('format') != _FORMAT_NAME:
            raise ValueError(
                f'{path!r} is not a jax-spin archive '
                f'(format={metadata.get("format") if isinstance(metadata, dict) else None!r})'
            )

        version = metadata.get('format_version')
        if isinstance(version, bool) or version != _FORMAT_VERSION:
            raise ValueError(
                f'Unsupported jax-spin archive format_version {version!r}; '
                f'supported version is {_FORMAT_VERSION}'
            )

        if 'root' not in metadata:
            raise ValueError(f'Missing "root" entry in {_METADATA_FILENAME!r}')

        try:
            return _decode_node(zf, metadata['root'], like=like, context='model')
        except KeyError as exc:
            raise ValueError(
                f'Corrupted archive metadata in {path!r}: missing key {exc}'
            ) from exc


__all__ = ['load', 'save']
