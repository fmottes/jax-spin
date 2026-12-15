"""Lightweight declarative serialization schema registry for built-in types."""

from collections.abc import Callable
from typing import Any, Literal

FieldKind = Literal[
    'array',
    'node',
    'optional_node',
    'callable_node',
    'int_tuple',
    'int_tuple_list',
    'bool',
    'float',
    'optional_float',
]

_IO_SCHEMAS: dict[type[Any], dict[str, FieldKind]] = {}
_IO_TYPES: dict[str, type[Any]] = {}


def register_io_schema(
    schema: dict[str, FieldKind],
) -> Callable[[type[Any]], type[Any]]:
    """Register a declarative archive serialization schema on a built-in class."""

    def _decorator[T: type[Any]](cls: T) -> T:
        _IO_SCHEMAS[cls] = dict(schema)
        _IO_TYPES[cls.__name__] = cls
        return cls

    return _decorator
