# jax2onnx/converter/pytree_io.py

"""Map structured call arguments and results to the flat interface of a model.

An ONNX model has a flat list of tensors as inputs and outputs. A JAX function
may take and return pytrees, for example the state of a model. Every array leaf
becomes one tensor, named after its path in the pytree.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np
from jax import core
from jax.tree_util import (
    DictKey,
    FlattenedIndexKey,
    GetAttrKey,
    PyTreeDef,
    SequenceKey,
    tree_flatten,
    tree_flatten_with_path,
    tree_unflatten,
)


def _is_shape(value: object) -> bool:
    """Whether ``value`` is a shape such as ``("B", 3)``, not a container."""
    if type(value) not in (tuple, list):
        return False
    sizes = [size for size in value if size is not None]  # type: ignore[attr-defined]
    # A size of None is a mistake that is explained when the sizes are checked.
    return bool(sizes) and all(isinstance(s, (int, np.integer, str)) for s in sizes)


def _is_specification(value: object) -> bool:
    return isinstance(value, (jax.ShapeDtypeStruct, core.ShapedArray)) or _is_shape(
        value
    )


def path_name(path: Iterable[object]) -> str:
    """Return a readable name for a pytree path, such as ``bn.mean``."""
    parts: list[str] = []
    for entry in path:
        if isinstance(entry, (DictKey, FlattenedIndexKey)):
            parts.append(str(entry.key))
        elif isinstance(entry, SequenceKey):
            parts.append(str(entry.idx))
        elif isinstance(entry, GetAttrKey):
            parts.append(entry.name)
        else:
            parts.append(str(entry))
    # Flax NNX stores the array of a Variable under this attribute.
    if len(parts) > 1 and parts[-1] == "value":
        parts.pop()
    return ".".join(parts)


def unique_names(names: Iterable[str]) -> list[str]:
    """Append a counter to every repeated name."""
    result: list[str] = []
    seen: set[str] = set()
    for name in names:
        candidate, count = name, 0
        while candidate in seen:
            count += 1
            candidate = f"{name}_{count}"
        seen.add(candidate)
        result.append(candidate)
    return result


@dataclass(frozen=True)
class _Argument:
    leaves: tuple[Any, ...]
    paths: tuple[str, ...]
    treedef: PyTreeDef | None  # None: a single array, passed as it is


class CallArguments:
    """The positional arguments of an exported callable and their array leaves."""

    def __init__(self, inputs: Sequence[Any]) -> None:
        self._arguments = [self._flatten(value) for value in inputs]
        self.leaves: list[Any] = [
            leaf for argument in self._arguments for leaf in argument.leaves
        ]

    @staticmethod
    def _flatten(value: Any) -> _Argument:
        if _is_specification(value) or (type(value) in (tuple, list) and not value):
            return _Argument((value,), ("",), None)
        entries, treedef = tree_flatten_with_path(value, is_leaf=_is_specification)
        if len(entries) == 1 and not entries[0][0]:
            return _Argument((value,), ("",), None)
        return _Argument(
            tuple(leaf for _, leaf in entries),
            tuple(path_name(path) for path, _ in entries),
            treedef,
        )

    @property
    def structured(self) -> bool:
        """Whether an argument is a pytree rather than a single array."""
        return any(argument.treedef is not None for argument in self._arguments)

    def __len__(self) -> int:
        return len(self._arguments)

    def names(self, prefixes: Sequence[str]) -> list[str]:
        """Name every leaf after its argument and its path in that argument."""
        return unique_names(
            f"{prefix}.{path}" if path else prefix
            for prefix, argument in zip(prefixes, self._arguments, strict=True)
            for path in argument.paths
        )

    def leaf_index(self, index: int) -> int:
        """Return the position of the only leaf of argument ``index``."""
        argument = self._arguments[index]
        if argument.treedef is not None:
            raise ValueError(
                f"Input {index} is a pytree; a layout can only be set for an array."
            )
        return sum(len(previous.leaves) for previous in self._arguments[:index])

    def assemble(self, values: Sequence[Any]) -> list[Any]:
        """Rebuild the arguments from one value per leaf."""
        arguments: list[Any] = []
        start = 0
        for argument in self._arguments:
            stop = start + len(argument.leaves)
            part = values[start:stop]
            arguments.append(
                part[0]
                if argument.treedef is None
                else tree_unflatten(argument.treedef, part)
            )
            start = stop
        return arguments

    def flat_callable(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Return ``fn`` taking one positional argument per leaf."""
        if not self.structured:
            return fn

        def call(*values: Any, **kwargs: Any) -> Any:
            return fn(*self.assemble(values), **kwargs)

        return call


def flat_values(value: Any) -> list[Any]:
    """Return the array leaves of a result in the order of the model outputs."""
    return list(tree_flatten(value)[0])
