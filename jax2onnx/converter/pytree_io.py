# jax2onnx/converter/pytree_io.py

"""Map structured call arguments and results to the flat interface of a model.

An ONNX model has a flat list of tensors as inputs and outputs. A JAX function
may take and return pytrees, for example the state of a model. Every array leaf
becomes one tensor, named after its path in the pytree.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import sys
from typing import Any, TypeVar

import jax
import numpy as np
from jax import core
from jax.tree_util import (
    PyTreeDef,
    keystr,
    tree_flatten,
    tree_flatten_with_path,
    tree_unflatten,
    treedef_is_leaf,
)


_Tree = TypeVar("_Tree")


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


def path_name(path: Iterable[Any]) -> str:
    """Return a readable name for a pytree path, such as ``bn.mean``."""
    name: str = keystr(tuple(path), simple=True, separator=".")
    return name


def _is_variable(value: object) -> bool:
    """Whether ``value`` is a variable of Flax NNX, which holds its array as ``value``."""
    nnx = sys.modules.get("flax.nnx")
    return nnx is not None and isinstance(value, nnx.Variable)


def _entries(node: object) -> tuple[object, ...]:
    """The dictionaries in which a program can see the order of the parts."""
    # The last one belongs to flax.core.FrozenDict.
    return node, getattr(node, "__dict__", None), getattr(node, "_dict", None)


def keep_order(original: Any, copy: _Tree) -> _Tree:
    """Give the parts of ``copy`` the order that they have in ``original``.

    JAX sorts the keys of a dictionary when it builds a pytree, and Flax sorts the
    attributes of a module. A program that runs over ``layers.values()`` would then
    call the layers in another order.
    """
    if copy is original or type(copy) is not type(original):
        return copy
    parts, structure = tree_flatten(copy, is_leaf=lambda part: part is not copy)
    if treedef_is_leaf(structure):
        return copy
    for old, new in zip(_entries(original), _entries(copy)):
        if isinstance(old, dict) and isinstance(new, dict):
            for key in list(old):
                if key in new:
                    new[key] = new.pop(key)  # This moves the key to the end.
    originals = tree_flatten(original, is_leaf=lambda part: part is not original)[0]
    for old, new in zip(originals, parts):
        keep_order(old, new)
    return copy


def leaves_with_paths(
    tree: Any, is_leaf: Callable[[Any], bool] | None = None
) -> list[tuple[tuple[Any, ...], Any]]:
    """The leaves of ``tree``; the array of a variable has the path of the variable."""

    def stops(part: Any) -> bool:
        return _is_variable(part) or (is_leaf is not None and is_leaf(part))

    leaves: list[tuple[tuple[Any, ...], Any]] = []
    for path, part in tree_flatten_with_path(tree, is_leaf=stops)[0]:
        if _is_variable(part):
            for inner, leaf in tree_flatten_with_path(part, is_leaf=is_leaf)[0]:
                leaves.append(((*path, *inner[1:]), leaf))
        else:
            leaves.append((path, part))
    return leaves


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
    value: Any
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
            return _Argument(value, (value,), ("",), None)
        treedef = tree_flatten(value, is_leaf=_is_specification)[1]
        if treedef_is_leaf(treedef):
            return _Argument(value, (value,), ("",), None)
        entries = leaves_with_paths(value, is_leaf=_is_specification)
        return _Argument(
            value,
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
        """Rebuild the arguments from one value per leaf. Further values stay last."""
        arguments: list[Any] = []
        start = 0
        for argument in self._arguments:
            stop = start + len(argument.leaves)
            part = values[start:stop]
            arguments.append(
                part[0]
                if argument.treedef is None
                else keep_order(argument.value, tree_unflatten(argument.treedef, part))
            )
            start = stop
        return [*arguments, *values[start:]]


def flat_values(value: Any) -> list[Any]:
    """Return the array leaves of a result in the order of the model outputs."""
    return list(tree_flatten(value)[0])
