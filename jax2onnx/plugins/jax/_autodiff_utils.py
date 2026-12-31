# jax2onnx/plugins/jax/_autodiff_utils.py

"""Derivatives and batches of the primitives that patched functions bind.

JAX transforms a patched function in one of two ways:

- ``jax.grad(jnp.prod)`` calls the function with values that carry a derivative.
  The primitive has no rule for them, so the patch declines the call and JAX
  differentiates the original function.
- ``jax.grad(jax.jit(jnp.prod))`` records the primitive first, as ``lax.scan``,
  ``lax.cond`` and ``jax.checkpoint`` do. The call cannot be declined any more.
  ``derive_missing_rules`` gives each primitive rules that transform its
  implementation, which calls the original function.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import copy
from typing import Any

import jax
import numpy as np
from jax.dtypes import float0

from jax2onnx._compat.jax import (
    NOT_MAPPED,
    Primitive,
    ad,
    batching,
    batching_rule,
)
from jax2onnx.plugins._patching import inside_a_patch


_COMPLETE: set[Primitive] = set()


def differentiate(
    function: Callable[..., Any], operands: Sequence[Any], tangents: Sequence[Any]
) -> tuple[list[Any], list[Any]]:
    """The results of ``function`` as a flat list, and their derivatives.

    Only the operands that change are differentiated. A constant exponent, for
    example, would add ``0 * log(x)``, which is NaN for a negative ``x``. Integer
    and boolean results have no derivative.
    """
    changing = [
        index
        for index, tangent in enumerate(tangents)
        if type(tangent) is not ad.Zero and tangent.dtype != float0
    ]

    def evaluate(*values: Any) -> tuple[list[Any], list[Any]]:
        arguments = list(operands)
        for index, value in zip(changing, values, strict=True):
            arguments[index] = value
        results = jax.tree.leaves(function(*arguments))
        return [result for result in results if _is_inexact(result)], [
            None if _is_inexact(result) else result for result in results
        ]

    smooth, changes, results = jax.jvp(
        evaluate,
        [operands[index] for index in changing],
        [tangents[index] for index in changing],
        has_aux=True,
    )
    pairs = iter(zip(smooth, changes, strict=True))
    combined = [
        next(pairs) if result is None else (result, _no_change(result))
        for result in results
    ]
    return [result for result, _ in combined], [change for _, change in combined]


def _is_inexact(value: Any) -> bool:
    return bool(jax.dtypes.issubdtype(jax.typeof(value).dtype, np.inexact))


def _no_change(result: Any) -> ad.Zero:
    return ad.Zero(jax.typeof(result).to_tangent_aval())


def register_jvp_rule(
    primitive: Primitive,
    rule: Callable[..., tuple[Sequence[Any], Sequence[Any]]],
) -> None:
    """Register a rule for a primitive whose calls are not declined."""

    def outside_the_patch(*args: Any, **params: Any) -> Any:
        token = inside_a_patch.set(False)
        try:
            return rule(*args, **params)
        finally:
            inside_a_patch.reset(token)

    ad.primitive_jvps[primitive] = outside_the_patch


def derive_missing_rules(primitives: Iterable[Primitive]) -> None:
    """Derive the rules that ``primitives`` lack from their implementations.

    A batching rule of a plugin keeps the operator, for example ``Gemm``. The
    derived rule takes the cases for which it raises ``NotImplementedError``.
    """
    for primitive in primitives:
        if primitive in _COMPLETE:
            continue
        _COMPLETE.add(primitive)
        if primitive not in ad.primitive_jvps:
            ad.primitive_jvps[primitive] = _derivative_rule(primitive)
        if primitive not in ad.primitive_transposes:
            ad.primitive_transposes[primitive] = _transpose_rule(primitive)
        batching.fancy_primitive_batchers[primitive] = _batching_rule(
            primitive, batching_rule(primitive)
        )
        _keep_x64_mode(primitive)


def _keep_x64_mode(primitive: Primitive) -> None:
    """Apply the rules of ``primitive`` in the x64 mode in which a program calls it.

    ``jax.vmap(jax.jit(f))`` records the operations of ``f`` a second time, outside of
    a block ``with jax.enable_x64()`` in ``f``. JAX would narrow their types there. So
    a program records one of two copies of the primitive, which knows the mode.
    """
    copies = {}
    for x64 in (False, True):
        copies[x64] = duplicate = copy.copy(primitive)
        for table in (
            ad.primitive_jvps,
            ad.primitive_transposes,
            batching.fancy_primitive_batchers,
        ):
            table[duplicate] = _in_mode(x64, table[primitive])
        for rule in ("abstract_eval", "impl"):
            setattr(duplicate, rule, _in_mode(x64, getattr(primitive, rule)))

    def bind(*operands: Any, **params: Any) -> Any:
        return copies[jax.config.jax_enable_x64].bind(*operands, **params)

    setattr(primitive, "bind", bind)


def _in_mode(x64: bool, rule: Callable[..., Any]) -> Callable[..., Any]:
    def wrapper(*operands: Any, **params: Any) -> Any:
        with jax.enable_x64(x64):
            return rule(*operands, **params)

    return wrapper


def _decline_direct_calls(primitive: Primitive) -> None:
    if inside_a_patch.get():
        raise NotImplementedError(f"JAX transforms the original of {primitive.name}")


def _derivative_rule(primitive: Primitive) -> Callable[..., Any]:
    def rule(operands: Sequence[Any], tangents: Sequence[Any], /, **params: Any) -> Any:
        _decline_direct_calls(primitive)
        results, changes = differentiate(
            lambda *values: primitive.impl(*values, **params), operands, tangents
        )
        if primitive.multiple_results:
            return results, changes
        return results[0], changes[0]

    return rule


def _transpose_rule(primitive: Primitive) -> Callable[..., Any]:
    def rule(cotangents: Any, /, *operands: Any, **params: Any) -> list[Any]:
        _decline_direct_calls(primitive)
        unknown = [
            index
            for index, operand in enumerate(operands)
            if isinstance(operand, ad.UndefinedPrimal)
        ]

        def linear(*values: Any) -> list[Any]:
            arguments = list(operands)
            for index, value in zip(unknown, values, strict=True):
                arguments[index] = value
            return list(jax.tree.leaves(primitive.impl(*arguments, **params)))

        if not primitive.multiple_results:
            cotangents = [cotangents]
        shapes = [
            jax.ShapeDtypeStruct(operands[index].aval.shape, operands[index].aval.dtype)
            for index in unknown
        ]
        transposed: list[Any] = [None] * len(operands)
        values = jax.linear_transpose(linear, *shapes)(
            [ad.instantiate_zeros(cotangent) for cotangent in cotangents]
        )
        for index, value in zip(unknown, values, strict=True):
            transposed[index] = value
        return transposed

    return rule


def _batching_rule(
    primitive: Primitive, own_rule: Callable[..., Any] | None
) -> Callable[..., Any]:
    def rule(
        axis: Any, operands: Sequence[Any], axes: Sequence[int | None], /, **params: Any
    ) -> tuple[Any, Any]:
        in_axes = tuple(None if a is NOT_MAPPED else a for a in axes)
        if own_rule is not None:
            try:
                results, result_axes = own_rule(axis, operands, axes, **params)
                return results, result_axes
            except NotImplementedError:
                pass
        _decline_direct_calls(primitive)
        if all(a is None for a in in_axes):
            results = primitive.bind(*operands, **params)
            return results, (
                [None] * len(results) if primitive.multiple_results else None
            )
        results = jax.vmap(
            lambda *values: jax.tree.leaves(primitive.impl(*values, **params)),
            in_axes=in_axes,
            axis_size=axis.size,
        )(*operands)
        if primitive.multiple_results:
            return results, [0] * len(results)
        return results[0], 0

    return rule
