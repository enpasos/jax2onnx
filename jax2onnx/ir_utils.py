# jax2onnx/ir_utils.py

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import Any, cast

import numpy as np
import onnx_ir as ir


def tensor_to_numpy(tensor: object) -> np.ndarray[Any, np.dtype[Any]] | None:
    if tensor is None:
        return None
    if isinstance(tensor, np.ndarray):
        return cast(np.ndarray[Any, np.dtype[Any]], tensor)

    numpy_method = getattr(tensor, "numpy", None)
    if callable(numpy_method):
        try:
            result = numpy_method()
        except Exception:
            return None
        if isinstance(result, np.ndarray):
            return cast(np.ndarray[Any, np.dtype[Any]], result)
        return cast(np.ndarray[Any, np.dtype[Any]], np.asarray(result))

    try:
        return cast(np.ndarray[Any, np.dtype[Any]], np.asarray(tensor))
    except Exception:
        return None


def holds_numbers(array: np.ndarray | np.generic) -> bool:
    """Whether JAX can compute with a NumPy array, not one of texts, dates or objects."""
    return array.dtype.names is None and array.dtype.kind not in "OSTUMm"


def same_payload(first: np.ndarray, second: np.ndarray) -> bool:
    """Whether two arrays have the same type, shape and bytes.

    Bytes also tell apart zeros with different signs. Two weights usually differ in
    their first entries, so the rest is not read.
    """
    if first.shape != second.shape or first.dtype != second.dtype:
        return False
    if (
        first.__array_interface__["data"] == second.__array_interface__["data"]
        and first.strides == second.strides
    ):
        return True
    return bool(
        first.flat[:64].tobytes() == second.flat[:64].tobytes()
        and first.tobytes() == second.tobytes()
    )


def const_value_to_numpy(value: object) -> np.ndarray[Any, np.dtype[Any]] | None:
    if not isinstance(value, ir.Value):
        return None
    tensor = ir.convenience.get_const_tensor(value)
    if tensor is None:
        return None
    return tensor_to_numpy(tensor)


def tensor_attr(name: str, tensor: object) -> ir.Attr:
    return ir.convenience.convert_attribute(
        name,
        cast(Any, tensor),
        ir.AttributeType.TENSOR,
    )


def ir_dtype_to_numpy(
    dtype: object,
    *,
    default: np.dtype[Any] | None = np.dtype(np.float32),
) -> np.dtype[Any] | None:
    if isinstance(dtype, np.dtype):
        return dtype
    if isinstance(dtype, ir.DataType):
        try:
            return cast(np.dtype[Any], np.dtype(dtype.numpy()))
        except Exception:
            return default
    if isinstance(dtype, (int, np.integer)):
        try:
            return ir_dtype_to_numpy(ir.DataType(int(dtype)), default=default)
        except Exception:
            return default
    return default


def numpy_dtype_to_ir(dtype: object | None) -> ir.DataType:
    """Represent a known source dtype without substituting another precision."""
    if dtype is None:
        raise TypeError("Missing traced dtype; provide a typed source value")
    try:
        return ir.DataType.from_numpy(np.dtype(dtype))
    except Exception as exc:
        raise TypeError(f"Unsupported source dtype: {dtype}") from exc


def maybe_numpy_dtype(dtype: object | None) -> np.dtype[Any] | None:
    if dtype is None:
        return None
    try:
        return cast(np.dtype[Any], np.dtype(dtype))
    except TypeError:
        return None


def coerce_ir_shape_dim(
    dim: object,
    *,
    parse_integer_like: bool = True,
) -> int | str:
    if isinstance(dim, (int, np.integer)):
        return int(dim)
    if parse_integer_like:
        try:
            return int(cast(Any, dim))
        except Exception:
            pass
    return str(dim)


def coerce_ir_shape_dims(
    dims: Sequence[object],
    *,
    parse_integer_like: bool = True,
) -> tuple[int | str, ...]:
    return tuple(
        coerce_ir_shape_dim(dim, parse_integer_like=parse_integer_like) for dim in dims
    )


def ir_shape_from_dims(
    dims: Sequence[object],
    *,
    parse_integer_like: bool = True,
) -> ir.Shape:
    return ir.Shape(coerce_ir_shape_dims(dims, parse_integer_like=parse_integer_like))


def iter_ir_functions(function_container: object) -> Iterator[ir.Function]:
    if function_container is None:
        return

    values_method = getattr(function_container, "values", None)
    if callable(values_method):
        try:
            values_iterable = values_method()
        except Exception:
            return
    elif isinstance(function_container, Iterable) and not isinstance(
        function_container, (str, bytes)
    ):
        values_iterable = function_container
    else:
        return

    for fn in values_iterable:
        yield cast(ir.Function, fn)
