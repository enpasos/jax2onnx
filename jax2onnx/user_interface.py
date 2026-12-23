# jax2onnx/user_interface.py

"""
User-facing API for converting JAX functions and models to ONNX.

This module provides the primary interface for exporting JAX/Flax models to the
ONNX format. It supports dynamic shapes, runtime parameters, file-oriented export
profiles, and numerical validation against ONNX Runtime.

Key Functions:

- **to_onnx**: Convert a JAX function or Flax module to an ONNX model.
- **onnx_function**: Decorator to mark a function or class as an ONNX function node.
- **allclose**: Validate numerical equivalence between JAX and ONNX Runtime outputs.
- **allclose_onnxruntime_web**: Validate ONNX Runtime Web/WASM output against
  Python ONNX Runtime CPU output.

Example:
    ```python
    import jax.numpy as jnp

    from jax2onnx import to_onnx


    def my_model(x):
        return jnp.sin(x)


    to_onnx(
        my_model,
        inputs=[("B", 10)],
        return_mode="file",
        output_path="model.onnx",
    )

    to_onnx(
        my_model,
        inputs=[("B", 10)],
        return_mode="file",
        output_path="model.web.onnx",
        export_mode="web",
    )
    ```
"""

import logging
import importlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from contextlib import contextmanager
from typing import (
    Iterator,
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Mapping,
    Never,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    cast,
    overload,
    runtime_checkable,
)

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnx_ir as ir
from jax import core

from jax2onnx._compat.jax import preserve_precision_globals
from jax2onnx._operator_schemas import check_operators
from jax2onnx.converter.conversion_api import (
    InputSpec,
    ShapeDimSpec,
    ShapeTupleSpec,
    to_onnx as to_onnx_impl,
)
from jax2onnx.converter.four_bit_weights import orient_four_bit_weights
from jax2onnx.converter.ir_postprocess import postprocess_ir_model
from jax2onnx.converter.pytree_io import CallArguments, flat_values
from jax2onnx.converter.state_inputs import StateInput, prepare_state_inputs
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.plugins.plugin_system import onnx_function as onnx_function_impl
from jax2onnx.plugins.jax.random._prng_mode import (
    DEFAULT_PRNG_MODE,
    PrngMode,
    normalize_prng_mode,
    prng_mode_scope,
)

_LOGGER = logging.getLogger(__name__)

ReturnMode = Literal["proto", "ir", "file"]
_VALID_RETURN_MODES = {"proto", "ir", "file"}
ExportMode = Literal["standard", "web"]
_VALID_EXPORT_MODES = {"standard", "web"}
NormalizationMode = Literal["auto", "prefer_native", "force_decomposed"]
_VALID_NORMALIZATION_MODES = {"auto", "prefer_native", "force_decomposed"}


PathLikeStr = Union[str, os.PathLike[str]]
OnnxFunctionTarget = Union[Callable[..., Any], type[Any]]
OnnxFunctionDecorator = Callable[[OnnxFunctionTarget], OnnxFunctionTarget]


def _normalize_return_mode(value: str) -> ReturnMode:
    mode = value.lower().strip()
    if mode not in _VALID_RETURN_MODES:
        raise ValueError(
            f"Unsupported return_mode '{value}'. Expected one of: {sorted(_VALID_RETURN_MODES)}"
        )
    return cast(ReturnMode, mode)


def _normalize_export_mode(value: str) -> ExportMode:
    mode = value.lower().strip()
    if mode not in _VALID_EXPORT_MODES:
        raise ValueError(
            f"Unsupported export_mode '{value}'. Expected one of: {sorted(_VALID_EXPORT_MODES)}"
        )
    return cast(ExportMode, mode)


def _normalize_normalization_mode(value: str) -> NormalizationMode:
    mode = value.lower().strip()
    if mode not in _VALID_NORMALIZATION_MODES:
        raise ValueError(
            "Unsupported normalization_mode "
            f"'{value}'. Expected one of: {sorted(_VALID_NORMALIZATION_MODES)}"
        )
    return cast(NormalizationMode, mode)


@runtime_checkable
class _SupportsShapeAndDtype(Protocol):
    shape: Tuple[Any, ...]
    dtype: Any


UserInputSpec = Union[
    jax.ShapeDtypeStruct,
    core.ShapedArray,
    _SupportsShapeAndDtype,
    Sequence[ShapeDimSpec],
]


def _normalize_shape_tuple(candidate: Sequence[Any]) -> ShapeTupleSpec:
    dims: list[ShapeDimSpec] = []
    for dim in candidate:
        if isinstance(dim, (int, np.integer)):
            dims.append(int(dim))
        elif isinstance(dim, str):
            dims.append(dim)
        else:
            raise TypeError(
                "Shape tuples may only contain int or str entries; "
                f"received {type(dim)}."
            )
    return tuple(dims)


def _leaf_layout_indices(
    arguments: CallArguments, indices: Optional[Sequence[int]]
) -> Optional[Sequence[int]]:
    """Translate argument positions into positions of model inputs."""
    if indices is None:
        return None
    return [
        arguments.leaf_index(index) if 0 <= index < len(arguments) else index
        for index in indices
    ]


def _normalize_input_specs(raw_inputs: Sequence[Any]) -> List[InputSpec]:
    normalized: List[InputSpec] = []
    for item in raw_inputs:
        if isinstance(item, jax.ShapeDtypeStruct):
            dims = tuple(
                int(dim) if isinstance(dim, np.integer) else dim
                for dim in tuple(item.shape)
            )
            normalized.append(
                jax.ShapeDtypeStruct(dims, item.dtype, weak_type=item.weak_type)
            )
            continue
        if isinstance(item, core.ShapedArray):
            dims = tuple(
                int(dim) if isinstance(dim, np.integer) else dim for dim in item.shape
            )
            normalized.append(
                jax.ShapeDtypeStruct(dims, item.dtype, weak_type=item.weak_type)
            )
            continue
        if isinstance(item, _SupportsShapeAndDtype):
            dims = tuple(
                int(dim) if isinstance(dim, np.integer) else dim
                for dim in tuple(item.shape)
            )
            normalized.append(
                jax.ShapeDtypeStruct(
                    dims, item.dtype, weak_type=bool(getattr(item, "weak_type", False))
                )
            )
            continue
        if isinstance(item, (list, tuple)):
            normalized.append(_normalize_shape_tuple(item))
            continue
        raise TypeError(
            "Invalid 'inputs' entry. Expected a jax.ShapeDtypeStruct, "
            "jax.core.ShapedArray, array-like object, shape tuple/list, or a "
            f"pytree of these. Received {type(item)}."
        )
    return normalized


def _maybe_int_dim(dim: Any) -> int:
    return int(dim)


def _materialize_input_params_on_ir(
    model: ir.Model, param_map: Mapping[str, object]
) -> None:
    if not param_map:
        return

    graph = model.graph
    existing_inputs = {
        value.name for value in graph.inputs if getattr(value, "name", None)
    }
    initializer_names = {name for name in graph.initializers.keys() if name}

    referenced_names: set[str] = set()
    value_by_name: Dict[str, ir.Value] = {}

    def _record(value: Optional[ir.Value]) -> None:
        if value is None:
            return
        name = getattr(value, "name", None)
        if not name:
            return
        referenced_names.add(name)
        value_by_name.setdefault(name, value)

    for node in graph:
        for val in node.inputs:
            _record(val)
    for output in graph.outputs:
        _record(output)

    for name, python_value in param_map.items():
        if not name:
            continue
        if name in existing_inputs or name in initializer_names:
            continue
        if name not in referenced_names:
            continue

        existing_value = value_by_name.get(name)
        if existing_value is not None:
            graph.inputs.append(existing_value)
            existing_inputs.add(name)
            continue

        arr = np.asarray(python_value)
        try:
            ir_dtype = numpy_dtype_to_ir(arr.dtype)
        except Exception:
            ir_dtype = None
        if ir_dtype is None:
            continue

        shape = tuple(_maybe_int_dim(dim) for dim in arr.shape)
        new_value = ir.Value(
            name=name,
            type=ir.TensorType(ir_dtype),
            shape=ir.Shape(shape),
        )
        graph.inputs.append(new_value)
        existing_inputs.add(name)


_POSITIONAL_INPUT_NAME_RE = re.compile(r"^in_(\d+)(?:_nchw)?$")


_STATE_VALUE_ERRORS: tuple[type[Exception], ...] = (
    jax.errors.ConcretizationTypeError,
    jax.errors.TracerArrayConversionError,
    jax.errors.TracerBoolConversionError,
    jax.errors.TracerIntegerConversionError,
)
_STATE_VALUE_NOTE = (
    "Arrays declared through `state=` are traced as inputs, so the export cannot "
    "read their values. If this error involves such an array, compute with JAX "
    "operations, or leave the array undeclared so that it stays a constant."
)


@contextmanager
def _explain_state_value_errors(active: bool) -> Iterator[None]:
    """Add a hint when tracing fails on the value of an array declared as state."""
    try:
        yield
    except _STATE_VALUE_ERRORS as exc:
        if active:
            exc.add_note(_STATE_VALUE_NOTE)
        raise


def _normalize_io_names(
    names: Optional[Sequence[str]], *, kind: str
) -> Optional[List[str]]:
    if names is None:
        return None
    if isinstance(names, (str, bytes)):
        raise TypeError(f"{kind} must be a sequence of strings, not a single string.")

    normalized: List[str] = []
    seen: set[str] = set()
    for idx, entry in enumerate(names):
        if not isinstance(entry, str):
            raise TypeError(f"{kind}[{idx}] must be a string, received {type(entry)}.")
        if not entry.strip():
            raise ValueError(f"{kind}[{idx}] must be a non-empty string.")
        if entry in seen:
            raise ValueError(f"{kind} entries must be unique; duplicate '{entry}'.")
        seen.add(entry)
        normalized.append(entry)
    return normalized


def _top_graph_value_map(graph: ir.Graph) -> Dict[str, ir.Value]:
    """Return named values from the top graph only."""

    return ir.convenience.create_value_mapping(graph, include_subgraphs=False)


def _unique_values(values: Sequence[ir.Value]) -> List[ir.Value]:
    unique: List[ir.Value] = []
    seen: set[int] = set()
    for value in values:
        vid = id(value)
        if vid in seen:
            continue
        seen.add(vid)
        unique.append(value)
    return unique


def _resolve_positional_inputs(
    graph: ir.Graph, positional_input_count: int
) -> List[ir.Value]:
    if positional_input_count == 0:
        return []

    indexed: Dict[int, ir.Value] = {}
    for value in graph.inputs:
        name = getattr(value, "name", None)
        if not isinstance(name, str):
            continue
        match = _POSITIONAL_INPUT_NAME_RE.fullmatch(name)
        if match is None:
            continue
        idx = int(match.group(1))
        indexed.setdefault(idx, value)

    if all(idx in indexed for idx in range(positional_input_count)):
        return [indexed[idx] for idx in range(positional_input_count)]

    fallback = list(graph.inputs)[:positional_input_count]
    if len(fallback) != positional_input_count:
        raise ValueError(
            "Cannot map custom input_names to graph inputs: positional inputs were pruned."
        )
    return fallback


def _apply_custom_io_names_on_ir(
    model: ir.Model,
    *,
    input_names: Optional[Sequence[str]],
    output_names: Optional[Sequence[str]],
    positional_input_count: int,
) -> None:
    if not input_names and not output_names:
        return

    graph = model.graph
    rename_pairs: List[tuple[ir.Value, str]] = []

    if input_names is not None:
        positional_inputs = _resolve_positional_inputs(graph, positional_input_count)
        if len(positional_inputs) != len(input_names):
            raise ValueError(
                f"input_names length ({len(input_names)}) does not match positional graph inputs ({len(positional_inputs)})."
            )
        rename_pairs.extend(zip(positional_inputs, input_names))

    if output_names is not None:
        graph_outputs = list(graph.outputs)
        if len(graph_outputs) != len(output_names):
            raise ValueError(
                f"output_names length ({len(output_names)}) does not match graph outputs ({len(graph_outputs)})."
            )
        rename_pairs.extend(zip(graph_outputs, output_names))

    if not rename_pairs:
        return

    target_by_value: Dict[int, str] = {}
    for value, target in rename_pairs:
        vid = id(value)
        existing = target_by_value.get(vid)
        if existing is None:
            target_by_value[vid] = target
            continue
        if existing != target:
            raise ValueError(
                f"Conflicting custom names for one value: '{existing}' vs '{target}'."
            )

    targets = list(target_by_value.values())
    if len(set(targets)) != len(targets):
        raise ValueError("Custom input/output names must be globally unique.")

    renamed_ids = set(target_by_value.keys())
    occupied_by_other: set[str] = set()
    for value in _top_graph_value_map(graph).values():
        name = getattr(value, "name", None)
        if not name:
            continue
        if id(value) in renamed_ids:
            continue
        occupied_by_other.add(name)

    collisions = sorted(name for name in targets if name in occupied_by_other)
    if collisions:
        joined = ", ".join(collisions)
        raise ValueError(
            f"Custom names collide with existing graph value names: {joined}."
        )

    rename_values = _unique_values(
        [value for value, _ in rename_pairs if getattr(value, "name", None) is not None]
    )
    target_names = [target_by_value[id(value)] for value in rename_values]
    ir.convenience.rename_values(rename_values, target_names)


if TYPE_CHECKING:

    @overload
    def to_onnx(
        fn: Callable[..., Any],
        inputs: Sequence[UserInputSpec],
        input_params: Optional[Mapping[str, object]] = ...,
        model_name: str = ...,
        opset: int = ...,
        *,
        record_primitive_calls_file: Optional[str] = ...,
        return_mode: Literal["proto"] = ...,
        output_path: None = ...,
        inputs_as_nchw: Optional[Sequence[int]] = ...,
        outputs_as_nchw: Optional[Sequence[int]] = ...,
        input_names: Optional[Sequence[str]] = ...,
        output_names: Optional[Sequence[str]] = ...,
        export_mode: ExportMode = ...,
        normalization_mode: NormalizationMode = ...,
        prng_mode: PrngMode = ...,
        state: Optional[Sequence[StateInput]] = ...,
        allow_unused_state: bool = ...,
    ) -> onnx.ModelProto: ...

    @overload
    def to_onnx(
        fn: Callable[..., Any],
        inputs: Sequence[UserInputSpec],
        input_params: Optional[Mapping[str, object]] = ...,
        model_name: str = ...,
        opset: int = ...,
        *,
        record_primitive_calls_file: Optional[str] = ...,
        return_mode: Literal["ir"],
        output_path: Optional[PathLikeStr] = ...,
        inputs_as_nchw: Optional[Sequence[int]] = ...,
        outputs_as_nchw: Optional[Sequence[int]] = ...,
        input_names: Optional[Sequence[str]] = ...,
        output_names: Optional[Sequence[str]] = ...,
        export_mode: ExportMode = ...,
        normalization_mode: NormalizationMode = ...,
        prng_mode: PrngMode = ...,
        state: Optional[Sequence[StateInput]] = ...,
        allow_unused_state: bool = ...,
    ) -> ir.Model: ...

    @overload
    def to_onnx(
        fn: Callable[..., Any],
        inputs: Sequence[UserInputSpec],
        input_params: Optional[Mapping[str, object]] = ...,
        model_name: str = ...,
        opset: int = ...,
        *,
        record_primitive_calls_file: Optional[str] = ...,
        return_mode: Literal["file"],
        output_path: PathLikeStr,
        inputs_as_nchw: Optional[Sequence[int]] = ...,
        outputs_as_nchw: Optional[Sequence[int]] = ...,
        input_names: Optional[Sequence[str]] = ...,
        output_names: Optional[Sequence[str]] = ...,
        export_mode: ExportMode = ...,
        normalization_mode: NormalizationMode = ...,
        prng_mode: PrngMode = ...,
        state: Optional[Sequence[StateInput]] = ...,
        allow_unused_state: bool = ...,
    ) -> str: ...


def to_onnx(
    fn: Callable[..., Any],
    inputs: Sequence[UserInputSpec],
    input_params: Optional[Mapping[str, object]] = None,
    model_name: str = "jax_model",
    opset: int = 23,
    *,  # All arguments after this must be keyword-only
    record_primitive_calls_file: Optional[str] = None,
    return_mode: ReturnMode = "proto",
    output_path: Optional[PathLikeStr] = None,
    inputs_as_nchw: Optional[Sequence[int]] = None,
    outputs_as_nchw: Optional[Sequence[int]] = None,
    input_names: Optional[Sequence[str]] = None,
    output_names: Optional[Sequence[str]] = None,
    export_mode: ExportMode = "standard",
    normalization_mode: NormalizationMode = "auto",
    prng_mode: PrngMode = DEFAULT_PRNG_MODE,
    state: Optional[Sequence[StateInput]] = None,
    allow_unused_state: bool = False,
    **removed_options: Never,
) -> Union[onnx.ModelProto, ir.Model, str]:
    """
    Converts a JAX function or model into an ONNX model.

    This function serves as the main entry point for converting JAX/Flax models to ONNX format.
    It supports dynamic shapes and additional keyword configuration.
    Precision follows the prepared JAX computation and caller configuration.
    Shape-only inputs default to FP32; use typed inputs to request other dtypes.

    Args:
        fn: The JAX function or Flax module to convert.
        inputs: Sequence of input specifications. Each entry may be:
            * a `jax.ShapeDtypeStruct` (or `jax.core.ShapedArray`);
            * any array-like object exposing `.shape` and `.dtype`
              (e.g. `jax.Array`, `np.ndarray`);
            * a tuple/list of ints/strs describing the desired shape.
              Example: `[('B', 128), (1, 10)]` implies two inputs, the first with a dynamic batch dimension 'B' and fixed size 128;
            * a pytree of the entries above, such as a dict or an `nnx.State`.
              Each array in it becomes a model input named after its path,
              for example `in_0.encoder.mean`. A typed PRNG key becomes a
              `uint32` input with the words of the key.
        input_params: Keyword arguments supplied when tracing the callable,
            such as `"deterministic"` flags. These are normally fixed at export.
            Referenced values required by ONNX Functions may become graph inputs;
            inspect the exported interface before treating a flag as runtime input.
        model_name: Name to give the ONNX model. Defaults to "jax_model".
        opset: ONNX opset version to target. Defaults to 23.
        record_primitive_calls_file: Optional path to a file. If provided,
            details of each JAX primitive encountered during conversion will be
            recorded to this file. This log can be used by developers to manually
            create new test cases. Defaults to None (disabled).
        return_mode: Output mode. `"proto"` (default) returns an ONNX ModelProto,
            `"ir"` returns the intermediate onnx_ir.Model, and `"file"`
            serialises directly to disk.
        output_path: Destination path (str or PathLike) required when `return_mode` is
            `"file"`. Ignored otherwise.
        inputs_as_nchw: Optional sequence of input indices (0-based) that should be treated as NCHW layout.
            If specified for an input, jax2onnx assumes the external input is NCHW and will automatically
            transpose it to NHWC before feeding it to the JAX graph (which typically expects NHWC for images).
            This allows the exported ONNX model to accept NCHW inputs while preserving correct graph semantics.
        outputs_as_nchw: Optional sequence of output indices (0-based) that should be treated as NCHW layout.
            If specified for an output, jax2onnx assumes the external output should be NCHW and will automatically
            transpose the NHWC output derived from JAX graph to NCHW before returning it.
        input_names: Optional sequence of names for positional model inputs.
            When provided, names are assigned by positional index (0-based) after conversion.
            The name of a pytree input is the prefix of the names of its arrays.
            These names do not apply to entries supplied through `input_params`.
        output_names: Optional sequence of names for model outputs (0-based).
            Names are assigned after conversion in output order.
        export_mode: Serialization profile. `"standard"` preserves the existing
            file behavior, spilling large initializers into `.onnx.data` sidecars
            when needed. `"web"` writes a single self-contained `.onnx` file for
            browser/WASM deployment via `onnxruntime-web`. This only affects
            `return_mode="file"`; `"proto"` and `"ir"` return values are unchanged.
        normalization_mode: Export policy for normalization plugins that offer
            both native ONNX operators and explicit graphs. `"auto"` (default)
            follows a two-step policy: choose the most reproducibly accurate
            implementation in a defined test environment and fix its acceptance
            bounds; then permit a native replacement only if it meets those
            bounds. Export does not benchmark each model. The current selection
            is explicit for Flax NNX and Linen GroupNorm, and Equinox, Flax
            NNX, and Linen RMSNorm and LayerNorm. Fixed
            comparative bounds currently cover selected LayerNorm cases,
            not GroupNorm or RMSNorm. `"prefer_native"` requests a native operator
            when eligible (`LayerNormalization` from opset 17, fast-variance
            `GroupNormalization` from 21, `RMSNormalization` from 23), falling
            back to the explicit graph otherwise. Eligibility is determined
            by the plugin and opset, without a per-model accuracy check. Linen
            LayerNorm with use_fast_variance=False traces JAX in every mode.
            `"force_decomposed"` selects the explicit graph. Runtime graph optimization is separate from
            the exported representation. See the user guide for tested limits.
        prng_mode: The default `"threefry"` reproduces JAX's random bits for a
            given key with `jax_threefry_partitionable=True` (the JAX default).
            Floating samples can differ slightly due to rounding. It needs opset
            18 or later; samplers that build floats from bits, such as `uniform`
            and `normal`, use `BitCast` from opset 26 and an exact arithmetic
            equivalent below it. `"onnx"` asks for ONNX random operators, which
            ignore the key and give other samples than JAX. `split`, `fold_in`
            and `key` use Threefry in both modes.
        state: Optional sequence of `StateInput` entries. Each names one array
            that is a pytree leaf of `fn` and exports it as a graph input with
            the array as its saved default, instead of an anonymous constant.
            Declared arrays are traced as inputs, so the export cannot read
            their values. See the user guide page on model state inputs.
        allow_unused_state: Leave declared arrays that the exported computation
            does not read out of the model instead of raising.

    Returns:
        * If `return_mode="proto"` (default): Returns an `onnx.ModelProto` object.
        * If `return_mode="ir"`: Returns an `onnx_ir.Model` object (intermediate representation).
        * If `return_mode="file"`: Returns the string path to the saved file.

    Raises:
        ValueError: If `return_mode` is "file" but `output_path` is not provided.
        ValueError: If `return_mode` is invalid.
        TypeError: If `input_params` keys are not strings.
        UnfaithfulExportError: If the model would behave differently from JAX.
            The message names the operation, explains the difference and lists
            the choices to proceed.

    Example:
        ```python
        import jax.numpy as jnp

        from jax2onnx import to_onnx


        def linear(x, w, b):
            return jnp.dot(x, w) + b


        input_specs = [
            ("B", 32),  # x: [Batch, 32]
            (32, 10),  # w: [32, 10]
            (10,),  # b: [10]
        ]

        to_onnx(
            linear,
            inputs=input_specs,
            model_name="linear_model",
            return_mode="file",
            output_path="linear_model.onnx",
        )
        ```
    """

    if "enable_double_precision" in removed_options:
        raise TypeError(
            "enable_double_precision was removed; configure the JAX model and typed inputs instead"
        )
    if removed_options:
        unexpected = next(iter(removed_options))
        raise TypeError(f"to_onnx() got an unexpected keyword argument {unexpected!r}")

    # Formatted only when enabled: `inputs` can hold all arrays of a model.
    _LOGGER.info(
        "Converting JAX function to ONNX model with parameters: "
        "model_name=%s, opset=%s, input_shapes=%s, input_params=%s, "
        "record_primitive_calls_file=%s, return_mode=%s, output_path=%s, "
        "inputs_as_nchw=%s, outputs_as_nchw=%s, input_names=%s, output_names=%s, "
        "export_mode=%s, normalization_mode=%s, prng_mode=%s",
        model_name,
        opset,
        inputs,
        input_params,
        record_primitive_calls_file,
        return_mode,
        output_path,
        inputs_as_nchw,
        outputs_as_nchw,
        input_names,
        output_names,
        export_mode,
        normalization_mode,
        prng_mode,
    )

    # Determine the nature of the 'inputs' argument to prepare for to_onnx_impl
    normalized_mode = _normalize_return_mode(return_mode)
    normalized_export_mode = _normalize_export_mode(export_mode)
    normalized_normalization_mode = _normalize_normalization_mode(normalization_mode)
    normalized_prng_mode = normalize_prng_mode(prng_mode)

    file_path: Optional[str] = None
    if normalized_mode == "file":
        if output_path is None:
            raise ValueError(
                "`output_path` must be provided when return_mode is 'file'."
            )
        file_path = os.fspath(output_path)

    # A pytree argument contributes one model input for each of its arrays.
    arguments = CallArguments(inputs or ())
    normalized_inputs: List[InputSpec] = _normalize_input_specs(arguments.leaves)

    normalized_input_names = _normalize_io_names(input_names, kind="input_names")
    normalized_output_names = _normalize_io_names(output_names, kind="output_names")

    if normalized_input_names is not None and len(normalized_input_names) != len(
        arguments
    ):
        raise ValueError(
            f"input_names length ({len(normalized_input_names)}) must match "
            f"the number of positional inputs ({len(arguments)})."
        )
    if arguments.structured:
        normalized_input_names = arguments.names(
            normalized_input_names or [f"in_{index}" for index in range(len(arguments))]
        )
        inputs_as_nchw = _leaf_layout_indices(arguments, inputs_as_nchw)

    param_map: Dict[str, object] = {}
    if input_params:
        for key, value in input_params.items():
            if not isinstance(key, str):
                raise TypeError(
                    "input_params must use string keys; "
                    f"received key of type {type(key)}."
                )
            param_map[key] = value

    if normalized_input_names is not None:
        collisions = sorted(set(normalized_input_names).intersection(param_map.keys()))
        if collisions:
            names = ", ".join(collisions)
            raise ValueError(
                f"input_names collide with names reserved by input_params: {names}."
            )

    if normalized_output_names is not None:
        collisions = sorted(set(normalized_output_names).intersection(param_map.keys()))
        if collisions:
            names = ", ".join(collisions)
            raise ValueError(
                f"output_names collide with names reserved by input_params: {names}."
            )

    reserved_state_names = set(param_map)
    reserved_state_names.update(
        normalized_input_names
        if normalized_input_names is not None
        else (f"in_{index}" for index in range(len(normalized_inputs)))
    )
    reserved_state_names.update(normalized_output_names or ())
    state_inputs = prepare_state_inputs(
        fn,
        state,
        data_input_count=len(normalized_inputs),
        reserved_names=reserved_state_names,
        allow_unused=allow_unused_state,
        assemble=arguments.assemble,
    )
    export_fn: Callable[..., Any] = arguments.flat_callable(fn)
    export_inputs: List[InputSpec] = normalized_inputs
    export_input_names = normalized_input_names
    if state_inputs is not None:
        if inputs_as_nchw is not None and any(
            isinstance(index, (int, np.integer)) and index >= len(normalized_inputs)
            for index in inputs_as_nchw
        ):
            raise ValueError("inputs_as_nchw can only refer to data inputs, not state.")
        # A state export is the ordinary export of g(*data, *state).
        export_fn = state_inputs.traced
        export_inputs = [*normalized_inputs, *state_inputs.specs]
        if normalized_input_names is not None:
            export_input_names = [*normalized_input_names, *state_inputs.names]

    with (
        preserve_precision_globals(),
        _explain_state_value_errors(state_inputs is not None),
        prng_mode_scope(normalized_prng_mode),
    ):
        result = to_onnx_impl(
            fn=export_fn,
            inputs=export_inputs,
            input_params=param_map,
            model_name=model_name,
            opset=opset,
            record_primitive_calls_file=record_primitive_calls_file,
            protective_clone=(normalized_mode == "ir"),
            inputs_as_nchw=inputs_as_nchw,
            outputs_as_nchw=outputs_as_nchw,
            input_names=export_input_names,
            output_names=normalized_output_names,
            normalization_mode=normalized_normalization_mode,
            state=state_inputs,
        )
        postprocess_ir_model(result)

    def _save_model_proto(
        model_proto: onnx.ModelProto,
        dest: str,
        *,
        mode: ExportMode,
        external_threshold: int = 1_048_576,  # 1 MB default before spilling to .data
    ) -> str:
        dest_dir = os.path.dirname(dest)
        if dest_dir:
            os.makedirs(dest_dir, exist_ok=True)
        data_location = os.path.basename(dest) + ".data"
        data_path = os.path.join(dest_dir or ".", data_location)

        if mode == "web":
            onnx.save_model(model_proto, dest, save_as_external_data=False)
            # A previous standard export to the same path may have left a sidecar.
            try:
                if os.path.exists(data_path):
                    os.remove(data_path)
            except OSError:
                pass
            return dest

        onnx.save_model(
            model_proto,
            dest,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=data_location,
            size_threshold=external_threshold,
            convert_attribute=False,
        )
        # Only keep the .data sidecar if the export actually referenced external data.
        if not any(init.external_data for init in model_proto.graph.initializer):
            # No external payloads; remove an empty sidecar if one was produced.
            try:
                if os.path.exists(data_path) and os.path.getsize(data_path) == 0:
                    os.remove(data_path)
            except OSError:
                pass
        return dest

    _materialize_input_params_on_ir(result, param_map)
    protected: set[ir.Value] = set()
    if state_inputs is None:
        _apply_custom_io_names_on_ir(
            result,
            input_names=normalized_input_names,
            output_names=normalized_output_names,
            positional_input_count=len(normalized_inputs),
        )
    else:
        positional_count = len(export_inputs)
        positional = _resolve_positional_inputs(result.graph, positional_count)
        data_values = positional[: len(normalized_inputs)]
        data_names = (
            normalized_input_names
            if normalized_input_names is not None
            else [str(value.name) for value in data_values]
        )
        _apply_custom_io_names_on_ir(
            result,
            input_names=[*data_names, *state_inputs.names],
            output_names=normalized_output_names,
            positional_input_count=positional_count,
        )
        # State remains abstract through general optimization and naming.
        protected = state_inputs.attach_defaults(
            result, positional[len(normalized_inputs) :]
        )
    orient_four_bit_weights(result.graph, protected)
    check_operators(result)
    if normalized_mode == "ir":
        return result

    model_proto = ir.to_proto(result)
    if normalized_mode == "file":
        assert file_path is not None
        return _save_model_proto(model_proto, file_path, mode=normalized_export_mode)
    return model_proto


@overload
def onnx_function(
    target: None = ...,
    *,
    unique: bool = ...,
    namespace: Optional[str] = ...,
    name: Optional[str] = ...,
    type: Optional[str] = ...,  # noqa: A002 - user-facing keyword
) -> OnnxFunctionDecorator: ...


@overload
def onnx_function(
    target: OnnxFunctionTarget,
    *,
    unique: bool = ...,
    namespace: Optional[str] = ...,
    name: Optional[str] = ...,
    type: Optional[str] = ...,  # noqa: A002 - user-facing keyword
) -> OnnxFunctionTarget: ...


def onnx_function(
    target: Optional[OnnxFunctionTarget] = None,
    *,
    unique: bool = False,
    namespace: Optional[str] = None,
    name: Optional[str] = None,
    type: Optional[str] = None,  # noqa: A002 - user-facing keyword
) -> Union[OnnxFunctionTarget, OnnxFunctionDecorator]:
    """
    Decorator to mark a function or class as an ONNX function.

    This decorator is used to indicate that a function or class should be converted to
    an ONNX function node when included in a model. It allows the function to be traced
    and exported as a reusable component with its own namespace in the ONNX graph.

    Args:
        target: The target function or class to decorate. When omitted, the decorator
            must be called with parentheses.
        unique: If True, reuse a single ONNX Function definition for all call sites
            that share the same callable type and captured parameters.
        namespace: Custom domain prefix for the emitted FunctionProto. Defaults to
            ``"custom"`` when omitted.
        name: Optional human-readable base name for the ONNX function. When set,
            this overrides the callable's Python name for the function `op_type`
            and FunctionProto name; the domain still derives from ``namespace``.
        type: Alias for ``name``; preferred keyword for setting the function
            `op_type`/display name in ONNX. If both ``name`` and ``type`` are
            supplied, ``type`` takes precedence.

    Raises:
        ValueError: If the same target is decorated again with a conflicting
            namespace or display-name override.

    Returns:
        The decorated function or class with ONNX function capabilities.

    Example:
        ```python
        import jax.numpy as jnp
        from flax import nnx

        from jax2onnx import onnx_function


        @onnx_function
        def my_custom_op(x, y):
            return jnp.sin(x) * y


        @onnx_function
        class MLPBlock(nnx.Module):
            def __init__(self, features, rngs):
                self.dense = nnx.Linear(features, rngs=rngs)
                self.activation = nnx.relu

            def __call__(self, x):
                return self.activation(self.dense(x))
        ```
    """

    return cast(
        Union[OnnxFunctionTarget, OnnxFunctionDecorator],
        onnx_function_impl(
            target, unique=unique, namespace=namespace, name=name, type=type
        ),
    )


def allclose(
    fn: Callable[..., Any],
    onnx_model_path: str,
    inputs: Sequence[Any],
    input_params: Optional[Dict[str, Any]] = None,
    rtol: float = 1e-3,
    atol: float = 1e-5,
    *,
    inputs_as_nchw: Optional[Sequence[int]] = None,
    outputs_as_nchw: Optional[Sequence[int]] = None,
    **removed_options: Never,
) -> Tuple[bool, str]:
    """
    Checks if JAX and ONNX Runtime outputs remain numerically close.

    Args:
        fn: JAX callable to compare against the exported ONNX model.
        onnx_model_path: Path to a serialized model that ORT can execute.
        inputs: Concrete input arrays (or shape tuples, which will be sampled).
        input_params: Optional keyword arguments applied to both call sites.
        rtol: Relative tolerance for floating-point comparisons.
        atol: Absolute tolerance for floating-point comparisons.

    Returns:
        `(is_match, message)` where `is_match` indicates success and `message`
        provides context when a mismatch occurs.

    Example:
        ```python
        import jax.numpy as jnp

        from jax2onnx import allclose, to_onnx


        def my_func(x):
            return jnp.sin(x)


        model_path = to_onnx(
            my_func,
            inputs=[("B", 10)],
            return_mode="file",
            output_path="my_model.onnx",
        )

        validation_inputs = [(5, 10)]
        is_match, msg = allclose(
            my_func,
            model_path,
            inputs=validation_inputs,
            atol=1e-5,
        )

        assert is_match, f"Validation failed: {msg}"
        ```
    """

    if "enable_double_precision" in removed_options:
        raise TypeError(
            "enable_double_precision was removed; use the same JAX context as export"
        )
    if removed_options:
        unexpected = next(iter(removed_options))
        raise TypeError(f"allclose() got an unexpected keyword argument {unexpected!r}")

    _LOGGER.info(
        "Comparing JAX and ONNX outputs (path=%s, rtol=%s, atol=%s)",
        onnx_model_path,
        rtol,
        atol,
    )

    arguments = CallArguments(inputs)
    xs = _validation_inputs_to_arrays(arguments.leaves)
    inputs_as_nchw = _leaf_layout_indices(arguments, inputs_as_nchw)

    params = dict(input_params or {})
    with preserve_precision_globals():
        return _run_allclose(
            arguments.flat_callable(fn),
            onnx_model_path,
            xs,
            params,
            rtol=rtol,
            atol=atol,
            inputs_as_nchw=inputs_as_nchw,
            outputs_as_nchw=outputs_as_nchw,
        )


def allclose_onnxruntime_web(
    onnx_model_path: str,
    inputs: Sequence[Any],
    input_params: Optional[Dict[str, Any]] = None,
    rtol: float = 1e-3,
    atol: float = 1e-5,
    *,
    inputs_as_nchw: Optional[Sequence[int]] = None,
    node_command: str = "node",
    runner: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Validate that `onnxruntime-web/wasm` matches Python ONNX Runtime CPU output.

    This helper is intended for deployment-readiness checks. It executes the
    serialized model once with Python `onnxruntime` on `CPUExecutionProvider`,
    then executes the same model and feeds through `onnxruntime-web/wasm`.
    The default runner is Node.js; pass `runner="chrome"` or set
    `JAX2ONNX_ONNXRUNTIME_WEB_RUNNER=chrome` to validate in a real browser via
    Playwright/Chromium.

    Args:
        onnx_model_path: Path to a serialized ONNX model, typically produced with
            `to_onnx(..., return_mode="file", export_mode="web")`.
        inputs: Concrete input arrays (or shape tuples, which will be sampled).
        input_params: Optional named ONNX inputs that correspond to runtime
            parameters materialized during export.
        rtol: Relative tolerance for output comparison.
        atol: Absolute tolerance for output comparison.
        inputs_as_nchw: Optional sequence of input indices that should be
            transposed from NHWC validation arrays to NCHW ONNX feeds.
        node_command: Node.js executable used to run the Web/WASM validator.
        runner: Optional runtime selector. Use `"node"` for Node.js WASM
            validation or `"chrome"`/`"browser"` for Playwright Chromium.

    Returns:
        `(is_match, message)` where `is_match` indicates success and `message`
        contains the Web runner result or failure details.

    Example:
        ```python
        import numpy as np

        from jax2onnx import allclose_onnxruntime_web


        is_match, message = allclose_onnxruntime_web(
            "model.web.onnx",
            inputs=[np.zeros((2, 10), dtype=np.float32)],
            rtol=1e-5,
            atol=1e-5,
            runner="node",
        )

        assert is_match, message
        ```
    """

    arguments = CallArguments(inputs)
    xs = _validation_inputs_to_arrays(arguments.leaves)
    inputs_as_nchw = _leaf_layout_indices(arguments, inputs_as_nchw)
    params = dict(input_params or {})

    try:
        ort = cast(Any, importlib.import_module("onnxruntime"))
    except ImportError as exc:
        return False, f"onnxruntime is required for CPU reference execution: {exc}"

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess_options.enable_mem_pattern = False
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1

    try:
        session = ort.InferenceSession(
            onnx_model_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:  # pragma: no cover - defensive aid
        return False, f"Failed to create CPU ONNX Runtime session: {exc}"

    ort_xs = list(xs)
    if inputs_as_nchw:
        nhwc_to_nchw = [0, 3, 1, 2]
        for idx in inputs_as_nchw:
            if 0 <= idx < len(ort_xs):
                val = ort_xs[idx]
                if hasattr(val, "ndim") and val.ndim == 4:
                    ort_xs[idx] = np.transpose(val, nhwc_to_nchw)

    try:
        ort_inputs = _build_ort_inputs(session, ort_xs, params)
        expected_outputs = session.run(None, ort_inputs)
    except Exception as exc:  # pragma: no cover - defensive aid
        return False, f"Failed to run CPU ONNX Runtime reference: {exc}"

    output_names = [output_meta.name for output_meta in session.get_outputs()]
    if len(output_names) != len(expected_outputs):
        return (
            False,
            f"Output metadata mismatch (names={len(output_names)} outputs={len(expected_outputs)})",
        )

    try:
        spec = {
            "modelPath": str(Path(onnx_model_path).resolve()),
            "rtol": float(rtol),
            "atol": float(atol),
            "inputs": [
                _array_to_onnxruntime_web_tensor(name, value)
                for name, value in ort_inputs.items()
            ],
            "outputs": [
                _array_to_onnxruntime_web_tensor(name, value)
                for name, value in zip(output_names, expected_outputs, strict=True)
            ],
        }
    except TypeError as exc:
        return False, str(exc)

    configured_runner = (
        runner
        if runner is not None
        else os.getenv("JAX2ONNX_ONNXRUNTIME_WEB_RUNNER", "node")
    )
    runner_name = configured_runner.strip().lower()
    if runner_name == "node":
        script_name = "validate_onnxruntime_web.mjs"
    elif runner_name in {"browser", "chrome"}:
        script_name = "validate_onnxruntime_web_chrome.mjs"
        runner_name = "chrome"
    else:
        return (
            False,
            "Unsupported onnxruntime-web runner "
            f"'{runner_name}'. Use 'node' or 'chrome'.",
        )

    script_path = Path(__file__).resolve().parent.parent / "scripts" / script_name
    if not script_path.is_file():
        return (
            False,
            f"onnxruntime-web/{runner_name} validation script not found: {script_path}",
        )

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", encoding="utf-8", delete=False
    ) as tmp:
        spec_path = Path(tmp.name)
        json.dump(spec, tmp, allow_nan=False)

    try:
        completed = subprocess.run(
            [node_command, str(script_path), str(spec_path)],
            cwd=str(script_path.parent.parent),
            text=True,
            capture_output=True,
            check=False,
            env=os.environ.copy(),
        )
    except FileNotFoundError:
        return False, f"Node.js command not found: {node_command}"
    finally:
        try:
            spec_path.unlink()
        except OSError:
            pass

    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        stdout = completed.stdout.strip()
        details = stderr or stdout or f"exit code {completed.returncode}"
        return False, f"onnxruntime-web/{runner_name} validation failed: {details}"

    summary = (
        completed.stdout.strip() or f"onnxruntime-web/{runner_name} outputs match."
    )
    return True, summary


def _validation_inputs_to_arrays(inputs: Sequence[Any]) -> List[Any]:
    def _is_shape(x: Any) -> bool:
        return isinstance(x, (tuple, list)) and all(
            isinstance(dim, (int, str)) for dim in x
        )

    if all(_is_shape(x) for x in inputs):
        return [
            np.random.rand(*[d if isinstance(d, int) else 2 for d in shape]).astype(
                np.float32
            )
            for shape in inputs
        ]
    return list(inputs)


def _array_to_onnxruntime_web_tensor(name: str, value: Any) -> Dict[str, Any]:
    arr = np.asarray(value)
    tensor_type = _onnxruntime_web_tensor_type(arr.dtype)
    if arr.dtype == np.dtype(np.float16):
        data: list[Any] = (
            np.ascontiguousarray(arr).view(np.uint16).reshape(-1).astype(int).tolist()
        )
    else:
        data = [_json_safe_scalar(item, arr.dtype) for item in arr.reshape(-1)]
    return {
        "name": name,
        "type": tensor_type,
        "dims": [int(dim) for dim in arr.shape],
        "data": data,
    }


def _onnxruntime_web_tensor_type(dtype: np.dtype[Any]) -> str:
    np_dtype = np.dtype(dtype)
    dtype_map = {
        np.dtype(np.float16): "float16",
        np.dtype(np.float32): "float32",
        np.dtype(np.float64): "float64",
        np.dtype(np.uint8): "uint8",
        np.dtype(np.int8): "int8",
        np.dtype(np.uint16): "uint16",
        np.dtype(np.int16): "int16",
        np.dtype(np.uint32): "uint32",
        np.dtype(np.int32): "int32",
        np.dtype(np.uint64): "uint64",
        np.dtype(np.int64): "int64",
        np.dtype(np.bool_): "bool",
    }
    mapped = dtype_map.get(np_dtype)
    if mapped is not None:
        return mapped
    if np_dtype.kind in ("U", "S"):
        return "string"
    raise TypeError(f"onnxruntime-web validation does not support dtype {np_dtype}.")


def _json_safe_scalar(value: Any, dtype: np.dtype[Any]) -> Any:
    np_dtype = np.dtype(dtype)
    if np_dtype.kind == "b":
        return bool(value)
    if np_dtype.kind in ("i", "u"):
        as_int = int(value)
        if np_dtype.itemsize >= 8:
            return str(as_int)
        return as_int
    if np_dtype.kind == "f":
        as_float = float(value)
        if np.isnan(as_float):
            return "NaN"
        if np.isposinf(as_float):
            return "Infinity"
        if np.isneginf(as_float):
            return "-Infinity"
        return as_float
    if np_dtype.kind in ("U", "S"):
        return str(value)
    raise TypeError(f"Cannot serialize dtype {np_dtype} for onnxruntime-web.")


def _run_allclose(
    fn: Callable[..., Any],
    model_path: str,
    xs: List[Any],
    params: Dict[str, Any],
    *,
    rtol: float,
    atol: float,
    inputs_as_nchw: Optional[Sequence[int]] = None,
    outputs_as_nchw: Optional[Sequence[int]] = None,
) -> Tuple[bool, str]:
    ort = cast(Any, importlib.import_module("onnxruntime"))

    # Use single-threaded ORT to reduce nondeterminism across runs.
    sess_options = ort.SessionOptions()
    # Disable ORT graph rewrites (e.g., QuickGelu fusion) that may not support
    # float64 and can break validation for otherwise valid models.
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    # Avoid buffer re-use across dynamic shapes (Range/If) that can trigger ORT
    # shape mismatch errors during validation.
    sess_options.enable_mem_pattern = False

    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        model_path,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )

    # Prepare ORT inputs (handling potential NCHW transposition)
    ort_xs = list(xs)
    if inputs_as_nchw:
        nhwc_to_nchw = [0, 3, 1, 2]
        for idx in inputs_as_nchw:
            if 0 <= idx < len(ort_xs):
                # Transpose input to NCHW for ORT
                # Assumes input is 4D (NHWC)
                val = ort_xs[idx]
                if hasattr(val, "ndim") and val.ndim == 4:
                    ort_xs[idx] = np.transpose(val, nhwc_to_nchw)

    ort_inputs = _build_ort_inputs(session, ort_xs, params)
    ort_outputs = session.run(None, ort_inputs)

    jax_args = [_to_jax_array(x) for x in xs]
    jax_kwargs = {k: _to_jax_kwarg(v) for k, v in params.items()}

    try:
        jax_result = fn(*jax_args, **jax_kwargs)
    except Exception as exc:  # pragma: no cover - defensive aid
        return False, f"Failed to evaluate JAX function: {exc}"

    jax_host = jax.device_get(jax_result)
    jax_outputs = [_to_numpy_output(val) for val in flat_values(jax_host)]

    if len(jax_outputs) != len(ort_outputs):
        return (
            False,
            f"Output count mismatch (JAX={len(jax_outputs)} vs ORT={len(ort_outputs)})",
        )

    for idx, (expected, got) in enumerate(zip(jax_outputs, ort_outputs)):
        expected_arr = np.asarray(expected)
        got_arr = np.asarray(got)

        # Handle NCHW output transposition if needed
        if outputs_as_nchw and idx in outputs_as_nchw:
            # ORT output is NCHW, JAX is NHWC. Transpose ORT back to NHWC.
            nchw_to_nhwc = [0, 2, 3, 1]
            if got_arr.ndim == 4:
                got_arr = np.transpose(got_arr, nchw_to_nhwc)

        if np.issubdtype(expected_arr.dtype, np.complexfloating) and (
            np.issubdtype(got_arr.dtype, np.floating)
            or got_arr.dtype.name == "bfloat16"
        ):
            if (
                got_arr.ndim == expected_arr.ndim + 1
                and got_arr.shape[:-1] == expected_arr.shape
                and got_arr.shape[-1] == 2
            ):
                got_unpacked = (
                    got_arr.astype(np.float32)
                    if got_arr.dtype.name == "bfloat16"
                    else got_arr
                )
                got_arr = got_unpacked[..., 0] + 1j * got_unpacked[..., 1]
                got_arr = got_arr.astype(expected_arr.dtype, copy=False)

        if expected_arr.shape != got_arr.shape:
            return (
                False,
                "Output {} shape mismatch (JAX {} vs ORT {})".format(
                    idx, expected_arr.shape, got_arr.shape
                ),
            )

        if _is_floating_dtype(expected_arr) or _is_floating_dtype(got_arr):
            expected_cmp = (
                expected_arr.astype(np.float32)
                if expected_arr.dtype.name == "bfloat16"
                else expected_arr
            )
            got_cmp = (
                got_arr.astype(np.float32)
                if got_arr.dtype.name == "bfloat16"
                else got_arr
            )
            if not np.issubdtype(got_cmp.dtype, np.complexfloating) or np.issubdtype(
                expected_cmp.dtype, np.complexfloating
            ):
                got_cmp = got_cmp.astype(expected_cmp.dtype, copy=False)
            if not np.allclose(
                expected_cmp,
                got_cmp,
                rtol=rtol,
                atol=atol,
                equal_nan=True,
            ):
                diff = np.abs(expected_cmp - got_cmp)
                max_diff = float(diff.max()) if diff.size else 0.0
                return (
                    False,
                    f"Output {idx} mismatch (max abs diff {max_diff}, rtol={rtol}, atol={atol})",
                )
        else:
            if not np.array_equal(
                expected_arr, got_arr.astype(expected_arr.dtype, copy=False)
            ):
                return (False, f"Output {idx} mismatch (non-floating tensors differ)")

    return True, "Outputs match within tolerance."


def _build_ort_inputs(
    session: Any,
    xs: List[Any],
    params: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    feed: Dict[str, np.ndarray] = {}
    positional_iter = iter(xs)

    for input_meta in session.get_inputs():
        name = input_meta.name
        if name in params:
            feed[name] = _to_numpy_input(params[name], input_meta)
        else:
            try:
                value = next(positional_iter)
            except StopIteration as exc:  # pragma: no cover - defensive
                raise ValueError(
                    f"Not enough positional inputs provided for ORT (missing value for '{name}')"
                ) from exc
            feed[name] = _to_numpy_input(value, input_meta)

    try:
        next(positional_iter)
    except StopIteration:
        pass
    else:  # pragma: no cover - defensive
        raise ValueError("Too many positional inputs supplied for ORT session")

    return feed


def _key_words(value: Any) -> Any:
    """Return the ``uint32`` words that stand for a typed key in a model."""
    if jnp.issubdtype(getattr(value, "dtype", None), jax.dtypes.prng_key):
        return jax.random.key_data(value)
    return value


def _to_numpy_input(value: Any, input_meta: Any) -> np.ndarray:
    arr = cast(np.ndarray, np.asarray(_key_words(value)))
    expected_dtype = getattr(input_meta, "type", None)

    if isinstance(expected_dtype, str) and expected_dtype.startswith("tensor("):
        dtype_name = expected_dtype[len("tensor(") : -1]
        bfloat16_type = jnp.dtype("bfloat16").type
        dtype_map = {
            "float": np.float32,
            "double": np.float64,
            "float16": np.float16,
            "bf16": bfloat16_type,
            "bfloat16": bfloat16_type,
            "int64": np.int64,
            "int32": np.int32,
            "int16": np.int16,
            "int8": np.int8,
            "uint64": np.uint64,
            "uint32": np.uint32,
            "uint16": np.uint16,
            "uint8": np.uint8,
            "bool": np.bool_,
        }
        target_dtype = dtype_map.get(dtype_name)
        if target_dtype is not None:
            if np.issubdtype(arr.dtype, np.complexfloating) and (
                np.issubdtype(target_dtype, np.floating)
                or np.dtype(target_dtype).name == "bfloat16"
            ):
                expected_shape = getattr(input_meta, "shape", None)
                if expected_shape is not None and len(expected_shape) == arr.ndim + 1:
                    last_dim = expected_shape[-1]
                    last_dim_as_int: int | None
                    try:
                        last_dim_as_int = int(last_dim)
                    except (TypeError, ValueError):
                        last_dim_as_int = None
                    if last_dim_as_int is not None and last_dim_as_int != 2:
                        raise ValueError(
                            "Expected trailing dimension of size 2 to pack complex input."
                        )
                    packed = np.stack([arr.real, arr.imag], axis=-1).astype(
                        target_dtype
                    )
                    return cast(np.ndarray, packed)
                raise ValueError(
                    "Cannot map complex input to expected real tensor without trailing dimension of size 2."
                )
            if arr.dtype != target_dtype:
                arr = arr.astype(target_dtype)

    return arr


def _to_jax_array(value: Any) -> jax.Array:
    if isinstance(value, (np.ndarray, np.generic)):
        array = jnp.asarray(value, dtype=value.dtype)
        if np.dtype(array.dtype) != value.dtype:
            raise ValueError(
                f"Reference input dtype {value.dtype} would be narrowed to {array.dtype}; configure JAX as for export"
            )
        return cast(jax.Array, array)
    return cast(jax.Array, jnp.asarray(value))


def _to_jax_kwarg(value: Any) -> Any:
    if isinstance(value, (np.ndarray, np.generic)):
        return _to_jax_array(value)
    if isinstance(value, (list, tuple)):
        return jnp.asarray(value)
    return value


def _to_numpy_output(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    return cast(np.ndarray, np.asarray(_key_words(value)))


def _is_floating_dtype(arr: np.ndarray) -> bool:
    return (
        arr.dtype.name == "bfloat16"
        or np.issubdtype(arr.dtype, np.floating)
        or np.issubdtype(arr.dtype, np.complexfloating)
    )
