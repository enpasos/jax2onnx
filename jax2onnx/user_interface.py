# jax2onnx/user_interface.py

"""
User-facing API for converting JAX functions and models to ONNX.

This module provides the primary interface for exporting JAX/Flax models to the
ONNX format. It supports dynamic shapes, runtime parameters, file-oriented export
profiles, and numerical validation against ONNX Runtime.

Key Functions:

- **to_onnx**: Convert a JAX function or Flax module to an ONNX model.
- **onnx_function**: Decorator to mark a function or class as an ONNX function node.
- **allclose**: Validate numerical equivalence between JAX and ONNX Runtime outputs,
  on the CPU, in Node.js or in a browser.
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
import os
import threading
import warnings
from contextlib import contextmanager, suppress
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
    TypeVar,
    overload,
    runtime_checkable,
)

import jax
import numpy as np
import onnx
import onnx_ir as ir
from jax import core

from jax2onnx._comparison import (
    ModelRunError,
    Runtime,
    compare_outputs,
    cpu_session,
    example_arrays,
    jax_arguments,
    jax_outputs,
    model_inputs,
    run_model,
    session_inputs,
)
from jax2onnx._compat.jax import preserve_precision_globals
from jax2onnx._operator_schemas import check_operators
from jax2onnx._web import WebRuntimeError
from jax2onnx.converter.conversion_api import (
    InputSpec,
    ShapeDimSpec,
    ShapeTupleSpec,
    to_onnx as to_onnx_impl,
)
from jax2onnx.converter.four_bit_weights import orient_four_bit_weights
from jax2onnx.converter.ir_postprocess import postprocess_ir_model
from jax2onnx.converter.pytree_io import CallArguments
from jax2onnx.converter.state_inputs import StateInput, prepare_state_inputs
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.plugins.plugin_system import onnx_function as onnx_function_impl
from jax2onnx.plugins.plugin_system import undecorated
from jax2onnx.plugins.jax.random._prng_mode import (
    DEFAULT_PRNG_MODE,
    PrngMode,
    normalize_prng_mode,
    prng_mode_scope,
)

_LOGGER = logging.getLogger(__name__)

# An export replaces functions in the whole process, so another one has to wait.
_ONE_EXPORT = threading.RLock()

ReturnMode = Literal["proto", "ir", "file"]
_VALID_RETURN_MODES = {"proto", "ir", "file"}
ExportMode = Literal["standard", "web"]
_VALID_EXPORT_MODES = {"standard", "web"}
_EXTERNAL_DATA_THRESHOLD = 1_048_576  # bytes of a weight that gets into its own file
_LARGEST_FILE = 2**31 - 1  # bytes; a limit of the format
NormalizationMode = Literal["auto", "prefer_native", "force_decomposed"]
_VALID_NORMALIZATION_MODES = {"auto", "prefer_native", "force_decomposed"}


PathLikeStr = Union[str, os.PathLike[str]]
OnnxFunctionTarget = TypeVar("OnnxFunctionTarget", bound=Callable[..., Any])


class OnnxFunctionDecorator(Protocol):
    """Returned by ``onnx_function(...)``. The decorated object keeps its type."""

    def __call__(self, target: OnnxFunctionTarget, /) -> OnnxFunctionTarget: ...


def _normalize_opset(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"opset must be an integer, for example 23. Received {value!r}."
        )
    if value < 1:
        raise ValueError(f"opset must be at least 1. Received {value}.")
    return int(value)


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
    @property
    def shape(self) -> Tuple[Any, ...]: ...

    @property
    def dtype(self) -> Any: ...


# `Any` stands for a pytree of the other entries. A type checker cannot know
# which classes are registered as pytrees.
UserInputSpec = Union[
    jax.ShapeDtypeStruct,
    core.ShapedArray,
    _SupportsShapeAndDtype,
    Sequence[ShapeDimSpec],
    Any,
]


def _checked_size(size: Any) -> Any:
    """Return a size of an input: an integer, a name or a symbolic size of JAX."""
    if size is not None and not isinstance(size, (int, np.integer)):
        return size
    if size is None or size < 0:
        error = TypeError if size is None else ValueError
        raise error(
            f"An input cannot have the size {size}. Use a name such as 'B' for an "
            "axis of unknown size."
        )
    return int(size)


def _normalize_shape_tuple(candidate: Sequence[Any]) -> ShapeTupleSpec:
    dims: list[ShapeDimSpec] = []
    for dim in map(_checked_size, candidate):
        if not isinstance(dim, (int, str)):
            raise TypeError(
                "Shape tuples may only contain int or str entries; "
                f"received {type(dim)}."
            )
        dims.append(dim)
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
        if isinstance(
            item, (jax.ShapeDtypeStruct, core.ShapedArray, _SupportsShapeAndDtype)
        ):
            normalized.append(
                jax.ShapeDtypeStruct(
                    tuple(map(_checked_size, item.shape)),
                    item.dtype,
                    weak_type=bool(getattr(item, "weak_type", False)),
                )
            )
        elif isinstance(item, (list, tuple)):
            normalized.append(_normalize_shape_tuple(item))
        else:
            raise TypeError(
                "Invalid 'inputs' entry. Expected a jax.ShapeDtypeStruct, "
                "jax.core.ShapedArray, array-like object, shape tuple/list, or a "
                f"pytree of these. Received {type(item)}. "
                "'inputs' has one entry for each argument, "
                "for example [('B', 3)]."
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


def _write_files(model: ir.Model, path: str, mode: ExportMode) -> None:
    """Write ``model`` to ``path``, and large weights to another file beside it."""
    folder, name = os.path.split(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    weights: list[str | None] = []
    if mode == "web":
        size = sum(
            value.const_value.nbytes
            for graph in model.graphs()
            for value in graph.initializers.values()
            if value.const_value is not None
        )
        if size > _LARGEST_FILE:
            raise ValueError(
                f"The weights have {size:,} bytes, but one ONNX file can hold at most "
                f"{_LARGEST_FILE:,}. export_mode='standard' uses a second file for them."
            )
        ir.save(model, path)
    else:
        ir.save(
            model,
            path,
            external_data=f"{name}.data",
            size_threshold_bytes=_EXTERNAL_DATA_THRESHOLD,
            callback=lambda tensor, _: weights.append(tensor.name),
        )
    if not weights:
        # An earlier export to the same path can have left its weights.
        with suppress(OSError):
            os.remove(f"{path}.data")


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

    # A variable holds the mode, so the call also has to say what the path is.
    @overload
    def to_onnx(
        fn: Callable[..., Any],
        inputs: Sequence[UserInputSpec],
        input_params: Optional[Mapping[str, object]] = ...,
        model_name: str = ...,
        opset: int = ...,
        *,
        record_primitive_calls_file: Optional[str] = ...,
        return_mode: ReturnMode,
        output_path: Optional[PathLikeStr],
        inputs_as_nchw: Optional[Sequence[int]] = ...,
        outputs_as_nchw: Optional[Sequence[int]] = ...,
        input_names: Optional[Sequence[str]] = ...,
        output_names: Optional[Sequence[str]] = ...,
        export_mode: ExportMode = ...,
        normalization_mode: NormalizationMode = ...,
        prng_mode: PrngMode = ...,
        state: Optional[Sequence[StateInput]] = ...,
        allow_unused_state: bool = ...,
    ) -> Union[onnx.ModelProto, ir.Model, str]: ...


@jax.transfer_guard("allow")  # The weights have to get into the model.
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
            the array as its saved default, instead of a constant.
            Declared arrays are traced as inputs, so the export cannot read
            their values. See the user guide page on model state inputs.
        allow_unused_state: Leave declared arrays that the exported computation
            does not read out of the model instead of raising.

    Returns:
        * If `return_mode="proto"` (default): Returns an `onnx.ModelProto` object.
        * If `return_mode="ir"`: Returns an `onnx_ir.Model` object (intermediate representation).
        * If `return_mode="file"`: Returns the string path to the saved file.

    Raises:
        ValueError: If an argument has an invalid value, for example a size of -1 in
            `inputs`, or if `return_mode="file"` has no `output_path`.
        TypeError: If an argument has the wrong type, for example if `inputs` is not
            a list with one entry for each argument.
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
    target_opset = _normalize_opset(opset)

    file_path: Optional[str] = None
    if normalized_mode == "file":
        if output_path is None:
            raise ValueError(
                "`output_path` must be provided when return_mode is 'file'."
            )
        file_path = os.fspath(output_path)
    elif output_path is not None:
        warnings.warn(
            f"to_onnx writes no file with return_mode={normalized_mode!r}. "
            "Use return_mode='file' to write the model to output_path.",
            stacklevel=2,
        )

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

    # The main graph shows the operations of the exported function itself.
    fn = undecorated(fn)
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
        nchw_inputs = set(inputs_as_nchw or ())
        export_input_names = [
            *(
                normalized_input_names
                or (
                    f"in_{index}_nchw" if index in nchw_inputs else f"in_{index}"
                    for index in range(len(normalized_inputs))
                )
            ),
            *state_inputs.names,
        ]

    with (
        _ONE_EXPORT,
        preserve_precision_globals(),
        _explain_state_value_errors(state_inputs is not None),
        prng_mode_scope(normalized_prng_mode),
    ):
        result = to_onnx_impl(
            fn=export_fn,
            inputs=export_inputs,
            input_params=param_map,
            model_name=model_name,
            opset=target_opset,
            record_primitive_calls_file=record_primitive_calls_file,
            protective_clone=(normalized_mode == "ir"),
            inputs_as_nchw=inputs_as_nchw,
            outputs_as_nchw=outputs_as_nchw,
            input_names=export_input_names,
            output_names=normalized_output_names,
            normalization_mode=normalized_normalization_mode,
            state=state_inputs,
            source=fn,
        )
        postprocess_ir_model(result)

    _materialize_input_params_on_ir(result, param_map)
    protected: set[ir.Value] = set()
    if state_inputs is not None:
        # State remains abstract through general optimization and naming.
        protected = state_inputs.attach_defaults(
            result, result.graph.inputs[len(normalized_inputs) : len(export_inputs)]
        )
    orient_four_bit_weights(result.graph, protected)
    check_operators(result)
    if normalized_mode == "ir":
        return result
    if normalized_mode == "file":
        assert file_path is not None
        _write_files(result, file_path, normalized_export_mode)
        return file_path
    return ir.to_proto(result)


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
    target: Optional[Callable[..., Any]] = None,
    *,
    unique: bool = False,
    namespace: Optional[str] = None,
    name: Optional[str] = None,
    type: Optional[str] = None,  # noqa: A002 - user-facing keyword
) -> Union[Callable[..., Any], OnnxFunctionDecorator]:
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
                self.dense = nnx.Linear(features, features, rngs=rngs)
                self.activation = nnx.relu

            def __call__(self, x):
                return self.activation(self.dense(x))
        ```
    """

    decorated: Union[Callable[..., Any], OnnxFunctionDecorator] = onnx_function_impl(
        target, unique=unique, namespace=namespace, name=name, type=type
    )
    return decorated


@jax.transfer_guard("allow")
def allclose(
    fn: Callable[..., Any],
    onnx_model_path: PathLikeStr,
    inputs: Sequence[Any],
    input_params: Optional[Mapping[str, Any]] = None,
    rtol: float = 1e-3,
    atol: float = 1e-5,
    *,
    inputs_as_nchw: Optional[Sequence[int]] = None,
    outputs_as_nchw: Optional[Sequence[int]] = None,
    runtime: Runtime = "cpu",
    optimize: bool = False,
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
        inputs_as_nchw: Positions of image inputs exported in the NCHW layout.
            Pass the images themselves in the layout of ``fn`` (NHWC).
        outputs_as_nchw: Positions of image outputs exported in the NCHW layout.
        runtime: Where the model runs: ``"cpu"`` for ONNX Runtime in this process,
            ``"node"`` for ONNX Runtime Web in Node.js, or ``"chromium"``,
            ``"firefox"`` or ``"webkit"`` for ONNX Runtime Web in that browser.
            The web runtimes need Node.js and the npm package ``onnxruntime-web``
            in the working directory or above it. Browsers also need ``playwright``.
        optimize: Whether ONNX Runtime optimizes the graph, which is its default in
            an application. Otherwise every node runs as it was exported.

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

    if isinstance(onnx_model_path, (onnx.ModelProto, ir.Model)):
        raise TypeError(
            "allclose needs the path of a saved model, not the model itself"
        )
    arguments = CallArguments(inputs)
    values = example_arrays(arguments.leaves)
    parameters = dict(input_params or {})
    onnx_model_path = os.fspath(onnx_model_path)
    session = cpu_session(onnx_model_path, optimize=optimize)
    feeds = model_inputs(
        session_inputs(session),
        values,
        parameters,
        _leaf_layout_indices(arguments, inputs_as_nchw) or (),
    )
    try:
        outputs = run_model(onnx_model_path, session, feeds, runtime, optimize=optimize)
    except (ModelRunError, WebRuntimeError) as error:
        return False, str(error)
    args, kwargs = jax_arguments(values, parameters)
    with preserve_precision_globals():
        try:
            result = arguments.flat_callable(fn)(*args, **kwargs)
        except Exception as exc:
            return False, f"Failed to evaluate JAX function: {exc}"
        expected = jax_outputs(result)
    problem = compare_outputs(
        expected,
        outputs,
        rtol=rtol,
        atol=atol,
        outputs_as_nchw=outputs_as_nchw or (),
    ).problem
    return problem is None, problem or "Outputs match within tolerance."


def allclose_onnxruntime_web(
    onnx_model_path: PathLikeStr,
    inputs: Sequence[Any],
    input_params: Optional[Dict[str, Any]] = None,
    rtol: float = 1e-3,
    atol: float = 1e-5,
    *,
    inputs_as_nchw: Optional[Sequence[int]] = None,
    node_command: str = "node",
    runner: Optional[str] = None,
    npm_directory: Optional[PathLikeStr] = None,
) -> Tuple[bool, str]:
    """
    Validate that `onnxruntime-web/wasm` matches Python ONNX Runtime CPU output.

    This helper needs no JAX function. It executes the serialized model once with
    Python `onnxruntime` on `CPUExecutionProvider`, then executes the same model
    and feeds through `onnxruntime-web/wasm`. Use `allclose(..., runtime="node")`
    to compare the Web output with JAX.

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
        runner: `"node"` for Node.js, or `"chromium"`, `"firefox"` or `"webkit"`
            for a browser started by Playwright. If omitted, the environment
            variable `JAX2ONNX_ONNXRUNTIME_WEB_RUNNER` is used, or else `"node"`.
            `"chrome"` and `"browser"` are other names of `"chromium"`.
        npm_directory: Directory with the npm packages `onnxruntime-web` and, for
            a browser, `playwright`. The working directory if omitted.

    Returns:
        `(is_match, message)` where `is_match` indicates success and `message`
        contains the largest difference or failure details.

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

    onnx_model_path = os.fspath(onnx_model_path)
    arguments = CallArguments(inputs)
    try:
        session = cpu_session(onnx_model_path)
        feeds = model_inputs(
            session_inputs(session),
            example_arrays(arguments.leaves),
            input_params or {},
            _leaf_layout_indices(arguments, inputs_as_nchw) or (),
        )
        expected = run_model(onnx_model_path, session, feeds)
    except Exception as exc:
        return False, f"Failed to run the model in ONNX Runtime on the CPU: {exc}"

    if runner is None:
        runner = os.getenv("JAX2ONNX_ONNXRUNTIME_WEB_RUNNER", "node")
    try:
        outputs = run_model(
            onnx_model_path,
            session,
            feeds,
            runner,
            node_command=node_command,
            npm_directory=npm_directory,
        )
    except (ModelRunError, WebRuntimeError, TypeError, ValueError) as error:
        return False, f"onnxruntime-web/{runner} validation failed: {error}"
    comparison = compare_outputs(list(expected.values()), outputs, rtol=rtol, atol=atol)
    return comparison.problem is None, comparison.problem or (
        f"onnxruntime-web/{runner} outputs match "
        f"(max abs diff {comparison.largest_error})."
    )
