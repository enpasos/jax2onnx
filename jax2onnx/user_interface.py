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
    ModelState,
    Runtime,
    compare_outputs,
    cpu_session,
    example_arrays,
    jax_arguments,
    jax_outputs,
    model_inputs,
    run_model,
    session_inputs,
    without_state,
)
from jax2onnx._compat.jax import preserve_precision_globals
from jax2onnx._web import WebRuntimeError
from jax2onnx.plugins._announcements import announcements
from jax2onnx.plugins._module_state import call_with_state
from jax2onnx.converter.conversion_api import (
    InputSpec,
    ShapeDimSpec,
    ShapeTupleSpec,
    to_onnx as to_onnx_impl,
)
from jax2onnx.converter.four_bit_weights import orient_four_bit_weights
from jax2onnx.converter.interface_names import number_nodes
from jax2onnx.converter.ir_postprocess import postprocess_ir_model
from jax2onnx.converter.pytree_io import CallArguments
from jax2onnx.converter.state_inputs import StateInput, prepare_state_inputs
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
    Export a JAX function or model to ONNX.

    The exported model keeps the dtypes of the JAX computation. An input that is
    given as a shape has the dtype `float32`.

    An array that a call changes in a Flax NNX module, such as a cache, becomes an
    input `state.<path>` and an output `new_state.<path>`. The default value of the
    input is the state during the export.

    Args:
        fn: The JAX function, or the Flax or Equinox module, to export.
        inputs: One entry for each positional argument of `fn`. An entry is a
            shape such as `("B", 128)`, a `jax.ShapeDtypeStruct`, or an array, of
            which only the shape and the dtype are used. A string in a shape names
            a variable dimension. An entry can also be a pytree of these, such as a
            dictionary or an `nnx.State`. Each array in it becomes an input named
            after its path, for example `in_0.encoder.mean`. A typed PRNG key
            becomes a `uint32` input with the words of the key.
        input_params: Keyword arguments for `fn`, such as
            `{"deterministic": True}`. They are fixed at export. Only a flag, `True`
            or `False`, that a dropout layer or an ONNX function receives as an
            argument of the same name becomes a graph input.
        model_name: Name of the ONNX graph.
        opset: Target ONNX opset.
        record_primitive_calls_file: Path of a file to which the export writes each
            JAX primitive that it meets, for debugging.
        return_mode: `"proto"` returns an `onnx.ModelProto`, `"ir"` returns an
            `onnx_ir.Model`, and `"file"` writes the model to `output_path`.
        output_path: Path of the file for `return_mode="file"`.
        inputs_as_nchw: Indices of the inputs that the ONNX model accepts in the
            layout NCHW, while `fn` expects NHWC.
        outputs_as_nchw: Indices of the outputs that the ONNX model returns in the
            layout NCHW, while `fn` returns NHWC.
        input_names: Names of the graph inputs, in the order of `inputs`. By default,
            they are called `in_0`, `in_1`, and so on. For a pytree, the name is the
            first part of the names of its arrays.
        output_names: Names of the graph outputs, one per array or per returned
            element. By default, they are called `out_0`, `out_1`, and so on, or like
            the keys of a returned dictionary.
        export_mode: `"standard"` stores large weights in a second file next to
            `output_path`. `"web"` writes a single file for ONNX Runtime Web. This
            option only matters for `return_mode="file"`.
        normalization_mode: `"auto"` exports normalization layers in the form that
            jax2onnx prefers for its accuracy. `"prefer_native"` uses the operators
            `LayerNormalization`, `GroupNormalization` and `RMSNormalization` where
            possible, `"force_decomposed"` always uses basic operators.
        prng_mode: `"onnx"` exports `jax.random` with the random operators of ONNX,
            which ignore the key. `"threefry"` produces the same random bits as JAX
            for the same key. From version 1.0, `"threefry"` is the default.
        state: Weights to export as named graph inputs with a saved default, one
            `StateInput` for each array.
        allow_unused_state: Leave out arrays in `state` that the exported model
            does not use, instead of raising an error.

    Returns:
        The model, or for `return_mode="file"` the path of the file.

    Raises:
        TypeError: If an argument is unknown or has the wrong type.
        ValueError: If an argument has an invalid value, or if `output_path` is
            missing for `return_mode="file"`.
        UnfaithfulExportError: If the model would behave differently from `fn`. The
            message explains the difference and lists the ways to proceed.

    Example:
        ```python
        import jax.numpy as jnp

        from jax2onnx import to_onnx


        def linear(x, w, b):
            return jnp.dot(x, w) + b


        to_onnx(
            linear,
            inputs=[("B", 32), (32, 10), (10,)],
            return_mode="file",
            output_path="linear.onnx",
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
            stacklevel=3,  # past the decorator of this function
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
        data_input_count=len(arguments),
        reserved_names=reserved_state_names,
        allow_unused=allow_unused_state,
    )
    export_fn: Callable[..., Any] = fn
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
        announcements() as changes,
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
            assemble=arguments.assemble,
        )
        postprocess_ir_model(result)
    model_inputs = {value.name for value in result.graph.inputs}
    for change, new_input in changes.items():
        if new_input not in model_inputs:
            # The level skips the decorator of this function.
            warnings.warn(change.value, FutureWarning, stacklevel=3)

    protected: set[ir.Value] = set()
    if state_inputs is not None:
        # State remains abstract through general optimization and naming.
        protected = state_inputs.attach_defaults(
            result, result.graph.inputs[len(normalized_inputs) : len(export_inputs)]
        )
    orient_four_bit_weights(result.graph, protected)
    number_nodes(result)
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
    Keep a function or a class as a named, reusable function in the ONNX model.

    Args:
        target: The function or class. Omit it to pass options, as in
            `@onnx_function(unique=True)`.
        unique: Let modules with equal weights share one definition.
        namespace: First part of the ONNX domain. The default is `"custom"`.
        name: Name of the ONNX function. The default is the name in Python.
        type: The same as `name`. If both are given, `type` is used.

    Raises:
        ValueError: If the target is decorated again with another name or namespace.

    Returns:
        The decorated function or class.

    Example:
        ```python
        import jax.numpy as jnp
        from flax import nnx

        from jax2onnx import onnx_function


        @onnx_function
        def sine_product(x, y):
            return jnp.sin(x) * y


        @onnx_function
        class MLPBlock(nnx.Module):
            def __init__(self, features, *, rngs):
                self.dense = nnx.Linear(features, features, rngs=rngs)

            def __call__(self, x):
                return nnx.relu(self.dense(x))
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
    Compare an exported model in ONNX Runtime with the JAX function.

    The function compares the shapes and values of all outputs, and warns if a dtype
    is different. By default, ONNX Runtime runs on the CPU without graph optimizations.
    If `fn` changes the state of a Flax module, the exported model starts with the
    present state, too, and the new state is also compared. `fn` keeps its old state.
    ONNX Runtime Web always starts with the state that is stored in the model.

    Args:
        fn: The JAX function or module.
        onnx_model_path: Path of the exported model.
        inputs: Input arrays, in the layout that `fn` expects. For a list of shapes,
            random `float32` values are used.
        input_params: Keyword arguments for `fn`. If the ONNX model has inputs with
            the same names, it receives the values, too.
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        inputs_as_nchw: The same value as in the call of `to_onnx`.
        outputs_as_nchw: The same value as in the call of `to_onnx`.
        runtime: Where the model runs: `"cpu"` for ONNX Runtime in this process,
            `"node"` for ONNX Runtime Web in Node.js, or `"chromium"`, `"firefox"` or
            `"webkit"` for ONNX Runtime Web in this browser. ONNX Runtime Web needs
            Node.js and the npm package `onnxruntime-web` in the working directory
            or above it. A browser also needs the package `playwright`.
        optimize: Let ONNX Runtime optimize the graph, as it does by default in an
            application.

    Returns:
        `(matches, message)`. The message describes the first difference.

    Example:
        ```python
        import jax.numpy as jnp

        from jax2onnx import allclose, to_onnx


        def model(x):
            return jnp.sin(x)


        path = to_onnx(
            model,
            inputs=[("B", 10)],
            return_mode="file",
            output_path="model.onnx",
        )
        matches, message = allclose(model, path, inputs=[(5, 10)])
        assert matches, message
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
        without_state(session_inputs(session), len(values)),
        values,
        parameters,
        _leaf_layout_indices(arguments, inputs_as_nchw) or (),
    )
    args, kwargs = jax_arguments(values, parameters)
    with preserve_precision_globals():
        try:
            expected, arrays = call_with_state(
                fn, arguments.assemble(args), kwargs, jax_outputs
            )
        except Exception as exc:
            return False, f"Failed to evaluate JAX function: {exc}"
    names = [name for name in feeds if name not in parameters]
    state = ModelState(session, arrays, dict(zip(names, args)))
    new_state = [entry.name for entry in session.get_outputs()][len(expected) :]
    if unknown := state.unknown(new_state):
        return False, (
            f"The exported model has state that the JAX function does not change: "
            f"{', '.join(unknown)}. Compare it with the function that was exported."
        )
    # ONNX Runtime Web cannot replace the state that is stored in the model.
    feeds.update(state.inputs(replaces_defaults=runtime == "cpu"))
    try:
        outputs = run_model(onnx_model_path, session, feeds, runtime, optimize=optimize)
    except (ModelRunError, WebRuntimeError) as error:
        return False, str(error)
    expected += state.outputs(new_state)
    problem = compare_outputs(
        expected,
        outputs,
        rtol=rtol,
        atol=atol,
        outputs_as_nchw=outputs_as_nchw or (),
        warn_about_types=True,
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
    Compare a model in ONNX Runtime Web with ONNX Runtime on the CPU.

    The function does not run JAX. To compare ONNX Runtime Web with JAX, use
    `allclose(..., runtime="node")`.

    Args:
        onnx_model_path: Path of a model that was exported with
            `return_mode="file"` and `export_mode="web"`.
        inputs: Input arrays, in the layout that the JAX function expects. For a
            list of shapes, random `float32` values are used.
        input_params: Values for graph inputs that were created from
            `input_params` during the export.
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        inputs_as_nchw: The same value as in the call of `to_onnx`.
        node_command: Command that starts Node.js.
        runner: `"node"` runs the model in Node.js, and `"chromium"`, `"firefox"` or
            `"webkit"` in this browser. The default is the value of the environment
            variable `JAX2ONNX_ONNXRUNTIME_WEB_RUNNER`, or `"node"` if it is not
            set. `"chrome"` and `"browser"` are other names of `"chromium"`.
        npm_directory: Folder with the npm packages `onnxruntime-web` and, for a
            browser, `playwright`. The default is the working directory.

    Returns:
        `(matches, message)`. The message describes the largest difference or the
        error.

    Example:
        ```python
        import numpy as np

        from jax2onnx import allclose_onnxruntime_web

        matches, message = allclose_onnxruntime_web(
            "model.onnx", inputs=[np.zeros((2, 10), dtype=np.float32)]
        )
        assert matches, message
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
