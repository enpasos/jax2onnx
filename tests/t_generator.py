# tests/t_generator.py

import hashlib
import inspect
import logging
import os
import shutil
from contextlib import contextmanager
from typing import Any, Dict, List, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnx_ir as ir
from onnx import TensorProto

from logging_config import configure_logging
from jax2onnx import allclose, allclose_onnxruntime_web
from jax2onnx._deployment_report import deployment_readiness_report
from jax2onnx.plugins.plugin_system import (
    EXAMPLE_REGISTRY,
    PLUGIN_REGISTRY,
    _FactoryValue,
    _materialize,
    import_all_plugins as import_all_plugins,
)
from jax2onnx.plugins._complex_utils import _base_dtype_for_complex
from jax2onnx.plugins.jax.random._prng_mode import DEFAULT_PRNG_MODE
from jax2onnx.user_interface import to_onnx

try:
    from onnx import mapping as _onnx_mapping
except ImportError:  # pragma: no cover - defensive fallback for older/newer onnx
    _onnx_mapping = None


_FALLBACK_NP_TYPE_TO_TENSOR_TYPE = {
    np.dtype(np.bool_): TensorProto.BOOL,
    np.dtype(np.uint8): TensorProto.UINT8,
    np.dtype(np.uint16): TensorProto.UINT16,
    np.dtype(np.uint32): TensorProto.UINT32 if hasattr(TensorProto, "UINT32") else None,
    np.dtype(np.uint64): TensorProto.UINT64 if hasattr(TensorProto, "UINT64") else None,
    np.dtype(np.int8): TensorProto.INT8,
    np.dtype(np.int16): TensorProto.INT16,
    np.dtype(np.int32): TensorProto.INT32,
    np.dtype(np.int64): TensorProto.INT64,
    np.dtype(np.float16): TensorProto.FLOAT16,
    np.dtype(np.float32): TensorProto.FLOAT,
    np.dtype(np.float64): TensorProto.DOUBLE,
    np.dtype(np.complex64): TensorProto.COMPLEX64,
    np.dtype(np.complex128): TensorProto.COMPLEX128,
}
if hasattr(TensorProto, "BFLOAT16"):
    _FALLBACK_NP_TYPE_TO_TENSOR_TYPE[np.dtype(jnp.bfloat16)] = TensorProto.BFLOAT16


@contextmanager
def _temporary_x64(enabled: bool):
    with jax.enable_x64(enabled):
        yield


def _np_dtype_to_onnx_enum(dtype: np.dtype | type) -> int | None:
    """Map numpy dtype to ONNX TensorProto enum without relying on onnx.mapping."""

    np_dtype = np.dtype(dtype)
    if _onnx_mapping is not None and hasattr(_onnx_mapping, "NP_TYPE_TO_TENSOR_TYPE"):
        mapped = _onnx_mapping.NP_TYPE_TO_TENSOR_TYPE.get(np_dtype)
        if mapped is not None:
            return mapped

    mapped = _FALLBACK_NP_TYPE_TO_TENSOR_TYPE.get(np_dtype)
    if mapped is None and np_dtype.kind == "U":  # unicode strings map to string tensor
        return TensorProto.STRING
    if mapped is None and np_dtype.kind == "S":
        return TensorProto.STRING
    if mapped is None and np_dtype.kind == "O":
        return None
    return mapped


# Define base directories.
TESTS_DIR = os.path.dirname(__file__)

# Configure logger for this module
logger = logging.getLogger("jax2onnx.tests.t_generator")
# Basic logging configuration if not set elsewhere
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


def _env_flag(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in {"1", "true", "yes", "on"}


def _generated_export_mode() -> str:
    configured = os.getenv("JAX2ONNX_EXPORT_MODE", "").strip().lower()
    if configured:
        return configured
    if _env_flag("JAX2ONNX_VALIDATE_ONNXRUNTIME_WEB"):
        return "web"
    return "standard"


def _cast_output_types_need_fix(model: onnx.ModelProto) -> bool:
    """Detect Cast/CastLike value_info dtype mismatches.

    Returns True when any value_info disagrees with the expected dtype.
    """
    int64_outputs: set[str] = set()
    int32_outputs: set[str] = set()

    def _record(outputs, dtype_idx):
        if dtype_idx == TensorProto.INT64:
            int64_outputs.update(outputs)
        elif dtype_idx == TensorProto.INT32:
            int32_outputs.update(outputs)

    initializer_dtypes = {init.name: init.data_type for init in model.graph.initializer}
    value_info_dtypes = {
        vi.name: vi.type.tensor_type.elem_type
        for vi in list(model.graph.value_info) + list(model.graph.input)
        if vi.type and vi.type.WhichOneof("value") == "tensor_type"
    }

    for node in model.graph.node:
        if node.op_type == "Cast":
            to_attr = next((attr for attr in node.attribute if attr.name == "to"), None)
            if to_attr is not None:
                _record(node.output, to_attr.i)
        elif node.op_type == "CastLike" and len(node.input) >= 2:
            exemplar = node.input[1]
            dtype_idx = initializer_dtypes.get(exemplar) or value_info_dtypes.get(
                exemplar
            )
            if dtype_idx is not None:
                _record(node.output, dtype_idx)

    if not int64_outputs and not int32_outputs:
        return False

    needs_fix = False
    for vi in model.graph.value_info:
        type_proto = vi.type
        if not type_proto or type_proto.WhichOneof("value") != "tensor_type":
            continue
        tensor_type = type_proto.tensor_type
        if vi.name in int64_outputs and tensor_type.elem_type != TensorProto.INT64:
            needs_fix = True
        elif vi.name in int32_outputs and tensor_type.elem_type != TensorProto.INT32:
            needs_fix = True

    return needs_fix


# --- Cleaning and Setup ---
def clean_generated_dir(directory: str):
    if os.path.exists(directory):
        shutil.rmtree(directory)
    os.makedirs(directory, exist_ok=True)
    init_path = os.path.join(directory, "__init__.py")
    with open(init_path, "w"):
        pass


def clean_generated_test_dirs():
    clean_generated_dir(os.path.join(TESTS_DIR, "primitives"))
    clean_generated_dir(os.path.join(TESTS_DIR, "examples"))


# --- Metadata Loading ---
def extract_from_metadata(mds) -> list[dict[str, Any]]:
    metadata_list = []

    for entry in mds:
        testcases = entry.get("testcases", [])
        for testcase in testcases:
            testcase["context"] = entry.get("context", "default")
            testcase["component"] = entry.get("component", "default")
            testcase["jax_doc"] = entry.get("jax_doc", "")
            testcase["onnx"] = entry.get("onnx", "")
            testcase["source"] = entry.get("source", "")
            testcase["since"] = entry.get("since", "")
            testcase["description"] = entry.get("description", "")
            testcase["children"] = entry.get("children", [])
            metadata_list.append(testcase)
    return metadata_list


def load_metadata_from_plugins() -> list[dict[str, Any]]:
    import_all_plugins()

    items2 = [
        {**plugin.metadata, "jaxpr_primitive": name}
        for name, plugin in PLUGIN_REGISTRY.items()
        if hasattr(plugin, "metadata")
    ]
    example_items2 = [dict(md) for md in EXAMPLE_REGISTRY.values()]
    return items2 + example_items2


def load_plugin_metadata() -> list[dict[str, Any]]:
    md = load_metadata_from_plugins()
    return extract_from_metadata(md)


# --- Test Param Generation ---
def _prepare_f64_input_variant(params: dict[str, Any]) -> None:
    """Prepare the existing polymorphic input fixture without changing its model.

    Only a uniformly FP32 floating fixture requests widening. Explicit half,
    mixed-width and weak values retain their source semantics. The resulting
    fixture is shared by export, source evaluation and numerical validation.
    """
    values = params.get("input_values")
    dtypes = params.get("input_dtypes")
    declared_dtypes = [np.dtype(dtype) for dtype in dtypes] if dtypes else []
    if values is not None:
        declared_dtypes.extend(
            np.dtype(value.dtype)
            for value in values
            if hasattr(value, "dtype") and not getattr(value, "weak_type", False)
        )
    floating_dtypes = {
        dtype
        for dtype in declared_dtypes
        if dtype.kind == "f" or dtype.name == "bfloat16"
    }
    if floating_dtypes and floating_dtypes != {np.dtype(np.float32)}:
        return

    if dtypes is not None:
        params["input_dtypes"] = [
            np.float64 if np.dtype(dtype) == np.dtype(np.float32) else dtype
            for dtype in dtypes
        ]
    elif values is None and params.get("input_shapes") is not None:
        params["input_dtypes"] = [np.float64] * len(params["input_shapes"])

    if values is not None:
        params["input_values"] = [
            (
                np.asarray(value, dtype=np.float64)
                if (
                    hasattr(value, "dtype")
                    and not getattr(value, "weak_type", False)
                    and np.dtype(value.dtype) == np.dtype(np.float32)
                )
                else value
            )
            for value in values
        ]


def generate_test_params(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Generates test parameters for a given metadata entry.
    This involves:
    1. Creating dynamic and concrete shape variants if "B" (batch dim) is present.
    2. For each of those, creating float32 (default) and float64 variants.
    """
    has_callable = entry.get("callable") is not None
    has_factory = entry.get("callable_factory") is not None

    # Accept either a ready function or a factory that builds it.
    if not has_callable and not has_factory:
        logger.debug(
            f"Skipping entry, no callable/callable_factory: {entry.get('testcase', 'Unknown')}"
        )
        return []

    entry = dict(entry)

    callable_factory = entry.pop("callable_factory", None)
    if callable_factory is not None:
        raise AssertionError(
            "Plugin metadata must expose callables via construct_and_call; "
            "'callable_factory' entries are no longer supported."
        )

    callable_obj = entry.get("callable")

    factory_callable = None
    if callable_obj is not None and getattr(
        callable_obj, "__jax2onnx_factory__", False
    ):
        factory_callable = entry["callable"]

    if factory_callable is not None:
        entry["_callable_factory_ref"] = factory_callable
        entry["callable"] = factory_callable.with_dtype(jnp.float32)

    # ---- Sanity check for the new optional field ---------------------------------
    entry_input_dtypes = entry.get("input_dtypes")
    entry_input_shapes = entry.get("input_shapes", [])
    if (
        entry_input_dtypes is not None
        and entry_input_shapes is not None
        and len(entry_input_dtypes) != len(entry_input_shapes)
    ):
        raise ValueError(
            f"[metadata] In testcase '{entry.get('testcase')}' the "
            "`input_dtypes` list must have the same length as `input_shapes`."
        )

    # Part 1: Handle dynamic vs. concrete shapes
    # entry_input_shapes is typically List[Tuple[Union[str, int], ...]]
    # e.g., entry_input_shapes = [("B", 28, 28, 3)]
    entry_input_shapes = entry.get("input_shapes", [])

    intermediate_params_list: List[Dict[str, Any]] = []

    has_dynamic_dim = False
    if isinstance(entry_input_shapes, (list, tuple)):
        for (
            shape_spec
        ) in entry_input_shapes:  # shape_spec is a tuple like ("B", 28, 28, 3)
            if isinstance(shape_spec, (list, tuple)) and "B" in shape_spec:
                has_dynamic_dim = True
                break

    run_only_dynamic = entry.get("run_only_dynamic", False)

    if has_dynamic_dim:
        # Create dynamic variant
        dynamic_param_set = entry.copy()
        dynamic_param_set["testcase"] += "_dynamic"
        # input_shapes for dynamic remains as is (e.g., [("B", 28, 28, 3)])
        intermediate_params_list.append(dynamic_param_set)

        # 👉  Skip the concrete branch when the testcase opts‑in
        if not run_only_dynamic:
            concrete_param_set = entry.copy()
            # The testcase name for the concrete version usually doesn't get a special suffix
            # if the dynamic one is already explicitly named.

            # Convert input_shapes for concrete version
            concrete_input_s = []
            for (
                shape_spec
            ) in entry_input_shapes:  # e.g., shape_spec is ("B", 28, 28, 3)
                if isinstance(shape_spec, (list, tuple)):
                    concrete_input_s.append(
                        tuple(3 if dim == "B" else dim for dim in shape_spec)
                    )
                else:
                    # This case should ideally not happen with well-formed metadata
                    concrete_input_s.append(shape_spec)
            concrete_param_set["input_shapes"] = concrete_input_s

            # Convert expected_output_shapes if they exist for concrete version
            if "expected_output_shapes" in entry:
                concrete_output_s = []
                entry_expected_output_shapes = entry.get("expected_output_shapes", [])
                for shape_spec in entry_expected_output_shapes:
                    if isinstance(shape_spec, (list, tuple)):
                        concrete_output_s.append(
                            tuple(3 if dim == "B" else dim for dim in shape_spec)
                        )
                    else:
                        concrete_output_s.append(shape_spec)
                concrete_param_set["expected_output_shapes"] = concrete_output_s
            intermediate_params_list.append(concrete_param_set)
    else:
        # No dynamic "B" dimension, just use the entry as is (it's effectively concrete)
        intermediate_params_list.append(entry.copy())

    # Part 2: For each base parameter set from Part 1, create float32 and float64 variants
    final_params_list: List[Dict[str, Any]] = []
    for base_param_set in intermediate_params_list:
        testcase_name = str(base_param_set.get("testcase", ""))
        explicit_f64_name = testcase_name.endswith("_f64")
        run_only_f64_variant = (
            base_param_set.get("run_only_f64_variant", False) or explicit_f64_name
        )
        run_only_f32_variant = base_param_set.get("run_only_f32_variant", False)
        disable_float64_test_from_meta = base_param_set.get(
            "disable_float64_test", False
        )  # Existing flag

        factory_ref = base_param_set.get("_callable_factory_ref")

        if run_only_f64_variant:
            # Only generate the float64 enabled variant, using the original testcase name
            p_f64_only = base_param_set.copy()
            p_f64_only["_jax_x64_test_setting"] = True
            # testcase name remains p_f64_only["testcase"] (no suffix)

            if factory_ref is not None:
                p_f64_only["callable"] = factory_ref.with_dtype(jnp.float64)
                p_f64_only.pop("_callable_factory_ref", None)

            _prepare_f64_input_variant(p_f64_only)
            final_params_list.append(p_f64_only)
        else:
            # Default behavior: generate f32 variant (base name)
            p_f32 = base_param_set.copy()
            p_f32["_jax_x64_test_setting"] = False
            # testcase name remains base_param_set["testcase"]

            if factory_ref is not None:
                p_f32["callable"] = factory_ref.with_dtype(jnp.float32)
                p_f32.pop("_callable_factory_ref", None)

            if not run_only_f64_variant:
                final_params_list.append(p_f32)

            # And f64 variant if applicable (and not disabled)
            if (
                not disable_float64_test_from_meta and not run_only_f32_variant
            ):  # Check existing flag and suppress if f32-only
                p_f64 = base_param_set.copy()
                p_f64["testcase"] += "_f64"  # Add suffix
                p_f64["_jax_x64_test_setting"] = True

                if factory_ref is not None:
                    p_f64["callable"] = factory_ref.with_dtype(jnp.float64)
                    p_f64.pop("_callable_factory_ref", None)

                _prepare_f64_input_variant(p_f64)
                final_params_list.append(p_f64)

    for params in final_params_list:
        expected_dtypes = params.get("expected_output_dtypes")
        if expected_dtypes is not None and any(
            isinstance(dtype, _FactoryValue) for dtype in expected_dtypes
        ):
            # Only an authored marker requests variant-dependent expectations.
            # Fixed source dtypes retain both their type and metadata identity.
            requested_dtype = (
                jnp.float64 if params["_jax_x64_test_setting"] else jnp.float32
            )
            params["expected_output_dtypes"] = _materialize(
                expected_dtypes, requested_dtype
            )

    return final_params_list


# --- Organizing Tests ---
def organize_tests_by_context_and_component_from_params(
    params: list[dict[str, Any]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouping: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for param in params:
        context = param.get("context", "default")
        component_name = param.get("component", "default").replace(".", "_")
        grouping.setdefault((context, component_name), []).append(param)
    return grouping


_GLOBAL_PLUGIN_GROUPING = None


def get_plugin_grouping(reset=False) -> dict[tuple[str, str], list[dict[str, Any]]]:
    global _GLOBAL_PLUGIN_GROUPING
    if reset:
        _GLOBAL_PLUGIN_GROUPING = None
    if _GLOBAL_PLUGIN_GROUPING is None:
        plugin_params = []
        for md in load_plugin_metadata():
            plugin_params.extend(generate_test_params(md))
        _GLOBAL_PLUGIN_GROUPING = organize_tests_by_context_and_component_from_params(
            plugin_params
        )
    return _GLOBAL_PLUGIN_GROUPING


def to_onnx_options_for_test_param(tp: dict[str, Any]) -> dict[str, Any]:
    """Options that a generated test passes to ``to_onnx`` for ``tp``.

    ``scripts/emit_expect_graph.py`` exports through the same options, so the
    snippet it prints describes the graph that the generated test checks.
    """
    return dict(
        input_params=tp.get("input_params", {}),
        model_name=tp["testcase"],
        opset=tp.get("opset_version", 23),
        inputs_as_nchw=tp.get("inputs_as_nchw"),
        outputs_as_nchw=tp.get("outputs_as_nchw"),
        input_names=tp.get("input_names"),
        output_names=tp.get("output_names"),
        export_mode=_generated_export_mode(),
        normalization_mode=tp.get("normalization_mode", "auto"),
        prng_mode=tp.get("prng_mode", DEFAULT_PRNG_MODE),
    )


def input_specs_for_test_param(tp: dict[str, Any], callable_obj: Any) -> List[Any]:
    """Input specs that a generated test passes to ``to_onnx`` for ``tp``."""
    use_x64 = tp.get("_jax_x64_test_setting", False)
    input_values_from_testcase = tp.get("input_values")
    input_shapes_from_testcase = tp.get("input_shapes")
    input_dtypes_from_testcase = tp.get("input_dtypes")
    processed_input_specs_for_to_onnx: List[Any]

    def _input_spec(value: Any, shape: tuple[Any, ...] | None = None):
        if type(value) in (bool, int, float, complex):
            source = jax.eval_shape(lambda x: x, value)
        else:
            source = jax.ShapeDtypeStruct(
                np.shape(value),
                np.asarray(value).dtype,
                weak_type=bool(getattr(value, "weak_type", False)),
            )
        return jax.ShapeDtypeStruct(
            source.shape if shape is None else shape,
            source.dtype,
            weak_type=source.weak_type,
        )

    processed_input_specs_for_to_onnx = []
    if input_shapes_from_testcase is not None:
        processed_input_specs_for_to_onnx = []
        if input_dtypes_from_testcase:
            if len(input_dtypes_from_testcase) != len(input_shapes_from_testcase):
                raise ValueError(
                    f"Testcase '{tp['testcase']}': `input_dtypes` length must match `input_shapes`."
                )
            for shape_spec, dt in zip(
                input_shapes_from_testcase, input_dtypes_from_testcase
            ):
                current_shape_tuple = (
                    tuple(shape_spec)
                    if isinstance(shape_spec, (list, tuple))
                    else (shape_spec,)
                )
                processed_input_specs_for_to_onnx.append(
                    jax.ShapeDtypeStruct(current_shape_tuple, dt)
                )
            logger.info(
                f"Test '{tp['testcase']}': Using ShapeDtypeStructs from `input_shapes` + `input_dtypes`: {processed_input_specs_for_to_onnx}."
            )
        else:
            for index, shape_spec in enumerate(input_shapes_from_testcase):
                current_shape_tuple = (
                    tuple(shape_spec)
                    if isinstance(shape_spec, (list, tuple))
                    else (shape_spec,)
                )
                if input_values_from_testcase is not None:
                    processed_input_specs_for_to_onnx.append(
                        _input_spec(
                            input_values_from_testcase[index], current_shape_tuple
                        )
                    )
                else:
                    processed_input_specs_for_to_onnx.append(
                        jax.ShapeDtypeStruct(current_shape_tuple, jnp.float32)
                    )
            logger.info(
                f"Test '{tp['testcase']}': Using explicit input_shapes from testcase (no dtype list supplied): {processed_input_specs_for_to_onnx}."
            )
    elif input_values_from_testcase is not None:
        shapes_from_values = [_input_spec(val) for val in input_values_from_testcase]
        processed_input_specs_for_to_onnx = shapes_from_values
        logger.info(
            f"Test '{tp['testcase']}': Using ShapeDtypeStructs for to_onnx from input_values: {processed_input_specs_for_to_onnx}. "
            f"jax_x64={use_x64}."
        )
    else:
        sig = inspect.signature(callable_obj)
        if not sig.parameters:
            processed_input_specs_for_to_onnx = []
            logger.info(
                f"Test '{tp['testcase']}': Callable takes no arguments. Using empty input_specs for to_onnx."
            )
        else:
            raise ValueError(
                f"Testcase '{tp['testcase']}' must provide 'input_shapes' or 'input_values'."
            )
    return processed_input_specs_for_to_onnx


def make_test_function(tp: dict[str, Any]):
    """Create a test function from test parameters."""
    test_case_name_safe = tp["testcase"].replace(".", "_").replace(" ", "_")
    func_name = f"test_{test_case_name_safe}"

    def run_test(self=None):  # Pytest will inject 'self' if it's a method of a class
        configure_logging()
        # --- move this UP, before any jax/jnp use ---
        use_x64 = tp.get("_jax_x64_test_setting", False)
        callable_obj = tp["callable"]
        if hasattr(callable_obj, "instantiate"):
            callable_obj = callable_obj.instantiate()

        input_values_from_testcase = tp.get("input_values")
        input_shapes_from_testcase = tp.get("input_shapes")
        input_dtypes_from_testcase = tp.get("input_dtypes")
        expected_output_dtypes_from_testcase = tp.get("expected_output_dtypes")

        seed_material = "|".join(
            [
                tp.get("context", ""),
                tp.get("component", ""),
                tp["testcase"],
                str(int(use_x64)),
            ]
        ).encode("utf-8")
        testcase_seed = int(hashlib.sha256(seed_material).hexdigest()[:16], 16)
        testcase_rng = np.random.default_rng(testcase_seed)

        # Shared helper for generating numeric inputs from shapes/dtypes
        def _rand(shape, dtype):
            """
            Return a NumPy array/random scalar of the requested shape and dtype,
            always as an np.ndarray (so .astype is available).
            """
            size = shape if shape else ()
            if np.issubdtype(dtype, np.floating):
                raw = testcase_rng.standard_normal(size=size) * 0.25
            elif np.issubdtype(dtype, np.integer):
                raw = testcase_rng.integers(0, 5, size=size if shape else ())
            elif dtype == np.bool_ or dtype == np.dtype(bool):
                raw = testcase_rng.random(size=size) > 0.5
            else:
                raw = testcase_rng.standard_normal(size=size)
            arr = np.array(raw)
            return arr.astype(dtype)

        processed_input_specs_for_to_onnx = input_specs_for_test_param(tp, callable_obj)

        input_params_from_testcase = tp.get("input_params", {})
        testcase_name = tp["testcase"]
        expected_num_funcs = tp.get("expected_number_of_function_instances")
        expected_output_shapes_from_testcase = tp.get("expected_output_shapes")
        onnx_input_names_from_testcase = tp.get("input_names")
        tp.get("output_names")
        inputs_as_nchw = tp.get("inputs_as_nchw")
        outputs_as_nchw = tp.get("outputs_as_nchw")
        export_mode = _generated_export_mode()
        normalization_mode = tp.get("normalization_mode", "auto")

        def _validate_onnxruntime_web_if_enabled(
            xs_for_num_check: Sequence[Any],
            *,
            rtol: float,
            atol: float,
        ) -> None:
            if not _env_flag("JAX2ONNX_VALIDATE_ONNXRUNTIME_WEB"):
                return
            web_runner = os.getenv("JAX2ONNX_ONNXRUNTIME_WEB_RUNNER", "node").strip()
            logger.info(
                "Running onnxruntime-web/%s check for '%s'...",
                web_runner,
                testcase_name,
            )
            passed_web, web_msg = allclose_onnxruntime_web(
                model_path,
                list(xs_for_num_check),
                input_params_from_testcase,
                rtol=rtol,
                atol=atol,
                inputs_as_nchw=inputs_as_nchw,
            )
            assert (
                passed_web
            ), f"onnxruntime-web/{web_runner} check failed for {testcase_name}: {web_msg}"
            logger.info(
                "onnxruntime-web/%s check passed for %s.",
                web_runner,
                testcase_name,
            )

        def _runtime_array(value: Any) -> np.ndarray:
            return np.asarray(value)

        context_path = tp.get("context", "default.unknown").split(".")
        tp.get("opset_version", 23)
        model_folder_path = os.path.join("onnx", *context_path)
        os.makedirs(model_folder_path, exist_ok=True)
        model_path = os.path.join(model_folder_path, f"{test_case_name_safe}.onnx")

        logger.info(
            f"Converting '{testcase_name}' to ONNX with input shapes: {processed_input_specs_for_to_onnx}, "
            f"jax_x64: {use_x64}, "
            f"inputs_as_nchw: {inputs_as_nchw}, outputs_as_nchw: {outputs_as_nchw}, "
            f"export_mode: {export_mode}, normalization_mode: {normalization_mode}"
        )
        try:
            to_onnx_kwargs = dict(
                fn=callable_obj,
                inputs=processed_input_specs_for_to_onnx,
                return_mode="file",
                output_path=model_path,
                **to_onnx_options_for_test_param(tp),
            )
            written_model_path = to_onnx(**to_onnx_kwargs)
            if written_model_path != model_path:
                logger.warning(
                    "to_onnx returned a different path than requested output_path. "
                    f"Using '{written_model_path}' instead of '{model_path}'."
                )
                model_path = written_model_path
            onnx_model = onnx.load_model(model_path)
            # Also checks the declared types and shapes against the operators.
            onnx.checker.check_model(onnx_model, full_check=True)
            if _cast_output_types_need_fix(onnx_model):
                raise AssertionError(
                    f"to_onnx returned an ONNX model for '{testcase_name}' with "
                    "Cast/CastLike value_info dtype mismatches. Conversion must "
                    "emit a fully-typed graph."
                )
            if input_params_from_testcase:
                existing_inputs = {vi.name for vi in onnx_model.graph.input}
                for pname, pval in input_params_from_testcase.items():
                    if pname in existing_inputs:
                        continue
                    arr = np.asarray(pval)
                    elem_type = _np_dtype_to_onnx_enum(arr.dtype)
                    if elem_type is None:
                        continue
                    shape = list(arr.shape)
                    vi = onnx.helper.make_tensor_value_info(pname, elem_type, shape)
                    onnx_model.graph.input.extend([vi])
        except Exception as e:
            logger.error(
                f"Failed during to_onnx conversion for '{testcase_name}' with jax_x64={use_x64}: {e}",
                exc_info=True,
            )
            raise

        post_check = tp.get("post_check_onnx_graph")
        if post_check:
            assert post_check(
                onnx_model
            ), f"Post-conversion graph check failed for '{testcase_name}'."

        logger.info(f"Model saved to: {model_path}")

        # --- ONNX checker, shape inference, and deployment report (if requested) ---
        if tp.get("check_deployment_readiness_report", False):
            report = deployment_readiness_report(onnx_model)
            if not report.checker.ok:
                raise AssertionError(
                    f"Deployment readiness checker failed for '{testcase_name}': "
                    f"{report.checker.message}"
                )
            if not report.shape_inference.ok:
                raise AssertionError(
                    f"Deployment readiness shape inference failed for "
                    f"'{testcase_name}': {report.shape_inference.message}"
                )
            logger.info(
                "Deployment readiness report for '%s': %d inputs, %d outputs, "
                "%d operator kinds, %d warnings.",
                testcase_name,
                len(report.inputs),
                len(report.outputs),
                len(report.operators),
                len(report.warnings),
            )

        if tp.get("check_onnx_load", False):
            onnx_model = onnx.load_model(model_path)
            if _cast_output_types_need_fix(onnx_model):
                raise AssertionError(
                    f"Reloaded ONNX model for '{testcase_name}' still has "
                    "Cast/CastLike value_info dtype mismatches. Conversion must "
                    "emit a stable graph."
                )
            onnx.checker.check_model(onnx_model)

        if tp.get("check_onnx_shape_inference", False):
            try:
                onnx_model = onnx.shape_inference.infer_shapes(onnx_model)
            except Exception as e:
                raise AssertionError(
                    f"ONNX shape inference failed for '{testcase_name}': {e}"
                ) from e
            if _cast_output_types_need_fix(onnx_model):
                raise AssertionError(
                    f"Shape-inferred ONNX model for '{testcase_name}' has "
                    "Cast/CastLike value_info dtype mismatches."
                )

        source_output_specs: list[Any] | None = None

        def observe_source_outputs(*args, **kwargs):
            nonlocal source_output_specs
            result = callable_obj(*args, **kwargs)
            source_output_specs = [
                (
                    jax.eval_shape(lambda x: x, value)
                    if type(value) in (bool, int, float, complex)
                    else jax.ShapeDtypeStruct(value.shape, value.dtype)
                )
                for value in jax.tree.leaves(result)
            ]
            return result

        # Optional per-test override: skip numeric validation entirely
        if tp.get("skip_numeric_validation", False):
            logger.warning(
                f"Skipping numeric validation for '{testcase_name}' (per-test flag)."
            )
        elif input_values_from_testcase:
            initializers = {init.name for init in onnx_model.graph.initializer}
            runnable_graph_input_names = [
                inp.name
                for inp in onnx_model.graph.input
                if inp.name not in initializers
            ]
            if len(input_values_from_testcase) != len(runnable_graph_input_names):
                logger.warning(
                    f"Skipping numerical validation for '{testcase_name}' due to input count mismatch."
                )
            else:
                logger.info(
                    f"Running numerical check for '{testcase_name}' (jax_x64={use_x64})..."
                )
                rtol, atol = _get_rtol_atol(tp, use_x64)

                xs_for_num_check = list(input_values_from_testcase)

                passed, msg = allclose(
                    observe_source_outputs,
                    model_path,
                    xs_for_num_check,
                    input_params_from_testcase,
                    rtol=rtol,
                    atol=atol,
                    inputs_as_nchw=inputs_as_nchw,
                    outputs_as_nchw=outputs_as_nchw,
                )
                assert passed, f"Numerical check failed for {testcase_name}: {msg}"
                logger.info(f"Numerical check passed for {testcase_name}.")
                _validate_onnxruntime_web_if_enabled(
                    xs_for_num_check,
                    rtol=rtol,
                    atol=atol,
                )

        # ------------------------------------------------------------------
        # ✅  NUMERICAL CHECK – fall-back to default float32 dtypes
        # ------------------------------------------------------------------
        #
        # If a testcase gives `input_shapes` but forgets an explicit
        # `input_dtypes`, we still want to run the end-to-end numeric
        # comparison.  Assume `jnp.float32` for every tensor unless the
        # testcase overrode it.
        #
        # NOTE: This branch now also covers zero-arg callables and cases where
        # `input_shapes_from_testcase == []`. In that situation we still run
        # numeric validation with an empty input list to exercise ORT.
        elif (input_shapes_from_testcase is not None) or (
            len(inspect.signature(callable_obj).parameters) == 0
        ):
            # Build a dtype list: honour explicit list if present.
            # Shape-only FP64 variants already declare their prepared dtypes.
            #
            # NOTE: This branch now also covers zero-arg callables and cases where
            # `input_shapes_from_testcase == []`. In that situation we still run
            # numeric validation with an empty input list to exercise ORT.
            shapes_for_num_check = input_shapes_from_testcase or []

            if input_dtypes_from_testcase is None:
                input_dtypes_from_testcase = [jnp.float32] * len(shapes_for_num_check)

            symbol_map: dict[str, int] = {}
            concrete_shapes: list[tuple[int, ...]] = []
            for shape_tuple in shapes_for_num_check:
                concrete_shape = tuple(
                    symbol_map.setdefault(dim, 2) if isinstance(dim, str) else dim
                    for dim in shape_tuple
                )
                concrete_shapes.append(concrete_shape)

            xs_for_num_check = [
                _rand(shp, dt)
                for shp, dt in zip(concrete_shapes, input_dtypes_from_testcase)
            ]  # ← may legitimately be [] for zero-arg callables

            # tolerances for this branch as well
            rtol, atol = _get_rtol_atol(tp, use_x64)

            if not shapes_for_num_check:
                logger.info(
                    f"Running numerical check for '{testcase_name}' with zero inputs "
                    f"(callable takes no arguments)."
                )

            passed_numerical, validation_message = allclose(
                observe_source_outputs,
                model_path,
                xs_for_num_check,
                input_params_from_testcase,
                rtol=rtol,
                atol=atol,
                inputs_as_nchw=inputs_as_nchw,
                outputs_as_nchw=outputs_as_nchw,
            )
            assert (
                passed_numerical
            ), f"Numerical check failed for {testcase_name}: {validation_message}"
            logger.info(f"Numerical check passed for {testcase_name}.")
            _validate_onnxruntime_web_if_enabled(
                xs_for_num_check,
                rtol=rtol,
                atol=atol,
            )

        # ------------------------------------------------------------------
        # If we reach here, it means numeric validation was skipped or not applicable.
        # We can add more conditions or logging if needed.
        # ------------------------------------------------------------------

        post_check_runtime = tp.get("post_check_onnx_runtime")
        if post_check_runtime is not None:
            if not callable(post_check_runtime):
                raise TypeError(
                    f"Test '{testcase_name}': post_check_onnx_runtime must be callable."
                )

            runtime_input_sets = tp.get("runtime_input_values")
            if runtime_input_sets is None:
                if input_values_from_testcase is None:
                    raise AssertionError(
                        f"Test '{testcase_name}': post_check_onnx_runtime requires "
                        "`runtime_input_values` or `input_values`."
                    )
                runtime_input_sets = [input_values_from_testcase]

            for runtime_case_index, runtime_inputs_raw in enumerate(runtime_input_sets):
                runtime_inputs = [_runtime_array(v) for v in runtime_inputs_raw]
                runtime_outputs = _run_onnx_model_for_shape_check(
                    onnx_model,
                    runtime_inputs,
                    onnx_input_names_from_testcase,
                )
                contract_result = post_check_runtime(
                    onnx_model=onnx_model,
                    inputs=runtime_inputs,
                    outputs=runtime_outputs,
                    testcase=tp,
                )
                assert contract_result is not False, (
                    f"Runtime ONNX contract check failed for '{testcase_name}' "
                    f"(runtime_input_values[{runtime_case_index}])."
                )
            logger.info(f"Runtime ONNX contract checks passed for '{testcase_name}'.")

        # --- Function Count Check ---
        if expected_num_funcs is not None:
            num_found_funcs = len(list(onnx_model.functions))
            assert (
                num_found_funcs == expected_num_funcs
            ), f"Test '{testcase_name}': Expected {expected_num_funcs} ONNX functions, found {num_found_funcs}."
            logger.info(f"Found expected {num_found_funcs} ONNX functions.")

        # Compare numerically validated outputs with their actual source dtypes,
        # independently of the explicit metadata expectations checked below.
        jax_eval_inputs_sds = [
            jax.ShapeDtypeStruct(
                tuple(2 if isinstance(dim, str) else dim for dim in spec.shape),
                spec.dtype,
                weak_type=spec.weak_type,
            )
            for spec in processed_input_specs_for_to_onnx
        ]

        def eval_target_jax_func(*args):
            return callable_obj(*args, **input_params_from_testcase)

        # Reuse the existing native reference, including eager-only functions.
        # Existing export-only cases retain their authored graph/type checks;
        # they do not acquire a native reference by attempting abstract tracing.
        if not tp.get("skip_numeric_validation", False):
            assert (
                source_output_specs is not None
            ), f"Test '{testcase_name}': Native reference was not executed."
        if source_output_specs is not None:
            assert len(source_output_specs) == len(
                onnx_model.graph.output
            ), f"Test '{testcase_name}': Source/ONNX output count mismatch."
            for index, (source, output) in enumerate(
                zip(source_output_specs, onnx_model.graph.output)
            ):
                source_dtype = _np_dtype_to_onnx_enum(source.dtype)
                assert (
                    source_dtype is not None
                ), f"Test '{testcase_name}', output {index}: Unsupported source dtype {source.dtype}."
                if np.issubdtype(source.dtype, np.complexfloating):
                    source_dtype = int(
                        _base_dtype_for_complex(ir.DataType(source_dtype))
                    )
                    dimensions = output.type.tensor_type.shape.dim
                    assert len(dimensions) == len(source.shape) + 1
                    assert dimensions[-1].dim_value == 2
                assert output.type.tensor_type.elem_type == source_dtype, (
                    f"Test '{testcase_name}', output '{output.name}' (index {index}): "
                    f"ONNX dtype differs from source dtype {source.dtype}."
                )

        # --- Expected Output Dtypes Validation ---
        if expected_output_dtypes_from_testcase:
            logger.info(
                f"== Validating expected output dtypes for '{testcase_name}' =="
            )
            if len(onnx_model.graph.output) != len(
                expected_output_dtypes_from_testcase
            ):
                raise AssertionError(
                    f"Test '{testcase_name}': Output count mismatch for dtype validation. "
                    f"Expected {len(expected_output_dtypes_from_testcase)} output dtypes, "
                    f"ONNX model has {len(onnx_model.graph.output)} outputs."
                )

            for i, expected_dtype_np in enumerate(expected_output_dtypes_from_testcase):
                onnx_output_vi = onnx_model.graph.output[i]
                actual_onnx_dtype_enum = onnx_output_vi.type.tensor_type.elem_type

                # Convert expected numpy dtype to ONNX enum for comparison
                # Ensure expected_dtype_np is a numpy.dtype object
                if not isinstance(expected_dtype_np, np.dtype):
                    try:
                        expected_dtype_np = np.dtype(expected_dtype_np)
                    except TypeError:
                        raise TypeError(
                            f"Test '{testcase_name}', output {i}: Expected dtype {expected_dtype_np} is not a valid numpy dtype."
                        )

                expected_onnx_dtype_enum = _np_dtype_to_onnx_enum(expected_dtype_np)

                if expected_onnx_dtype_enum is None:
                    raise ValueError(
                        f"Test '{testcase_name}', output {i}: Could not map expected numpy dtype {expected_dtype_np} to ONNX dtype."
                    )

                assert actual_onnx_dtype_enum == expected_onnx_dtype_enum, (
                    f"Test '{testcase_name}', output '{onnx_output_vi.name}' (index {i}): "
                    f"Expected ONNX output dtype {onnx.TensorProto.DataType.Name(expected_onnx_dtype_enum)} (from expected_output_dtypes), "
                    f"but got ONNX dtype {onnx.TensorProto.DataType.Name(actual_onnx_dtype_enum)}."
                )
            logger.info(f"Expected output dtypes validated for '{testcase_name}'.")

        # --- Refined Shape Checking Logic ---
        if expected_output_shapes_from_testcase:
            logger.info(f"== Checking output shapes for '{testcase_name}' ==")

            onnx_graph_structural_shapes = []
            for output_node_info in onnx_model.graph.output:
                dims = []
                for d_proto in output_node_info.type.tensor_type.shape.dim:
                    if d_proto.HasField("dim_param") and d_proto.dim_param:
                        dims.append(d_proto.dim_param)
                    elif d_proto.HasField("dim_value"):
                        dims.append(d_proto.dim_value)
                    else:
                        dims.append(None)  # Represent unknown fixed dimension
                logger.info(
                    f"ONNX Graph Output: {output_node_info.name}  Defined Structural Shape: {tuple(dims)}"
                )
                onnx_graph_structural_shapes.append(tuple(dims))

            runtime_onnx_output_shapes = []
            expected_concrete_jax_shapes = []

            # Determine the effective expected output shapes for the ONNX graph structure
            effective_expected_output_shapes = list(
                expected_output_shapes_from_testcase
            )  # Default to original

            if use_x64:  # use_x64 is tp.get("_jax_x64_test_setting", False)
                x64_specific_expected_shapes = tp.get("x64_expected_output_shapes")
                if x64_specific_expected_shapes is not None:
                    logger.info(
                        f"Test '{testcase_name}': Using x64_expected_output_shapes: {x64_specific_expected_shapes} "
                        f"due to use_x64={use_x64}."
                    )
                    effective_expected_output_shapes = list(
                        x64_specific_expected_shapes
                    )
                elif tp.get(
                    "shape_dynamic_on_x64"
                ):  # Legacy or alternative flag, if you used it previously
                    logger.warning(
                        f"Test '{testcase_name}': Legacy flag 'shape_dynamic_on_x64' found. "
                        f"Adjusting expectation to dynamic for x64."
                    )
                    if effective_expected_output_shapes:  # Ensure not empty
                        effective_expected_output_shapes[0] = (
                            "JAX2ONNX_DYNAMIC_DIM_SENTINEL",
                        )

            if input_values_from_testcase:
                try:
                    # Use the same potentially float64 inputs for ONNX runtime
                    onnx_runtime_inputs = [
                        _runtime_array(v) for v in input_values_from_testcase
                    ]
                    onnx_outputs_numerical = _run_onnx_model_for_shape_check(
                        onnx_model,
                        onnx_runtime_inputs,
                        onnx_input_names_from_testcase,
                    )
                    runtime_onnx_output_shapes = [
                        tuple(out.shape) for out in onnx_outputs_numerical
                    ]
                    logger.info(
                        f"Shape Check ({testcase_name}): ONNX runtime actual output shapes: {runtime_onnx_output_shapes}"
                    )

                    # --- Code to get JAX-side concrete shapes for comparison ---
                    jax_concrete_inputs_for_exec = []
                    if (
                        input_values_from_testcase
                    ):  # If the testcase provides concrete input values
                        # Ensure these values are JAX arrays with dtypes reflecting use_x64
                        # jax_eval_inputs_sds was prepared earlier with correct dtypes for this.
                        if len(input_values_from_testcase) != len(jax_eval_inputs_sds):
                            raise ValueError(  # Should not happen if jax_eval_inputs_sds derived correctly
                                f"Internal inconsistency: input_values_from_testcase length ({len(input_values_from_testcase)}) "
                                f"does not match jax_eval_inputs_sds length ({len(jax_eval_inputs_sds)}) for {testcase_name}."
                            )
                        for idx, val_spec in enumerate(input_values_from_testcase):
                            # Use the dtype from jax_eval_inputs_sds, as it correctly considers use_x64
                            sds_for_dtype = jax_eval_inputs_sds[idx]
                            jax_concrete_inputs_for_exec.append(
                                jnp.asarray(val_spec, dtype=sds_for_dtype.dtype)
                            )
                    # If input_values_from_testcase is empty, but jax_eval_inputs_sds is not (e.g. from input_shapes):
                    elif (
                        jax_eval_inputs_sds
                    ):  # This case is for tests specified by shapes, not static arange with no args
                        for sds in jax_eval_inputs_sds:
                            # For shape-based tracing to get JAX output shapes, zeros are fine.
                            jax_concrete_inputs_for_exec.append(
                                jnp.zeros(sds.shape, dtype=sds.dtype)
                            )
                    # If both are empty (e.g. for static arange like `lambda: jnp.arange(5)`),
                    # jax_concrete_inputs_for_exec remains empty, which is correct.

                    # Temporarily enable x64 for this JAX execution if use_x64 is set for the test variant
                    with _temporary_x64(use_x64):
                        jax_fn_outputs_for_shape = eval_target_jax_func(
                            *jax_concrete_inputs_for_exec
                        )

                    if not isinstance(jax_fn_outputs_for_shape, (list, tuple)):
                        jax_fn_outputs_for_shape = [jax_fn_outputs_for_shape]
                    expected_concrete_jax_shapes = [
                        tuple(out.shape) for out in jax_fn_outputs_for_shape
                    ]
                    logger.info(
                        f"Shape Check ({testcase_name}): JAX callable expected concrete shapes: {expected_concrete_jax_shapes}"
                    )

                except Exception as e:
                    logger.error(
                        f"Shape Check ({testcase_name}): Error during runtime execution for shape comparison: {e}",
                        exc_info=True,
                    )

            # Now use 'effective_expected_output_shapes' in the structural shape assertion block
            if len(onnx_graph_structural_shapes) != len(
                effective_expected_output_shapes
            ):
                raise AssertionError(
                    f"[❌] '{testcase_name}': Output count mismatch for shape assertion. "
                    f"Testcase expects {len(effective_expected_output_shapes)} output shapes, "
                    f"ONNX graph defines {len(onnx_graph_structural_shapes)}."
                )

            final_assert_messages = []
            all_checks_passed = True

            for i, expected_shape_spec_adjusted in enumerate(
                effective_expected_output_shapes
            ):
                onnx_graph_shape = onnx_graph_structural_shapes[i]

                # Compare rank
                if len(expected_shape_spec_adjusted) != len(onnx_graph_shape):
                    all_checks_passed = False
                    # Use expected_shape_spec_from_testcase for original intent in log if different
                    original_expected_spec = (
                        expected_output_shapes_from_testcase[i]
                        if i < len(expected_output_shapes_from_testcase)
                        else "N/A"
                    )
                    final_assert_messages.append(
                        f"Output {i} for '{testcase_name}': Rank mismatch. "
                        f"Adjusted expectation for rank: {len(expected_shape_spec_adjusted)} (from {expected_shape_spec_adjusted}), "
                        f"Original testcase expectation: {original_expected_spec}. "
                        f"ONNX graph rank {len(onnx_graph_shape)} (from ONNX: {onnx_graph_shape})."
                    )
                    continue

                # Compare dimensions (symbolic or concrete)
                graph_dim_match = True
                for j, expected_dim_representation in enumerate(
                    expected_shape_spec_adjusted
                ):
                    onnx_graph_actual_dim = onnx_graph_shape[j]

                    if expected_dim_representation == "JAX2ONNX_DYNAMIC_DIM_SENTINEL":
                        if not isinstance(onnx_graph_actual_dim, (str, type(None))):
                            if isinstance(onnx_graph_actual_dim, int):
                                graph_dim_match = False
                                break
                        elif isinstance(onnx_graph_actual_dim, str) and (
                            onnx_graph_actual_dim == "JAX2ONNX_DYNAMIC_DIM_SENTINEL"
                            or onnx_graph_actual_dim.startswith("dynamic_")
                        ):
                            pass
                        elif onnx_graph_actual_dim is None:
                            pass
                        else:
                            graph_dim_match = False
                            break
                    elif isinstance(expected_dim_representation, str):
                        if onnx_graph_actual_dim == expected_dim_representation:
                            pass
                        elif onnx_graph_actual_dim is None:
                            pass
                        elif isinstance(
                            onnx_graph_actual_dim, str
                        ) and onnx_graph_actual_dim.startswith("dynamic_"):
                            pass
                        else:
                            graph_dim_match = False
                            break
                    elif isinstance(
                        expected_dim_representation, int
                    ):  # Concrete dim in testcase
                        if onnx_graph_actual_dim != expected_dim_representation:
                            graph_dim_match = False
                            break
                    # else: expected_dim_representation might be None, handle if necessary

                if not graph_dim_match:
                    all_checks_passed = False
                    original_expected_spec = (
                        expected_output_shapes_from_testcase[i]
                        if i < len(expected_output_shapes_from_testcase)
                        else "N/A"
                    )
                    final_assert_messages.append(
                        f"Output {i} for '{testcase_name}' (ONNX Graph Structure): Mismatch. "
                        f"Adjusted expectation: {expected_shape_spec_adjusted}, "
                        f"Original testcase expectation: {original_expected_spec}. "
                        f"Actual ONNX Graph: {onnx_graph_shape}."
                    )

                # Compare with runtime shapes if available
                if (
                    input_values_from_testcase
                ):  # implies runtime_onnx_output_shapes and expected_concrete_jax_shapes are populated
                    if i < len(runtime_onnx_output_shapes) and i < len(
                        expected_concrete_jax_shapes
                    ):
                        actual_runtime_shape = runtime_onnx_output_shapes[i]
                        authoritative_jax_runtime_shape = expected_concrete_jax_shapes[
                            i
                        ]
                        if actual_runtime_shape != authoritative_jax_runtime_shape:
                            all_checks_passed = False
                            final_assert_messages.append(
                                f"Output {i} for '{testcase_name}' (Runtime Shape): Mismatch. "
                                f"Expected (from JAX execution): {authoritative_jax_runtime_shape}, "
                                f"Actual ONNX runtime: {actual_runtime_shape}."
                            )
                    elif i < len(
                        expected_concrete_jax_shapes
                    ):  # JAX produced output, ONNX didn't (or fewer)
                        all_checks_passed = False
                        final_assert_messages.append(
                            f"Output {i} for '{testcase_name}' (Runtime): JAX expected shape {expected_concrete_jax_shapes[i]} but ONNX runtime output missing or produced fewer outputs."
                        )
                    # Could add a case for ONNX producing more outputs than JAX if necessary

            if not all_checks_passed:
                raise AssertionError(
                    f"[❌] Test '{testcase_name}': Output shape checks failed.\n"
                    + "\n".join(final_assert_messages)
                )
            logger.info(
                f"-> '{testcase_name}': Output shapes checks passed (graph structure and runtime)."
            )

    def test_func(self=None):
        with jax.enable_x64(bool(tp.get("_jax_x64_test_setting", False))):
            return run_test(self)

    test_func.__name__ = func_name
    setattr(test_func, "_testcase_params", tp)
    return test_func


# Helper function to run ONNX model for shape check
def _run_onnx_model_for_shape_check(
    model_proto: onnx.ModelProto,
    input_values_list: Sequence[np.ndarray],
    input_names_list_from_testcase: Sequence[str] | None = None,
) -> List[np.ndarray]:
    # Ensure onnxruntime is available
    try:
        import onnxruntime
    except ImportError:
        logger.error(
            "onnxruntime is not installed. Skipping ONNX model execution for shape check."
        )
        # Return empty list or raise error, depending on desired strictness
        return []

    sess_options = onnxruntime.SessionOptions()
    # Reduce nondeterminism: run single-threaded.
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    model_bytes = model_proto.SerializeToString()
    try:
        ort_session = onnxruntime.InferenceSession(
            model_bytes, sess_options, providers=providers
        )
    except Exception as e:
        logger.error(
            f"Failed to create ONNX InferenceSession for model '{model_proto.graph.name}': {e}"
        )
        raise

    # Determine input names for the ONNX model
    model_graph_input_names = [inp.name for inp in ort_session.get_inputs()]
    initializers = {init.name for init in model_proto.graph.initializer}
    # Runnable inputs are graph inputs that are not initializers
    runnable_model_input_names = [
        name for name in model_graph_input_names if name not in initializers
    ]

    # Use input names from testcase if provided, otherwise use inferred runnable names
    if input_names_list_from_testcase:
        current_input_names_for_onnx = list(input_names_list_from_testcase)
    else:
        current_input_names_for_onnx = runnable_model_input_names

    # Validate input counts
    if len(current_input_names_for_onnx) != len(input_values_list):
        error_msg_detail = (
            f"Mismatch in number of ONNX input names to use ({len(current_input_names_for_onnx)}: {current_input_names_for_onnx}) "
            f"and provided input_values ({len(input_values_list)}). Model expects {len(runnable_model_input_names)} runnable inputs: {runnable_model_input_names}."
        )
        logger.error(error_msg_detail)
        # If names weren't from testcase and count matches runnable_model_input_names, try to use those
        if (
            len(runnable_model_input_names) == len(input_values_list)
            and not input_names_list_from_testcase
        ):
            logger.warning(
                f"Using inferred runnable_model_input_names for ONNX session: {runnable_model_input_names}"
            )
            current_input_names_for_onnx = runnable_model_input_names
        else:
            raise ValueError(
                error_msg_detail
                + " Please define 'input_names' in testcase if order/names are ambiguous or if params are also graph inputs."
            )

    # Create input dictionary for ONNX runtime
    inputs_dict = {
        name: val for name, val in zip(current_input_names_for_onnx, input_values_list)
    }
    try:
        outputs = ort_session.run(None, inputs_dict)
    except Exception as e:
        logger.error(
            f"ONNX runtime error during model execution for '{model_proto.graph.name}': {e}"
        )
        # Log details of inputs provided to ONNX runtime for easier debugging
        inputs_summary = {k: (v.shape, str(v.dtype)) for k, v in inputs_dict.items()}
        logger.error(f"Inputs provided to ONNX runtime: {inputs_summary}")
        raise
    return outputs


# --- Test Class Registration ---
def generate_test_class(context: str, component: str, namespace: dict):
    # Component name might contain '.', replace for valid class name
    class_name_suffix = component.replace(".", "_")
    class_name = f"Test_{class_name_suffix}"

    # Retrieve test cases using the original context and component key
    # The component name used in get_plugin_grouping keys is already sanitized ('.' -> '_')
    testcases = get_plugin_grouping().get((context, component.replace(".", "_")), [])

    attrs = {}
    for tp in testcases:
        # Ensure test case names are unique and valid Python identifiers
        test_name_safe = (
            tp["testcase"].replace(".", "_").replace(" ", "_").replace("-", "_")
        )
        attrs[f"test_{test_name_safe}"] = make_test_function(tp)

    if attrs:
        # Create the test class and add it to the provided namespace (e.g., globals() of the test file)
        namespace[class_name] = type(class_name, (object,), attrs)
        logger.debug(
            f"Generated test class: {class_name} with {len(attrs)} test methods."
        )
    else:
        logger.debug(
            f"No test cases found for {context}.{component}, so class {class_name} was not generated."
        )


# --- Minimal Test File Generation ---
def create_minimal_test_file(directory: str, context: str, components: list[str]):
    folder_parts = context.split(".")  # e.g., "primitives.lax" -> ["primitives", "lax"]
    folder_name = folder_parts[0]  # "primitives"
    # Use the last part of the context for the sub_folder_name/file_name part
    sub_folder_or_file_name_part = (
        folder_parts[-1] if len(folder_parts) > 0 else folder_name
    )

    target_dir = os.path.join(directory, folder_name)  # e.g., tests/primitives
    os.makedirs(target_dir, exist_ok=True)

    # Ensure __init__.py exists in the target_dir (e.g., tests/primitives/__init__.py)
    init_path_target_dir = os.path.join(target_dir, "__init__.py")
    if not os.path.exists(init_path_target_dir):
        with open(init_path_target_dir, "w"):
            pass

    # Filename based on the last part of the context
    # e.g., tests/primitives/test_lax.py
    filename = os.path.join(target_dir, f"test_{sub_folder_or_file_name_part}.py")

    mode = "a" if os.path.exists(filename) else "w"
    if mode == "w":
        logger.info(f"Generating new test file: {filename}")
    else:
        logger.info(f"Appending to existing test file: {filename}")

    with open(filename, mode) as f:
        if mode == "w":  # Write header only for new files
            f.write("# Auto-generated by tests/t_generator.py\n")
            f.write("from tests.t_generator import generate_test_class\n\n")

        # For each component, generate the class registration call
        for component in components:  # component is like "conv", "add", etc.
            # The component name passed to generate_test_class should be the original one from metadata
            # (before sanitization for file/class naming if that was different)
            f.write(f"# Tests for {context}.{component}\n")
            f.write(
                f"generate_test_class(context={repr(context)}, component={repr(component)}, namespace=globals())\n\n"
            )


def create_minimal_test_files(
    grouping: dict[tuple[str, str], list[dict[str, Any]]], directory: str
):
    """Creates minimal test files, grouping components by context."""
    context_components: dict[str, list[str]] = {}
    for (context_key, component_key_sanitized), test_params_list in grouping.items():
        if not test_params_list:
            continue
        # Retrieve the original component name from the first test parameter set
        # This assumes 'component' in test_params_list[0] is the original, unsanitized name.
        original_component_name = test_params_list[0].get(
            "component", component_key_sanitized
        )

        context_components.setdefault(context_key, []).append(original_component_name)

    # Ensure unique components per context before writing files
    unique_context_components = {
        ctx: sorted(list(set(comps))) for ctx, comps in context_components.items()
    }

    for context_str, components_list in unique_context_components.items():
        create_minimal_test_file(directory, context_str, components_list)


# --- Main Generation ---
def generate_all_tests():
    """Cleans generated directories and creates all test files."""
    logger.info("Starting generation of all test files...")
    clean_generated_test_dirs()
    # Get plugin grouping (force reset to load fresh metadata and apply new generate_test_params logic)
    plugin_grouping_data = get_plugin_grouping(reset=True)
    create_minimal_test_files(plugin_grouping_data, TESTS_DIR)
    logger.info("Test file generation complete.")


def _get_rtol_atol(tp, use_x64):
    if use_x64:
        default_rtol, default_atol = 1e-7, 1e-7
        rtol = tp.get("rtol_f64", tp.get("rtol", default_rtol))
        atol = tp.get("atol_f64", tp.get("atol", default_atol))
    else:
        default_rtol, default_atol = 1e-5, 1e-5
        rtol = tp.get("rtol_f32", tp.get("rtol", default_rtol))
        atol = tp.get("atol_f32", tp.get("atol", default_atol))
    return rtol, atol


if __name__ == "__main__":
    # This allows the script to be run directly to regenerate tests.
    # Ensure JAX/ONNX and other dependencies are available in the environment.
    # It's good practice to also import and configure logging here if not done by an imported module.
    # For example:
    # logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(name)s - %(message)s')

    logger.info("Running t_generator.py script...")
    generate_all_tests()
