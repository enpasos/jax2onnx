# tests/extra_tests/helpers/issue52_scatter_payload_fixture.py

from __future__ import annotations

import importlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys
from types import ModuleType
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
)
from collections.abc import Mapping
from enum import Enum

import jax
import jax.extend.core as jax_core_ext

from jax2onnx._compat import jax as jax_compat
import jax.numpy as jnp
import numpy as np
import onnx
from jax import core
from onnx import AttributeProto
import onnx_ir as ir

from jax2onnx import to_onnx
from jax2onnx.converter.typing_support import AxisOverrideInfo, AxisOverrideMap

DATA_DIR = Path(__file__).resolve().parents[1] / "payloads"
PAYLOAD_PATH = DATA_DIR / "issue52_feedforward_payload.npz"


@dataclass
class ArrayLoader:
    arrays: Dict[str, np.ndarray]

    def get(self, ref: str) -> np.ndarray:
        return np.asarray(self.arrays[ref])


def _import_module(module_name: str) -> ModuleType:
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError:
        if module_name == "jaxlib._jax":
            for candidate in ("jaxlib.xla_extension", "jaxlib._xla"):
                try:
                    return importlib.import_module(candidate)
                except ModuleNotFoundError:
                    continue
        raise


def _deserialize_aval(desc: Dict[str, Any]) -> core.AbstractValue:
    if desc["type"] == "ShapedArray":
        dtype = None if desc["dtype"] is None else np.dtype(desc["dtype"])
        return core.ShapedArray(
            tuple(desc["shape"]), dtype, desc.get("weak_type", False)
        )
    if desc["type"] == "AbstractToken":
        return jax_compat.AbstractToken()
    raise TypeError(f"Unsupported aval description: {desc}")


def _deserialize_var(
    desc: Dict[str, Any], var_map: Dict[str, jax_core_ext.Var]
) -> jax_core_ext.Var:
    name = desc["name"]
    if name in var_map:
        return var_map[name]
    aval_desc = desc.get("aval")
    if not isinstance(aval_desc, dict):
        raise TypeError(f"Unexpected aval descriptor for {name!r}: {aval_desc!r}")
    aval = _deserialize_aval(aval_desc)
    try:
        var = jax_core_ext.Var(aval)
    except TypeError:
        var = jax_core_ext.Var(name, aval)
    var_map[name] = var
    return var


def _deserialize_literal(desc: Dict[str, Any], loader: ArrayLoader) -> _LiteralType:
    aval = _deserialize_aval(desc["aval"])
    value_desc = desc["value"]
    if value_desc["kind"] == "array":
        val = loader.get(value_desc["ref"])
    else:
        val = value_desc["value"]
    return _LiteralType(val, aval)


def _deserialize_value(desc: Any, loader: ArrayLoader) -> Any:
    if isinstance(desc, dict) and "__type__" in desc:
        kind = desc["__type__"]
        if kind == "ClosedJaxpr":
            return _deserialize_closed_jaxpr(desc, loader)
        if kind == "Jaxpr":
            return _deserialize_jaxpr(desc, loader)
        if kind == "array":
            return loader.get(desc["ref"])
        if kind == "list":
            return [_deserialize_value(v, loader) for v in desc["items"]]
        if kind == "tuple":
            return tuple(_deserialize_value(v, loader) for v in desc["items"])
        if kind == "namedtuple":
            cls = getattr(_import_module(desc["module"]), desc["name"])
            values = [_deserialize_value(v, loader) for v in desc["fields"]]
            try:
                return cls(*values)
            except TypeError:
                field_names = getattr(cls, "_fields", None)
                if field_names is not None:
                    mapping = dict(zip(field_names, values))
                    return cls(**mapping)
                raise
        if kind == "enum":
            module = _import_module(desc["module"])
            enum_cls = getattr(module, desc["name"], None)
            if enum_cls is None:
                enum_cls = _ENUM_FALLBACKS.get((desc["module"], desc["name"]))
                if enum_cls is None:
                    raise AttributeError(
                        f"Enum {desc['name']} not available in {desc['module']}"
                    )
            return enum_cls[desc["member"]]
        if kind == "dtype":
            return np.dtype(desc["value"])
        raise TypeError(f"Unsupported descriptor: {desc}")
    if isinstance(desc, dict):
        return {k: _deserialize_value(v, loader) for k, v in desc.items()}
    return desc


def _deserialize_atom(
    desc: Dict[str, Any], loader: ArrayLoader, var_map: Dict[str, jax_core_ext.Var]
) -> core.Atom:
    kind = desc["kind"]
    if kind == "var":
        name = desc["name"]
        if name not in var_map:
            raise KeyError(f"Variable '{name}' referenced before definition")
        return var_map[name]
    if kind == "literal":
        return _deserialize_literal(desc, loader)
    raise TypeError(f"Unsupported atom kind: {kind}")


def _deserialize_eqn(
    desc: Dict[str, Any], loader: ArrayLoader, var_map: Dict[str, jax_core_ext.Var]
) -> core.JaxprEqn:
    primitive = _primitive_registry()[desc["primitive"]]
    invars = [_deserialize_atom(atom, loader, var_map) for atom in desc["invars"]]
    outvars = [_deserialize_var(var, var_map) for var in desc["outvars"]]
    params = _sanitize_params(_deserialize_value(desc["params"], loader))
    if primitive.name == "scan":
        # Nested scans are evaluated by JAX itself, which reads the params off the
        # equation rather than going through the bind wrapper, so translate here.
        params = _scan_params_for_running_jax(params, len(invars))
    else:
        params = _indexing_params_for_running_jax(primitive.name, params)
    eqn = jax_compat.new_jaxpr_eqn(
        invars,
        outvars,
        primitive,
        params,
        effects=(),
    )
    return eqn


def _deserialize_jaxpr(desc: Dict[str, Any], loader: ArrayLoader) -> jax_core_ext.Jaxpr:
    var_map: Dict[str, jax_core_ext.Var] = {}
    constvars = [_deserialize_var(var, var_map) for var in desc["constvars"]]
    invars = [_deserialize_var(var, var_map) for var in desc["invars"]]
    outvars = [_deserialize_var(var, var_map) for var in desc["outvars"]]
    eqns = [_deserialize_eqn(eqn, loader, var_map) for eqn in desc["eqns"]]
    return jax_core_ext.Jaxpr(constvars, invars, outvars, eqns)


def _deserialize_closed_jaxpr(
    desc: Dict[str, Any], loader: ArrayLoader
) -> jax_core_ext.ClosedJaxpr:
    jaxpr = _deserialize_jaxpr(desc["jaxpr"], loader)
    consts = [_deserialize_value(c, loader) for c in desc["consts"]]
    return jax_core_ext.ClosedJaxpr(jaxpr, consts)


_PrimitiveType = getattr(jax_core_ext, "Primitive")
_LiteralType = getattr(jax_core_ext, "Literal")
_FALLBACK_IMPLS: Dict[str, Callable[..., Any]] = {
    "square": lambda x: jnp.square(x),
}


class _ArrayCopySemantics(Enum):
    REUSE_INPUT = "REUSE_INPUT"
    DONATE_INPUT = "DONATE_INPUT"
    UNKNOWN = "UNKNOWN"


_ENUM_FALLBACKS: Dict[tuple[str, str], type[Enum]] = {
    ("jaxlib._jax", "ArrayCopySemantics"): _ArrayCopySemantics,
    ("jaxlib.xla_extension", "ArrayCopySemantics"): _ArrayCopySemantics,
}


def _scan_params_for_running_jax(
    params: Dict[str, Any], num_invars: int
) -> Dict[str, Any]:
    """Translate the payload's legacy ``scan`` params to the running JAX's shape.

    The recorded payload stores ``num_consts``/``num_carry``, which JAX 0.11
    replaced with the ``ft_in``/``ft_out`` flat-tree descriptors. The generic
    kwarg-stripping fallback below cannot synthesise those, so build them here.
    """

    if "num_consts" not in params:
        return params
    try:
        from jax._src.flattree import FTTuple, nones
    except ImportError:  # pragma: no cover - JAX < 0.11 keeps the integer params
        return params

    num_consts = int(params["num_consts"])
    num_carry = int(params["num_carry"])
    num_xs = num_invars - num_consts - num_carry
    inner = params["jaxpr"]
    inner_jaxpr = getattr(inner, "jaxpr", inner)
    num_ys = len(inner_jaxpr.outvars) - num_carry
    if num_xs < 0 or num_ys < 0:
        return params

    translated = dict(params)
    translated.pop("num_consts", None)
    translated.pop("num_carry", None)
    translated["ft_in"] = FTTuple(nones(num_consts), nones(num_carry), nones(num_xs))
    translated["ft_out"] = FTTuple(nones(num_carry), nones(num_ys))
    return translated


@lru_cache(maxsize=1)
def _unset_indexing_params_of_running_jax() -> Dict[str, frozenset[str]]:
    """Params that the running JAX leaves at ``None`` on indexing equations."""

    def probe(x: jax.Array) -> tuple[jax.Array, ...]:
        index = jnp.asarray([0])
        return (
            x[index],
            x.at[index].set(1.0),
            x.at[index].add(1.0),
            x.at[index].multiply(2.0),
            x.at[index].min(0.0),
            x.at[index].max(0.0),
        )

    closed = jax.make_jaxpr(probe)(jnp.zeros(2))
    return {
        eqn.primitive.name: frozenset(
            key for key, value in eqn.params.items() if value is None
        )
        for eqn in closed.jaxpr.eqns
        if eqn.primitive.name == "gather" or eqn.primitive.name.startswith("scatter")
    }


def _indexing_params_for_running_jax(
    primitive_name: str, params: Dict[str, Any]
) -> Dict[str, Any]:
    """Add params that the payload predates, such as JAX 0.12.1's ``out_sharding``.

    The bind wrapper below adds them for an equation it binds itself. An
    equation inside a scan body is evaluated by JAX, which needs them here.
    """

    if not isinstance(params, dict):
        return params
    missing = _unset_indexing_params_of_running_jax().get(primitive_name, frozenset())
    missing = missing - params.keys()
    if not missing:
        return params
    return {**params, **dict.fromkeys(missing)}


def _wrap_primitive_bind(primitive: _PrimitiveType) -> None:
    if getattr(primitive, "_sharding_bind_wrapped", False):
        return
    orig_bind = primitive.bind

    def _compat_bind(*args, **params):
        current = params
        while True:
            try:
                return orig_bind(*args, **current)
            except TypeError as exc:
                message = str(exc)
                unexpected = re.search(
                    r"unexpected keyword argument '([^']+)'", message
                )
                if unexpected:
                    key = unexpected.group(1)
                    if key in current:
                        new_params = dict(current)
                        new_params.pop(key, None)
                        current = new_params
                        continue
                missing = re.search(
                    r"required keyword-only argument: '([^']+)'", message
                )
                if missing:
                    key = missing.group(1)
                    if key not in current:
                        new_params = dict(current)
                        new_params[key] = None
                        current = new_params
                        continue
                raise

    primitive.bind = _compat_bind  # type: ignore[assignment]
    primitive._sharding_bind_wrapped = True  # type: ignore[attr-defined]


@lru_cache(maxsize=1)
def _primitive_registry() -> Dict[str, _PrimitiveType]:
    def _collect(module: Any, registry: Dict[str, _PrimitiveType]) -> None:
        for attr in getattr(module, "__dict__", {}).values():
            if isinstance(attr, _PrimitiveType):
                _wrap_primitive_bind(attr)
                registry.setdefault(attr.name, attr)

    registry: Dict[str, _PrimitiveType] = {}
    primitives_mod = getattr(jax_core_ext, "primitives", None)
    if primitives_mod is not None:
        _collect(primitives_mod, registry)

    for module in list(sys.modules.values()):
        name = getattr(module, "__name__", "")
        if not name.startswith("jax"):
            continue
        _collect(module, registry)

    safe_modules = (
        "jax",
        "jax.core",
        "jax.lax",
        "jax.lax.control_flow",
        "jax.lax.parallel",
        "jax.lax.slicing",
        "jax.scipy",
        "jax.numpy",
        "jax.numpy.linalg",
        "jax.numpy.fft",
        "jax.nn",
        "jax.random",
    )
    for module_name in safe_modules:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        _collect(module, registry)

    for attr in core.__dict__.values():
        if isinstance(attr, _PrimitiveType):
            registry.setdefault(attr.name, attr)
    for name, impl in _FALLBACK_IMPLS.items():
        registry.setdefault(name, _build_fallback_primitive(name, impl))
    return registry


def _build_fallback_primitive(name: str, fn: Callable[..., Any]) -> _PrimitiveType:
    prim = _PrimitiveType(name)
    prim.def_impl(fn)
    _wrap_primitive_bind(prim)
    return prim


def _load_payload() -> Tuple[core.ClosedJaxpr, jax.Array, jax.Array, jax.Array]:
    with jax.enable_x64():
        data = np.load(PAYLOAD_PATH, allow_pickle=False)
        meta_json = data["meta"].tobytes().decode("utf-8")
        meta = json.loads(meta_json)
        arrays = {k: data[k] for k in data.files if k != "meta"}
        loader = ArrayLoader(arrays)

        closed = _deserialize_closed_jaxpr(meta["closed_jaxpr"], loader)
        prim0 = jnp.asarray(
            _deserialize_value(meta["prim0"], loader), dtype=jnp.float64
        )
        initial_time = jnp.array([meta["initial_time"]], dtype=jnp.float64)
        time_step = jnp.array([meta["time_step"]], dtype=jnp.float64)

        return closed, prim0, initial_time, time_step


def _feed_forward_fn(
    closed: core.ClosedJaxpr,
) -> Callable[[jax.Array, jax.Array, jax.Array], Any]:
    def ff(
        y_current: jax.Array,
        t_arr: jax.Array,
        dt_arr: jax.Array,
    ) -> Any:
        return core.eval_jaxpr(closed.jaxpr, closed.consts, y_current, t_arr, dt_arr)

    return ff


def _axis0_override(
    value: Any, *, op_type: Optional[str]
) -> Optional[AxisOverrideInfo]:
    meta = getattr(value, "meta", None)
    if meta is None:
        return None
    maybe = meta.get("loop_axis0_override")
    if isinstance(maybe, (int, np.integer)):
        return AxisOverrideInfo(extent=int(maybe), op_type=op_type)
    return None


def _collect_axis0_overrides(graph: Any, overrides: AxisOverrideMap) -> None:
    for node in graph.all_nodes():
        for out in getattr(node, "outputs", ()):
            producer = out.producer() if hasattr(out, "producer") else None
            op_type = getattr(producer, "op_type", None)
            override = _axis0_override(out, op_type=op_type)
            if isinstance(override, AxisOverrideInfo) and override.extent > 1:
                overrides.setdefault(out.name, override)
        attrs = getattr(node, "attributes", {})
        if not isinstance(attrs, dict):
            continue
        for attr in attrs.values():
            attr_type = getattr(attr, "type", None)
            if attr_type == "GRAPH":
                subgraph = attr.as_graph()
                if subgraph is not None:
                    _collect_axis0_overrides(subgraph, overrides)
            elif attr_type == "GRAPHS":
                for subgraph in attr.as_graphs():
                    _collect_axis0_overrides(subgraph, overrides)


def _restamp_onnx_axis0(
    graph: onnx.GraphProto,
    overrides: AxisOverrideMap,
) -> None:
    allowed_ops = {"Expand", "Mul", "Div", "Add", "Sub", "ScatterND"}

    def _apply(value_info: onnx.ValueInfoProto) -> None:
        info = overrides.get(value_info.name)
        if info is None or not info.allows_restamp(allowed_ops):
            return
        tensor_type = value_info.type.tensor_type
        if tensor_type is None or not tensor_type.shape.dim:
            return
        dim0 = tensor_type.shape.dim[0]
        if dim0.HasField("dim_value") and dim0.dim_value not in (
            0,
            info.extent,
            1,
        ):
            return
        dim0.ClearField("dim_param")
        dim0.dim_value = info.extent

    for collection in (graph.value_info, graph.output, graph.input):
        for value_info in collection:
            _apply(value_info)

    for node in graph.node:
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH:
                _restamp_onnx_axis0(attr.g, overrides)
            elif attr.type == AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    _restamp_onnx_axis0(subgraph, overrides)


def export_models(
    trace_axis0: bool = False,
) -> Tuple[Any, Any, Any, Any, Any]:
    with jax.enable_x64():
        closed, prim0, t_arr, dt_arr = _load_payload()
        ff = _feed_forward_fn(closed)
        inputs: List[Any] = [prim0, t_arr, dt_arr]
        ir_model = to_onnx(
            ff,
            inputs=inputs,
            model_name="feed_forward_step",
            return_mode="ir",
        )

        if trace_axis0:
            # The original sandbox prints a detailed trace; tests only care about the side
            # effects of restamping, so we skip verbose logging here.
            pass

        overrides: AxisOverrideMap = {}
        _collect_axis0_overrides(ir_model.graph, overrides)

        model_proto = ir.to_proto(ir_model)
        _restamp_onnx_axis0(model_proto.graph, overrides)
        return model_proto, ir_model, prim0, t_arr, dt_arr


__all__ = [
    "_feed_forward_fn",
    "_load_payload",
    "_primitive_registry",
    "export_models",
]


def _sanitize_params(params: Any) -> Any:
    if isinstance(params, Mapping):
        sanitized = dict(params.items())
    elif hasattr(params, "items"):
        sanitized = dict(params.items())
    else:
        return params
    # Payloads can contain control-flow params from older JAX releases.
    # JAX 0.10 removed these keywords from scan's abstract eval path.
    sanitized.pop("copy_semantics", None)
    sanitized.pop("linear", None)
    sanitized.pop("_split_transpose", None)
    return sanitized
