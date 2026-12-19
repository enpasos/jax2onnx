# jax2onnx/converter/ir_constants.py

from __future__ import annotations
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, Optional, cast
import numpy as np
from numpy.typing import ArrayLike, NDArray


class ConstantFolder:
    def __init__(self) -> None:
        # JAX literals can be unhashable. Keep each object alive alongside its
        # value so Python cannot reuse its id across inlined JAXPRs.
        self._known: Dict[int, tuple[object, NDArray[np.generic]]] = {}
        self._producer: Dict[int, tuple[Any, int]] = {}
        self._handlers: Dict[str, Callable[..., Any]] = {}

    def register_const(self, var: object, value: ArrayLike) -> NDArray[np.generic]:
        arr = cast(NDArray[np.generic], np.asarray(value))
        self._known[id(var)] = (var, arr)
        return arr

    def install_producers(self, jaxpr: Any) -> None:
        self._producer.clear()
        for eqn in jaxpr.eqns:
            for output_index, out in enumerate(eqn.outvars):
                self._producer[id(out)] = (eqn, output_index)

    @contextmanager
    def producer_scope(self, jaxpr: Any) -> Iterator[None]:
        previous_producers = dict(self._producer)
        self.install_producers(jaxpr)
        try:
            yield
        finally:
            self._producer.clear()
            self._producer.update(previous_producers)

    def register_handler(
        self, primitive_name: str, handler: Callable[..., Any]
    ) -> None:
        self._handlers[str(primitive_name)] = handler

    def try_evaluate(self, var: Any) -> Optional[NDArray[np.generic]]:
        vid = id(var)
        cached = self._known.get(vid)
        if cached is not None and cached[0] is var:
            return cached[1]

        literal = getattr(var, "val", None)
        if literal is not None:
            return self.register_const(var, literal)

        producer = self._producer.get(vid)
        if producer is None:
            return None
        eqn, output_index = producer

        handler = self._handlers.get(eqn.primitive.name)
        if handler is None:
            return None

        inputs: list[NDArray[np.generic]] = []
        for invar in eqn.invars:
            val = self.try_evaluate(invar)
            if val is None:
                return None
            inputs.append(val)

        try:
            out = handler(*inputs, **eqn.params)
        except Exception:
            return None

        output_count = len(eqn.outvars)
        if output_count == 1:
            outputs = (out,)
        elif isinstance(out, (tuple, list)):
            outputs = tuple(out)
            if len(outputs) != output_count:
                return None
        else:
            return None

        values = [
            self.register_const(outvar, raw_output)
            for outvar, raw_output in zip(eqn.outvars, outputs)
        ]
        return values[output_index]
