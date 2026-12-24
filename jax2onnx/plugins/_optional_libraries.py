# jax2onnx/plugins/_optional_libraries.py

"""Libraries that a model can use, but that an export does not need."""

from __future__ import annotations

import functools
import importlib.util
import logging
from importlib.metadata import PackageNotFoundError, version
from typing import Final

logger: Final[logging.Logger] = logging.getLogger(__name__)

# Package name and the module that has to import. The plugins for a library are
# in the folder of the same name.
OPTIONAL_LIBRARIES: Final[dict[str, str]] = {
    "dm_pix": "dm_pix",
    "equinox": "equinox",
    "flax": "flax.nnx",
}
_REPAIR: Final[dict[str, str]] = {
    "flax": (
        " Flax up to 0.12.12 does not work with JAX 0.12.2. To repair the "
        "environment, run:\n"
        '    pip install --upgrade jax2onnx "jax<0.12.2"'
    ),
}


@functools.cache
def is_usable(package: str) -> bool:
    """Return False for an optional library that is missing or does not import.

    A missing library is normal. One that is installed but fails to import is
    reported once, because models that use it cannot be exported.
    """
    module = OPTIONAL_LIBRARIES.get(package)
    if module is None:
        return True
    if importlib.util.find_spec(package) is None:
        return False
    try:
        importlib.import_module(module)
    except Exception as exc:
        logger.warning(
            "jax2onnx cannot import %s with the installed %s and %s: %s\n"
            "Models that use %s cannot be exported.%s",
            module,
            _installed_version("jax"),
            _installed_version(package),
            exc,
            package,
            _REPAIR.get(package, ""),
        )
        return False
    return True


def _installed_version(package: str) -> str:
    try:
        return f"{package} {version(package)}"
    except PackageNotFoundError:
        return f"{package} (unknown version)"
