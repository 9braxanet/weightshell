"""Compatibility alias: the built-in runner was pure NumPy before the JAX port.  `NumpyRunner`
is the JAX runner; `--runner numpy` still selects it."""
from .jax_runner import SUPPORTED, JaxRunner

NumpyRunner = JaxRunner

__all__ = ["NumpyRunner", "JaxRunner", "SUPPORTED"]
