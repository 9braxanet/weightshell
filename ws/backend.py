"""The compute backend: JAX, with 64-bit arrays enabled at import time.

Every module imports `jnp` (and the helpers below) from here, so this is the only place
that imports jax.  64-bit mode is switched on before any array exists: patch deltas are
float64 for F32/F64 tensors and must round-trip bit for bit, and the statistics follow
NumPy's float64 conventions.

    jnp              jax.numpy — the array library used by every op
    to_host(x)       np.ndarray view/copy for I/O, hashing and rendering (the only places
                     NumPy is used)
    from_host(x)     jax array from a NumPy array / list / scalar
    key(seed)        PRNG key for a --seed (fresh entropy when seed is None)
    split(key, n)    independent sub-keys
    jit              jax.jit

Devices: JAX runs on the CPU here.  The experimental `jax-metal` plugin (extra `metal`)
would place arrays on the GPU, but it does not support 64-bit floats, so it is not
installed by default and not exercised by the tests.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402  (after the x64 flag on purpose)
from jax import Array  # noqa: E402

jit = jax.jit


def to_host(x: Any) -> np.ndarray:
    """A NumPy array of `x` (zero-copy when possible).  For I/O, hashing and display only."""
    return np.asarray(x)


def from_host(x: Any, dtype: Any = None) -> Array:
    """A jax array from host data."""
    return jnp.asarray(x, dtype=dtype)


def is_array(x: Any) -> bool:
    return isinstance(x, (jax.Array, np.ndarray))


def key(seed: int | None) -> Array:
    """PRNG key derived from an integer seed; `None` draws fresh entropy from the OS."""
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little")
    return jax.random.key(int(seed) & 0xFFFFFFFF)


def split(k: Array, n: int = 2) -> Array:
    return jax.random.split(k, n)


def x64_enabled() -> bool:
    return bool(jax.config.jax_enable_x64)


def describe() -> str:
    devs = jax.devices()
    return f"jax {jax.__version__} on {devs[0].platform} ({len(devs)} device{'s' if len(devs) != 1 else ''}), x64 {'on' if x64_enabled() else 'off'}"


__all__ = ["jax", "jnp", "Array", "jit", "to_host", "from_host", "is_array", "key", "split", "x64_enabled", "describe"]
