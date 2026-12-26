"""Structural engineering: new / resize / LoRA / loop metadata / config, as pure functions."""
from __future__ import annotations

import json
import math
from typing import Any

from ..backend import Array, jax, jit, jnp, key
from .write import OpError, fit_shape


def parse_shape(text: str) -> tuple[int, ...]:
    """`64x128`, `64,128`, `(64, 128)` → (64, 128)."""
    t = text.strip().strip("()[]")
    for sep in ("x", "X", "×"):
        t = t.replace(sep, ",")
    parts = [p for p in t.split(",") if p.strip()]
    try:
        return tuple(int(p) for p in parts)
    except ValueError as e:
        raise OpError(f"bad shape {text!r}: expected e.g. 64x128 or 64,128") from e


def new_tensor(shape: tuple[int, ...], init: str = "zeros", seed: int | None = 0, std: float | None = None) -> Array:
    if init == "zeros":
        return jnp.zeros(shape, dtype=jnp.float32)
    if init == "ones":
        return jnp.ones(shape, dtype=jnp.float32)
    if init == "normal":
        s = std if std is not None else (1.0 / math.sqrt(shape[-1]) if shape else 1.0)
        return jax.random.normal(key(seed), tuple(shape), dtype=jnp.float32) * jnp.float32(s)
    if init == "identity":
        if len(shape) != 2:
            raise OpError("identity init needs a 2-D shape")
        return jnp.eye(shape[0], shape[1], dtype=jnp.float32)
    raise OpError(f"unknown init {init!r}: zeros | ones | normal | identity")


def resize(a, shape: tuple[int, ...], pad: float = 0.0) -> Array:
    return fit_shape(a, shape, pad)


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------


def lora_init(shape: tuple[int, ...], rank: int, seed: int | None = 0) -> tuple[Array, Array]:
    """A: (rank, in) Kaiming-uniform-like, B: (out, rank) zeros — so attach is a no-op until trained."""
    if len(shape) != 2:
        raise OpError(f"lora attach needs a 2-D weight, got shape {shape}")
    out_, in_ = shape
    bound = 1.0 / math.sqrt(in_)
    a = jax.random.uniform(key(seed), (rank, in_), dtype=jnp.float32, minval=-bound, maxval=bound)
    b = jnp.zeros((out_, rank), dtype=jnp.float32)
    return a, b


@jit
def _lora_merge(w, a, b, scale):
    return (w.astype(jnp.float64) + scale * (b.astype(jnp.float64) @ a.astype(jnp.float64))).astype(jnp.float32)


def lora_merge(w, a, b, alpha: float | None = None) -> Array:
    rank = a.shape[0]
    scale = (alpha / rank) if alpha is not None else 1.0
    return _lora_merge(jnp.asarray(w), jnp.asarray(a), jnp.asarray(b), jnp.asarray(scale, dtype=jnp.float64))


def lora_names(name: str) -> tuple[str, str]:
    base = name[: -len(".weight")] if name.endswith(".weight") else name
    return base + ".lora_A.weight", base + ".lora_B.weight"


# ---------------------------------------------------------------------------
# metadata / config
# ---------------------------------------------------------------------------


def parse_layer_range(text: str, n_layers: int | None = None) -> tuple[int, int]:
    """`10:14` → (10, 14) half-open; `12` → (12, 13); `layers.10:14` accepted."""
    t = text.strip()
    if t.startswith("layers."):
        t = t[len("layers.") :]
    if ":" in t:
        a, b = t.split(":", 1)
        start = int(a) if a else 0
        end = int(b) if b else (n_layers if n_layers is not None else start + 1)
    else:
        start = int(t)
        end = start + 1
    if end <= start:
        raise OpError(f"empty layer range {text!r}")
    if n_layers is not None and (start < 0 or end > n_layers):
        raise OpError(f"layer range {text!r} outside layers.0–{n_layers - 1}")
    return start, end


def loop_spec(start: int, end: int, k: int) -> dict[str, int]:
    if k < 1:
        raise OpError("--k must be ≥ 1")
    return {"start": start, "end": end, "k": k}


def parse_config_value(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def config_set(config: dict, key_: str, value: Any) -> dict:
    """Return a new config dict with dotted `key_` set to `value`."""
    out = json.loads(json.dumps(config))
    node = out
    parts = key_.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
        if not isinstance(node, dict):
            raise OpError(f"config key {key_!r}: {p!r} is not an object")
    node[parts[-1]] = value
    return out


def config_get(config: dict, key_: str | None) -> Any:
    if not key_:
        return config
    node: Any = config
    for p in key_.split("."):
        if not isinstance(node, dict) or p not in node:
            raise OpError(f"config has no key {key_!r}; top-level keys: {', '.join(sorted(config)) or 'none'}")
        node = node[p]
    return node


# ---------------------------------------------------------------------------
# growth (Net2Net width, SOLAR depth) — array-level helpers
# ---------------------------------------------------------------------------


@jit
def _grow_width(gate, up, down, mapping):
    inter = up.shape[0]
    counts = jnp.bincount(mapping, length=inter).astype(jnp.float64)
    g2 = gate.astype(jnp.float32)[mapping] if gate is not None else None
    u2 = up.astype(jnp.float32)[mapping]
    d2 = down.astype(jnp.float64)[:, mapping] / counts[mapping][None, :]
    return g2, u2, d2.astype(jnp.float32)


def grow_width_mlp(gate, up, down, to: int, seed: int | None = 0) -> tuple[Array | None, Array, Array, Array]:
    """Net2Net widening of an MLP from `inter` to `to` units.

    New units duplicate randomly chosen existing units in gate/up (rows); the down
    projection columns of each duplicated unit and its copy are halved, so the function
    is preserved exactly (SwiGLU is elementwise in the unit, so duplicates compute the
    same activation).  Returns (gate', up', down', mapping) where mapping[j] is the
    source unit of new unit j; the choice of duplicated units is determined by `seed`.
    """
    inter = up.shape[0]
    if to <= inter:
        raise OpError(f"--to {to} must exceed the current width {inter}")
    extra = jax.random.randint(key(seed), (to - inter,), 0, inter)
    mapping = jnp.concatenate([jnp.arange(inter), extra])
    g2, u2, d2 = _grow_width(None if gate is None else jnp.asarray(gate), jnp.asarray(up), jnp.asarray(down), mapping)
    return g2, u2, d2, mapping
