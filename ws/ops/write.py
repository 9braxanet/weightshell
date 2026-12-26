"""Write primitives as pure functions: arrays in, new arrays out (never in place).

Every function accepts jax or NumPy input and returns a jax array.  Shape and argument
validation happens eagerly (so the error messages are produced before any tracing); the
arithmetic is jitted and retraces once per tensor shape.  The command layer reads the
selected region, calls one of these, and stages the result.
"""
from __future__ import annotations

import math
from functools import partial
from typing import Any

import numpy as np

from ..backend import Array, jax, jit, jnp, key, split


class OpError(Exception):
    pass


def _f32(a) -> Array:
    return jnp.asarray(a, dtype=jnp.float32)


def _f64(a) -> Array:
    return jnp.asarray(a, dtype=jnp.float64)


# ---------------------------------------------------------------------------
# elementwise
# ---------------------------------------------------------------------------

_EXPR_NS: dict[str, Any] = {
    "np": np,
    "numpy": np,
    "jnp": jnp,
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "pi": math.pi,
    "e": math.e,
    "sqrt": jnp.sqrt,
    "exp": jnp.exp,
    "log": jnp.log,
    "tanh": jnp.tanh,
    "sign": jnp.sign,
    "clip": jnp.clip,
    "where": jnp.where,
    "mean": jnp.mean,
    "std": jnp.std,
}


def set_value(x, value: str | float) -> Array:
    """Constant, or an expression over `x` (e.g. `x * 2`, `np.clip(x, -1, 1)`).  `x` is a jax
    array inside the expression; `np.*` still works on it (NumPy converts) and `jnp` is in scope."""
    x = _f32(x)
    if isinstance(value, (int, float)):
        return jnp.full_like(x, float(value))
    try:
        return jnp.full_like(x, float(value))
    except ValueError:
        pass
    ns = dict(_EXPR_NS)
    ns["x"] = x
    try:
        out = eval(value, {"__builtins__": {}}, ns)  # noqa: S307 - operator-supplied expression
    except Exception as e:  # pragma: no cover - message path
        raise OpError(f"cannot evaluate {value!r}: {e}") from e
    out = jnp.asarray(out, dtype=jnp.float32)
    if out.shape != x.shape:
        try:
            out = jnp.broadcast_to(out, x.shape).astype(jnp.float32)
        except ValueError as exc:
            raise OpError(f"expression result has shape {tuple(out.shape)}, expected {tuple(x.shape)}") from exc
    return out


@jit
def _scale(x, k):
    return x.astype(jnp.float32) * k.astype(jnp.float32)


def scale(x, k: float) -> Array:
    return _scale(jnp.asarray(x), jnp.asarray(k))


@jit
def _add(x, v):
    return x.astype(jnp.float32) + v.astype(jnp.float32)


def add(x, value) -> Array:
    x = _f32(x)
    v = _f32(value)
    if v.ndim and v.shape != x.shape:
        try:
            v = jnp.broadcast_to(v, x.shape)
        except ValueError as e:
            raise OpError(f"cannot add shape {tuple(v.shape)} to shape {tuple(x.shape)}") from e
    return _add(x, v)


def zero(x) -> Array:
    return jnp.zeros_like(_f32(x))


@jit
def _noise(x, k, std):
    return x.astype(jnp.float32) + jax.random.normal(k, x.shape, dtype=jnp.float32) * std.astype(jnp.float32)


def noise(x, std: float, seed: int | None = None) -> Array:
    """Add N(0, std²) noise; the draw is determined by `seed` (fresh entropy when None)."""
    return _noise(jnp.asarray(x), key(seed), jnp.asarray(std))


@jit
def _clip(x, lo, hi):
    return jnp.clip(x.astype(jnp.float32), lo, hi)


def clip(x, lo: float, hi: float) -> Array:
    return _clip(jnp.asarray(x), jnp.asarray(lo), jnp.asarray(hi))


# ---------------------------------------------------------------------------
# directions and rank
# ---------------------------------------------------------------------------


def _unit(v) -> Array:
    v = _f64(v).ravel()
    n = float(jnp.linalg.norm(v))
    if n == 0:
        raise OpError("direction vector is all zeros")
    return v / n


def infer_axis(shape: tuple[int, ...], vlen: int, default: str | None = None) -> str:
    """Which axis of a (out, in) matrix a vector of length `vlen` lives on."""
    if len(shape) != 2:
        raise OpError(f"direction ops need a 2-D matrix, got shape {shape}")
    out_, in_ = shape
    if in_ == vlen and out_ != vlen:
        return "in"
    if out_ == vlen and in_ != vlen:
        return "out"
    if in_ == vlen and out_ == vlen:
        if default:
            return default
        raise OpError(f"matrix is square ({out_}×{in_}); say which axis the direction lives on with --axis in|out")
    raise OpError(f"direction has length {vlen} but the matrix is {out_}×{in_}; expected {in_} (input axis) or {out_} (output axis)")


@partial(jit, static_argnames=("axis",))
def _project_out_many(w64, units, axis):
    """Sequentially remove each unit row of `units` from W (in float64)."""
    out = w64
    for i in range(units.shape[0]):
        u = units[i]
        if axis == "in":
            out = out - jnp.outer(out @ u, u)
        else:
            out = out - jnp.outer(u, u @ out)
    return out.astype(jnp.float32)


def _check_direction(w64: Array, u: Array, axis: str) -> None:
    if axis == "in":
        if u.size != w64.shape[1]:
            raise OpError(f"direction length {u.size} ≠ input dim {w64.shape[1]}")
    elif axis == "out":
        if u.size != w64.shape[0]:
            raise OpError(f"direction length {u.size} ≠ output dim {w64.shape[0]}")
    else:
        raise OpError("axis must be 'in' or 'out'")


def project_out(w, v, axis: str) -> Array:
    """Remove unit direction v from W.

    axis="in":  W ← W − (W v) vᵀ   (W can no longer read v from its input)
    axis="out": W ← W − v (vᵀ W)   (W can no longer write v to its output)
    """
    w64 = _f64(w)
    if w64.ndim != 2:
        raise OpError(f"project-out needs a 2-D matrix, got shape {tuple(w64.shape)}")
    u = _unit(v)
    _check_direction(w64, u, axis)
    return _project_out_many(w64, u[None, :], axis)


@partial(jit, static_argnames=("axis",))
def _energy_along(w64, u, axis):
    tot = jnp.sum(w64**2)
    comp = w64 @ u if axis == "in" else u @ w64
    return jnp.where(tot > 0, jnp.sum(comp**2) / jnp.where(tot > 0, tot, 1.0), 0.0)


def energy_along(w, v, axis: str) -> float:
    """Fraction of ‖W‖² held along unit direction v."""
    return float(_energy_along(_f64(w), _unit(v), axis))


@partial(jit, static_argnames=("k", "axis"))
def _principal_directions(w64, k, axis):
    u, s, vt = jnp.linalg.svd(w64, full_matrices=False)
    return vt[:k] if axis == "in" else u[:, :k].T


def principal_directions(w, k: int, axis: str) -> Array:
    """Top-k singular directions of W on the given axis (rows of the result are unit vectors)."""
    w64 = _f64(w)
    if w64.ndim != 2:
        w64 = w64.reshape(w64.shape[0], -1)
    k = max(1, min(int(k), min(w64.shape)))
    return _principal_directions(w64, k, axis)


def project_out_many(w, vs, axis: str) -> Array:
    w64 = _f64(w)
    if w64.ndim != 2:
        raise OpError(f"project-out needs a 2-D matrix, got shape {tuple(w64.shape)}")
    vs = jnp.atleast_2d(_f64(vs))
    norms = jnp.linalg.norm(vs, axis=1)
    if bool(jnp.any(norms == 0)):
        raise OpError("direction vector is all zeros")
    units = vs / norms[:, None]
    _check_direction(w64, units[0], axis)
    return _project_out_many(w64, units, axis)


@partial(jit, static_argnames=("k",))
def _lowrank(w64, k):
    u, s, vt = jnp.linalg.svd(w64, full_matrices=False)
    return ((u[:, :k] * s[:k]) @ vt[:k]).astype(jnp.float32)


def lowrank(w, k: int) -> Array:
    w64 = _f64(w)
    if w64.ndim != 2:
        raise OpError(f"lowrank needs a 2-D matrix, got shape {tuple(w64.shape)}")
    k = int(k)
    if k < 1:
        raise OpError("rank must be ≥ 1")
    return _lowrank(w64, min(k, min(w64.shape)))


# ---------------------------------------------------------------------------
# copying / resizing
# ---------------------------------------------------------------------------


def fit_shape(a, shape: tuple[int, ...], pad_value: float = 0.0) -> Array:
    """Crop or pad `a` to `shape` (pads with pad_value)."""
    a = jnp.asarray(a)
    if a.ndim != len(shape):
        raise OpError(f"cannot resize {tuple(a.shape)} to {tuple(shape)}: different number of dimensions")
    dtype = jnp.float32 if jnp.issubdtype(a.dtype, jnp.floating) else a.dtype
    sl = tuple(slice(0, min(s, t)) for s, t in zip(a.shape, shape))
    return jnp.full(tuple(shape), pad_value, dtype=dtype).at[sl].set(a[sl].astype(dtype))


def graft(src, dst, allow_resize: bool = False) -> Array:
    if tuple(src.shape) != tuple(dst.shape):
        if not allow_resize:
            raise OpError(f"shape mismatch: source {tuple(src.shape)} vs destination {tuple(dst.shape)}; use --allow-resize to pad/crop")
        src = fit_shape(src, tuple(dst.shape))
    return _f32(src)


# ---------------------------------------------------------------------------
# merges
# ---------------------------------------------------------------------------


@jit
def _merge_linear(a, b, weight):
    return ((1.0 - weight) * a.astype(jnp.float64) + weight * b.astype(jnp.float64)).astype(jnp.float32)


def merge_linear(a, b, weight: float) -> Array:
    return _merge_linear(jnp.asarray(a), jnp.asarray(b), jnp.asarray(weight, dtype=jnp.float64))


@partial(jit, static_argnames=("density",))
def _trim(t, density):
    k = int(math.ceil(density * t.size))
    if k <= 0:
        return jnp.zeros_like(t)
    thresh = jnp.sort(jnp.abs(t).ravel())[t.size - k]
    return jnp.where(jnp.abs(t) >= thresh, t, 0.0)


def trim_task_vector(tau, density: float) -> Array:
    """Keep the top `density` fraction of entries by magnitude; zero the rest."""
    t = _f64(tau)
    if density >= 1.0 or t.size == 0:
        return t
    return _trim(t, float(density))


@partial(jit, static_argnames=("density",))
def _ties(b, others, weight, density):
    stack = jnp.stack([_trim(o.astype(jnp.float64) - b, density) if density < 1.0 else o.astype(jnp.float64) - b for o in others])
    elected = jnp.sign(stack.sum(axis=0))
    agree = (jnp.sign(stack) == elected) & (stack != 0)
    num = jnp.where(agree, stack, 0.0).sum(axis=0)
    den = agree.sum(axis=0)
    merged = jnp.where(den > 0, num / jnp.maximum(den, 1), 0.0)
    return (b + weight * merged).astype(jnp.float32)


def ties_merge(base, others: list, weight: float = 1.0, density: float = 0.2) -> Array:
    """TIES: trim each task vector, elect the sign per element, average the agreeing values."""
    return _ties(_f64(base), [jnp.asarray(o) for o in others], jnp.asarray(weight, dtype=jnp.float64), float(density))


@partial(jit, static_argnames=("density",))
def _ties_conflicts(b, others, density):
    stack = jnp.stack([_trim(o.astype(jnp.float64) - b, density) if density < 1.0 else o.astype(jnp.float64) - b for o in others])
    nz = (stack != 0).sum(axis=0)
    pos = (stack > 0).sum(axis=0)
    neg = (stack < 0).sum(axis=0)
    conflict = (pos > 0) & (neg > 0)
    touched = nz > 0
    return conflict.sum() / jnp.maximum(1, touched.sum()), touched.sum() / max(1, nz.size)


def ties_conflicts(base, others: list, density: float = 0.2) -> dict[str, float]:
    c, t = _ties_conflicts(_f64(base), [jnp.asarray(o) for o in others], float(density))
    return {"conflict_fraction": float(c), "touched_fraction": float(t)}


@jit
def _dare(b, others, keys, weight, drop):
    acc = jnp.zeros_like(b)
    scale_ = jnp.maximum(1e-12, 1.0 - drop)
    for i, o in enumerate(others):
        tau = o.astype(jnp.float64) - b
        mask = jax.random.uniform(keys[i], tau.shape) >= drop
        acc = acc + jnp.where(mask, tau, 0.0) / scale_
    return (b + weight * acc).astype(jnp.float32)


def dare_merge(base, others: list, weight: float = 1.0, drop: float = 0.9, seed: int | None = 0) -> Array:
    """DARE: randomly drop a fraction `drop` of each task vector's entries and rescale the rest
    by 1/(1-drop).  The mask is determined by `seed` (one sub-key per model)."""
    keys = split(key(seed), max(1, len(others)))
    return _dare(_f64(base), [jnp.asarray(o) for o in others], keys, jnp.asarray(weight, dtype=jnp.float64), jnp.asarray(drop, dtype=jnp.float64))


@jit
def _stock(b, others):
    taus = [o.astype(jnp.float64) - b for o in others]
    n = len(taus)
    cos = []
    for i in range(n):
        for j in range(i + 1, n):
            ni, nj = jnp.linalg.norm(taus[i]), jnp.linalg.norm(taus[j])
            ok = (ni > 0) & (nj > 0)
            cos.append(jnp.where(ok, jnp.sum(taus[i] * taus[j]) / jnp.where(ok, ni * nj, 1.0), 0.0))
    c = jnp.mean(jnp.stack(cos))
    den = 1 + (n - 1) * c
    t = jnp.where(den != 0, n * c / jnp.where(den != 0, den, 1.0), 0.0)
    centroid = b + jnp.mean(jnp.stack(taus), axis=0)
    return (t * centroid + (1 - t) * b).astype(jnp.float32)


def stock_merge(base, others: list) -> Array:
    """Model Stock: interpolate between the base and the fine-tune centroid using the
    angle between fine-tune task vectors:  t = N cosθ / (1 + (N−1) cosθ)."""
    if len(others) < 2:
        raise OpError("stock merge needs at least two fine-tuned models (to estimate the angle between them)")
    return _stock(_f64(base), [jnp.asarray(o) for o in others])


@jit
def _soup(models):
    return jnp.mean(jnp.stack([m.astype(jnp.float64) for m in models]), axis=0).astype(jnp.float32)


def soup_merge(models: list) -> Array:
    """Uniform model soup: average of all the given arrays (including the current model)."""
    return _soup([jnp.asarray(m) for m in models])


# ---------------------------------------------------------------------------
# quantisation (simple symmetric per-group)
# ---------------------------------------------------------------------------


@partial(jit, static_argnames=("bits", "group"))
def _quantize(w64, bits, group):
    last = w64.shape[-1]
    ng = -(-last // group)
    padded = jnp.zeros(w64.shape[:-1] + (ng * group,), dtype=jnp.float64).at[..., :last].set(w64)
    g = padded.reshape(w64.shape[:-1] + (ng, group))
    qmax = 2 ** (bits - 1) - 1
    amax = jnp.abs(g).max(axis=-1, keepdims=True)
    scales = jnp.where(amax > 0, amax / qmax, 1.0)
    q = jnp.clip(jnp.rint(g / scales), -qmax, qmax).astype(jnp.int8)
    return q.reshape(w64.shape[:-1] + (ng * group,))[..., :last], scales[..., 0].astype(jnp.float32)


def quantize(w, bits: int = 8, group: int = 64) -> tuple[Array, Array]:
    """Symmetric group quantisation along the last axis.

    Returns (q, scales): q is int8 with values in [-(2^(bits-1)-1), 2^(bits-1)-1], scales is
    float32 of shape (*w.shape[:-1], n_groups).  Padding is used when the last dim is not
    a multiple of `group`.
    """
    if bits not in (4, 8):
        raise OpError("bits must be 4 or 8")
    w64 = _f64(w)
    if w64.ndim == 0:
        raise OpError("cannot quantise a scalar")
    return _quantize(w64, int(bits), int(group))


@partial(jit, static_argnames=("group",))
def _dequantize(q, scales, group):
    last = q.shape[-1]
    ng = scales.shape[-1]
    padded = jnp.zeros(q.shape[:-1] + (ng * group,), dtype=jnp.float64).at[..., :last].set(q)
    g = padded.reshape(q.shape[:-1] + (ng, group))
    out = g * scales.astype(jnp.float64)[..., None]
    return out.reshape(q.shape[:-1] + (ng * group,))[..., :last].astype(jnp.float32)


def dequantize(q, scales, group: int = 64) -> Array:
    return _dequantize(_f64(q), jnp.asarray(scales), int(group))
