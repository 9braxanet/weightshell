"""Extrapolation as pure functions: task vectors, ExPO, depth growth planning, evolutionary
merge helpers.  Merge rules (linear / ties / dare / stock / soup) live in ops.write."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..backend import Array, jax, jit, jnp
from .read import layer_number
from .write import OpError

# ---------------------------------------------------------------------------
# task vectors (Ilharco et al. 2022)
# ---------------------------------------------------------------------------


@jit
def _diff32(t, b):
    return (t.astype(jnp.float64) - b.astype(jnp.float64)).astype(jnp.float32)


def task_vector(base: dict[str, Any], tuned: dict[str, Any]) -> dict[str, Array]:
    """τ = θ_tuned − θ_base over the tensors present in both with matching shapes."""
    out: dict[str, Array] = {}
    for n, b in base.items():
        t = tuned.get(n)
        if t is None or tuple(t.shape) != tuple(b.shape):
            continue
        out[n] = _diff32(jnp.asarray(t), jnp.asarray(b))
    return out


@jit
def _axpy32(w, tau, scale):
    return (w.astype(jnp.float64) + scale * tau.astype(jnp.float64)).astype(jnp.float32)


def apply_task_vector(w, tau, scale: float) -> Array:
    return _axpy32(jnp.asarray(w), jnp.asarray(tau), jnp.asarray(scale, dtype=jnp.float64))


def task_vector_stats(tau: dict[str, Any]) -> dict[str, float]:
    norms = [float(jnp.linalg.norm(jnp.asarray(d, dtype=jnp.float64))) for d in tau.values()]
    nz = sum(int(jnp.count_nonzero(jnp.asarray(d))) for d in tau.values())
    tot = sum(int(d.size) for d in tau.values())
    return {"tensors": len(tau), "l2": math.sqrt(sum(n**2 for n in norms)), "nonzero_fraction": nz / tot if tot else 0.0}


# ---------------------------------------------------------------------------
# ExPO (Zheng et al. 2024)
# ---------------------------------------------------------------------------


@jit
def _expo(b, t, alpha):
    return (t + alpha * (t - b)).astype(jnp.float32)


def expo(base, tuned, alpha: float) -> Array:
    """θ = θ_tuned + α (θ_tuned − θ_base)."""
    b, t = jnp.asarray(base, dtype=jnp.float64), jnp.asarray(tuned, dtype=jnp.float64)
    if b.shape != t.shape:
        raise OpError(f"shape mismatch {tuple(b.shape)} vs {tuple(t.shape)}")
    return _expo(b, t, jnp.asarray(alpha, dtype=jnp.float64))


@dataclass
class ExpoRow:
    layer: str
    base_norm: float
    delta_norm: float
    growth: dict[float, float]  # alpha → ‖θ_α − θ_base‖ / ‖θ_base‖


@jit
def _sq_norms(b, t):
    b64, t64 = b.astype(jnp.float64), t.astype(jnp.float64)
    return jnp.sum(b64**2), jnp.sum((t64 - b64) ** 2)


def expo_scan(base: dict[str, Any], tuned: dict[str, Any], alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0)) -> list[ExpoRow]:
    """Norm growth per layer for several α (weight-only view of how far extrapolation moves)."""
    groups: dict[str, list[str]] = {}
    for n in base:
        if n in tuned and tuple(tuned[n].shape) == tuple(base[n].shape):
            li = layer_number(n)
            groups.setdefault(f"layers.{li}" if li is not None else n.split(".")[-2] if "." in n else n, []).append(n)
    rows = []
    for layer, names in groups.items():
        bn2 = dn2 = 0.0
        for n in names:
            b2, d2 = _sq_norms(jnp.asarray(base[n]), jnp.asarray(tuned[n]))
            bn2 += float(b2)
            dn2 += float(d2)
        bn, dn = math.sqrt(bn2), math.sqrt(dn2)
        rows.append(ExpoRow(layer, float(bn), float(dn), {a: float((1 + a) * dn / bn) if bn > 0 else float("nan") for a in alphas}))
    rows.sort(key=lambda r: (layer_number(r.layer + ".x") is None, layer_number(r.layer + ".x") or 0, r.layer))
    return rows


# ---------------------------------------------------------------------------
# depth up-scaling (Kim et al. 2023, SOLAR)
# ---------------------------------------------------------------------------


def grow_depth_plan(n_layers: int, copy_start: int, copy_end: int, at: int) -> list[int]:
    """New layer list (as source indices): layers[:at] + layers[copy_start:copy_end] + layers[at:]."""
    if not 0 <= copy_start < copy_end <= n_layers:
        raise OpError(f"copy range {copy_start}:{copy_end} outside layers 0–{n_layers - 1}")
    if not 0 <= at <= n_layers:
        raise OpError(f"insertion point {at} outside 0–{n_layers}")
    src = list(range(n_layers))
    return src[:at] + src[copy_start:copy_end] + src[at:]


def rename_layer(name: str, new_index: int) -> str:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            parts[i + 1] = str(new_index)
            return ".".join(parts)
    raise OpError(f"{name} is not a layer tensor")


# ---------------------------------------------------------------------------
# evolutionary merge (Akiba et al. 2024) — coefficient search helpers
# ---------------------------------------------------------------------------


@jit
def _merge_coeffs(b, others, coeffs):
    out = (1.0 - jnp.sum(coeffs)) * b
    for i, o in enumerate(others):
        out = out + coeffs[i] * o.astype(jnp.float64)
    return out.astype(jnp.float32)


def merge_with_coefficients(base, others: list, coeffs) -> Array:
    """W = (1 − Σc) base + Σ c_i other_i for one layer's coefficient vector."""
    return _merge_coeffs(jnp.asarray(base, dtype=jnp.float64), [jnp.asarray(o) for o in others], jnp.asarray(coeffs, dtype=jnp.float64))


@jit
def _mutate(coeffs, k, sigma):
    child = coeffs + sigma * jax.random.normal(k, coeffs.shape, dtype=coeffs.dtype)
    child = jnp.clip(child, 0.0, 1.0)
    # keep each layer's total ≤ 1
    tot = child.sum(axis=-1, keepdims=True)
    return jnp.where(tot > 1, child / jnp.maximum(tot, 1e-12), child)


def mutate(coeffs, key_, sigma: float = 0.15) -> Array:
    """Gaussian mutation of a coefficient array, clipped to [0, 1] with each row's total ≤ 1.
    `key_` is a jax PRNG key (see ws.backend.key / split)."""
    return _mutate(jnp.asarray(coeffs, dtype=jnp.float64), key_, jnp.asarray(sigma, dtype=jnp.float64))


__all__ = ["task_vector", "apply_task_vector", "task_vector_stats", "expo", "expo_scan", "ExpoRow", "grow_depth_plan", "rename_layer", "merge_with_coefficients", "mutate"]
