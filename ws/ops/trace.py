"""Causal tracing, importance scores and weight-baked steering, as pure functions.

    recovery            how much of a corrupted prediction one activation patch restores
    wanda_scores        |W_ij| · ‖X_j‖₂  (weight magnitude × input activation norm)
    fisher_merge        Σ F_i W_i / Σ F_i over models, with a floor on the weights
    bake_delta          rank-one update that adds c·v̂ to a matrix's output on its mean input
    effective_coefficients  per-token size of the baked shift (1.0 = exactly c·v̂)
    top_entries         the n largest entries of a score tensor as (index, score)
    region_overlap      how much of a patch's delta falls inside an addressed region
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..backend import Array, jnp, to_host


def recovery(p_clean: float, p_corrupt: float, p_patched: float) -> float:
    """Fraction of the clean − corrupted gap that the patch recovers (0 = none, 1 = all;
    can be negative or exceed 1)."""
    gap = p_clean - p_corrupt
    if abs(gap) < 1e-12:
        return float("nan")
    return float((p_patched - p_corrupt) / gap)


def wanda_scores(w: Array, col_sq_norm: Array) -> Array:
    """Wanda importance |W_ij| · ‖X_j‖₂ for W (out, in) given Σ_t X_tj² per input column."""
    return jnp.abs(jnp.asarray(w, jnp.float64)) * jnp.sqrt(jnp.asarray(col_sq_norm, jnp.float64))[None, :]


def fisher_merge(ws: list, fs: list, floor: float = 1e-12) -> Array:
    """Fisher-weighted average of same-shaped tensors: Σ F_i W_i / Σ F_i, where every F_i is
    first scaled to mean 1 so a model with globally larger gradients does not dominate."""
    num = None
    den = None
    for w, f in zip(ws, fs):
        f64 = jnp.asarray(f, jnp.float64)
        f64 = f64 / (jnp.mean(f64) + floor) + floor
        w64 = jnp.asarray(w, jnp.float64)
        num = f64 * w64 if num is None else num + f64 * w64
        den = f64 if den is None else den + f64
    return (num / den).astype(jnp.asarray(ws[0]).dtype)


def bake_delta(v: Array, mu: Array, coef: float) -> Array:
    """Rank-one update Δ = coef · v̂ ⊗ μ / (μ·μ) for a matrix W (out, in): (W + Δ) a = W a + coef·v̂ · (a·μ)/(μ·μ),
    so on the mean input a = μ the output shifts by exactly coef · v̂."""
    v64 = jnp.asarray(v, jnp.float64)
    v64 = v64 / (jnp.linalg.norm(v64) + 1e-12)
    mu64 = jnp.asarray(mu, jnp.float64)
    return coef * jnp.outer(v64, mu64) / (jnp.dot(mu64, mu64) + 1e-12)


def effective_coefficients(x: Array, mu: Array) -> Array:
    """(a·μ)/(μ·μ) for every row a of x: the multiple of coef·v̂ each token actually receives."""
    mu64 = jnp.asarray(mu, jnp.float64)
    return jnp.asarray(x, jnp.float64) @ mu64 / (jnp.dot(mu64, mu64) + 1e-12)


def top_entries(scores: Array, n: int) -> list[tuple[tuple[int, ...], float]]:
    flat = to_host(jnp.asarray(scores)).ravel()
    n = min(n, flat.size)
    idx = np.argpartition(-flat, n - 1)[:n]
    idx = idx[np.argsort(-flat[idx])]
    shape = tuple(scores.shape)
    return [(tuple(int(i) for i in np.unravel_index(int(k), shape)), float(flat[k])) for k in idx]


def threshold_for_top(scores: list, frac: float | None = None, count: int | None = None) -> float:
    """Score threshold selecting the top `frac` (or top `count`) entries over several tensors."""
    flat = np.concatenate([to_host(jnp.asarray(s)).ravel() for s in scores])
    k = count if count is not None else max(1, int(round(frac * flat.size)))
    k = min(max(1, k), flat.size)
    return float(np.partition(flat, flat.size - k)[flat.size - k])


def concentration(scores: Array, frac: float = 0.01) -> float:
    """Share of the total score carried by the top `frac` of entries."""
    flat = np.sort(to_host(jnp.asarray(scores)).ravel())[::-1]
    k = max(1, int(round(frac * flat.size)))
    tot = float(flat.sum())
    return float(flat[:k].sum() / tot) if tot > 0 else 0.0


def region_overlap(delta: Any, item: Any) -> dict:
    """How much of TensorDelta `delta` falls inside `item`'s region: {kind, elements, l2, note}."""
    kind = delta.kind
    try:
        if kind == "sparse":
            shape = tuple(delta.shape)
            if item.index is None:
                vals = jnp.asarray(delta.delta, jnp.float64)
                return {"kind": kind, "elements": int(delta.indices.shape[0]), "l2": float(jnp.linalg.norm(vals)), "note": ""}
            mask = jnp.zeros(shape, bool).at[item.index].set(True).ravel()
            hit = mask[jnp.asarray(delta.indices)]
            vals = jnp.where(hit, jnp.asarray(delta.delta, jnp.float64), 0.0)
            return {"kind": kind, "elements": int(jnp.sum(hit)), "l2": float(jnp.linalg.norm(vals)), "note": ""}
        if kind == "dense":
            d = jnp.asarray(item.read(jnp.asarray(delta.delta)), jnp.float64)
            return {"kind": kind, "elements": int(jnp.count_nonzero(d)), "l2": float(jnp.linalg.norm(d)), "note": ""}
        # replace
        if delta.new is None:
            return {"kind": kind, "elements": int(math.prod(delta.old_shape or ())), "l2": float("nan"), "note": "tensor deleted"}
        if delta.old is None:
            return {"kind": kind, "elements": int(math.prod(delta.shape)), "l2": float("nan"), "note": "tensor created"}
        if tuple(delta.old_shape or ()) != tuple(delta.shape):
            return {"kind": kind, "elements": int(math.prod(delta.shape)), "l2": float("nan"), "note": f"reshaped {tuple(delta.old_shape or ())} → {tuple(delta.shape)}"}
        d = jnp.asarray(item.read(jnp.asarray(delta.new, jnp.float64) - jnp.asarray(delta.old, jnp.float64)))
        return {"kind": kind, "elements": int(jnp.count_nonzero(d)), "l2": float(jnp.linalg.norm(d)), "note": "full replace"}
    except Exception as e:  # a region that no longer fits the tensor as it was then
        return {"kind": kind, "elements": 0, "l2": float("nan"), "note": f"region does not apply: {type(e).__name__}"}


__all__ = ["recovery", "wanda_scores", "fisher_merge", "bake_delta", "effective_coefficients", "top_entries", "threshold_for_top", "concentration", "region_overlap"]
