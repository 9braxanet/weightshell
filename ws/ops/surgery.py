"""Surgery recipes as pure functions: remove-direction, laser, reinit-dormant, rank-one-edit,
line-scale.  (pin and transplant are address-level operations and live in the command layer,
built on project_out / graft.)"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..backend import Array, jax, jit, jnp, key, split, to_host
from .read import layer_number
from .spectrum import fit_power_law
from .write import OpError, energy_along, lowrank, project_out, project_out_many

# ---------------------------------------------------------------------------
# remove-direction (Arditi et al. 2024; Takehi et al. 2026)
# ---------------------------------------------------------------------------


def remove_direction(w, vs, axis: str) -> Array:
    return project_out_many(w, vs, axis)


def direction_scan(w, vs, axis: str) -> dict[str, float]:
    """Energy the matrix holds along the directions, and the norm change removal would cause."""
    vs2 = jnp.atleast_2d(jnp.asarray(vs, dtype=jnp.float64))
    share = float(sum(energy_along(w, v, axis) for v in vs2))
    new = project_out_many(w, vs2, axis)
    n0 = float(jnp.linalg.norm(jnp.asarray(w, dtype=jnp.float64)))
    return {"energy_share": share, "norm_before": n0, "norm_after": float(jnp.linalg.norm(new.astype(jnp.float64))), "removed_norm": float(math.sqrt(max(0.0, share)) * n0)}


# ---------------------------------------------------------------------------
# LASER (Sharma et al. 2023)
# ---------------------------------------------------------------------------


@dataclass
class LaserCandidate:
    tensor: str
    keep: float
    rank_before: int
    rank_after: int
    alpha_before: float
    alpha_after: float
    norm_before: float
    norm_after: float
    score: float  # improvement in distance to the healthy α band [2, 6]

    @property
    def energy_kept(self) -> float:
        return (self.norm_after / self.norm_before) ** 2 if self.norm_before else 0.0


def band_distance(alpha: float) -> float:
    if not math.isfinite(alpha):
        return float("nan")
    return max(0.0, 2.0 - alpha, alpha - 6.0)


def laser_rank(shape: tuple[int, ...], keep: float) -> int:
    return max(1, int(round(keep * min(shape))))


@jit
def _singular_values_svd(w64):
    return jnp.linalg.svd(w64, compute_uv=False)


def laser_scan(name: str, w, keeps: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)) -> list[LaserCandidate]:
    """Sweep keep-fractions on one matrix; weight-only ranking by the change in the ESD α.

    One decomposition serves the whole sweep: the rank-r truncation of W has singular values
    s[:r] (and zeros, which the fit ignores), so α after truncation is fitted on s[:r]² directly
    instead of re-decomposing each reconstructed matrix."""
    w64 = jnp.asarray(w, dtype=jnp.float64)
    if w64.ndim != 2:
        raise OpError(f"laser needs 2-D matrices, got shape {tuple(w64.shape)}")
    s = to_host(_singular_values_svd(w64))
    a0 = fit_power_law(s**2).alpha
    n0 = float(math.sqrt(float((s**2).sum())))
    out = []
    for keep in keeps:
        r = laser_rank(w64.shape, keep)
        a1 = fit_power_law(s[:r] ** 2).alpha
        d0, d1 = band_distance(a0), band_distance(a1)
        score = (d0 - d1) if math.isfinite(d0) and math.isfinite(d1) else float("nan")
        if math.isfinite(score) and abs(score) < 1e-6:
            score = 0.0  # floating-point noise is not movement
        out.append(LaserCandidate(name, keep, int(s.size), r, float(a0), float(a1), n0, float(math.sqrt(float((s[:r] ** 2).sum()))), float(score)))
    return out


def laser_apply(w, keep: float) -> Array:
    return lowrank(w, laser_rank(tuple(w.shape), keep))


# ---------------------------------------------------------------------------
# reinit-dormant (Sokar et al. 2023; Dohare et al. 2024)
# ---------------------------------------------------------------------------


@jit
def _reinit(gate, up, down, units, kg, ku):
    inter = up.shape[0]
    live = jnp.ones(inter, dtype=bool).at[units].set(False)
    any_live = live.any()

    def reinit_rows(mat, k):
        m32 = mat.astype(jnp.float32)
        ref_mask = jnp.where(any_live, live, True)[:, None]
        n = jnp.maximum(jnp.sum(ref_mask) * mat.shape[1], 1)
        mean = jnp.sum(jnp.where(ref_mask, m32, 0.0)) / n
        std = jnp.sqrt(jnp.sum(jnp.where(ref_mask, (m32 - mean) ** 2, 0.0)) / n)
        std = jnp.where(std > 0, std, 1e-3).astype(jnp.float32)
        rows = jax.random.normal(k, (units.shape[0], mat.shape[1]), dtype=jnp.float32) * std
        return m32.at[units].set(rows)

    g2 = reinit_rows(gate, kg) if gate is not None else None
    u2 = reinit_rows(up, ku)
    d2 = down.astype(jnp.float32).at[:, units].set(0.0)
    return g2, u2, d2


def reinit_dormant(gate, up, down, units, seed: int = 0) -> tuple[Array | None, Array, Array]:
    """Re-initialise the input rows of `units` (gate/up) from the empirical distribution of
    the live rows and zero their output columns (down), so the reset is function-preserving
    at the moment of reset.  The new rows are determined by `seed`."""
    units = jnp.asarray(units, dtype=jnp.int64)
    kg, ku = split(key(seed), 2)
    return _reinit(None if gate is None else jnp.asarray(gate), jnp.asarray(up), jnp.asarray(down), units, kg, ku)


@jit
def _mlp_forward(x64, gate, up, down):
    u = x64 @ up.astype(jnp.float64).T
    if gate is not None:
        g = x64 @ gate.astype(jnp.float64).T
        act = g / (1 + jnp.exp(-g)) * u
    else:
        act = u / (1 + jnp.exp(-u))
    return act @ down.astype(jnp.float64).T


def mlp_forward(x, gate, up, down) -> Array:
    """SwiGLU (or plain SiLU when gate is None) MLP on rows of x: used to verify function preservation."""
    return _mlp_forward(jnp.asarray(x, dtype=jnp.float64), None if gate is None else jnp.asarray(gate), jnp.asarray(up), jnp.asarray(down))


# ---------------------------------------------------------------------------
# rank-one edit (Meng et al. 2022, ROME)
# ---------------------------------------------------------------------------


@jit
def _rome(w64, k, v, K, lam):
    n_in = w64.shape[1]
    if K is not None:
        C = K.T @ K / K.shape[0] + lam * jnp.eye(n_in)
    else:
        C = jnp.eye(n_in)
    ck = jnp.linalg.solve(C, k)
    denom = k @ ck
    resid = v - w64 @ k
    w_new = w64 + jnp.outer(resid, ck) / jnp.where(denom != 0, denom, 1.0)
    stats = (jnp.linalg.norm(resid), jnp.linalg.norm(w_new - w64), jnp.linalg.norm(w64), jnp.linalg.norm(w_new))
    drift = jnp.linalg.norm((w_new - w64) @ K.T) / jnp.maximum(1e-12, jnp.linalg.norm(w64 @ K.T)) if K is not None else None
    return w_new.astype(jnp.float32), denom, stats, drift


def rank_one_edit(w, key_vec, value, keys_sample=None, lam: float = 1e-3) -> tuple[Array, dict[str, float]]:
    """W' = W + (v − W k)(C⁻¹k)ᵀ / (kᵀ C⁻¹ k) with C = K Kᵀ/n + λI estimated from sampled keys
    (identity when no sample is given).  Guarantees W' k = v; the C-weighting keeps W' close to
    W on the sampled keys (the least-squares preservation term)."""
    w64 = jnp.asarray(w, dtype=jnp.float64)
    k = jnp.asarray(key_vec, dtype=jnp.float64).ravel()
    v = jnp.asarray(value, dtype=jnp.float64).ravel()
    if w64.ndim != 2 or k.size != w64.shape[1] or v.size != w64.shape[0]:
        raise OpError(f"rank-one edit: W is {tuple(w64.shape)}, key must have length {w64.shape[1]} (got {k.size}), value length {w64.shape[0]} (got {v.size})")
    n_in = w64.shape[1]
    K = None
    if keys_sample is not None:
        K = jnp.asarray(keys_sample, dtype=jnp.float64)
        if K.ndim != 2 or K.shape[1] != n_in:
            raise OpError(f"key sample must be (n, {n_in}); got {tuple(K.shape)}")
    w_new, denom, (r0, upd, n0, n1), drift = _rome(w64, k, v, K, jnp.asarray(lam, dtype=jnp.float64))
    if float(denom) == 0:
        raise OpError("key is zero")
    stats = {"residual_before": float(r0), "update_norm": float(upd), "norm_before": float(n0), "norm_after": float(n1)}
    if drift is not None:
        stats["sample_drift"] = float(drift)
    return w_new, stats


# ---------------------------------------------------------------------------
# LiNeS (Wang et al. 2024)
# ---------------------------------------------------------------------------


def line_scale_factor(name: str, n_layers: int, start: float, end: float) -> float:
    """Depth-linear scale: layer l → start + (end − start)·l/(L−1); embeddings → start; other
    non-layer tensors (final norm, lm_head) → end."""
    li = layer_number(name)
    if li is None:
        return start if "embed" in name else end
    if n_layers <= 1:
        return end
    return start + (end - start) * li / (n_layers - 1)


@jit
def _scale32(d, f):
    return d.astype(jnp.float32) * f.astype(jnp.float32)


def line_scale(deltas: dict[str, Any], n_layers: int, start: float = 0.0, end: float = 1.0) -> dict[str, Array]:
    return {n: _scale32(jnp.asarray(d), jnp.asarray(line_scale_factor(n, n_layers, start, end))) for n, d in deltas.items()}


__all__ = ["remove_direction", "direction_scan", "LaserCandidate", "laser_scan", "laser_apply", "laser_rank", "band_distance", "reinit_dormant", "mlp_forward", "rank_one_edit", "line_scale", "line_scale_factor", "project_out"]
