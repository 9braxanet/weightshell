"""Diagnostics: super weights, heavy-tailed α, dormant units, contrast directions, massive
activations, loop directions, head scores.  Pure functions over arrays.

Weight-only scans take weight matrices; activation-based scans (▲) take arrays of
activations collected by a runner or supplied from a file, so they are testable
without any runtime.  Reductions and decompositions run in jnp; the index lists that
come out (which units are dormant, which channels are massive, which pairs of matrices
share a direction) are assembled on host from the converted results.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np

from ..backend import Array, jax, jit, jnp, key, to_host
from .read import layer_number
from .spectrum import PowerLawFit, alpha_of


def _f64(a) -> Array:
    return jnp.asarray(a, dtype=jnp.float64)


# ---------------------------------------------------------------------------
# super weights (Yu et al. 2024)
# ---------------------------------------------------------------------------


@dataclass
class SuperWeight:
    tensor: str
    index: tuple[int, int]
    value: float
    z: float  # |w| / std of the tensor
    ratio_to_next: float  # |w| / second largest |w| in the tensor
    layer: int | None
    confirmed: bool | None = None  # by an activation spike, when activations are given


@partial(jit, static_argnames=("n",))
def _largest_entries(w64, n):
    flat = jnp.abs(w64).ravel()
    vals, idx = jax.lax.top_k(flat, n)
    return idx, vals, w64.ravel()[idx], jnp.std(w64)


def super_weights(matrices: dict[str, Any], k: int = 6, per_tensor: int = 2) -> list[SuperWeight]:
    """Largest-magnitude entries across the given matrices (meant for mlp.down_proj), ranked by z-score."""
    cands: list[SuperWeight] = []
    for name, w in matrices.items():
        w64 = _f64(w)
        if w64.ndim != 2 or w64.size == 0:
            continue
        n = min(per_tensor + 1, w64.size)
        idx, mags, vals, std = (to_host(x) for x in _largest_entries(w64, n))
        std = float(std) or 1e-12
        for rank_i in range(min(per_tensor, n)):
            i = int(idx[rank_i])
            nxt = float(mags[rank_i + 1]) if rank_i + 1 < n else 0.0
            r, c = np.unravel_index(i, w64.shape)
            cands.append(SuperWeight(name, (int(r), int(c)), float(vals[rank_i]), float(mags[rank_i] / std), float(mags[rank_i] / nxt) if nxt > 0 else float("inf"), layer_number(name)))
    cands.sort(key=lambda s: -s.z)
    return cands[:k]


def confirm_super_weights(cands: list[SuperWeight], resid: dict[int, Any], k: float = 20.0) -> list[SuperWeight]:
    """Mark a candidate confirmed when its output channel carries a massive activation
    (max |resid[:, channel]| > k × median channel max) in the residual stream after its layer."""
    out = []
    for s in cands:
        if s.layer is None or (s.layer + 1) not in resid:
            out.append(s)
            continue
        mags = jnp.abs(_f64(resid[s.layer + 1])).max(axis=0)
        med = float(jnp.median(mags)) or 1e-12
        s.confirmed = bool(mags[s.index[0]] > k * med)
        out.append(s)
    return out


# ---------------------------------------------------------------------------
# α scan (Martin & Mahoney)
# ---------------------------------------------------------------------------


@dataclass
class AlphaRow:
    tensor: str
    fit: PowerLawFit
    shape: tuple[int, ...]

    @property
    def flag(self) -> str:
        a = self.fit.alpha
        if not np.isfinite(a):
            return ""
        if a < 2:
            return "α < 2"
        if a > 6:
            return "α > 6"
        return ""


def alpha_scan(matrices: dict[str, Any]) -> list[AlphaRow]:
    rows = []
    for name, w in matrices.items():
        w64 = _f64(w)
        if w64.ndim != 2 or min(w64.shape) < 10:
            continue
        rows.append(AlphaRow(name, alpha_of(w64), tuple(int(d) for d in w64.shape)))
    return rows


# ---------------------------------------------------------------------------
# dormant units (Sokar et al. 2023)
# ---------------------------------------------------------------------------


@jit
def _dormant_scores(acts):
    a = jnp.abs(acts).mean(axis=0)
    denom = a.mean()
    return jnp.where(denom > 0, a / jnp.where(denom > 0, denom, 1.0), 0.0)


def dormant_scores(mlp_acts) -> Array:
    """Normalised activation score per unit: mean|a_i| / mean_j mean|a_j|.  Shape (inter,)."""
    return _dormant_scores(_f64(mlp_acts))


def dormant_units(mlp_acts, tau: float = 0.025) -> tuple[np.ndarray, Array]:
    """Indices of units whose normalised score ≤ tau (host int array), and all scores."""
    s = dormant_scores(mlp_acts)
    return np.flatnonzero(to_host(s <= tau)), s


@jit
def _silent_score(gate, up, down):
    score = jnp.linalg.norm(up.astype(jnp.float64), axis=1) * jnp.linalg.norm(down.astype(jnp.float64), axis=0)
    if gate is not None:
        score = score * jnp.linalg.norm(gate.astype(jnp.float64), axis=1)
    return score, jnp.median(score)


def silent_units(gate, up, down, rel: float = 1e-3) -> np.ndarray:
    """Weight-only proxy for dormancy: units whose input rows or output column are ~zero
    relative to the median unit."""
    score, med = _silent_score(None if gate is None else jnp.asarray(gate), jnp.asarray(up), jnp.asarray(down))
    med = float(med) or 1e-12
    return np.flatnonzero(to_host(score <= rel * med))


# ---------------------------------------------------------------------------
# contrast directions (Arditi et al. 2024)
# ---------------------------------------------------------------------------


@dataclass
class Direction:
    v: Array  # unit vector (hidden,)
    mean_a: float
    mean_b: float
    std_a: float
    std_b: float
    separation: float  # d' = |μa − μb| / sqrt((σa² + σb²)/2)


@jit
def _contrast(a64, b64):
    d = a64.mean(axis=0) - b64.mean(axis=0)
    n = jnp.linalg.norm(d)
    v = d / jnp.where(n > 0, n, 1.0)
    pa, pb = a64 @ v, b64 @ v
    sep = jnp.abs(pa.mean() - pb.mean()) / jnp.sqrt((pa.var() + pb.var()) / 2 + 1e-12)
    return n, v, pa.mean(), pb.mean(), pa.std(), pb.std(), sep


def contrast_direction(a, b) -> Direction:
    """Difference-of-means direction between activation sets A (n, hidden) and B (m, hidden)."""
    a64, b64 = _f64(a), _f64(b)
    if a64.ndim != 2 or b64.ndim != 2 or a64.shape[1] != b64.shape[1]:
        raise ValueError(f"activation sets must be (n, hidden) with the same hidden size; got {tuple(a64.shape)} and {tuple(b64.shape)}")
    n, v, ma, mb, sa, sb, sep = _contrast(a64, b64)
    if float(n) == 0:
        raise ValueError("the two sets have identical means; no direction")
    return Direction(v, float(ma), float(mb), float(sa), float(sb), float(sep))


@jit
def _writer(v, w64):
    comp = v @ w64
    tot = jnp.sum(w64**2)
    return jnp.where(tot > 0, jnp.sum(comp**2) / jnp.where(tot > 0, tot, 1.0), 0.0), jnp.linalg.norm(comp)


def writers_of(v, matrices: dict[str, Any]) -> list[tuple[str, float, float]]:
    """Which output matrices (down_proj / o_proj) write direction v: energy share ‖vᵀW‖²/‖W‖²
    and the raw norm ‖vᵀW‖, sorted by share."""
    v = _f64(v)
    v = v / jnp.linalg.norm(v)
    rows = []
    for name, w in matrices.items():
        w64 = _f64(w)
        if w64.ndim != 2 or w64.shape[0] != v.size:
            continue
        share, norm = _writer(v, w64)
        rows.append((name, float(share), float(norm)))
    rows.sort(key=lambda r: -r[1])
    return rows


# ---------------------------------------------------------------------------
# massive activations and attention sinks (Sun et al. 2024; Xiao et al. 2023)
# ---------------------------------------------------------------------------


@dataclass
class Massive:
    layer: int
    token: int
    channel: int
    value: float
    ratio: float  # |value| / median |activation| in that layer


def massive_activations(resid: dict[int, Any], k: float = 100.0, top: int = 10) -> list[Massive]:
    out: list[Massive] = []
    for layer, h in resid.items():
        h64 = _f64(h)
        if h64.size == 0:
            continue
        habs = jnp.abs(h64)
        med = float(jnp.median(habs)) or 1e-12
        mask = to_host(habs > k * med)
        if not mask.any():
            continue
        hh, ha = to_host(h64), to_host(habs)
        for t, c in np.argwhere(mask):
            out.append(Massive(int(layer), int(t), int(c), float(hh[t, c]), float(ha[t, c] / med)))
    out.sort(key=lambda m: -m.ratio)
    return out[:top]


def attention_sinks(attn: list, sink_pos: int = 0) -> list[tuple[int, float]]:
    """Per layer, the mean attention paid to `sink_pos` by all heads and later positions."""
    rows = []
    for li, pat in enumerate(attn):
        pat = jnp.asarray(pat)
        if pat.shape[1] <= sink_pos + 1:
            continue
        rows.append((li, float(pat[:, sink_pos + 1 :, sink_pos].mean())))
    return rows


# ---------------------------------------------------------------------------
# loop directions: matrices sharing a dominant output direction
# ---------------------------------------------------------------------------


@dataclass
class SharedDirection:
    a: str
    b: str
    cosine: float
    share_a: float  # energy share of the top output direction in matrix a
    share_b: float
    v: Array


@partial(jit, static_argnames=("k",))
def _top_left_vectors(w64, k):
    """Top-k left singular vectors (columns) and energy shares σ_i²/Σσ².  For wide matrices
    (out ≤ in) they are the leading eigenvectors of the out×out Gram matrix W Wᵀ, which is
    much cheaper than a full SVD; tall matrices use the SVD."""
    m, n = w64.shape
    if m <= n:
        lam, u = jnp.linalg.eigh(w64 @ w64.T)
        lam = jnp.clip(lam[::-1], 0.0, None)
        u = u[:, ::-1]
        tot = jnp.maximum(jnp.sum(lam), 1e-30)
        return u[:, :k], lam[:k] / tot
    u, s, _ = jnp.linalg.svd(w64, full_matrices=False)
    tot = jnp.maximum(jnp.sum(s**2), 1e-30)
    return u[:, :k], (s[:k] ** 2) / tot


def top_output_directions(w, k: int = 3) -> tuple[Array, Array]:
    """Top-k left singular vectors (columns) of W and their energy shares σ_i²/Σσ²."""
    w64 = _f64(w)
    k = min(k, min(w64.shape))
    return _top_left_vectors(w64, k)


def top_output_direction(w) -> tuple[Array, float]:
    u, share = top_output_directions(w, 1)
    return u[:, 0], float(share[0])


def shared_output_directions(matrices: dict[str, Any], min_cos: float = 0.6, min_share: float = 0.05, top: int = 3) -> list[SharedDirection]:
    """Pairs of output matrices whose dominant output directions coincide (loop-direction
    candidates in the sense of Takehi et al.: several layers writing the same residual
    direction).  The top-`top` directions of each matrix are compared so that one huge
    entry (a super weight) does not hide a shared direction."""
    dirs = {}
    for name, w in matrices.items():
        w64 = _f64(w)
        if w64.ndim != 2:
            continue
        u, share = top_output_directions(w64, top)
        dirs[name] = (u, to_host(share))
    names = sorted(dirs)
    out: list[SharedDirection] = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ua, sa = dirs[a]
            ub, sb = dirs[b]
            if ua.shape[0] != ub.shape[0]:
                continue
            cos = to_host(jnp.abs(ua.T @ ub))  # (ka, kb)
            best = None
            for ia in range(cos.shape[0]):
                for ib in range(cos.shape[1]):
                    c = float(cos[ia, ib])
                    if c >= min_cos and min(sa[ia], sb[ib]) >= min_share:
                        key_ = c * min(sa[ia], sb[ib])
                        if best is None or key_ > best[0]:
                            best = (key_, c, float(sa[ia]), float(sb[ib]), ia)
            if best is not None:
                out.append(SharedDirection(a, b, best[1], best[2], best[3], ua[:, best[4]]))
    out.sort(key=lambda s: -(s.cosine * min(s.share_a, s.share_b)))
    return out


# ---------------------------------------------------------------------------
# head behavioural scores from attention patterns (Elhage et al.; Olsson et al.)
# ---------------------------------------------------------------------------


def induction_scores(pat, period: int) -> Array:
    """pat: (H, T, T) attention on a sequence whose second half repeats the first (period = T//2).
    Induction score of a head = mean attention from position i (≥ period) to i − period + 1."""
    pat = _f64(pat)
    H, T, _ = pat.shape
    i = jnp.arange(period, T)
    if i.size == 0:
        return jnp.zeros(H)
    return pat[:, i, i - period + 1].mean(axis=1)


def prev_token_scores(pat) -> Array:
    pat = _f64(pat)
    H, T, _ = pat.shape
    if T <= 1:
        return jnp.zeros(H)
    i = jnp.arange(1, T)
    return pat[:, i, i - 1].mean(axis=1)


def synthetic_repeat_sequence(vocab: int, period: int, seed: int = 0) -> list[int]:
    first = [int(t) for t in to_host(jax.random.randint(key(seed), (period,), 0, vocab))]
    return first + first


__all__ = [
    "SuperWeight",
    "super_weights",
    "confirm_super_weights",
    "AlphaRow",
    "alpha_scan",
    "dormant_scores",
    "dormant_units",
    "silent_units",
    "Direction",
    "contrast_direction",
    "writers_of",
    "Massive",
    "massive_activations",
    "attention_sinks",
    "SharedDirection",
    "shared_output_directions",
    "top_output_direction",
    "top_output_directions",
    "induction_scores",
    "prev_token_scores",
    "synthetic_repeat_sequence",
    "field",
    "Any",
]
