"""Read-only statistics: info, stats, top, outliers, rank, compare.

Pure functions: arrays in (jax or NumPy, converted with jnp.asarray), plain dicts /
lists of Python scalars out.  Reductions and decompositions run in jnp (64-bit); the
small bookkeeping that follows — ordering a handful of channels, walking the energy
curve — runs on host NumPy over the converted result.  Rendering lives in the command
layer.
"""
from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np

from ..backend import Array, jax, jit, jnp, to_host


def _f64(a) -> Array:
    return jnp.asarray(a, dtype=jnp.float64)


# ---------------------------------------------------------------------------
# jitted kernels
# ---------------------------------------------------------------------------


@jit
def _info_kernel(x):
    finite = jnp.isfinite(x)
    n = finite.sum()
    safe = jnp.maximum(n, 1)
    xf = jnp.where(finite, x, 0.0)
    mean = xf.sum() / safe
    std = jnp.sqrt(jnp.where(finite, (x - mean) ** 2, 0.0).sum() / safe)
    return (
        n,
        jnp.min(jnp.where(finite, x, jnp.inf)),
        jnp.max(jnp.where(finite, x, -jnp.inf)),
        mean,
        std,
        jnp.sqrt((xf**2).sum()),
        jnp.count_nonzero(x == 0),
        jnp.count_nonzero(jnp.isnan(x)),
        jnp.count_nonzero(jnp.isinf(x)),
    )


@jit
def _row_stats(m):
    """Per-row norm, mean, std, excess kurtosis, sparsity, max|x| of a 2-D array; non-finite
    entries are ignored (NumPy's conventions: kurtosis is nan for < 4 values or zero variance)."""
    finite = jnp.isfinite(m)
    n = finite.sum(axis=1)
    safe = jnp.maximum(n, 1)
    x = jnp.where(finite, m, 0.0)
    mean = x.sum(axis=1) / safe
    dev = jnp.where(finite, m - mean[:, None], 0.0)
    s2 = (dev**2).sum(axis=1) / safe
    s4 = (dev**4).sum(axis=1) / safe
    kurt = jnp.where((n >= 4) & (s2 > 0), s4 / jnp.where(s2 > 0, s2, 1.0) ** 2 - 3.0, jnp.nan)
    empty = n == 0
    return (
        jnp.where(empty, 0.0, jnp.sqrt((x**2).sum(axis=1))),
        jnp.where(empty, jnp.nan, mean),
        jnp.where(empty, jnp.nan, jnp.sqrt(s2)),
        kurt,
        jnp.where(empty, 1.0, jnp.sum(finite & (m == 0), axis=1) / safe),
        jnp.where(empty, 0.0, jnp.max(jnp.where(finite, jnp.abs(m), -jnp.inf), axis=1)),
    )


@jit
def _kurtosis_kernel(x):
    m = x.mean()
    s2 = jnp.mean((x - m) ** 2)
    return jnp.where(s2 == 0, jnp.nan, jnp.mean((x - m) ** 4) / jnp.where(s2 == 0, 1.0, s2) ** 2 - 3.0)


@partial(jit, static_argnames=("n",))
def _topk(key, flat, n):
    vals, idx = jax.lax.top_k(key, n)
    return idx, flat[idx]


@jit
def _gram_singular_values(m):
    """Singular values of a 2-D matrix, descending, as the square roots of the eigenvalues of
    the smaller Gram matrix (W Wᵀ or Wᵀ W).  Those eigenvalues *are* the empirical spectral
    density the power-law fit works on; this costs one symmetric eigendecomposition instead of
    a full SVD and agrees with the SVD to ~1e-15 relative on the dominant part of the spectrum."""
    g = m @ m.T if m.shape[0] <= m.shape[1] else m.T @ m
    lam = jnp.linalg.eigvalsh(g)
    return jnp.sqrt(jnp.clip(lam, 0.0, None))[::-1]


@jit
def _compare_kernel(x, y):
    d = y - x
    return jnp.linalg.norm(d), jnp.linalg.norm(x), jnp.linalg.norm(y), jnp.dot(x, y), jnp.count_nonzero(d)


# ---------------------------------------------------------------------------
# public functions
# ---------------------------------------------------------------------------


def info(a) -> dict[str, Any]:
    x = _f64(a).ravel()
    if x.size == 0:  # jnp.min/max have no identity on empty arrays; NumPy's guard was `finite.size`
        n = zeros = nan = inf = 0
        mn = mx = mean = std = norm = 0.0
    else:
        n, mn, mx, mean, std, norm, zeros, nan, inf = (v.item() for v in _info_kernel(x))
    has = n > 0
    return {
        "shape": tuple(int(d) for d in jnp.shape(a)),
        "elements": int(x.size),
        "min": float(mn) if has else float("nan"),
        "max": float(mx) if has else float("nan"),
        "mean": float(mean) if has else float("nan"),
        "std": float(std) if has else float("nan"),
        "norm": float(norm) if has else 0.0,
        "zeros": int(zeros),
        "nan": int(nan),
        "inf": int(inf),
    }


def kurtosis(x) -> float:
    """Excess kurtosis (Fisher)."""
    x = _f64(x).ravel()
    if x.size < 4:
        return float("nan")
    return float(_kurtosis_kernel(x))


def stats(a) -> dict[str, float]:
    rows = stats_by(_f64(a).reshape(1, -1), "row")
    r = rows[0]
    del r["index"]
    return r


def stats_by(a, by: str) -> list[dict[str, Any]]:
    """Per-row (axis 0) or per-column (axis 1) statistics of a 2-D array."""
    m = _f64(a)
    if m.ndim == 1:
        m = m[None, :] if by == "row" else m[:, None]
    if m.ndim != 2:
        m = m.reshape(m.shape[0], -1)
    if by == "col":
        m = m.T
    if m.shape[1] == 0:  # no values per row: every row is "empty" (nan mean/std/kurtosis, sparsity 1)
        nan = float("nan")
        return [{"norm": 0.0, "mean": nan, "std": nan, "kurtosis": nan, "sparsity": 1.0, "max_abs": 0.0, "index": i} for i in range(m.shape[0])]
    cols = [to_host(v) for v in _row_stats(m)]
    out = []
    for i in range(m.shape[0]):
        out.append(
            {
                "norm": float(cols[0][i]),
                "mean": float(cols[1][i]),
                "std": float(cols[2][i]),
                "kurtosis": float(cols[3][i]),
                "sparsity": float(cols[4][i]),
                "max_abs": float(cols[5][i]),
                "index": i,
            }
        )
    return out


def top(a, n: int = 20, by: str = "abs") -> list[tuple[tuple[int, ...], float]]:
    """Largest entries (by abs|value) or rows/columns (by rownorm|colnorm) with indices."""
    m = _f64(a)
    if by in ("rownorm", "colnorm"):
        if m.ndim == 1:
            norms = jnp.abs(m)
        else:
            mm = m.reshape(m.shape[0], -1) if by == "rownorm" else m.reshape(m.shape[0], -1).T
            norms = jnp.linalg.norm(mm, axis=1)
        norms_h = to_host(norms)
        order = np.argsort(-norms_h)[:n]
        return [((int(i),), float(norms_h[i])) for i in order]
    flat = m.ravel()
    key = jnp.abs(flat) if by == "abs" else flat
    key = jnp.where(jnp.isfinite(key), key, -jnp.inf)
    n = min(n, flat.size)
    if n == 0:
        return []
    idx, vals = _topk(key, flat, n)
    return [(tuple(int(j) for j in np.unravel_index(int(i), m.shape)), float(v)) for i, v in zip(to_host(idx), to_host(vals))]


def outliers(a, k: float = 20.0, axis: str = "col") -> dict[str, Any]:
    """Channels whose max |x| exceeds k × the median channel max |x|."""
    m = _f64(a)
    if m.ndim == 1:
        mags = jnp.abs(m)
        kind = "element"
    else:
        mm = m.reshape(m.shape[0], -1)
        mags = jnp.abs(mm).max(axis=0) if axis == "col" else jnp.abs(mm).max(axis=1)
        kind = "column" if axis == "col" else "row"
    med = float(jnp.median(mags)) if mags.size else 0.0
    thresh = k * med
    mags_h = to_host(mags)
    idx = np.flatnonzero(mags_h > thresh) if med > 0 else np.flatnonzero(mags_h > 0)
    order = idx[np.argsort(-mags_h[idx])]
    return {
        "kind": kind,
        "median": med,
        "threshold": thresh,
        "channels": [(int(i), float(mags_h[i]), float(mags_h[i] / med) if med > 0 else float("inf")) for i in order],
        "n_channels": int(mags_h.size),
    }


def singular_values(a) -> Array:
    """Singular values, descending (float64).  See `_gram_singular_values` for the method."""
    m = _f64(a)
    if m.ndim == 1:
        return jnp.linalg.norm(m)[None]
    if m.ndim > 2:
        m = m.reshape(m.shape[0], -1)
    return _gram_singular_values(m)


def rank(a, energy: float = 0.99, sv=None) -> dict[str, Any]:
    """Effective rank (entropy of the normalised spectrum) and the energy curve."""
    s = to_host(singular_values(a) if sv is None else _f64(sv))
    s = s[s > 0]
    if s.size == 0:
        return {"effective_rank": 0.0, "rank_at_energy": 0, "energy": energy, "n": 0, "curve": [], "stable_rank": 0.0}
    p = s / s.sum()
    eff = float(np.exp(-np.sum(p * np.log(p))))
    e = s**2
    cum = np.cumsum(e) / e.sum()
    k = int(np.searchsorted(cum, energy) + 1)
    curve = [(lvl, int(np.searchsorted(cum, lvl) + 1)) for lvl in (0.5, 0.8, 0.9, 0.95, 0.99, 0.999)]
    return {
        "effective_rank": eff,
        "rank_at_energy": k,
        "energy": energy,
        "n": int(s.size),
        "curve": curve,
        "stable_rank": float(e.sum() / e.max()),
        "cum": cum,
        "sv": s,
    }


def compare_tensor(a, b) -> dict[str, float]:
    """Relative Frobenius change, cosine and changed fraction between two same-shape arrays."""
    x, y = _f64(a).ravel(), _f64(b).ravel()
    if x.shape != y.shape:
        return {"rel_change": float("nan"), "cosine": float("nan"), "changed_fraction": 1.0, "l2_delta": float("nan")}
    nd, nx, ny, dot, nnz = (v.item() for v in _compare_kernel(x, y))
    return {
        "rel_change": float(nd / nx) if nx > 0 else (0.0 if nd == 0 else float("inf")),
        "cosine": float(dot / (nx * ny)) if nx > 0 and ny > 0 else float("nan"),
        "changed_fraction": float(nnz / x.size) if x.size else 0.0,
        "l2_delta": float(nd),
    }


def layer_of(name: str) -> str:
    """`model.layers.15.mlp.down_proj.weight` → `layers.15`; other names → their first component."""
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return f"layers.{parts[i + 1]}"
    return parts[1] if parts[0] == "model" and len(parts) > 1 else parts[0]


def layer_number(name: str) -> int | None:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None
