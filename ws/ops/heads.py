"""Attention-head slicing and QK / OV circuit composition.

Conventions (Hugging Face Llama/Qwen layout, weights stored as (out, in)):
    q_proj : (H·d, hidden)      k_proj, v_proj : (KV·d, hidden)      o_proj : (hidden, H·d)
Head h uses rows h·d:(h+1)·d of q, rows kv·d:(kv+1)·d of k/v with kv = h // (H/KV), and
columns h·d:(h+1)·d of o.

    QK circuit  = W_qᵀ W_k   (hidden × hidden)   — which input directions attend to which
    OV circuit  = W_o  W_v   (hidden × hidden)   — what is moved from the attended position
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..address import HeadGeometry, head_geometry
from ..backend import Array, jit, jnp, to_host
from .read import singular_values


@dataclass
class HeadSlices:
    q: Array
    k: Array
    v: Array
    o: Array
    h: int
    kv: int


def slice_head(q, k, v, o, h: int, g: HeadGeometry) -> HeadSlices:
    d = g.head_dim
    kv = h // g.group
    q, k, v, o = (jnp.asarray(x) for x in (q, k, v, o))
    return HeadSlices(q[h * d : (h + 1) * d], k[kv * d : (kv + 1) * d], v[kv * d : (kv + 1) * d], o[:, h * d : (h + 1) * d], h, kv)


@jit
def _qk(q, k):
    return q.astype(jnp.float64).T @ k.astype(jnp.float64)


@jit
def _ov(o, v):
    return o.astype(jnp.float64) @ v.astype(jnp.float64)


@jit
def _head_norms(q, k, v, o):
    n = jnp.linalg.norm
    return n(q), n(k), n(v), n(o), n(_qk(q, k)), n(_ov(o, v))


def qk_circuit(hs: HeadSlices) -> Array:
    return _qk(hs.q, hs.k)


def ov_circuit(hs: HeadSlices) -> Array:
    return _ov(hs.o, hs.v)


def head_table(q, k, v, o, config: dict) -> tuple[HeadGeometry, list[dict[str, Any]]]:
    g = head_geometry(config, tuple(q.shape), tuple(k.shape))
    rows = []
    for h in range(g.n_heads):
        hs = slice_head(q, k, v, o, h, g)
        nq, nk, nv, no, nqk, nov = (float(x) for x in _head_norms(hs.q, hs.k, hs.v, hs.o))
        rows.append({"head": h, "kv": hs.kv, "q": nq, "k": nk, "v": nv, "o": no, "qk": nqk, "ov": nov})
    return g, rows


@jit
def _circuit_norms(m):
    return jnp.linalg.norm(m), jnp.linalg.norm(m - m.T), jnp.trace(m)


def circuit_stats(m) -> dict[str, Any]:
    m = jnp.asarray(m, dtype=jnp.float64)
    s = to_host(singular_values(m))
    e = s**2
    cum = np.cumsum(e) / e.sum() if e.sum() > 0 else np.ones_like(e)
    square = m.shape[0] == m.shape[1]
    norm, asym, tr = (float(x) for x in _circuit_norms(m)) if square else (float(jnp.linalg.norm(m)), float("nan"), float("nan"))
    return {
        "shape": tuple(int(d) for d in m.shape),
        "norm": norm,
        "trace": tr if square else float("nan"),
        "top_sv": [float(x) for x in s[:5]],
        "rank90": int(np.searchsorted(cum, 0.9) + 1),
        "stable_rank": float(e.sum() / e.max()) if e.max() > 0 else 0.0,
        "symmetry": asym / norm if square and norm > 0 else float("nan"),
    }


@jit
def _positive_eigen_mass(m):
    re = jnp.linalg.eigvals(m).real
    tot = jnp.sum(jnp.abs(re))
    return jnp.where(tot > 0, jnp.sum(jnp.where(re > 0, re, 0.0)) / jnp.where(tot > 0, tot, 1.0), 0.0)


def copy_score(ov, embed=None, unembed=None) -> float:
    """Fraction of positive eigenvalue mass of the OV circuit (Elhage et al. copying score).

    With embed (V×hidden) and unembed (V×hidden) the circuit is taken through the
    vocabulary: W_U W_OV W_Eᵀ is V×V; its trace proxy on the hidden space is used instead
    (Σ eigenvalues), which is cheap and sign-equivalent.
    """
    m = jnp.asarray(ov, dtype=jnp.float64)
    if embed is not None and unembed is not None:
        m = jnp.asarray(unembed, dtype=jnp.float64) @ m @ jnp.asarray(embed, dtype=jnp.float64).T
    return float(_positive_eigen_mass(m))
