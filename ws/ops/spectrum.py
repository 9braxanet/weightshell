"""SVD spectrum and the ESD power-law tail fit.

The empirical spectral density (ESD) of a weight matrix W is the set of eigenvalues
λ_i = σ_i² of WᵀW (Martin & Mahoney).  Its tail is fitted with a continuous power law
p(λ) ∝ λ^(-α) for λ ≥ xmin by the Clauset–Shalizi–Newman MLE,
    α̂ = 1 + n / Σ ln(λ_i / xmin),
with xmin chosen to minimise the Kolmogorov–Smirnov distance between the empirical and
fitted CDFs (CSN 2009).  The verdict bands follow the heavy-tailed self-regularisation
heuristic: α < 2 over-correlated / over-fit, 2 ≤ α ≤ 6 healthy, α > 6 under-trained.
They are heuristics, not guarantees.

Backend split: the spectrum itself (the eigendecomposition) is computed in jnp; the
KS-minimised xmin search is a loop over a few hundred scalar candidates on a vector of
min(shape) values, which runs on host NumPy after conversion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import Array, jnp, to_host
from .read import singular_values


@dataclass
class PowerLawFit:
    alpha: float
    xmin: float
    ks: float
    n_tail: int
    n_total: int
    verdict: str
    band: str  # over-correlated | healthy | under-trained

    @property
    def sigma(self) -> float:
        """Asymptotic standard error of α̂."""
        return (self.alpha - 1) / math.sqrt(self.n_tail) if self.n_tail > 0 else float("nan")


def verdict_for(alpha: float) -> tuple[str, str]:
    if not math.isfinite(alpha):
        return "undetermined", "undetermined"
    if alpha < 2:
        return "over-correlated", "α < 2: over-correlated / over-fit tail (heuristic)"
    if alpha > 6:
        return "under-trained", "α > 6: under-trained / random-like tail (heuristic)"
    return "healthy", "2 ≤ α ≤ 6: healthy heavy tail (heuristic)"


def fit_power_law(x, min_tail: int = 10, max_candidates: int = 200) -> PowerLawFit:
    """CSN continuous power-law MLE with KS-minimised xmin on the sample `x` (> 0).

    Host-side NumPy: the sample is one small vector (the spectrum) and the xmin search is a
    scalar loop."""
    x = to_host(x).astype(np.float64).ravel()
    x = np.sort(x[np.isfinite(x) & (x > 0)])
    n = x.size
    if n < min_tail:
        return PowerLawFit(float("nan"), float("nan"), float("nan"), 0, n, "too few values for a tail fit", "undetermined")
    uniq = np.unique(x)
    # candidate xmins: every unique value that leaves at least min_tail points in the tail
    cands = uniq[: max(1, np.searchsorted(uniq, x[n - min_tail], side="right"))]
    if cands.size > max_candidates:
        cands = cands[np.linspace(0, cands.size - 1, max_candidates).astype(int)]
    best = None
    for xmin in cands:
        tail = x[x >= xmin]
        m = tail.size
        if m < min_tail:
            continue
        s = np.sum(np.log(tail / xmin))
        if s <= 0:
            continue
        alpha = 1.0 + m / s
        emp = np.arange(1, m + 1) / m
        fit = 1.0 - (tail / xmin) ** (1.0 - alpha)
        ks = float(np.max(np.abs(emp - fit)))
        if best is None or ks < best[0]:
            best = (ks, alpha, float(xmin), m)
    if best is None:
        return PowerLawFit(float("nan"), float("nan"), float("nan"), 0, n, "fit failed", "undetermined")
    ks, alpha, xmin, m = best
    band, verdict = verdict_for(alpha)
    return PowerLawFit(float(alpha), xmin, ks, m, n, verdict, band)


def esd(a, sv=None) -> Array:
    s = singular_values(a) if sv is None else jnp.asarray(sv, dtype=jnp.float64)
    return s**2


def spectrum(a, fit: bool = False) -> dict:
    s = singular_values(a)
    s_h = to_host(s)
    out = {"sv": s, "n": int(s.size), "max": float(s_h[0]) if s.size else 0.0, "min": float(s_h[-1]) if s.size else 0.0}
    out["condition"] = float(s_h[0] / s_h[-1]) if s.size and s_h[-1] > 0 else float("inf")
    if fit:
        out["fit"] = fit_power_law(esd(a, s))
    return out


def alpha_of(a) -> PowerLawFit:
    return fit_power_law(esd(a))
