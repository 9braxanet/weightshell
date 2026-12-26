"""`doctor`: run the scans and rank surgical opportunities.

Weight-only scans always run; activation-based scans run when activations are supplied
(collected by a runner or loaded from a file).  Every finding carries a heuristic
confidence in [0, 1] that drives the ranking; the confidences are rules of thumb, not
calibrated probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..backend import jnp
from . import diagnose as D
from .read import layer_number, outliers


@dataclass
class Finding:
    site: str
    finding: str
    recipe: str
    effect: str
    confidence: float
    basis: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelView:
    """The tensors doctor needs, fetched lazily by role.  `get(name)` returns an array."""

    names: list[str]
    get: Callable[[str], Any]
    n_layers: int

    def by_leaf(self, leaf: str) -> dict[str, Any]:
        return {n: self.get(n) for n in self.names if n.endswith(leaf + ".weight") or n.endswith(leaf)}

    def layer_tensors(self, li: int, leaf: str) -> Any | None:
        for n in self.names:
            if f"layers.{li}.{leaf}" in n and n.endswith(".weight"):
                return self.get(n)
        return None


def _layers_text(nums: list[int]) -> str:
    nums = sorted(set(nums))
    if not nums:
        return "-"
    if len(nums) == 1:
        return f"layers.{nums[0]}"
    if nums == list(range(nums[0], nums[-1] + 1)):
        return f"layers.{nums[0]}–{nums[-1]}"
    return "layers." + ",".join(str(n) for n in nums[:6]) + ("…" if len(nums) > 6 else "")


def scan_super_weights(view: ModelView, k: int = 6, resid: dict[int, Any] | None = None) -> list[Finding]:
    mats = view.by_leaf("mlp.down_proj")
    if not mats:
        return []
    cands = D.super_weights(mats, k=k)
    if resid:
        cands = D.confirm_super_weights(cands, resid)
    strong = [c for c in cands if c.z >= 10]
    if not strong:
        return []
    top = strong[0]
    conf = min(0.95, 0.3 + 0.65 * min(1.0, (top.z - 10) / 40))
    if any(c.confirmed for c in strong):
        conf = max(conf, 0.9)
    sites = ", ".join(f"{c.tensor.replace('.weight', '')}[{c.index[0]},{c.index[1]}]" for c in strong[:3])
    return [
        Finding(
            site=sites,
            finding=f"{len(strong)} super-weight candidate{'s' if len(strong) != 1 else ''}: max z = {top.z:.3g} (|w| / tensor std), {top.ratio_to_next:.3g}× the next entry" + (f"; activation spike {'confirmed' if top.confirmed else 'not seen'}" if top.confirmed is not None else ""),
            recipe="pin",
            effect="protect them: a later laser / quantize / merge that touches them refuses unless --force",
            confidence=conf,
            basis="Yu et al. 2024",
            data={"candidates": strong},
        )
    ]


def scan_alpha(view: ModelView, leaves: tuple[str, ...] = ("mlp.down_proj",), deep: bool = False) -> list[Finding]:
    mats: dict[str, Any] = {}
    if deep:
        for n in view.names:
            a = view.get(n)
            if a.ndim == 2 and min(a.shape) >= 10 and jnp.issubdtype(a.dtype, jnp.floating):
                mats[n] = a
    else:
        for leaf in leaves:
            mats.update(view.by_leaf(leaf))
    rows = D.alpha_scan(mats)
    low = [r for r in rows if r.flag == "α < 2"]
    high = [r for r in rows if r.flag == "α > 6"]
    out = []
    if low:
        nums = [layer_number(r.tensor) for r in low if layer_number(r.tensor) is not None]
        leaf = low[0].tensor.split("layers.")[-1].split(".", 1)[-1].replace(".weight", "") if "layers." in low[0].tensor else low[0].tensor
        out.append(Finding(f"{_layers_text(nums)} {leaf}", f"{len(low)} matrices with α < 2 (over-correlated tail; min α = {min(r.fit.alpha for r in low):.3g})", "laser", "rank truncation may move α into the healthy band; scan keep-fractions first", 0.45, "Martin & Mahoney; Sharma et al. 2023", {"rows": low}))
    if high:
        nums = [layer_number(r.tensor) for r in high if layer_number(r.tensor) is not None]
        leaf = high[0].tensor.split("layers.")[-1].split(".", 1)[-1].replace(".weight", "") if "layers." in high[0].tensor else high[0].tensor
        out.append(Finding(f"{_layers_text(nums)} {leaf}", f"{len(high)} matrices with α > 6 (under-trained / random-like tail; max α = {max(r.fit.alpha for r in high):.3g})", "alpha", "no edit; these matrices look untrained — more data or merging from a trained sibling, not surgery", 0.35, "Martin & Mahoney", {"rows": high}))
    return out


def scan_loop_directions(view: ModelView) -> list[Finding]:
    mats = view.by_leaf("mlp.down_proj")
    mats.update(view.by_leaf("self_attn.o_proj"))
    shared = D.shared_output_directions(mats)
    if not shared:
        return []
    s = shared[0]
    nums = sorted({ln for ln in (layer_number(s.a), layer_number(s.b)) if ln is not None})
    conf = min(0.95, s.cosine**2 * (0.5 + min(1.0, 2 * min(s.share_a, s.share_b))))
    return [
        Finding(
            site=f"{s.a.replace('.weight', '')} + {s.b.replace('.weight', '')}",
            finding=f"share a dominant output direction (cos = {s.cosine:.3g}; energy share {s.share_a:.1%} / {s.share_b:.1%})" + (f"; {len(shared) - 1} more pair{'s' if len(shared) > 2 else ''}" if len(shared) > 1 else ""),
            recipe="remove-direction",
            effect=f"orthogonalise {_layers_text(nums)} against the direction (loop fix); scan reports the energy each matrix holds along it",
            confidence=conf,
            basis="Takehi et al. 2026; Arditi et al. 2024",
            data={"pairs": shared},
        )
    ]


def scan_dormant(view: ModelView, mlp_acts: dict[int, Any] | None = None, tau: float = 0.025) -> list[Finding]:
    found: dict[int, Any] = {}
    total_units = 0
    if mlp_acts:
        for li, acts in mlp_acts.items():
            idx, _ = D.dormant_units(acts, tau)
            total_units += acts.shape[1]
            if idx.size:
                found[li] = idx
        how = f"normalised activation ≤ {tau} on the prompt set"
    else:
        for li in range(view.n_layers):
            up = view.layer_tensors(li, "mlp.up_proj")
            down = view.layer_tensors(li, "mlp.down_proj")
            if up is None or down is None:
                continue
            gate = view.layer_tensors(li, "mlp.gate_proj")
            idx = D.silent_units(gate, up, down)
            total_units += up.shape[0]
            if idx.size:
                found[li] = idx
        how = "near-zero input rows / output column (weight-only proxy; run with activations to confirm)"
    if not found:
        return []
    n = sum(v.size for v in found.values())
    frac = n / max(1, total_units)
    conf = min(0.9, 0.5 + 5 * frac) if mlp_acts else min(0.8, 0.4 + 5 * frac)
    return [
        Finding(
            site=f"{_layers_text(list(found))} mlp",
            finding=f"{n} dormant MLP unit{'s' if n != 1 else ''} ({frac:.1%} of units): {how}",
            recipe="reinit-dormant",
            effect="re-initialise their input rows and zero their output columns (function-preserving at reset); frees capacity for further training",
            confidence=conf,
            basis="Sokar et al. 2023; Dohare et al. 2024",
            data={"units": found},
        )
    ]


def scan_outlier_channels(view: ModelView, k: float = 20.0) -> list[Finding]:
    out = []
    for name, w in view.by_leaf("mlp.down_proj").items():
        d = outliers(w, k=k, axis="row")  # rows of down_proj = residual channels written
        if d["channels"]:
            ch = d["channels"][0]
            out.append(Finding(f"{name.replace('.weight', '')} row {ch[0]}", f"{len(d['channels'])} output channel{'s' if len(d['channels']) != 1 else ''} with max|w| > {k:g}× the median channel (top: {ch[2]:.3g}×)", "outliers", "salient-channel / massive-activation candidates: keep in higher precision when quantising; inspect with `heat`", min(0.6, 0.2 + ch[2] / 200), "Sun et al. 2024; Xiao et al. 2023"))
    return out[:3]


def scan_massive(resid: dict[int, Any], attn: list[Any] | None) -> list[Finding]:
    out = []
    ms = D.massive_activations(resid)
    if ms:
        m = ms[0]
        out.append(Finding(f"layers.{m.layer} resid token {m.token} channel {m.channel}", f"massive activation {m.value:.3g} ({m.ratio:.3g}× the layer median |activation|); {len(ms)} found", "massive", "expected in trained LLMs (attention-sink carriers); protect the channel when quantising; do not zero", min(0.8, 0.3 + m.ratio / 1000), "Sun et al. 2024"))
    if attn:
        sinks = D.attention_sinks(attn)
        strong = [(li, f) for li, f in sinks if f > 0.5]
        if strong:
            out.append(Finding(_layers_text([li for li, _ in strong]), f"attention sink: {max(f for _, f in strong):.0%} of attention goes to position 0 in {len(strong)} layer{'s' if len(strong) != 1 else ''}", "massive", "normal for trained models; relevant to KV-cache eviction, not a surgery target", 0.3, "Xiao et al. 2023"))
    return out


def doctor(view: ModelView, deep: bool = False, resid: dict[int, Any] | None = None, mlp_acts: dict[int, Any] | None = None, attn: list[Any] | None = None) -> list[Finding]:
    findings: list[Finding] = []
    findings += scan_super_weights(view, resid=resid)
    findings += scan_loop_directions(view)
    findings += scan_dormant(view, mlp_acts)
    findings += scan_alpha(view, deep=deep)
    findings += scan_outlier_channels(view)
    if resid:
        findings += scan_massive(resid, attn)
    findings.sort(key=lambda f: -f.confidence)
    return findings
