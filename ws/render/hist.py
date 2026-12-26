"""Terminal histogram with unicode bars."""
from __future__ import annotations

import math

import numpy as np

from ..backend import to_host
from . import fmt, get_console

BLOCKS = " ▏▎▍▌▋▊▉█"


def bar(frac: float, width: int) -> str:
    frac = max(0.0, min(1.0, frac))
    full = int(frac * width)
    rem = frac * width - full
    s = "█" * full
    if full < width:
        s += BLOCKS[int(rem * 8)]
    return s.ljust(width)


def histogram(values, bins: int = 40, log: bool = False, width: int = 50, title: str | None = None) -> str:
    """Display boundary: values are converted to host NumPy before binning."""
    v = to_host(values).astype(np.float64).ravel()
    v = v[np.isfinite(v)]
    lines: list[str] = []
    if title:
        lines.append(title)
    if v.size == 0:
        lines.append("  (no finite values)")
        return "\n".join(lines)
    counts, edges = np.histogram(v, bins=bins)
    if log:
        heights = np.log10(counts + 1)
        label = "log10(count+1)"
    else:
        heights = counts.astype(np.float64)
        label = "count"
    top = heights.max() if heights.max() > 0 else 1.0
    lines.append(f"  n={v.size:,}  min={fmt(v.min())}  max={fmt(v.max())}  mean={fmt(v.mean())}  std={fmt(v.std())}  bars: {label}")
    ew = max(len(fmt(e)) for e in edges)
    for i, c in enumerate(counts):
        lo, hi = fmt(edges[i]), fmt(edges[i + 1])
        lines.append(f"  {lo:>{ew}} … {hi:>{ew}} │{bar(heights[i] / top, width)}│ {int(c):,}")
    return "\n".join(lines)


def print_histogram(values, **kw) -> None:
    get_console().print(histogram(values, **kw), markup=False, highlight=False)


def sparkline(values, width: int = 40) -> str:
    v = to_host(values).astype(np.float64)
    if v.size == 0:
        return ""
    if v.size > width:
        idx = np.linspace(0, v.size - 1, width).astype(int)
        v = v[idx]
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    ramp = "▁▂▃▄▅▆▇█"
    if hi - lo < 1e-12:
        return ramp[0] * v.size
    out = []
    for x in v:
        k = int((x - lo) / (hi - lo) * (len(ramp) - 1)) if math.isfinite(x) else 0
        out.append(ramp[k])
    return "".join(out)
