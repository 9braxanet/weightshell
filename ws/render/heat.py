"""Terminal heatmap: block-mean downsampling, diverging blue–white–red (signed) or white–red (abs)."""
from __future__ import annotations

import numpy as np
from rich.text import Text

from ..backend import to_host
from . import fmt, get_console

RAMP = " ·░▒▓█"


def downsample(a, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Block-mean downsample a 2-D array to at most rows×cols.  Returns (grid, row_starts, col_starts).
    Display boundary: the array is converted to host NumPy first."""
    a = to_host(a).astype(np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2:
        a = a.reshape(a.shape[0], -1)
    r, c = a.shape
    rs = int(np.ceil(r / rows)) if r > rows else 1
    cs = int(np.ceil(c / cols)) if c > cols else 1
    nr, nc = int(np.ceil(r / rs)), int(np.ceil(c / cs))
    grid = np.zeros((nr, nc))
    for i in range(nr):
        blk = a[i * rs : (i + 1) * rs]
        for j in range(nc):
            grid[i, j] = np.nanmean(blk[:, j * cs : (j + 1) * cs])
    return grid, np.arange(nr) * rs, np.arange(nc) * cs


def _colour(t: float, signed: bool) -> str:
    """t in [-1,1] (signed) or [0,1] (abs) → rgb string."""
    if signed:
        if t < 0:
            k = min(1.0, -t)
            r, g, b = int(255 * (1 - k)), int(255 * (1 - k)), 255
        else:
            k = min(1.0, t)
            r, g, b = 255, int(255 * (1 - k)), int(255 * (1 - k))
    else:
        k = min(1.0, max(0.0, t))
        r, g, b = 255, int(255 * (1 - k)), int(255 * (1 - k))
    return f"rgb({r},{g},{b})"


def heatmap(a, rows: int = 48, cols: int = 96, use_abs: bool = False, title: str | None = None, row_offset: int = 0, col_offset: int = 0) -> Text:
    a = to_host(a)
    grid, rstart, cstart = downsample(a, rows, cols)
    if use_abs:
        grid = np.abs(grid)
    vmax = float(np.nanmax(np.abs(grid))) if grid.size else 0.0
    if vmax == 0:
        vmax = 1.0
    signed = not use_abs
    text = Text()
    if title:
        text.append(title + "\n", style="bold")
    gutter = max(len(str(int(rstart[-1] + row_offset))), 3) if len(rstart) else 3
    # column ticks every ~12 cells
    tick_line = " " * (gutter + 1)
    step = max(1, grid.shape[1] // 8)
    marks = []
    for j in range(0, grid.shape[1], step):
        marks.append((j, str(int(cstart[j] + col_offset))))
    line = list(tick_line + " " * grid.shape[1])
    for j, s in marks:
        for k, ch in enumerate(s):
            if gutter + 1 + j + k < len(line):
                line[gutter + 1 + j + k] = ch
    text.append("".join(line).rstrip() + "\n", style="dim")
    for i in range(grid.shape[0]):
        text.append(f"{int(rstart[i] + row_offset):>{gutter}} ", style="dim")
        for j in range(grid.shape[1]):
            v = grid[i, j] / vmax
            k = min(len(RAMP) - 1, int(abs(v) * (len(RAMP) - 1) + 0.999)) if abs(v) > 0 else 0
            glyph = RAMP[k]
            if signed:
                text.append(glyph, style=f"{_colour(v, True)} on white" if abs(v) > 0.02 else "on white")
            else:
                text.append(glyph, style=f"{_colour(abs(v), False)} on white")
        text.append("\n")
    scale = "white–red |x|" if use_abs else "blue (−) – white – red (+)"
    text.append(
        f"  shape {tuple(np.shape(a))} → {grid.shape[0]}×{grid.shape[1]} cells (block mean)  scale: {scale}  max|cell| = {fmt(vmax)}  glyph ∝ magnitude",
        style="dim",
    )
    return text


def print_heatmap(a, **kw) -> None:
    get_console().print(heatmap(a, **kw))
