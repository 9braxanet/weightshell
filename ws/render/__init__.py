"""Rendering helpers shared by the CLI and the shell.

Both front ends print through the same rich Console so their output is identical.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Any

from rich.console import Console

_console: Console | None = None


def get_console() -> Console:
    global _console
    if _console is None:
        width = None
        if not sys.stdout.isatty() and "COLUMNS" not in os.environ:
            width = 160  # piped / scripted output: wide enough that tables do not wrap
        _console = Console(highlight=False, emoji=False, soft_wrap=False, width=width)
    return _console


def set_console(console: Console | None) -> None:
    global _console
    _console = console


def out(*args: Any, **kw: Any) -> None:
    """Print through the shared console.  Markup is off unless asked for, so tensor
    addresses like w[0:4] and runner tags like [mlx] print literally."""
    kw.setdefault("markup", False)
    get_console().print(*args, **kw)


def fmt(x: Any) -> str:
    """4 significant figures for floats; thousands separators for ints.  0-d arrays (jax or
    NumPy scalars) are converted with `.item()` first."""
    if x is None:
        return "-"
    if getattr(x, "ndim", None) == 0 and hasattr(x, "item"):
        x = x.item()
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return f"{x:,}"
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(xf):
        return "nan"
    if math.isinf(xf):
        return "inf" if xf > 0 else "-inf"
    if xf == 0:
        return "0"
    if abs(xf) >= 1e4 or abs(xf) < 1e-3:
        return f"{xf:.4g}"
    s = f"{xf:.4g}"
    return s


def fmt_int(n: Any) -> str:
    return f"{int(n):,}"


def fmt_pct(frac: float) -> str:
    return f"{100.0 * frac:.3g}%"


def fmt_shape(shape: Any) -> str:
    return "(" + ", ".join(str(int(s)) for s in shape) + ")" if shape is not None else "-"


def human_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


__all__ = ["get_console", "set_console", "out", "fmt", "fmt_int", "fmt_pct", "fmt_shape", "human_bytes", "sys"]
