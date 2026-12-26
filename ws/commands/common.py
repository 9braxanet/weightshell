"""Helpers shared by command modules: reading regions, staging results, vector specs."""
from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

import numpy as np

from ..address import AddressError, Item, Selection
from ..backend import Array, from_host, jnp
from ..ops.write import OpError
from ..render import fmt, get_console, out
from ..staging import StagingError, require_float, stage, staging_summary
from ..store import Model, StoreError, is_float_dtype
from . import UsageError

Errors = (UsageError, StagingError, StoreError, AddressError, OpError)


def argv_text(ns: Any) -> str:
    """The command line as typed (for patch `commands[]`)."""
    argv = getattr(ns, "_argv", None) or []
    return shlex.join(argv)


def region(model: Model, item: Item) -> Array:
    """Current (staged-aware) value of the addressed region."""
    return item.read(model.current(item.name))


def stage_region(model: Model, item: Item, value, command: str, force: bool = False) -> None:
    """Write `value` into the region of the current tensor and stage the whole tensor."""
    require_float(model, item.name)
    cur = model.current(item.name)
    new = item.write(cur, value)
    check_pins(model, item.name, cur, new, force)
    stage(model, item.name, new, command)


def check_pins(model: Model, name: str, old, new, force: bool) -> None:
    if force or not model.pins:
        return
    for pin in model.pins:
        if pin.name != name:
            continue
        if tuple(old.shape) != tuple(new.shape):
            raise StagingError(f"{pin.text} is pinned and the tensor would change shape; use --force to override")
        try:
            if not bool(jnp.array_equal(pin.read(jnp.asarray(old)), pin.read(jnp.asarray(new)))):
                raise StagingError(f"{pin.text} is pinned (protected); the edit would change it — use --force to override")
        except (IndexError, AddressError):  # pragma: no cover
            pass


def print_staged(model: Model) -> None:
    out(staging_summary(model))


def print_error(e: Exception) -> None:
    get_console().print(f"[red]error:[/red] {e}", markup=True, highlight=False)


def float_selection(sess, text: str, model: Model | None = None) -> Selection:
    sel = sess.select(text, model)
    m = model or sess.model
    for it in sel:
        if not is_float_dtype(m.current_dtype(it.name)):
            raise StagingError(f"{it.name} is {m.current_dtype(it.name)}; arithmetic edits need a float tensor — run `dequant {it.name}` first")
    return sel


def parse_float(text: str, what: str = "value") -> float:
    try:
        return float(text)
    except ValueError as e:
        raise UsageError(f"{what} must be a number, got {text!r}") from e


def load_vector(sess, spec: str, model: Model | None = None) -> Array:
    """A vector from: file.npy | file.npz[:key] | file.txt | @selection | tensor[slice].
    Files are read with NumPy (the I/O boundary) and converted."""
    m = model or sess.model
    s = spec.strip()
    p = Path(s.split(":")[0]).expanduser() if not s.startswith("@") else None
    if p is not None and p.exists() and p.is_file():
        suf = p.suffix.lower()
        if suf == ".npy":
            v = np.load(p)
        elif suf == ".npz":
            key = s.split(":", 1)[1] if ":" in s else None
            with np.load(p) as z:
                v = z[key] if key else z[z.files[0]]
        else:
            v = np.loadtxt(p)
        return _as_vector(v, spec)
    sel = sess.select(s, m)
    if len(sel) != 1:
        raise UsageError(f"{spec!r} resolves to {len(sel)} regions; a direction must be a single 1-D region")
    v = region(m, sel.items[0])
    return _as_vector(v, spec)


def _as_vector(v, spec: str) -> Array:
    v = jnp.squeeze(from_host(v, dtype=jnp.float64) if not isinstance(v, jnp.ndarray) else v.astype(jnp.float64))
    if v.ndim != 1:
        raise UsageError(f"{spec!r} has shape {tuple(v.shape)}; a direction must be 1-D (use a slice like tensor[:, 5])")
    return v


def parse_model_sel(sess, text: str) -> tuple[Model, str]:
    """`modelname:sel` → (model, sel); plain `sel` → (current, sel)."""
    if ":" in text and not text.startswith("@"):
        head, rest = text.split(":", 1)
        if head in sess.models:
            return sess.models[head], rest
    return sess.model, text


def describe_item(model: Model, item: Item) -> str:
    return f"{item.text}  {model.current_shape(item.name)} {model.current_dtype(item.name)}"


def bar_pct(frac: float) -> str:
    return f"{100.0 * frac:.3g}%"


def model_names_2d(model: Model) -> list[str]:
    return [n for n in model.current_names() if len(model.current_shape(n)) == 2 and is_float_dtype(model.current_dtype(n))]


def fmt_shape(shape) -> str:
    return "(" + ", ".join(str(int(s)) for s in shape) + ")" if shape is not None else "-"


__all__ = ["Errors", "argv_text", "region", "stage_region", "check_pins", "print_staged", "print_error", "float_selection", "parse_float", "load_vector", "parse_model_sel", "describe_item", "bar_pct", "model_names_2d", "fmt", "fmt_shape", "out"]
