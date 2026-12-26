"""Tensor addressing: paths, globs, NumPy slices, named selections, head/neuron resolvers.

Resolution rules (DESIGN §3):
  * the common `model.` prefix is optional:  layers.0.mlp.down_proj.weight ≡ model.layers.0.mlp.down_proj.weight
  * `.weight` is optional:  layers.0.mlp.down_proj  →  ...down_proj.weight  (if that tensor exists)
  * globs use fnmatch:  layers.*.self_attn.q_proj,  layers.1[0-9].*
  * a NumPy slice may follow the path:  layers.0.mlp.down_proj[:, 100:164]
  * `@name` refers to a saved selection
"""
from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .backend import Array, jax, jnp


class AddressError(Exception):
    pass


Index = tuple[Any, ...]  # tuple of slice / int / Ellipsis


@dataclass(frozen=True)
class Item:
    """One addressed region: a tensor name and an optional index tuple."""

    name: str
    index: Index | None = None
    index_text: str = ""

    @property
    def text(self) -> str:
        return self.name + (f"[{self.index_text}]" if self.index is not None else "")

    def read(self, arr):
        """The addressed region of `arr` (a view for NumPy input, a new jax array otherwise)."""
        if self.index is None:
            return arr
        self.check_bounds(tuple(arr.shape))
        return arr[self.index]

    def read_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        """Shape of the region for a tensor of `shape`, without materialising anything."""
        if self.index is None:
            return tuple(shape)
        self.check_bounds(tuple(shape))
        return tuple(jax.eval_shape(lambda: jnp.zeros(shape, dtype=jnp.float32)[self.index]).shape)

    def write(self, arr, value) -> Array:
        """Return a new array equal to `arr` with the region replaced by `value` (broadcast).
        Float tensors are written as float32."""
        a = jnp.asarray(arr)
        out = a.astype(jnp.float32) if jnp.issubdtype(a.dtype, jnp.floating) else a
        v = jnp.asarray(value)
        if self.index is None:
            if v.shape != out.shape and v.ndim != 0:
                raise AddressError(f"{self.name}: value shape {tuple(v.shape)} does not match tensor shape {tuple(out.shape)}")
            return jnp.broadcast_to(v, out.shape).astype(out.dtype)
        self.check_bounds(tuple(out.shape))
        return out.at[self.index].set(v.astype(out.dtype))

    def check_bounds(self, shape: tuple[int, ...]) -> None:
        """Raise AddressError for integer indices outside the tensor (jax would clamp them silently)."""
        idx = self.index
        if idx is None:
            return
        explicit = [p for p in idx if p is not Ellipsis]
        if len(explicit) > len(shape):
            raise AddressError(f"{self.text}: index out of range for shape {shape} (too many indices for array: array is {len(shape)}-dimensional, but {len(explicit)} were indexed)")
        axis = 0
        for p in idx:
            if p is Ellipsis:
                axis += len(shape) - len(explicit)
                continue
            if isinstance(p, int) and not -shape[axis] <= p < shape[axis]:
                raise AddressError(f"{self.text}: index out of range for shape {shape} (index {p} is out of bounds for axis {axis} with size {shape[axis]})")
            axis += 1

    def is_whole(self) -> bool:
        return self.index is None


@dataclass
class Selection:
    items: list[Item]
    text: str = ""

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)

    def names(self) -> list[str]:
        return [i.name for i in self.items]


# ---------------------------------------------------------------------------
# slice parsing
# ---------------------------------------------------------------------------

_SLICE_RE = re.compile(r"^(?P<path>[^\[\]]+)(?:\[(?P<idx>.*)\])?$")


def _parse_int(tok: str) -> int | None:
    tok = tok.strip()
    if tok == "":
        return None
    try:
        return int(tok)
    except ValueError as e:
        raise AddressError(f"bad index {tok!r}: expected an integer") from e


def parse_index(text: str) -> Index:
    parts = [p.strip() for p in text.split(",")]
    out: list[Any] = []
    for p in parts:
        if p == "...":
            out.append(Ellipsis)
        elif ":" in p:
            bits = p.split(":")
            if len(bits) > 3:
                raise AddressError(f"bad slice {p!r}")
            out.append(slice(*[_parse_int(b) for b in bits]))
        elif p == "":
            raise AddressError(f"empty index component in [{text}]")
        else:
            out.append(_parse_int(p))
    return tuple(out)


def index_to_text(idx: Index) -> str:
    bits = []
    for p in idx:
        if p is Ellipsis:
            bits.append("...")
        elif isinstance(p, slice):
            s = "" if p.start is None else str(p.start)
            e = "" if p.stop is None else str(p.stop)
            st = "" if p.step is None else ":" + str(p.step)
            bits.append(f"{s}:{e}{st}")
        else:
            bits.append(str(p))
    return ", ".join(bits)


def split_path(text: str) -> tuple[str, str | None]:
    m = _SLICE_RE.match(text.strip())
    if not m:
        raise AddressError(f"cannot parse address {text!r}")
    return m.group("path"), m.group("idx")


# ---------------------------------------------------------------------------
# name resolution
# ---------------------------------------------------------------------------

_GLOB_CHARS = set("*?[")


def _is_glob(s: str) -> bool:
    return any(c in _GLOB_CHARS for c in s)


def candidates(path: str) -> list[str]:
    """Spellings of `path` to try, in order of preference."""
    out = [path]
    if not path.startswith("model."):
        out.append("model." + path)
    if not path.endswith(".weight"):
        out.append(path + ".weight")
        if not path.startswith("model."):
            out.append("model." + path + ".weight")
    return out


def resolve_names(path: str, names: list[str]) -> list[str]:
    """Resolve a (possibly glob) path to tensor names, honouring the optional prefixes."""
    name_set = set(names)
    if _is_glob(path):
        out: list[str] = []
        for cand in candidates(path):
            out = sorted(n for n in names if fnmatch.fnmatchcase(n, cand))
            if out:
                return out
        raise AddressError(not_found_message(path, names))
    for cand in candidates(path):
        if cand in name_set:
            return [cand]
    # a module prefix (`layers.1`, `layers.1.mlp`) selects every tensor beneath it
    for cand in (path, "model." + path) if not path.startswith("model.") else (path,):
        under = sorted(n for n in names if n.startswith(cand + "."))
        if under:
            return under
    raise AddressError(not_found_message(path, names))


_NUM_RE = re.compile(r"^(?P<prefix>.*?\.)?(?P<num>\d+)(?P<rest>\..*)?$")


def not_found_message(path: str, names: list[str]) -> str:
    """`layers.99 not found; layers.0–27 exist` style message."""
    m = _NUM_RE.match(path)
    if m:
        prefix = m.group("prefix") or ""
        nums = set()
        for n in names:
            for cand in (prefix, "model." + prefix):
                if cand and n.startswith(cand):
                    tail = n[len(cand) :].split(".", 1)[0]
                    if tail.isdigit():
                        nums.add(int(tail))
        if nums and int(m.group("num")) not in nums:
            lo, hi = min(nums), max(nums)
            base = prefix.rstrip(".")
            return f"{path} not found; {base}.{lo}–{hi} exist"
    # suggest siblings under the longest existing module prefix
    parts = path.split(".")
    for k in range(len(parts) - 1, 0, -1):
        pre = ".".join(parts[:k]) + "."
        kids = set()
        for n in names:
            for cand in (pre, "model." + pre):
                if n.startswith(cand):
                    kids.add(n[len(cand) :].split(".", 1)[0])
        kids = sorted(kids)
        if kids:
            shown = ", ".join(kids[:12]) + (" …" if len(kids) > 12 else "")
            return f"{path} not found; {pre.rstrip('.')} has: {shown}"
    tops = sorted({n.split(".", 1)[0] for n in names})
    return f"{path} not found; top-level: {', '.join(tops[:12])}"


# ---------------------------------------------------------------------------
# selections
# ---------------------------------------------------------------------------


def parse_selection(text: str, names: list[str], saved: dict[str, Selection] | None = None) -> Selection:
    """Parse `text` into a Selection against the given tensor names."""
    text = text.strip()
    if not text:
        raise AddressError("empty selection")
    if text.startswith("@"):
        key = text[1:]
        if saved and key in saved:
            return saved[key]
        raise AddressError(f"no saved selection @{key}" + (f"; saved: {', '.join('@' + k for k in saved)}" if saved else ""))
    items: list[Item] = []
    for piece in _split_top_level(text):
        path, idx = split_path(piece)
        index = parse_index(idx) if idx is not None else None
        for n in resolve_names(path, names):
            items.append(Item(n, index, index_to_text(index) if index is not None else ""))
    return Selection(items, text)


def _split_top_level(text: str) -> list[str]:
    """Split on whitespace / commas that are not inside [...]."""
    out, cur, depth = [], [], 0
    for ch in text:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if depth == 0 and ch in " ,":
            if cur:
                out.append("".join(cur))
                cur = []
            continue
        cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


# ---------------------------------------------------------------------------
# config-driven resolvers: heads and neurons
# ---------------------------------------------------------------------------


@dataclass
class HeadGeometry:
    n_heads: int
    n_kv: int
    head_dim: int
    hidden: int

    @property
    def group(self) -> int:
        return max(1, self.n_heads // max(1, self.n_kv))


def head_geometry(config: dict, q_shape: tuple[int, ...] | None = None, k_shape: tuple[int, ...] | None = None) -> HeadGeometry:
    n_heads = config.get("num_attention_heads")
    if n_heads is None:
        raise AddressError("config.json has no num_attention_heads; cannot resolve heads")
    hidden = config.get("hidden_size") or (q_shape[1] if q_shape else None)
    head_dim = config.get("head_dim") or (q_shape[0] // n_heads if q_shape else (hidden // n_heads if hidden else None))
    if head_dim is None:
        raise AddressError("cannot infer head_dim: set head_dim or hidden_size in config.json")
    n_kv = config.get("num_key_value_heads") or (k_shape[0] // head_dim if k_shape else n_heads)
    return HeadGeometry(int(n_heads), int(n_kv), int(head_dim), int(hidden or n_heads * head_dim))


def find_layer_tensor(layer: str, leaf: str, names: list[str]) -> str:
    """Find `<...>layers.<L>.<leaf>.weight` for a layer address like `layers.15` or `15`."""
    layer = layer.strip()
    if layer.isdigit():
        layer = f"layers.{layer}"
    for cand in candidates(f"{layer}.{leaf}"):
        if cand in names:
            return cand
    raise AddressError(not_found_message(f"{layer}.{leaf}", names))


def layer_index(layer: str) -> int:
    m = re.search(r"(\d+)$", layer.strip())
    if not m:
        raise AddressError(f"{layer!r} is not a layer address (expected layers.N or N)")
    return int(m.group(1))


def select_heads(layer: str, h: int, names: list[str], config: dict, shapes: Callable[[str], tuple[int, ...]]) -> Selection:
    """q/k/v/o slices of attention head `h` of `layer`."""
    q = find_layer_tensor(layer, "self_attn.q_proj", names)
    k = find_layer_tensor(layer, "self_attn.k_proj", names)
    v = find_layer_tensor(layer, "self_attn.v_proj", names)
    o = find_layer_tensor(layer, "self_attn.o_proj", names)
    g = head_geometry(config, shapes(q), shapes(k))
    if not 0 <= h < g.n_heads:
        raise AddressError(f"head {h} out of range; heads 0–{g.n_heads - 1} exist")
    kv = h // g.group
    d = g.head_dim
    qs = slice(h * d, (h + 1) * d)
    ks = slice(kv * d, (kv + 1) * d)
    items = [
        Item(q, (qs, slice(None)), f"{qs.start}:{qs.stop}, :"),
        Item(k, (ks, slice(None)), f"{ks.start}:{ks.stop}, :"),
        Item(v, (ks, slice(None)), f"{ks.start}:{ks.stop}, :"),
        Item(o, (slice(None), qs), f":, {qs.start}:{qs.stop}"),
    ]
    return Selection(items, f"select heads {layer} h={h}")


def select_neuron(layer: str, i: int, names: list[str], shapes: Callable[[str], tuple[int, ...]]) -> Selection:
    """up/gate row and down column of MLP unit `i` of `layer`."""
    items: list[Item] = []
    for leaf in ("mlp.gate_proj", "mlp.up_proj"):
        try:
            n = find_layer_tensor(layer, leaf, names)
        except AddressError:
            continue
        inter = shapes(n)[0]
        if not 0 <= i < inter:
            raise AddressError(f"neuron {i} out of range; 0–{inter - 1} exist")
        items.append(Item(n, (i, slice(None)), f"{i}, :"))
    down = find_layer_tensor(layer, "mlp.down_proj", names)
    inter = shapes(down)[1]
    if not 0 <= i < inter:
        raise AddressError(f"neuron {i} out of range; 0–{inter - 1} exist")
    items.append(Item(down, (slice(None), i), f":, {i}"))
    return Selection(items, f"select neuron {layer} i={i}")


def module_tree(names: list[str], numel: Callable[[str], int]) -> dict:
    """Nested dict of the dotted hierarchy with parameter counts.  Leaves have key '__leaf__'."""
    root: dict = {"__params__": 0, "__children__": {}}
    for n in names:
        node = root
        node["__params__"] += numel(n)
        for part in n.split("."):
            node = node["__children__"].setdefault(part, {"__params__": 0, "__children__": {}})
            node["__params__"] += numel(n)
        node["__leaf__"] = n
    return root


def strip_prefix(name: str) -> str:
    return name[6:] if name.startswith("model.") else name


__all__ = [
    "AddressError",
    "Item",
    "Selection",
    "parse_selection",
    "parse_index",
    "resolve_names",
    "select_heads",
    "select_neuron",
    "head_geometry",
    "HeadGeometry",
    "find_layer_tensor",
    "layer_index",
    "module_tree",
    "not_found_message",
    "field",
]
