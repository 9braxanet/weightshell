"""Checkpoint abstraction: lazy tensor access, formats, sharding, config.json, hashing, save.

A `Store` is a read-only view of a checkpoint on disk.  A `Model` is a Store
plus the session's committed edits (an overlay of modified / new tensors and a
set of deleted names), the staged edit, the edit history and snapshots.

Storage dtypes use the safetensors names: F32 F16 BF16 F64 I8 U8 I16 I32 I64 BOOL.
In memory tensors are jax arrays (see ws/backend.py); BF16 tensors are held as float32
and rounded to bfloat16 on commit / save; the storage dtype is remembered so `save`
writes them back as BF16.  NumPy appears only at the file boundary (safetensors / npz /
pt bytes, memmaps) and for content hashing, which runs over host bytes.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .backend import Array, from_host, jnp, to_host

# ---------------------------------------------------------------------------
# dtypes
# ---------------------------------------------------------------------------

ST_TO_NP: dict[str, np.dtype] = {
    "F64": np.dtype("float64"),
    "F32": np.dtype("float32"),
    "F16": np.dtype("float16"),
    "BF16": np.dtype("float32"),  # held as float32 in memory
    "I64": np.dtype("int64"),
    "I32": np.dtype("int32"),
    "I16": np.dtype("int16"),
    "I8": np.dtype("int8"),
    "U8": np.dtype("uint8"),
    "BOOL": np.dtype("bool"),
}
NP_TO_ST: dict[str, str] = {
    "float64": "F64",
    "float32": "F32",
    "float16": "F16",
    "int64": "I64",
    "int32": "I32",
    "int16": "I16",
    "int8": "I8",
    "uint8": "U8",
    "bool": "BOOL",
}
ST_ITEMSIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
FLOAT_DTYPES = {"F64", "F32", "F16", "BF16"}
INT_DTYPES = {"I64", "I32", "I16", "I8", "U8"}


def is_float_dtype(st: str) -> bool:
    return st in FLOAT_DTYPES


def bf16_bytes_to_f32(buf: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(buf, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)


def f32_to_bf16_bytes(arr) -> bytes:
    """Round-to-nearest-even float32 -> bfloat16 raw bytes (host side, for files)."""
    a = np.ascontiguousarray(to_host(arr), dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    rounding = ((u >> 16) & 1) + 0x7FFF
    out = ((u + rounding) >> 16).astype(np.uint16)
    # keep NaN as NaN
    nan = np.isnan(a)
    if nan.any():
        out = np.where(nan, np.uint16(0x7FC0), out)
    return out.tobytes()


def round_to_bf16(arr) -> Array:
    """Return a float32 array holding values exactly representable in bfloat16
    (round-to-nearest-even, as the file writer does)."""
    return jnp.asarray(arr, dtype=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)


def cast_to_storage(arr, st: str) -> Array:
    """Cast an in-memory array to the representation used for storage dtype `st`."""
    if st == "BF16":
        return round_to_bf16(arr)
    npdt = ST_TO_NP[st]
    a = jnp.asarray(arr)
    if st in INT_DTYPES:
        info = np.iinfo(npdt)
        if jnp.issubdtype(a.dtype, jnp.floating):
            a = jnp.rint(a)
        return jnp.clip(a, info.min, info.max).astype(npdt)
    return a.astype(npdt)


def to_storage_bytes(arr, st: str) -> bytes:
    """Raw little-endian bytes of `arr` in storage dtype `st` (host side)."""
    if st == "BF16":
        return f32_to_bf16_bytes(to_host(jnp.asarray(arr, dtype=jnp.float32)))
    return np.ascontiguousarray(to_host(cast_to_storage(arr, st))).tobytes()


def storage_dtype_of(arr) -> str:
    name = np.dtype(arr.dtype).name
    if name not in NP_TO_ST:
        raise StoreError(f"unsupported dtype {name}")
    return NP_TO_ST[name]


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


class StoreError(Exception):
    pass


# ---------------------------------------------------------------------------
# raw safetensors reader/writer (no framework dependency, bf16 aware)
# ---------------------------------------------------------------------------


@dataclass
class TensorInfo:
    name: str
    dtype: str  # storage dtype
    shape: tuple[int, ...]
    file: str  # file holding the data ("" for in-memory formats)
    offset: int = 0  # byte offset of the data inside that file
    nbytes: int = 0

    @property
    def numel(self) -> int:
        return int(math.prod(self.shape)) if self.shape else 1


class SafetensorsFile:
    def __init__(self, path: str | Path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n).decode("utf-8"))
        self.data_start = 8 + n
        self.metadata: dict[str, str] = header.pop("__metadata__", {}) or {}
        self.infos: dict[str, TensorInfo] = {}
        for name, h in header.items():
            b0, b1 = h["data_offsets"]
            self.infos[name] = TensorInfo(name, h["dtype"], tuple(h["shape"]), self.path, self.data_start + b0, b1 - b0)
        self._mm: np.memmap | None = None

    def _mmap(self) -> np.memmap:
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        return self._mm

    def read(self, name: str) -> np.ndarray:
        info = self.infos[name]
        mm = self._mmap()
        buf = mm[info.offset : info.offset + info.nbytes]
        if info.dtype == "BF16":
            return bf16_bytes_to_f32(buf, info.shape)
        arr = np.frombuffer(buf, dtype=ST_TO_NP[info.dtype]).reshape(info.shape)
        return arr.copy()  # detach from the mmap; never modify the file


def write_safetensors(path: str | Path, tensors: dict[str, tuple[Any, str]], metadata: dict[str, str] | None = None) -> None:
    """Write {name: (array, storage_dtype)} as a safetensors file (arrays may be jax or NumPy)."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr, st = tensors[name]
        b = to_storage_bytes(arr, st)
        header[name] = {"dtype": st, "shape": [int(d) for d in arr.shape], "data_offsets": [offset, offset + len(b)]}
        blobs.append(b)
        offset += len(b)
    hjson = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - len(hjson) % 8) % 8
    hjson += b" " * pad
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for b in blobs:
            f.write(b)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Store: read-only checkpoint
# ---------------------------------------------------------------------------

WEIGHT_SUFFIXES = (".safetensors", ".npz", ".pt", ".pth", ".bin")


def _torch():
    try:
        import torch  # type: ignore

        return torch
    except ImportError as e:  # pragma: no cover - depends on environment
        raise StoreError(
            "PyTorch checkpoints need torch, which is not installed. "
            "Install the extra with: pip install 'weightshell[torch]'  (or convert the file to safetensors)"
        ) from e


class Store:
    """Read-only, lazy view of a checkpoint (file or directory)."""

    def __init__(self, path: str | Path):
        self.path = str(Path(path).expanduser())
        self.format = ""  # safetensors | safetensors-sharded | npz | pt
        self.infos: dict[str, TensorInfo] = {}
        self.config: dict[str, Any] = {}
        self.metadata: dict[str, str] = {}
        self.shard_of: dict[str, str] = {}  # name -> shard filename (sharded only)
        self._st_files: dict[str, SafetensorsFile] = {}
        self._npz: Any = None
        self._pt: dict[str, Any] | None = None
        self._cache: dict[str, Array] = {}  # tensors converted to jax arrays on first access
        self.dir: str | None = None
        self._open()

    # -- opening ---------------------------------------------------------
    def _open(self) -> None:
        p = Path(self.path)
        if not p.exists():
            raise StoreError(f"{self.path} does not exist")
        if p.is_dir():
            self.dir = str(p)
            cfg = p / "config.json"
            if cfg.exists():
                with open(cfg) as f:
                    self.config = json.load(f)
            index = p / "model.safetensors.index.json"
            if not index.exists():
                idx = sorted(p.glob("*.safetensors.index.json"))
                index = idx[0] if idx else index
            if index.exists():
                self._open_sharded(index)
                return
            st = sorted(p.glob("*.safetensors"))
            if st:
                if len(st) == 1:
                    self._open_safetensors(st[0])
                else:
                    self._open_shards(st)
                return
            for suf in (".npz", ".pt", ".pth", ".bin"):
                files = sorted(p.glob("*" + suf))
                if files:
                    self._open_file(files[0])
                    return
            raise StoreError(f"{self.path}: no safetensors / npz / pt files found in directory")
        self._open_file(p)
        cfg = p.parent / "config.json"
        if cfg.exists():
            with open(cfg) as f:
                self.config = json.load(f)
            self.dir = str(p.parent)

    def _open_file(self, p: Path) -> None:
        suf = p.suffix.lower()
        if suf == ".safetensors":
            self._open_safetensors(p)
        elif suf == ".npz":
            self._open_npz(p)
        elif suf in (".pt", ".pth", ".bin"):
            self._open_pt(p)
        else:
            raise StoreError(f"{p}: unknown checkpoint format (expected .safetensors, .npz, .pt/.pth, or a directory)")

    def _open_safetensors(self, p: Path) -> None:
        self.format = "safetensors"
        sf = SafetensorsFile(p)
        self._st_files[str(p)] = sf
        self.metadata = dict(sf.metadata)
        self.infos = dict(sf.infos)

    def _open_shards(self, files: list[Path]) -> None:
        self.format = "safetensors-sharded"
        for p in files:
            sf = SafetensorsFile(p)
            self._st_files[str(p)] = sf
            self.metadata.update(sf.metadata)
            for name, info in sf.infos.items():
                self.infos[name] = info
                self.shard_of[name] = p.name

    def _open_sharded(self, index: Path) -> None:
        with open(index) as f:
            idx = json.load(f)
        weight_map: dict[str, str] = idx.get("weight_map", {})
        files = sorted({index.parent / fn for fn in weight_map.values()})
        self._open_shards(files)
        self.index_metadata = idx.get("metadata", {})

    def _open_npz(self, p: Path) -> None:
        self.format = "npz"
        self._npz = np.load(str(p), allow_pickle=False)
        for name in self._npz.files:
            arr = self._npz[name]  # NpzFile reads lazily per key; we need shape/dtype
            st = storage_dtype_of(arr)
            self.infos[name] = TensorInfo(name, st, tuple(arr.shape), str(p), 0, arr.nbytes)

    def _open_pt(self, p: Path) -> None:
        torch = _torch()
        self.format = "pt"
        obj = torch.load(str(p), map_location="cpu", weights_only=True)
        if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
            obj = obj["state_dict"]
        if not isinstance(obj, dict):
            raise StoreError(f"{p}: expected a state dict, got {type(obj).__name__}")
        self._pt = {}
        for name, t in obj.items():
            if not hasattr(t, "shape"):
                continue
            if t.dtype == torch.bfloat16:
                st = "BF16"
                arr = t.view(torch.int16).numpy().view(np.uint16)
                arr = bf16_bytes_to_f32(arr.tobytes(), tuple(t.shape))
            else:
                arr = t.numpy()
                st = storage_dtype_of(arr)
            self._pt[name] = arr
            self.infos[name] = TensorInfo(name, st, tuple(arr.shape), str(p), 0, arr.nbytes)

    # -- access ----------------------------------------------------------
    def names(self) -> list[str]:
        return sorted(self.infos)

    def __contains__(self, name: str) -> bool:
        return name in self.infos

    def get(self, name: str) -> Array:
        """The tensor as a jax array: read from disk and converted on first access, then cached."""
        arr = self._cache.get(name)
        if arr is None:
            arr = from_host(self._read_host(name))
            self._cache[name] = arr
        return arr

    def _read_host(self, name: str) -> np.ndarray:
        info = self.infos[name]
        if self.format.startswith("safetensors"):
            return self._st_files[info.file].read(name)
        if self.format == "npz":
            return np.asarray(self._npz[name])
        if self.format == "pt":
            assert self._pt is not None
            return self._pt[name]
        raise StoreError("store is not open")

    def storage_of(self, name: str) -> str:
        info = self.infos[name]
        where = os.path.basename(info.file) if info.file else self.format
        if self.format.startswith("safetensors"):
            return f"{where} @ {info.offset:,} ({info.nbytes:,} bytes)"
        return f"{where} ({info.nbytes:,} bytes)"

    def other_files(self) -> list[Path]:
        """Non-weight files in the checkpoint directory (tokenizer etc.), copied on save."""
        if not self.dir:
            return []
        out = []
        for p in Path(self.dir).iterdir():
            if p.is_file() and not p.name.endswith(WEIGHT_SUFFIXES) and not p.name.endswith(".index.json") and p.name != "config.json":
                out.append(p)
        return out


# ---------------------------------------------------------------------------
# hashing
# ---------------------------------------------------------------------------


def tensor_hash(arr, st: str) -> str:
    """Content hash over the host bytes of `arr` (dtype name, shape, then raw data)."""
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{st}:{[int(d) for d in arr.shape]}:".encode())
    h.update(np.ascontiguousarray(to_host(arr)).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Model: store + session state
# ---------------------------------------------------------------------------


@dataclass
class Staged:
    """The uncommitted edit: full proposed arrays per tensor (None = delete)."""

    tensors: dict[str, Array | None] = field(default_factory=dict)
    dtypes: dict[str, str] = field(default_factory=dict)  # storage dtype of new/changed tensors
    commands: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.tensors)


@dataclass
class Snapshot:
    overlay: dict[str, Array]
    dtypes: dict[str, str]
    shapes: dict[str, tuple[int, ...]]
    deleted: set[str]
    history: list
    redo: list
    config: dict
    metadata: dict
    pins: list = field(default_factory=list)
    config_committed: dict = field(default_factory=dict)
    metadata_committed: dict = field(default_factory=dict)


class Model:
    """A checkpoint plus the session's edits.  All arrays are jax arrays and therefore immutable."""

    def __init__(self, store: Store, name: str):
        self.store = store
        self.name = name
        self.config: dict[str, Any] = json.loads(json.dumps(store.config))
        self.metadata: dict[str, str] = dict(store.metadata)
        # config / metadata as of the last commit; `commit` records the difference in the patch
        self.config_committed: dict[str, Any] = json.loads(json.dumps(store.config))
        self.metadata_committed: dict[str, str] = dict(store.metadata)
        self.overlay: dict[str, Array] = {}
        self.dtypes: dict[str, str] = {n: i.dtype for n, i in store.infos.items()}
        self.shapes: dict[str, tuple[int, ...]] = {n: i.shape for n, i in store.infos.items()}
        self.deleted: set[str] = set()
        self.staged = Staged()
        self.history: list = []  # applied patches, oldest first
        self.redo: list = []
        self.snapshots: dict[str, Snapshot] = {}
        self._hash_cache: dict[str, str] = {}
        self.patched: set[str] = set()  # names touched by committed patches
        self.pins: list = []  # pinned regions (address.Item); writes that change them need --force
        self.task_vectors: dict[str, dict[str, Array]] = {}  # name -> {tensor: delta}

    # -- names / shapes ----------------------------------------------------
    def names(self) -> list[str]:
        return sorted(n for n in self.shapes if n not in self.deleted)

    def __contains__(self, name: str) -> bool:
        return name in self.shapes and name not in self.deleted

    def shape(self, name: str) -> tuple[int, ...]:
        self._check(name)
        return self.shapes[name]

    def dtype(self, name: str) -> str:
        self._check(name)
        return self.dtypes[name]

    def numel(self, name: str) -> int:
        s = self.shapes[name]
        return int(math.prod(s)) if s else 1

    def total_params(self) -> int:
        return sum(self.numel(n) for n in self.names())

    def _check(self, name: str) -> None:
        if name not in self:
            raise StoreError(f"{name} not found")

    # -- data --------------------------------------------------------------
    def get(self, name: str) -> Array:
        """Committed value (store + committed patches)."""
        self._check(name)
        if name in self.overlay:
            return self.overlay[name]
        return self.store.get(name)

    def current(self, name: str) -> Array:
        """Value including the staged edit."""
        if name in self.staged.tensors:
            v = self.staged.tensors[name]
            if v is None:
                raise StoreError(f"{name} is staged for deletion")
            return v
        return self.get(name)

    def current_names(self) -> list[str]:
        names = set(self.names())
        for n, v in self.staged.tensors.items():
            if v is None:
                names.discard(n)
            else:
                names.add(n)
        return sorted(names)

    def current_shape(self, name: str) -> tuple[int, ...]:
        if name in self.staged.tensors and self.staged.tensors[name] is not None:
            return tuple(self.staged.tensors[name].shape)  # type: ignore[union-attr]
        return self.shape(name)

    def current_dtype(self, name: str) -> str:
        if name in self.staged.dtypes:
            return self.staged.dtypes[name]
        return self.dtype(name)

    def storage_of(self, name: str) -> str:
        if name in self.staged.tensors:
            return "staged (uncommitted)"
        if name in self.overlay:
            return "session memory (committed patch)"
        return self.store.storage_of(name)

    # -- committed-state mutation (used by staging/patch machinery only) ---
    def _set_committed(self, name: str, arr, st: str) -> None:
        self.overlay[name] = jnp.asarray(arr)
        self.dtypes[name] = st
        self.shapes[name] = tuple(arr.shape)
        self.deleted.discard(name)
        self._hash_cache.pop(name, None)
        self.patched.add(name)

    def _delete_committed(self, name: str) -> None:
        self.overlay.pop(name, None)
        self.deleted.add(name)
        self._hash_cache.pop(name, None)
        self.patched.add(name)

    # -- hashing -----------------------------------------------------------
    def tensor_hash(self, name: str) -> str:
        if name not in self._hash_cache:
            self._hash_cache[name] = tensor_hash(self.get(name), self.dtypes[name])
        return self._hash_cache[name]

    def content_hash(self) -> str:
        h = hashlib.blake2b(digest_size=16)
        for n in self.names():
            h.update(f"{n}:{self.tensor_hash(n)}\n".encode())
        return h.hexdigest()

    # -- snapshots ---------------------------------------------------------
    def take_snapshot(self) -> Snapshot:
        return Snapshot(
            overlay=dict(self.overlay),
            dtypes=dict(self.dtypes),
            shapes=dict(self.shapes),
            deleted=set(self.deleted),
            history=list(self.history),
            redo=list(self.redo),
            config=json.loads(json.dumps(self.config)),
            metadata=dict(self.metadata),
            pins=list(self.pins),
            config_committed=json.loads(json.dumps(self.config_committed)),
            metadata_committed=dict(self.metadata_committed),
        )

    def restore_snapshot(self, s: Snapshot) -> None:
        self.overlay = dict(s.overlay)
        self.dtypes = dict(s.dtypes)
        self.shapes = dict(s.shapes)
        self.deleted = set(s.deleted)
        self.history = list(s.history)
        self.redo = list(s.redo)
        self.config = json.loads(json.dumps(s.config))
        self.metadata = dict(s.metadata)
        self.config_committed = json.loads(json.dumps(s.config_committed))
        self.metadata_committed = dict(s.metadata_committed)
        self.pins = list(s.pins)
        self.staged = Staged()
        self._hash_cache.clear()
        self.patched = set(self.overlay) | set(self.deleted)

    # -- save --------------------------------------------------------------
    def save(self, path: str | Path, patched_only: bool = False, shard_size: int | None = None) -> list[str]:
        """Write the committed state as a new checkpoint. Returns the files written."""
        out = Path(path).expanduser()
        src = Path(self.store.path).resolve()
        protected = {src} | {Path(i.file).resolve() for i in self.store.infos.values() if i.file}
        if self.store.dir:
            protected.add(Path(self.store.dir).resolve())
        if out.exists() and out.resolve() in protected:
            raise StoreError(f"refusing to overwrite the loaded checkpoint {out.resolve()}; save to a new location")
        names = self.names()
        if patched_only:
            names = [n for n in names if n in self.patched]
        meta = dict(self.metadata)
        meta.setdefault("format", "pt")
        suf = out.suffix.lower()
        if suf == ".safetensors":
            out.parent.mkdir(parents=True, exist_ok=True)
            write_safetensors(out, {n: (self.get(n), self.dtypes[n]) for n in names}, meta)
            return [str(out)]
        if suf == ".npz":
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(str(out), **{n: to_host(cast_to_storage(self.get(n), self.dtypes[n])) for n in names})
            return [str(out)]
        if suf in (".pt", ".pth"):
            torch = _torch()
            out.parent.mkdir(parents=True, exist_ok=True)
            sd = {}
            for n in names:
                arr = to_host(cast_to_storage(self.get(n), self.dtypes[n]))
                t = torch.from_numpy(np.ascontiguousarray(arr))
                if self.dtypes[n] == "BF16":
                    t = t.to(torch.bfloat16)
                sd[n] = t
            torch.save(sd, str(out))
            return [str(out)]
        # directory: safetensors (sharded if the source was, or if shard_size given) + config.json + other files
        out.mkdir(parents=True, exist_ok=True)
        written: list[str] = []
        if self.config:
            with open(out / "config.json", "w") as f:
                json.dump(self.config, f, indent=2)
            written.append(str(out / "config.json"))
        for p in self.store.other_files():
            shutil.copy2(p, out / p.name)
            written.append(str(out / p.name))
        groups = self._shard_groups(names, shard_size)
        if len(groups) == 1:
            fn = out / "model.safetensors"
            write_safetensors(fn, {n: (self.get(n), self.dtypes[n]) for n in groups[0][1]}, meta)
            written.append(str(fn))
            return written
        weight_map: dict[str, str] = {}
        total = 0
        for fname, group in groups:
            fn = out / fname
            write_safetensors(fn, {n: (self.get(n), self.dtypes[n]) for n in group}, meta)
            written.append(str(fn))
            for n in group:
                weight_map[n] = fname
                total += self.numel(n) * ST_ITEMSIZE[self.dtypes[n]]
        with open(out / "model.safetensors.index.json", "w") as f:
            json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)
        written.append(str(out / "model.safetensors.index.json"))
        return written

    def _shard_groups(self, names: list[str], shard_size: int | None) -> list[tuple[str, list[str]]]:
        if shard_size is None and self.store.shard_of:
            shards = sorted(set(self.store.shard_of.values()))
            groups: dict[str, list[str]] = {s: [] for s in shards}
            for n in names:
                groups[self.store.shard_of.get(n, shards[-1])].append(n)
            # keep the file numbering of the source
            return [(s, g) for s, g in groups.items() if g]
        if shard_size is None:
            return [("model.safetensors", list(names))]
        groups_list: list[list[str]] = [[]]
        size = 0
        for n in names:
            nb = self.numel(n) * ST_ITEMSIZE[self.dtypes[n]]
            if groups_list[-1] and size + nb > shard_size:
                groups_list.append([])
                size = 0
            groups_list[-1].append(n)
            size += nb
        k = len(groups_list)
        return [(f"model-{i + 1:05d}-of-{k:05d}.safetensors", g) for i, g in enumerate(groups_list)]


def open_model(path: str | Path, name: str | None = None) -> Model:
    store = Store(path)
    if name is None:
        p = Path(store.path)
        name = p.stem if p.is_file() else p.name
    return Model(store, name)

