"""Patch format, export / apply / diff.

A patch is a directory or a `.wsp` zip:

    patch.json      {id, created, model_hash_before, model_hash_after, rationale,
                     commands[], stats{tensors, elements, fraction, l2_delta}, tensors{...}}
    delta/<n>.npz   one file per tensor: sparse (indices + values) or dense delta,
                    or full old/new arrays for shape changes, creations and deletions.

Deltas are stored in float64 for F32/F64 tensors, float32 for F16/BF16 and int64 for
integer tensors, so that  old + delta  and  new - delta  are exact after casting back to
the storage dtype; export → apply therefore restores the edited checkpoint bit for bit.
Deltas are computed and applied with jnp (64-bit mode); the files are plain NumPy npz,
written and read through the host boundary, so patches made before the JAX port apply
unchanged.
"""
from __future__ import annotations

import datetime as _dt
import io
import json
import math
import os
import secrets
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .backend import Array, from_host, jnp, to_host
from .store import Model, StoreError, cast_to_storage, is_float_dtype

DENSE_THRESHOLD = 0.25  # store a dense delta when more than 25% of a tensor changed


class PatchError(Exception):
    pass


def delta_dtype(st: str) -> np.dtype:
    if st in ("F32", "F64"):
        return np.dtype("float64")
    if st in ("F16", "BF16"):
        return np.dtype("float32")
    return np.dtype("int64")


def _n(x) -> int:
    return int(x) if x is not None else 0


@dataclass
class TensorDelta:
    name: str
    kind: str  # sparse | dense | replace
    shape: tuple[int, ...]  # shape after the edit (None-equivalent () for delete)
    dtype: str  # storage dtype after the edit
    indices: Array | None = None  # flat int64 indices (sparse)
    delta: Array | None = None  # values at indices (sparse) or full-shape delta (dense)
    old: Array | None = None  # replace: full old array (None = tensor did not exist)
    new: Array | None = None  # replace: full new array (None = tensor deleted)
    old_shape: tuple[int, ...] | None = None
    old_dtype: str | None = None

    @property
    def elements(self) -> int:
        if self.kind == "sparse":
            return int(self.indices.shape[0])  # type: ignore[union-attr]
        if self.kind == "dense":
            return int(jnp.count_nonzero(self.delta))
        n_new = int(math.prod(self.shape)) if self.new is not None else 0
        n_old = int(math.prod(self.old_shape)) if self.old is not None and self.old_shape else 0
        return max(n_new, n_old)

    @property
    def l2(self) -> float:
        if self.kind in ("sparse", "dense"):
            return float(jnp.linalg.norm(jnp.asarray(self.delta, dtype=jnp.float64)))
        new = jnp.zeros(1) if self.new is None else jnp.asarray(self.new, dtype=jnp.float64).ravel()
        old = jnp.zeros(1) if self.old is None else jnp.asarray(self.old, dtype=jnp.float64).ravel()
        if new.shape == old.shape:
            return float(jnp.linalg.norm(new - old))
        return float(jnp.sqrt(jnp.sum(new**2) + jnp.sum(old**2)))

    def summary(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind, "shape": list(self.shape), "dtype": self.dtype, "elements": self.elements, "l2_delta": self.l2}
        if self.kind == "replace":
            d["old_shape"] = list(self.old_shape) if self.old_shape is not None else None
            d["old_dtype"] = self.old_dtype
            d["new_exists"] = self.new is not None
            d["old_exists"] = self.old is not None
        return d


@dataclass
class Patch:
    id: str
    created: str
    model_hash_before: str
    model_hash_after: str
    rationale: str
    commands: list[str]
    tensors: dict[str, TensorDelta]
    stats: dict[str, Any] = field(default_factory=dict)
    total_params: int = 0
    config_changes: dict[str, list] = field(default_factory=dict)  # key -> [before, after] (None = absent)
    metadata_changes: dict[str, list] = field(default_factory=dict)

    # -- construction --------------------------------------------------------
    @staticmethod
    def new_id() -> str:
        return secrets.token_hex(4)

    @classmethod
    def build(cls, model_hash_before: str, model_hash_after: str, rationale: str, commands: list[str], tensors: dict[str, TensorDelta], total_params: int, config_changes: dict | None = None, metadata_changes: dict | None = None) -> "Patch":
        p = cls(
            id=cls.new_id(),
            created=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            model_hash_before=model_hash_before,
            model_hash_after=model_hash_after,
            rationale=rationale,
            commands=list(commands),
            tensors=tensors,
            total_params=total_params,
            config_changes=dict(config_changes or {}),
            metadata_changes=dict(metadata_changes or {}),
        )
        p.compute_stats()
        return p

    def compute_stats(self) -> None:
        elements = sum(t.elements for t in self.tensors.values())
        l2 = math.sqrt(sum(t.l2**2 for t in self.tensors.values()))
        self.stats = {
            "tensors": len(self.tensors),
            "elements": int(elements),
            "fraction": (elements / self.total_params) if self.total_params else 0.0,
            "l2_delta": l2,
        }

    # -- serialisation -------------------------------------------------------
    def to_json(self) -> dict[str, Any]:
        return {
            "format": "weightshell-patch/1",
            "id": self.id,
            "created": self.created,
            "model_hash_before": self.model_hash_before,
            "model_hash_after": self.model_hash_after,
            "rationale": self.rationale,
            "commands": self.commands,
            "stats": self.stats,
            "total_params": self.total_params,
            "config_changes": self.config_changes,
            "metadata_changes": self.metadata_changes,
            "tensors": {n: t.summary() for n, t in self.tensors.items()},
        }

    def _delta_files(self) -> dict[str, bytes]:
        out: dict[str, bytes] = {}
        for i, (name, t) in enumerate(self.tensors.items()):
            arrays: dict[str, np.ndarray] = {}  # host copies: the file format is NumPy npz
            if t.kind == "sparse":
                arrays["indices"] = to_host(t.indices).astype(np.int64)
                arrays["values"] = to_host(t.delta)
            elif t.kind == "dense":
                arrays["delta"] = to_host(t.delta)
            else:
                if t.old is not None:
                    arrays["old"] = to_host(t.old)
                if t.new is not None:
                    arrays["new"] = to_host(t.new)
            buf = io.BytesIO()
            np.savez(buf, **arrays)
            out[f"delta/{i:04d}_{_safe(name)}.npz"] = buf.getvalue()
        return out

    def _file_index(self) -> dict[str, str]:
        return {name: f"delta/{i:04d}_{_safe(name)}.npz" for i, name in enumerate(self.tensors)}

    def export(self, path: str | Path) -> str:
        p = Path(path).expanduser()
        meta = self.to_json()
        meta["files"] = self._file_index()
        files = self._delta_files()
        if p.suffix == ".wsp":
            p.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr("patch.json", json.dumps(meta, indent=2))
                for fn, b in files.items():
                    z.writestr(fn, b)
        else:
            p.mkdir(parents=True, exist_ok=True)
            (p / "delta").mkdir(exist_ok=True)
            (p / "patch.json").write_text(json.dumps(meta, indent=2))
            for fn, b in files.items():
                (p / fn).write_bytes(b)
        return str(p)

    @classmethod
    def load(cls, path: str | Path) -> "Patch":
        p = Path(path).expanduser()
        if not p.exists():
            raise PatchError(f"{p} does not exist")
        raw: dict[str, bytes] = {}
        if p.is_dir():
            for q in p.rglob("*"):
                if q.is_file():
                    raw[q.relative_to(p).as_posix()] = q.read_bytes()
        else:
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if not n.endswith("/"):
                        raw[n] = z.read(n)
        if "patch.json" not in raw:
            raise PatchError(f"{p}: not a weightshell patch (no patch.json)")
        meta = json.loads(raw["patch.json"].decode("utf-8"))
        tensors: dict[str, TensorDelta] = {}
        for name, s in meta.get("tensors", {}).items():
            fn = meta["files"][name]
            with np.load(io.BytesIO(raw[fn]), allow_pickle=False) as z:
                arrays = {k: from_host(z[k]) for k in z.files}
            t = TensorDelta(name, s["kind"], tuple(s["shape"]), s["dtype"])
            if t.kind == "sparse":
                t.indices, t.delta = arrays["indices"], arrays["values"]
            elif t.kind == "dense":
                t.delta = arrays["delta"]
            else:
                t.old = arrays.get("old")
                t.new = arrays.get("new")
                t.old_shape = tuple(s["old_shape"]) if s.get("old_shape") is not None else None
                t.old_dtype = s.get("old_dtype")
            tensors[name] = t
        patch = cls(
            id=meta["id"],
            created=meta["created"],
            model_hash_before=meta["model_hash_before"],
            model_hash_after=meta["model_hash_after"],
            rationale=meta.get("rationale", ""),
            commands=list(meta.get("commands", [])),
            tensors=tensors,
            stats=meta.get("stats", {}),
            total_params=int(meta.get("total_params", 0)),
            config_changes=dict(meta.get("config_changes", {})),
            metadata_changes=dict(meta.get("metadata_changes", {})),
        )
        if not patch.stats:
            patch.compute_stats()
        return patch


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name)


# ---------------------------------------------------------------------------
# building deltas from (old, new) pairs
# ---------------------------------------------------------------------------


def make_delta(name: str, old, old_dtype: str | None, new, new_dtype: str | None) -> TensorDelta:
    """Build the delta that turns `old` into `new` (either may be None for create/delete)."""
    old = None if old is None else jnp.asarray(old)
    new = None if new is None else jnp.asarray(new)
    if old is None or new is None or old.shape != new.shape or old_dtype != new_dtype:
        return TensorDelta(
            name,
            "replace",
            tuple(new.shape) if new is not None else (),
            new_dtype or old_dtype or "F32",
            old=old,
            new=new,
            old_shape=None if old is None else tuple(old.shape),
            old_dtype=old_dtype,
        )
    dd = delta_dtype(new_dtype)
    d = new.astype(dd) - old.astype(dd)
    changed = jnp.flatnonzero(d)
    n = d.size
    if n and changed.shape[0] / n > DENSE_THRESHOLD:
        return TensorDelta(name, "dense", tuple(new.shape), new_dtype, delta=d)
    return TensorDelta(name, "sparse", tuple(new.shape), new_dtype, indices=changed.astype(jnp.int64), delta=d.ravel()[changed])


def apply_delta(t: TensorDelta, cur, st: str | None, sign: int = 1) -> tuple[Array | None, str]:
    """Return (new array, storage dtype) after applying `t` forward (sign=1) or backward (sign=-1)."""
    if t.kind == "replace":
        if sign == 1:
            return (None, t.dtype) if t.new is None else (jnp.asarray(t.new), t.dtype)
        return (None, t.old_dtype or t.dtype) if t.old is None else (jnp.asarray(t.old), t.old_dtype or t.dtype)
    if cur is None:
        raise PatchError(f"{t.name}: cannot apply a delta to a missing tensor")
    st = st or t.dtype
    dd = delta_dtype(st)
    cur = jnp.asarray(cur)
    work = cur.astype(dd)
    if t.kind == "sparse":
        work = work.reshape(-1).at[jnp.asarray(t.indices)].add(sign * jnp.asarray(t.delta, dtype=dd)).reshape(cur.shape)
    else:
        work = work + sign * jnp.asarray(t.delta, dtype=dd)
    return cast_to_storage(work, st), st


def dict_changes(before: dict, after: dict) -> dict[str, list]:
    """Top-level key diff: key -> [before, after] with None for absent keys."""
    out = {}
    for k in sorted(set(before) | set(after)):
        if before.get(k) != after.get(k):
            out[k] = [before.get(k), after.get(k)]
    return out


def apply_dict_changes(d: dict, changes: dict[str, list], sign: int) -> dict:
    out = dict(d)
    for k, (before, after) in changes.items():
        val = after if sign > 0 else before
        if val is None:
            out.pop(k, None)
        else:
            out[k] = val
    return out


# ---------------------------------------------------------------------------
# applying a patch to a model (staged), with shape checking
# ---------------------------------------------------------------------------


@dataclass
class ApplyReport:
    ok: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    shape_mismatch: list[tuple[str, tuple, tuple]] = field(default_factory=list)
    hash_match: bool = False
    applied: bool = False

    @property
    def clean(self) -> bool:
        return not self.missing and not self.shape_mismatch

    def overlap(self) -> float:
        n = len(self.ok) + len(self.missing) + len(self.shape_mismatch)
        return len(self.ok) / n if n else 1.0


def check_patch(model: Model, patch: Patch) -> ApplyReport:
    rep = ApplyReport(hash_match=(model.content_hash() == patch.model_hash_before))
    for name, t in patch.tensors.items():
        if t.kind == "replace":
            if t.old is None:  # creation
                rep.ok.append(name)
                continue
            if name not in model:
                rep.missing.append(name)
                continue
            if model.current_shape(name) != t.old_shape:
                rep.shape_mismatch.append((name, model.current_shape(name), t.old_shape))
                continue
            rep.ok.append(name)
            continue
        if name not in model:
            rep.missing.append(name)
        elif model.current_shape(name) != t.shape:
            rep.shape_mismatch.append((name, model.current_shape(name), t.shape))
        else:
            rep.ok.append(name)
    return rep


def stage_patch(model: Model, patch: Patch, dry_run: bool = False) -> ApplyReport:
    """Check shapes; if everything matches (and not dry_run) stage the patch as an edit."""
    rep = check_patch(model, patch)
    if dry_run or not rep.clean:
        return rep
    for name, t in patch.tensors.items():
        cur = model.current(name) if name in model.current_names() else None
        st = model.current_dtype(name) if cur is not None else None
        new, new_st = apply_delta(t, cur, st, +1)
        model.staged.tensors[name] = new
        model.staged.dtypes[name] = new_st
    model.staged.commands.append(f"patch apply {patch.id}")
    if patch.config_changes:
        model.config = apply_dict_changes(model.config, patch.config_changes, +1)
    if patch.metadata_changes:
        model.metadata = apply_dict_changes(model.metadata, patch.metadata_changes, +1)
    rep.applied = True
    return rep


# ---------------------------------------------------------------------------
# patch diff
# ---------------------------------------------------------------------------


def patch_diff(a: Patch, b: Patch) -> list[dict[str, Any]]:
    """Per-tensor comparison of two patches."""
    rows = []
    for name in sorted(set(a.tensors) | set(b.tensors)):
        ta, tb = a.tensors.get(name), b.tensors.get(name)
        row: dict[str, Any] = {"tensor": name, "in_a": ta is not None, "in_b": tb is not None}
        if ta is not None and tb is not None and ta.kind != "replace" and tb.kind != "replace" and ta.shape == tb.shape:
            da = _dense(ta)
            db = _dense(tb)
            ia = set(jnp.flatnonzero(da).tolist())
            ib = set(jnp.flatnonzero(db).tolist())
            union = len(ia | ib)
            row["overlap"] = (len(ia & ib) / union) if union else 1.0
            row["l2_a"] = float(jnp.linalg.norm(da))
            row["l2_b"] = float(jnp.linalg.norm(db))
            row["l2_diff"] = float(jnp.linalg.norm(da - db))
            na, nb = float(jnp.linalg.norm(da)), float(jnp.linalg.norm(db))
            row["cosine"] = float(jnp.dot(da, db) / (na * nb)) if na and nb else 0.0
        else:
            row["overlap"] = 0.0
            row["l2_a"] = ta.l2 if ta else 0.0
            row["l2_b"] = tb.l2 if tb else 0.0
            row["l2_diff"] = float("nan")
            row["cosine"] = float("nan")
        rows.append(row)
    return rows


def _dense(t: TensorDelta) -> Array:
    n = int(math.prod(t.shape))
    if t.kind == "dense":
        return jnp.asarray(t.delta, dtype=jnp.float64).ravel()
    return jnp.zeros(n, dtype=jnp.float64).at[jnp.asarray(t.indices)].set(jnp.asarray(t.delta, dtype=jnp.float64))


__all__ = ["Patch", "TensorDelta", "PatchError", "ApplyReport", "make_delta", "apply_delta", "check_patch", "stage_patch", "patch_diff", "StoreError", "is_float_dtype", "os"]
