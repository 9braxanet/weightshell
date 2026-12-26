"""Staged edit → diff → commit → undo / redo → snapshot / rollback.

`Session` owns the open models, the current model, saved selections and the
command recorder.  Everything that mutates a model's committed state goes
through `commit`, `undo`, `redo` and `rollback` here, so the history is always
consistent with the overlay held by the Model.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

from .backend import jnp
from .address import AddressError, Selection, parse_selection
from .patch import Patch, TensorDelta, apply_delta, apply_dict_changes, dict_changes, make_delta
from .store import Model, cast_to_storage, is_float_dtype, open_model


class StagingError(Exception):
    pass


@dataclass
class DiffRow:
    name: str
    kind: str  # changed | new | deleted | reshaped
    elements: int
    numel: int
    fraction: float
    l2: float
    norm_before: float
    norm_after: float
    shape_before: tuple[int, ...] | None
    shape_after: tuple[int, ...] | None
    max_abs: float


# ---------------------------------------------------------------------------
# staging helpers used by write ops
# ---------------------------------------------------------------------------


def stage(model: Model, name: str, new, command: str, dtype: str | None = None) -> None:
    """Record `new` as the proposed value of `name` (fp32 for float tensors)."""
    new = jnp.asarray(new)
    if dtype is None:
        dtype = model.current_dtype(name) if name in model.current_names() else ("F32" if jnp.issubdtype(new.dtype, jnp.floating) else _np_st(new))
    if is_float_dtype(dtype):
        new = new.astype(jnp.float32)
    if name in model and tuple(model.get(name).shape) == tuple(new.shape) and dtype == model.dtype(name):
        # a bulk operation (merge, task-vector apply, …) that leaves this tensor exactly as committed
        # stages nothing for it; a re-stage back to the committed value clears the earlier staging
        if bool(jnp.array_equal(cast_to_storage(new, dtype), jnp.asarray(model.get(name)))):
            model.staged.tensors.pop(name, None)
            model.staged.dtypes.pop(name, None)
            return
    model.staged.tensors[name] = new
    model.staged.dtypes[name] = dtype
    if not model.staged.commands or model.staged.commands[-1] != command:
        model.staged.commands.append(command)


def stage_delete(model: Model, name: str, command: str) -> None:
    if name not in model.current_names():
        raise StagingError(f"{name} not found")
    model.staged.tensors[name] = None
    model.staged.dtypes[name] = model.current_dtype(name)
    if not model.staged.commands or model.staged.commands[-1] != command:
        model.staged.commands.append(command)


def _np_st(arr) -> str:
    from .store import storage_dtype_of

    return storage_dtype_of(arr)


def require_float(model: Model, name: str) -> None:
    st = model.current_dtype(name)
    if not is_float_dtype(st):
        raise StagingError(f"{name} is {st}; arithmetic edits need a float tensor — run `dequant {name}` first")


# ---------------------------------------------------------------------------
# diff
# ---------------------------------------------------------------------------


def _norm(a) -> float:
    return float(jnp.linalg.norm(a))


def _max_abs(a) -> float:
    return float(jnp.max(jnp.abs(a))) if a.size else 0.0


def diff_rows(model: Model) -> list[DiffRow]:
    rows: list[DiffRow] = []
    for name, new in model.staged.tensors.items():
        exists = name in model
        old = model.get(name) if exists else None
        if new is None:
            o = jnp.asarray(old, dtype=jnp.float64)
            rows.append(DiffRow(name, "deleted", o.size, o.size, 1.0, _norm(o), _norm(o), 0.0, tuple(o.shape), None, _max_abs(o)))
            continue
        st = model.staged.dtypes.get(name, "F32")
        newc = cast_to_storage(new, st).astype(jnp.float64)
        if old is None:
            rows.append(DiffRow(name, "new", newc.size, newc.size, 1.0, _norm(newc), 0.0, _norm(newc), None, tuple(newc.shape), _max_abs(newc)))
            continue
        o = jnp.asarray(old, dtype=jnp.float64)
        if o.shape != newc.shape:
            rows.append(DiffRow(name, "reshaped", newc.size, newc.size, 1.0, float(jnp.sqrt(jnp.sum(o**2) + jnp.sum(newc**2))), _norm(o), _norm(newc), tuple(o.shape), tuple(newc.shape), _max_abs(newc)))
            continue
        d = newc - o
        changed = int(jnp.count_nonzero(d))
        rows.append(
            DiffRow(
                name,
                "changed",
                changed,
                o.size,
                changed / o.size if o.size else 0.0,
                _norm(d),
                _norm(o),
                _norm(newc),
                tuple(o.shape),
                tuple(newc.shape),
                _max_abs(d),
            )
        )
    return rows


def current_total(model: Model) -> int:
    """Parameter count of the state including the staged edit."""
    return sum(int(math.prod(model.current_shape(n))) for n in model.current_names())


def staging_summary(model: Model) -> str:
    """`staged: 131,072 elements (0.016%) in 2 tensors · ‖Δ‖₂ = 3.21 · use diff / commit`"""
    rows = diff_rows(model)
    elements = sum(r.elements for r in rows)
    total = max(model.total_params(), current_total(model)) or 1
    l2 = math.sqrt(sum(r.l2**2 for r in rows))
    pct = 100.0 * elements / total
    n = len(rows)
    return f"staged: {elements:,} elements ({pct:.3g}%) in {n} tensor{'s' if n != 1 else ''} · ‖Δ‖₂ = {l2:.3g} · use diff / commit"


# ---------------------------------------------------------------------------
# commit / undo / redo
# ---------------------------------------------------------------------------


def pending_config_changes(model: Model) -> tuple[dict, dict]:
    return dict_changes(model.config_committed, model.config), dict_changes(model.metadata_committed, model.metadata)


def commit(model: Model, rationale: str = "") -> Patch:
    cfg_changes, meta_changes = pending_config_changes(model)
    if not model.staged and not cfg_changes and not meta_changes:
        raise StagingError("nothing staged")
    hash_before = model.content_hash()
    deltas: dict[str, TensorDelta] = {}
    for name, new in model.staged.tensors.items():
        exists = name in model
        old = model.get(name) if exists else None
        old_st = model.dtype(name) if exists else None
        if new is None:
            deltas[name] = make_delta(name, old, old_st, None, None)
        else:
            st = model.staged.dtypes.get(name, old_st or "F32")
            newc = cast_to_storage(new, st)
            d = make_delta(name, old, old_st, newc, st)
            if d.kind != "replace" and d.elements == 0:
                continue  # no-op
            deltas[name] = d
    commands = list(model.staged.commands)
    if not deltas and not cfg_changes and not meta_changes:
        model.staged = type(model.staged)()
        raise StagingError("staged edit is a no-op (no element changed); nothing committed")
    total = model.total_params()
    _apply_deltas(model, deltas, +1)
    hash_after = model.content_hash()
    patch = Patch.build(hash_before, hash_after, rationale, commands, deltas, total, cfg_changes, meta_changes)
    model.config_committed = json.loads(json.dumps(model.config))
    model.metadata_committed = dict(model.metadata)
    model.history.append(patch)
    model.redo.clear()
    model.staged = type(model.staged)()
    return patch


def _apply_deltas(model: Model, deltas: dict[str, TensorDelta], sign: int) -> None:
    for name, t in deltas.items():
        cur = model.get(name) if name in model else None
        st = model.dtype(name) if name in model else None
        new, new_st = apply_delta(t, cur, st, sign)
        if new is None:
            model._delete_committed(name)
        else:
            model._set_committed(name, new, new_st)


def apply_patch(model: Model, patch: Patch, sign: int) -> None:
    """Apply (sign=+1) or revert (sign=-1) a committed patch: tensors, config and metadata."""
    _apply_deltas(model, patch.tensors, sign)
    if patch.config_changes:
        model.config = apply_dict_changes(model.config, patch.config_changes, sign)
        model.config_committed = json.loads(json.dumps(model.config))
    if patch.metadata_changes:
        model.metadata = apply_dict_changes(model.metadata, patch.metadata_changes, sign)
        model.metadata_committed = dict(model.metadata)


def undo(model: Model) -> Patch:
    if model.staged:
        raise StagingError("there is a staged edit; `discard` or `commit` it before undo")
    if not model.history:
        raise StagingError("nothing to undo")
    patch = model.history.pop()
    apply_patch(model, patch, -1)
    model.redo.append(patch)
    return patch


def redo(model: Model) -> Patch:
    if model.staged:
        raise StagingError("there is a staged edit; `discard` or `commit` it before redo")
    if not model.redo:
        raise StagingError("nothing to redo")
    patch = model.redo.pop()
    apply_patch(model, patch, +1)
    model.history.append(patch)
    return patch


def discard(model: Model) -> int:
    """Drop the staged edit: staged tensors and pending config / metadata changes alike."""
    n = len(model.staged.tensors)
    model.staged = type(model.staged)()
    model.config = json.loads(json.dumps(model.config_committed))
    model.metadata = dict(model.metadata_committed)
    return n


# ---------------------------------------------------------------------------
# session
# ---------------------------------------------------------------------------


@dataclass
class Session:
    models: dict[str, Model] = field(default_factory=dict)
    current_name: str | None = None
    selections: dict[str, Selection] = field(default_factory=dict)
    importance: dict[str, Any] = field(default_factory=dict)  # model name → commands.circuits.Importance
    recording: Any = None  # open file handle while `record` is active
    record_path: str | None = None

    # -- models -------------------------------------------------------------
    def load(self, path: str, name: str | None = None) -> Model:
        m = open_model(path, name)
        base = m.name
        i = 2
        while m.name in self.models:
            m.name = f"{base}{i}"
            i += 1
        self.models[m.name] = m
        self.current_name = m.name
        return m

    @property
    def model(self) -> Model:
        if self.current_name is None:
            raise StagingError("no model loaded; use `load <path>`")
        return self.models[self.current_name]

    @property
    def current(self) -> Model | None:
        return self.models.get(self.current_name) if self.current_name else None

    def use(self, name: str) -> Model:
        if name not in self.models:
            raise StagingError(f"no model named {name!r}; open: {', '.join(self.models) or 'none'}")
        self.current_name = name
        return self.models[name]

    def get_model(self, name: str) -> Model:
        if name not in self.models:
            raise StagingError(f"no model named {name!r}; open: {', '.join(self.models) or 'none'}")
        return self.models[name]

    # -- selections ---------------------------------------------------------
    def select(self, text: str, model: Model | None = None) -> Selection:
        m = model or self.model
        try:
            return parse_selection(text, m.current_names(), self.selections)
        except AddressError as e:
            raise StagingError(str(e)) from e

    # -- snapshots ----------------------------------------------------------
    def snapshot(self, name: str) -> None:
        m = self.model
        if m.staged or any(pending_config_changes(m)):
            raise StagingError("there is a staged edit; `commit` or `discard` it before taking a snapshot")
        m.snapshots[name] = m.take_snapshot()

    def rollback(self, name: str) -> None:
        m = self.model
        if name not in m.snapshots:
            raise StagingError(f"no snapshot {name!r}; snapshots: {', '.join(m.snapshots) or 'none'}")
        m.restore_snapshot(m.snapshots[name])


__all__ = ["Session", "StagingError", "DiffRow", "stage", "stage_delete", "require_float", "diff_rows", "staging_summary", "commit", "undo", "redo", "discard", "apply_patch", "pending_config_changes"]
