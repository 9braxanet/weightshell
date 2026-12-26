"""Extrapolation recipes: task-vector make/apply/list, extrapolate (ExPO), grow depth/width,
evolve merge.  (merge --method linear|ties|dare|stock|soup lives in commands/write.py.)"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import tempfile
from pathlib import Path
from statistics import fmean
from typing import Any

from ..address import find_layer_tensor
from ..backend import jax, jnp, key, split
from ..ops import extrapolate as X
from ..ops.engineer import grow_width_mlp, parse_layer_range
from ..ops.read import layer_number
from ..render import fmt, fmt_pct, out
from ..render.tables import print_table
from ..staging import stage, stage_delete
from ..store import is_float_dtype
from . import UsageError, arg, command
from .common import argv_text, check_pins, print_staged
from .surgery import MODE, footer, mode, touched_line


# ---------------------------------------------------------------------------
# task vectors
# ---------------------------------------------------------------------------


@command("task-vector make", "τ = θ_tuned − θ_base, stored in the session under a name", "extrapolate", [arg("base"), arg("tuned"), arg("--name", default=None)], needs_model=False, completes="model")
def cmd_tv_make(sess, a):
    base, tuned = sess.get_model(a.base), sess.get_model(a.tuned)
    common = [n for n in base.current_names() if n in set(tuned.current_names()) and is_float_dtype(base.current_dtype(n))]
    tau = X.task_vector({n: base.current(n) for n in common}, {n: tuned.current(n) for n in common})
    name = a.name or f"{a.tuned}-{a.base}"
    target = sess.current or base
    target.task_vectors[name] = tau
    st = X.task_vector_stats(tau)
    out(f"task vector {name!r}: {st['tensors']} tensors, ‖τ‖₂ = {fmt(st['l2'])}, {fmt_pct(st['nonzero_fraction'])} of entries non-zero  (held in the session on {target.name}; apply with `task-vector apply {name} --scale k`)")
    skipped = len(set(base.current_names()) | set(tuned.current_names())) - len(tau)
    if skipped:
        out(f"  {skipped} tensors skipped (missing in one model or shape mismatch)")


@command("task-vector apply", "stage θ + scale·τ on the current model", "extrapolate", [arg("name"), arg("--scale", type=float, default=1.0), arg("--force", action="store_true")], completes="none")
def cmd_tv_apply(sess, a):
    m = sess.model
    tau = _find_tv(sess, a.name)
    cmd = argv_text(a)
    n = 0
    for name, d in tau.items():
        if name not in m.current_names():
            continue
        w = m.current(name)
        if w.shape != d.shape:
            continue
        new = X.apply_task_vector(w, d, a.scale)
        check_pins(m, name, w, new, a.force)
        stage(m, name, new, cmd)
        n += 1
    out(f"task-vector apply {a.name} × {a.scale:g}: {n} tensors")
    print_staged(m)


def _find_tv(sess, name):
    for m in sess.models.values():
        if name in m.task_vectors:
            return m.task_vectors[name]
    raise UsageError(f"no task vector {name!r}; make one with `task-vector make base tuned --name {name}`")


@command("task-vector list", "list task vectors held in the session", "extrapolate", needs_model=False, completes="none")
def cmd_tv_list(sess, a):
    rows = []
    for m in sess.models.values():
        for name, tau in m.task_vectors.items():
            st = X.task_vector_stats(tau)
            rows.append([name, m.name, st["tensors"], st["l2"], fmt_pct(st["nonzero_fraction"])])
    if not rows:
        out("no task vectors")
        return
    print_table(["name", "held on", "tensors", "‖τ‖₂", "non-zero"], rows)


# ---------------------------------------------------------------------------
# ExPO
# ---------------------------------------------------------------------------


@command("extrapolate", "ExPO: θ = θ_tuned + α(θ_tuned − θ_base), staged on the current model", "extrapolate", [arg("base"), arg("tuned"), arg("--alpha", type=float, default=0.5)] + MODE, completes="model")
def cmd_extrapolate(sess, a):
    m = sess.model
    apply = mode(a)
    base, tuned = sess.get_model(a.base), sess.get_model(a.tuned)
    names = [n for n in m.current_names() if n in set(base.current_names()) and n in set(tuned.current_names()) and is_float_dtype(m.current_dtype(n))]
    names = [n for n in names if base.current_shape(n) == tuned.current_shape(n) == m.current_shape(n)]
    if not names:
        raise UsageError("no tensors shared by the current model, base and tuned")
    b = {n: base.current(n) for n in names}
    t = {n: tuned.current(n) for n in names}
    rows = X.expo_scan(b, t, alphas=(0.0, a.alpha, 2 * a.alpha) if a.alpha > 0 else (0.0, 0.5, 1.0))
    alphas = list(rows[0].growth) if rows else []
    print_table(["layer", "‖θ_base‖", "‖θ_tuned − θ_base‖"] + [f"growth α={al:g}" for al in alphas], [[r.layer, r.base_norm, r.delta_norm] + [fmt_pct(r.growth[al]) for al in alphas] for r in rows], title=f"extrapolate {a.tuned} beyond {a.base}, α = {a.alpha:g}: relative distance from base per layer" + (" (scan)" if not apply else ""))
    if not apply:
        out("scan only · `--apply` stages θ_tuned + α(θ_tuned − θ_base) on the current model · basis: Zheng et al. 2024 (ExPO)")
        return
    cmd = argv_text(a)
    for n in names:
        new = X.expo(b[n], t[n], a.alpha)
        check_pins(m, n, m.current(n), new, a.force)
        stage(m, n, new, cmd)
    out(f"extrapolate  α={a.alpha:g}  touched {touched_line(m)}")
    footer(m, "Zheng et al. 2024 — stepping beyond the fine-tune along its own direction")


# ---------------------------------------------------------------------------
# grow depth / width
# ---------------------------------------------------------------------------


def _remap_loop(m, at: int, inserted: int) -> dict | None:
    """Shift a `weightshell.loop` spec past an insertion of `inserted` layers at `at`.
    Returns the new spec (None when there is none or it is unchanged); refuses when the
    insertion lands inside the looped block."""
    raw = m.metadata.get("weightshell.loop")
    if not raw:
        return None
    spec = json.loads(raw)
    ls, le = int(spec["start"]), int(spec["end"])
    if at >= le:
        out(f"loop spec {ls}:{le} unchanged (insertion at {at} is after the looped block)")
        return None
    if at <= ls:
        new = dict(spec, start=ls + inserted, end=le + inserted)
        out(f"loop spec {ls}:{le} → {new['start']}:{new['end']} (shifted past the inserted block)")
        return new
    raise UsageError(f"the inserted block at {at} would split the loop {ls}:{le}; `loop --clear` first and re-issue it after growing")


@command("grow depth", "depth up-scaling: duplicate layers a:b and insert the copy at c", "extrapolate", [arg("--copy", required=True, help="a:b (half-open)"), arg("--at", type=int, required=True)] + MODE, completes="none")
def cmd_grow_depth(sess, a):
    m = sess.model
    apply = mode(a)
    names = m.current_names()
    n_layers = int(m.config.get("num_hidden_layers") or (1 + max(layer_number(n) or 0 for n in names)))
    s, e = parse_layer_range(a.copy, n_layers)
    try:
        plan = X.grow_depth_plan(n_layers, s, e, a.at)
    except Exception as ex:
        raise UsageError(str(ex)) from ex
    rows = [[i, src, "copy" if (a.at <= i < a.at + (e - s)) else ("shift" if i != src else "")] for i, src in enumerate(plan)]
    print_table(["new layer", "from layer", "note"], rows, title=f"grow depth: {n_layers} → {len(plan)} layers (copy {s}:{e} at {a.at})" + (" (scan)" if not apply else ""))
    new_loop = _remap_loop(m, a.at, e - s)
    if not apply:
        out("scan only · `--apply` stages the new layer tensors and updates num_hidden_layers · basis: Kim et al. 2023 (SOLAR)")
        return
    cmd = argv_text(a)
    by_layer: dict[int, list[str]] = {}
    for n in names:
        li = layer_number(n)
        if li is not None:
            by_layer.setdefault(li, []).append(n)
    # stage from the highest new index down so nothing is read after being overwritten (reads come from committed state anyway)
    touched = 0
    for new_i in range(len(plan) - 1, -1, -1):
        src_i = plan[new_i]
        if new_i == src_i and new_i < a.at:
            continue
        for n in by_layer.get(src_i, []):
            target = X.rename_layer(n, new_i)
            stage(m, target, m.get(n), cmd, dtype=m.dtype(n))
            touched += 1
    m.config = dict(m.config, num_hidden_layers=len(plan))
    if new_loop is not None:
        m.metadata["weightshell.loop"] = json.dumps(new_loop)
    grow = json.loads(m.metadata.get("weightshell.grow", "[]"))
    grow.append({"copy": [s, e], "at": a.at, "layers_after": len(plan)})
    m.metadata["weightshell.grow"] = json.dumps(grow)
    out(f"grow depth  {touched} tensors staged  num_hidden_layers → {len(plan)}  (recorded in metadata weightshell.grow)")
    footer(m, "Kim et al. 2023 — duplicated blocks keep most of the function; train afterwards")


@command("grow width", "Net2Net widening of MLP layers to n units (function-preserving)", "extrapolate", [arg("sel", help="layer selection, e.g. layers.3 or layers.*"), arg("--to", type=int, required=True), arg("--seed", type=int, default=0)] + MODE, completes="layer")
def cmd_grow_width(sess, a):
    m = sess.model
    apply = mode(a)
    names = m.current_names()
    layers = sorted({layer_number(it.name) for it in _layer_selection(sess, a.sel) if layer_number(it.name) is not None})
    if not layers:
        raise UsageError(f"{a.sel}: no layers selected")
    rows = []
    cmd = argv_text(a)
    for li in layers:
        up_n = find_layer_tensor(f"layers.{li}", "mlp.up_proj", names)
        down_n = find_layer_tensor(f"layers.{li}", "mlp.down_proj", names)
        gate_n = None
        try:
            gate_n = find_layer_tensor(f"layers.{li}", "mlp.gate_proj", names)
        except Exception:
            pass
        up, down = m.current(up_n), m.current(down_n)
        gate = m.current(gate_n) if gate_n else None
        try:
            g2, u2, d2, mapping = grow_width_mlp(gate, up, down, a.to, a.seed + li)
        except Exception as ex:
            raise UsageError(str(ex)) from ex
        rows.append([f"layers.{li}", up.shape[0], a.to, a.to - up.shape[0], jnp.linalg.norm(down), jnp.linalg.norm(d2)])
        if apply:
            if gate_n:
                stage(m, gate_n, g2, cmd)
            stage(m, up_n, u2, cmd)
            stage(m, down_n, d2, cmd)
    print_table(["layer", "units", "→", "new units", "‖down‖ before", "‖down‖ after"], rows, title="grow width (Net2Net: duplicate units, split their output weights)" + (" (scan)" if not apply else ""))
    if not apply:
        out("scan only · `--apply` stages it · basis: Chen et al. 2015 (Net2Net)")
        return
    all_layers = {layer_number(n) for n in names if layer_number(n) is not None}
    if set(layers) == all_layers:
        m.config = dict(m.config, intermediate_size=a.to)
        out(f"intermediate_size → {a.to}")
    else:
        out(f"warning: only layers {layers} widened; intermediate_size left at {m.config.get('intermediate_size')} (standard loaders expect one width)")
    footer(m, "Chen et al. 2015 — duplicated units with split output weights compute the same function")


def _layer_selection(sess, text: str):
    """Accept a tensor selection, a layer address (layers.3, layers.*) or a bare layer number."""
    for cand in (text, f"{text}.mlp.up_proj", f"layers.{text}.mlp.up_proj"):
        try:
            return sess.select(cand)
        except Exception:
            continue
    raise UsageError(f"{text}: no layers selected (try layers.3 or layers.*)")


# ---------------------------------------------------------------------------
# evolve merge
# ---------------------------------------------------------------------------


@command("evolve merge", "evolutionary search over per-layer merge coefficients, scored by a metric command", "extrapolate", [arg("models", nargs="+"), arg("--metric", required=True, help="shell command; the candidate checkpoint path is appended; last number on stdout is the fitness (higher is better)"), arg("--gens", type=int, default=3), arg("--pop", type=int, default=6), arg("--seed", type=int, default=0), arg("--force", action="store_true")], completes="model")
def cmd_evolve_merge(sess, a):
    m = sess.model
    others = [sess.get_model(n) for n in a.models]
    names = [n for n in m.current_names() if is_float_dtype(m.current_dtype(n)) and all(n in set(o.current_names()) and o.current_shape(n) == m.current_shape(n) for o in others)]
    groups: dict[int, list[str]] = {}
    for n in names:
        li = layer_number(n)
        groups.setdefault(li if li is not None else -1, []).append(n)
    keys = sorted(groups)  # -1 = non-layer tensors
    rng = key(a.seed)  # every random draw below takes a fresh sub-key split from this
    k = len(others)

    def draw():
        nonlocal rng
        rng, sub = split(rng)
        return sub

    def build(coeffs) -> dict[str, Any]:
        outd = {}
        for gi, gkey in enumerate(keys):
            for n in groups[gkey]:
                outd[n] = X.merge_with_coefficients(m.current(n), [o.current(n) for o in others], coeffs[gi])
        return outd

    def score(coeffs) -> float:
        tensors = build(coeffs)
        with tempfile.TemporaryDirectory(prefix="ws-evolve-") as td:
            snap = m.take_snapshot()
            staged = m.staged
            try:
                m.staged = type(staged)()
                for n, v in tensors.items():
                    m._set_committed(n, v, m.dtype(n))
                m.save(td)
            finally:
                m.restore_snapshot(snap)
                m.staged = staged
            cmdline = shlex.split(a.metric) + [td]
            r = subprocess.run(cmdline, capture_output=True, text=True, check=False)
            nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", r.stdout)
            if r.returncode != 0 or not nums:
                raise UsageError(f"metric command failed (exit {r.returncode}): {r.stderr.strip()[:200] or r.stdout.strip()[:200]}")
            return float(nums[-1])

    pop = [jnp.clip(jax.random.uniform(draw(), (len(keys), k), dtype=jnp.float64) / k, 0, 1) for _ in range(a.pop)]
    pop[0] = jnp.full((len(keys), k), 1.0 / (k + 1), dtype=jnp.float64)  # uniform soup as a seed
    scored = [(score(c), c) for c in pop]
    scored.sort(key=lambda t: -t[0])
    out(f"gen 0: best {fmt(scored[0][0])}  mean {fmt(fmean(s for s, _ in scored))}  ({len(keys)} coefficient groups × {k} models, pop {a.pop})")
    for g in range(1, a.gens + 1):
        parents = scored[: max(2, a.pop // 3)]
        children = [X.mutate(parents[int(jax.random.randint(draw(), (), 0, len(parents)))][1], draw()) for _ in range(a.pop - len(parents))]
        scored = parents + [(score(c), c) for c in children]
        scored.sort(key=lambda t: -t[0])
        out(f"gen {g}: best {fmt(scored[0][0])}  mean {fmt(fmean(s for s, _ in scored))}")
    best_score, best = scored[0]
    rows = [[f"layers.{key}" if key >= 0 else "other", *[fmt(c) for c in best[gi]]] for gi, key in enumerate(keys)]
    print_table(["group"] + [f"c({o.name})" for o in others], rows[:40], title=f"best coefficients (fitness {fmt(best_score)})")
    cmd = argv_text(a)
    for n, v in build(best).items():
        check_pins(m, n, m.current(n), v, a.force)
        stage(m, n, v, cmd)
    footer(m, "Akiba et al. 2024 — per-layer coefficients found by evolutionary search on your metric")


__all__ = ["stage_delete", "Path"]
