"""Write commands (all staged): set scale add zero noise clip project-out lowrank graft merge quantize dequant."""
from __future__ import annotations

import json

from ..backend import Array, jnp
from ..ops import trace as TR
from ..ops import write as W
from ..render import fmt, fmt_pct, out
from ..render.tables import print_table
from ..staging import stage, stage_delete
from ..store import is_float_dtype
from . import UsageError, arg, command
from .common import argv_text, float_selection, load_vector, parse_float, parse_model_sel, print_staged, region, stage_region

FORCE = arg("--force", action="store_true", help="edit pinned weights anyway")


@command("set", "assign a constant or an expression over `x` (e.g. `x * 2`, `np.clip(x, -1, 1)`)", "write", [arg("sel"), arg("value"), FORCE])
def cmd_set(sess, a):
    m = sess.model
    cmd = argv_text(a)
    for it in float_selection(sess, a.sel):
        stage_region(m, it, W.set_value(region(m, it), a.value), cmd, a.force)
    print_staged(m)


@command("scale", "multiply by k", "write", [arg("sel"), arg("k"), FORCE])
def cmd_scale(sess, a):
    m = sess.model
    k = parse_float(a.k, "k")
    cmd = argv_text(a)
    for it in float_selection(sess, a.sel):
        stage_region(m, it, W.scale(region(m, it), k), cmd, a.force)
    print_staged(m)


@command("add", "add a constant, or a tensor region (`add <sel> @tensor` / `add <sel> other.tensor[...]`)", "write", [arg("sel"), arg("value"), FORCE])
def cmd_add(sess, a):
    m = sess.model
    cmd = argv_text(a)
    try:
        value: float | Array = float(a.value)
    except ValueError:
        src_model, src_sel = parse_model_sel(sess, a.value.lstrip("@") if a.value.startswith("@") and a.value[1:] not in sess.selections else a.value)
        ssel = sess.select(src_sel, src_model)
        if len(ssel) != 1:
            raise UsageError(f"{a.value!r} resolves to {len(ssel)} regions; `add` needs one")
        value = region(src_model, ssel.items[0]).astype(jnp.float32)
    for it in float_selection(sess, a.sel):
        stage_region(m, it, W.add(region(m, it), value), cmd, a.force)
    print_staged(m)


@command("zero", "set to zero", "write", [arg("sel"), FORCE])
def cmd_zero(sess, a):
    m = sess.model
    cmd = argv_text(a)
    for it in float_selection(sess, a.sel):
        stage_region(m, it, W.zero(region(m, it)), cmd, a.force)
    print_staged(m)


@command("noise", "add Gaussian noise", "write", [arg("sel"), arg("--std", type=float, required=True), arg("--seed", type=int, default=None), FORCE])
def cmd_noise(sess, a):
    m = sess.model
    cmd = argv_text(a)
    for i, it in enumerate(float_selection(sess, a.sel)):
        seed = None if a.seed is None else a.seed + i
        stage_region(m, it, W.noise(region(m, it), a.std, seed), cmd, a.force)
    print_staged(m)


@command("clip", "clip to [lo, hi]", "write", [arg("sel"), arg("lo"), arg("hi"), FORCE])
def cmd_clip(sess, a):
    m = sess.model
    lo, hi = parse_float(a.lo, "lo"), parse_float(a.hi, "hi")
    cmd = argv_text(a)
    for it in float_selection(sess, a.sel):
        stage_region(m, it, W.clip(region(m, it), lo, hi), cmd, a.force)
    print_staged(m)


def resolve_directions(sess, m, it, dir_spec, pca, axis):
    """Returns (directions (k×n), axis) for a project-out style command."""
    x = region(m, it)
    if x.ndim != 2:
        raise UsageError(f"{it.text} has shape {x.shape}; direction removal needs a 2-D matrix")
    if pca:
        ax = axis or "in"
        return W.principal_directions(x, pca, ax), ax
    if not dir_spec:
        raise UsageError("give a direction with --dir <file|tensor[slice]|@sel> or --pca k")
    v = load_vector(sess, dir_spec, m)
    ax = W.infer_axis(x.shape, v.size, axis)
    return v[None, :], ax


@command("project-out", "remove a direction: W ← W − (W v)vᵀ (axis in) or W ← W − v(vᵀW) (axis out)", "write", [arg("sel"), arg("--dir", dest="dir_spec", default=None, help="vector: file.npy/.npz/.txt, tensor[slice], or @sel"), arg("--pca", type=int, default=None, help="use the top-k principal directions of the selection"), arg("--axis", choices=["in", "out"], default=None), FORCE])
def cmd_project_out(sess, a):
    m = sess.model
    cmd = argv_text(a)
    for it in float_selection(sess, a.sel):
        x = region(m, it)
        vs, ax = resolve_directions(sess, m, it, a.dir_spec, a.pca, a.axis)
        before = sum(W.energy_along(x, v, ax) for v in vs)
        new = W.project_out_many(x, vs, ax)
        out(f"{it.text}: removed {len(vs)} direction{'s' if len(vs) != 1 else ''} on the {ax} axis; energy along them {fmt_pct(before)} → {fmt_pct(sum(W.energy_along(new, v, ax) for v in vs))}, ‖W‖ {fmt(jnp.linalg.norm(x))} → {fmt(jnp.linalg.norm(new))}")
        stage_region(m, it, new, cmd, a.force)
    print_staged(m)


@command("lowrank", "replace with the best rank-k approximation", "write", [arg("sel"), arg("k", type=int), FORCE])
def cmd_lowrank(sess, a):
    m = sess.model
    cmd = argv_text(a)
    for it in float_selection(sess, a.sel):
        x = region(m, it)
        new = W.lowrank(x, a.k)
        x64 = x.astype(jnp.float64)
        out(f"{it.text}: rank {min(x.shape)} → {min(a.k, min(x.shape))}, ‖W‖ {fmt(jnp.linalg.norm(x))} → {fmt(jnp.linalg.norm(new))}, residual {fmt_pct(float(jnp.linalg.norm(x64 - new) ** 2) / max(1e-30, float(jnp.linalg.norm(x64) ** 2)))} of energy")
        stage_region(m, it, new, cmd, a.force)
    print_staged(m)


@command("graft", "copy a tensor region from `model:sel` (or a sel of the current model) into dst", "write", [arg("src", help="src-model:sel or sel"), arg("dst"), arg("--allow-resize", action="store_true"), FORCE])
def cmd_graft(sess, a):
    m = sess.model
    cmd = argv_text(a)
    src_model, src_sel = parse_model_sel(sess, a.src)
    s = sess.select(src_sel, src_model)
    d = float_selection(sess, a.dst)
    if len(s) != len(d):
        raise UsageError(f"source resolves to {len(s)} regions, destination to {len(d)}; they must pair up")
    for si, di in zip(s, d):
        src = region(src_model, si)
        dst = region(m, di)
        new = W.graft(src, dst, a.allow_resize)
        stage_region(m, di, new, cmd, a.force)
        out(f"{src_model.name}:{si.text} {tuple(src.shape)} → {di.text} {tuple(dst.shape)}")
    print_staged(m)


@command("merge", "merge other model(s) into the current one: linear | ties | dare | stock | soup", "write", [arg("models", nargs="+", help="model name(s); an optional trailing selection restricts the merge"), arg("--method", choices=["linear", "ties", "dare", "stock", "soup", "fisher"], default="linear"), arg("--weight", type=float, default=0.5, help="linear: weight of B; ties/dare: scale of the merged task vector"), arg("--density", type=float, default=0.2, help="ties: fraction of entries kept"), arg("--drop", type=float, default=0.9, help="dare: drop rate"), arg("--seed", type=int, default=0), arg("--scan", action="store_true", help="report sign conflicts / norms, write nothing"), FORCE], completes="model")
def cmd_merge(sess, a):
    m = sess.model
    cmd = argv_text(a)
    names = list(a.models)
    path = None
    if names and names[-1] not in sess.models:
        path = names.pop()
    if not names:
        raise UsageError("give at least one other model name (see `models`)")
    others = [sess.get_model(n) for n in names]
    if a.method in ("linear",) and len(others) != 1:
        raise UsageError("linear merge takes exactly one other model")
    common = set(m.current_names())
    for o in others:
        common &= set(o.current_names())
    targets = sorted(n for n in common if is_float_dtype(m.current_dtype(n)))
    if path:
        targets = [n for n in targets if n in set(sess.select(path).names())]
    imps = None
    if a.method == "fisher":
        missing = [x.name for x in [m] + others if x.name not in sess.importance]
        if missing:
            raise UsageError(f"fisher merge needs an `importance` scan of every model (missing: {', '.join(missing)}); `use <model>` then `importance --method fisher` (or wanda) with the same prompts")
        imps = [sess.importance[x.name] for x in [m] + others]
        targets = [n for n in targets if all(n in im.scores for im in imps)]
        if not targets:
            raise UsageError("no tensor is scored in every model's importance scan")
    rows = []
    for n in targets:
        x = m.current(n)
        ys = [o.current(n) for o in others]
        if any(y.shape != x.shape for y in ys):
            rows.append([n, "shape mismatch — skipped", "", ""])
            continue
        if a.method == "linear":
            new = W.merge_linear(x, ys[0], a.weight)
        elif a.method == "ties":
            new = W.ties_merge(x, ys, a.weight, a.density)
        elif a.method == "dare":
            new = W.dare_merge(x, ys, a.weight, a.drop, a.seed)
        elif a.method == "stock":
            new = W.stock_merge(x, ys)
        elif a.method == "fisher":
            new = TR.fisher_merge([x] + ys, [im.scores[n] for im in imps])
        else:
            new = W.soup_merge([x] + ys)
        d = jnp.linalg.norm(new.astype(jnp.float64) - x.astype(jnp.float64))
        extra = ""
        if a.method == "ties":
            c = W.ties_conflicts(x, ys, a.density)
            extra = f"sign conflicts {fmt_pct(c['conflict_fraction'])} of touched"
        rows.append([n, fmt(jnp.linalg.norm(x)), fmt(d), extra])
        if not a.scan:
            stage(m, n, new, cmd)
    if a.scan or len(rows) <= 12:
        print_table(["tensor", "‖W‖", "‖Δ‖", "note"], rows, title=f"merge {a.method} ← {', '.join(names)}" + (" (scan)" if a.scan else ""))
    else:
        out(f"merge {a.method} ← {', '.join(names)}: {len(rows)} tensors")
    if not a.scan:
        print_staged(m)


@command("quantize", "symmetric group quantisation to int8 (4- or 8-bit levels) + a `.scales` tensor", "write", [arg("sel"), arg("--bits", type=int, choices=[4, 8], default=8), arg("--group", type=int, default=64), FORCE])
def cmd_quantize(sess, a):
    m = sess.model
    cmd = argv_text(a)
    sel = float_selection(sess, a.sel)
    for it in sel:
        if not it.is_whole():
            raise UsageError("quantize works on whole tensors")
        x = m.current(it.name)
        q, scales = W.quantize(x, a.bits, a.group)
        x64 = x.astype(jnp.float64)
        err = float(jnp.linalg.norm(W.dequantize(q, scales, a.group).astype(jnp.float64) - x64)) / max(1e-30, float(jnp.linalg.norm(x64)))
        stage(m, it.name, q, cmd, dtype="I8")
        stage(m, it.name + ".scales", scales, cmd, dtype="F32")
        quant = json.loads(m.metadata.get("weightshell.quant", "{}"))
        quant[it.name] = {"bits": a.bits, "group": a.group}
        m.metadata["weightshell.quant"] = json.dumps(quant)
        out(f"{it.name}: {a.bits}-bit symmetric, group {a.group}, {scales.size:,} scales, relative round-trip error {fmt(err)}")
    print_staged(m)


@command("dequant", "restore a quantised tensor to float32 from its `.scales`", "write", [arg("sel"), FORCE])
def cmd_dequant(sess, a):
    m = sess.model
    cmd = argv_text(a)
    sel = sess.select(a.sel)
    for it in sel:
        if is_float_dtype(m.current_dtype(it.name)):
            raise UsageError(f"{it.name} is already {m.current_dtype(it.name)}")
        sname = it.name + ".scales"
        if sname not in m.current_names():
            raise UsageError(f"{it.name}: no {sname} tensor; only weightshell-quantised tensors can be dequantised")
        quant = json.loads(m.metadata.get("weightshell.quant", "{}"))
        spec = quant.get(it.name, {"bits": 8, "group": 64})
        new = W.dequantize(m.current(it.name), m.current(sname), spec["group"])
        stage(m, it.name, new, cmd, dtype="F32")
        stage_delete(m, sname, cmd)
        quant.pop(it.name, None)
        m.metadata["weightshell.quant"] = json.dumps(quant)
        out(f"{it.name}: dequantised ({spec['bits']}-bit, group {spec['group']}) → F32")
    print_staged(m)
