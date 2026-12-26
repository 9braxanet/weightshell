"""Surgery recipes: remove-direction, laser, reinit-dormant, transplant, rank-one-edit, line-scale.
Each runs as --scan (report, nothing written; the default) or --apply (staged)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..address import find_layer_tensor, select_heads
from ..backend import from_host, jnp
from ..ops import diagnose as D
from ..ops import surgery as S
from ..ops.engineer import parse_layer_range
from ..ops.read import layer_number
from ..ops.spectrum import alpha_of
from ..ops.write import OpError
from ..render import fmt, fmt_pct, out
from ..render.tables import print_table
from ..staging import diff_rows, stage, staging_summary
from ..store import is_float_dtype
from . import UsageError, arg, command
from .common import argv_text, fmt_shape, float_selection, load_vector, model_names_2d, region, stage_region
from .diagnose import collect_activations, ACT_ARGS
from .write import resolve_directions

MODE = [arg("--scan", action="store_true", help="report candidates and expected effect; write nothing (default)"), arg("--apply", action="store_true", help="stage the edit"), arg("--force", action="store_true", help="edit pinned weights anyway")]


def mode(a) -> bool:
    """True → apply."""
    if a.scan and a.apply:
        raise UsageError("choose --scan or --apply")
    return bool(a.apply)


def footer(model, basis: str) -> None:
    out(f"  basis   {basis}")
    out(f"  {staging_summary(model)}")
    out('  staged · diff / commit -m "…" / discard')


def touched_line(model) -> str:
    rows = diff_rows(model)
    n = sum(r.elements for r in rows)
    return f"{n:,} elements ({fmt_pct(n / max(1, model.total_params()))} of weights) in {len(rows)} tensors"


# ---------------------------------------------------------------------------
# remove-direction
# ---------------------------------------------------------------------------


@command("remove-direction", "orthogonalise matrices against a direction (loop fix / refusal ablation)", "surgery", [arg("sel"), arg("--dir", dest="dir_spec", default=None), arg("--pca", type=int, default=None), arg("--axis", choices=["in", "out"], default=None)] + MODE)
def cmd_remove_direction(sess, a):
    m = sess.model
    apply = mode(a)
    sel = float_selection(sess, a.sel)
    rows = []
    cmd = argv_text(a)
    for it in sel:
        x = region(m, it)
        vs, ax = resolve_directions(sess, m, it, a.dir_spec, a.pca, a.axis or ("out" if a.dir_spec and x.ndim == 2 and x.shape[0] == x.shape[1] else None))
        sc = S.direction_scan(x, vs, ax)
        rows.append([it.text, ax, fmt_pct(sc["energy_share"]), sc["removed_norm"], sc["norm_before"], sc["norm_after"]])
        if apply:
            stage_region(m, it, S.remove_direction(x, vs, ax), cmd, a.force)
    print_table(["tensor", "axis", "energy along v", "‖removed‖", "‖W‖ before", "‖W‖ after"], rows, title="remove-direction" + (" (scan)" if not apply else ""))
    if apply:
        out(f"remove-direction  {len(sel)} matrices  touched {touched_line(m)}")
        footer(m, "Arditi et al. 2024; Takehi et al. 2026 — a matrix orthogonal to v can no longer write (axis out) / read (axis in) it")
    else:
        out("scan only · `--apply` stages it · basis: Arditi et al. 2024; Takehi et al. 2026")


# ---------------------------------------------------------------------------
# laser
# ---------------------------------------------------------------------------


@command("laser", "layer-selective rank reduction; --scan sweeps layers × keep fractions ranked by α-change", "surgery", [arg("sel", nargs="?", default=None, help="matrices to work on, e.g. layers.1.mlp.down_proj or layers.*.mlp.down_proj (whole tensors); or use --layers/--types"), arg("--layers", default=None, help="a:b"), arg("--types", default="mlp.down_proj", help="comma-separated leaf names"), arg("--keep", type=float, default=None, help="keep fraction of the rank (apply: required; scan: restricts the sweep)"), arg("--top", type=int, default=12)] + MODE)
def cmd_laser(sess, a):
    m = sess.model
    apply = mode(a)
    if a.sel:
        sel = float_selection(sess, a.sel)
        names, sliced = [], []
        for it in sel:
            if m.current(it.name).ndim != 2:
                raise UsageError(f"{it.name} is not a matrix ({fmt_shape(m.current_shape(it.name))}); laser needs 2-D tensors")
            if it.name not in names:
                names.append(it.name)
            if it.text != it.name and not it.text.endswith(it.name):
                sliced.append(it.text)
        if sliced:
            out(f"note: laser truncates whole matrices; slices ignored for {', '.join(sliced)}")
    else:
        n_layers = m.config.get("num_hidden_layers")
        lo, hi = parse_layer_range(a.layers, n_layers) if a.layers else (0, 10**6)
        leaves = [t.strip() for t in a.types.split(",") if t.strip()]
        names = [n for n in model_names_2d(m) if any(n.endswith(leaf + ".weight") or n.endswith(leaf) for leaf in leaves) and (layer_number(n) is not None and lo <= layer_number(n) < hi)]
        if not names:
            raise UsageError(f"no matrices match --types {a.types} in layers {lo}:{hi if hi < 10**6 else ''}; or name them directly: laser layers.1.mlp.down_proj --keep f")
    if apply and a.keep is None:
        raise UsageError("--apply needs --keep f (run --scan first)")
    keeps = (a.keep,) if a.keep is not None else (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
    cands = []
    for n in names:
        cands += S.laser_scan(n, m.current(n), keeps)
    if not apply:
        cands.sort(key=lambda c: -(c.score if math.isfinite(c.score) else -1e9))
        rows = [[c.tensor, c.keep, f"{c.rank_before}→{c.rank_after}", c.alpha_before, c.alpha_after, fmt_pct(c.energy_kept), c.score, _why(c)] for c in cands[: a.top]]
        print_table(["tensor", "keep", "rank", "α before", "α after", "energy kept", "score", "why"], rows, title=f"laser scan: {len(names)} matrices × {len(keeps)} keep fractions, ranked by movement of α towards [2, 6]")
        out("scan only · `laser <sel> --keep f --apply` (or `--layers a:b --types t`) stages it · basis: Sharma et al. 2023 · for a runner-based ranking use `check` after applying")
        return
    cmd = argv_text(a)
    for c in cands:
        w = m.current(c.tensor)
        new = S.laser_apply(w, c.keep)
        from .common import check_pins

        check_pins(m, c.tensor, w, new, a.force)
        stage(m, c.tensor, new, cmd)
        out(f"laser  {c.tensor}  keep={c.keep:g}   (rank {c.rank_before}→{c.rank_after})")
        out(f"  before  α={fmt(c.alpha_before)}  ‖W‖={fmt(c.norm_before)}   after  α={fmt(c.alpha_after)}  ‖W‖={fmt(c.norm_after)}   energy kept {fmt_pct(c.energy_kept)} … 100% of entries touched")
    footer(m, "Sharma et al. 2023 — reducing high-order components of late MLP matrices can improve reasoning")


def _why(c) -> str:
    if not math.isfinite(c.score):
        return "fit undetermined"
    if c.score > 0:
        return "α moves into the healthy band"
    if c.score == 0:
        return "α stays in band" if 2 <= c.alpha_before <= 6 else "no movement; α stays outside the band — nothing to gain here"
    return "α moves away from the band"


# ---------------------------------------------------------------------------
# reinit-dormant
# ---------------------------------------------------------------------------


@command("reinit-dormant", "re-initialise dormant MLP units' input weights and zero their output weights", "surgery", [arg("--layers", default=None), arg("--tau", type=float, default=0.025), arg("--seed", type=int, default=0)] + ACT_ARGS + MODE, completes="none")
def cmd_reinit_dormant(sess, a):
    m = sess.model
    apply = mode(a)
    acts = collect_activations(sess, m, a.prompts, a.acts, a.runner)
    if not acts.mlp:
        raise UsageError("no MLP activations (mlp.<l> arrays) available")
    lo, hi = parse_layer_range(a.layers, m.config.get("num_hidden_layers")) if a.layers else (0, 10**6)
    names = m.current_names()
    rows = []
    total = 0
    cmd = argv_text(a)
    for li in sorted(acts.mlp):
        if not lo <= li < hi:
            continue
        idx, scores = D.dormant_units(acts.mlp[li], a.tau)
        if idx.size == 0:
            continue
        up_n = find_layer_tensor(f"layers.{li}", "mlp.up_proj", names)
        down_n = find_layer_tensor(f"layers.{li}", "mlp.down_proj", names)
        try:
            gate_n = find_layer_tensor(f"layers.{li}", "mlp.gate_proj", names)
        except Exception:
            gate_n = None
        total += idx.size
        rows.append([f"layers.{li}", idx.size, fmt_pct(idx.size / acts.mlp[li].shape[1]), ", ".join(str(i) for i in idx[:10]) + (" …" if idx.size > 10 else "")])
        if apply:
            gate = m.current(gate_n) if gate_n else None
            g2, u2, d2 = S.reinit_dormant(gate, m.current(up_n), m.current(down_n), idx, a.seed)
            if gate_n:
                stage(m, gate_n, g2, cmd)
            stage(m, up_n, u2, cmd)
            stage(m, down_n, d2, cmd)
    print_table(["layer", "dormant units", "fraction", "indices"], rows, title=f"reinit-dormant (τ = {a.tau}) · {acts.source}" + (" (scan)" if not apply else ""))
    if not rows:
        out("no dormant units at this τ; nothing to do")
        return
    if apply:
        out(f"reinit-dormant  {total} units  touched {touched_line(m)}  (output columns zeroed → function unchanged on the prompt set)")
        footer(m, "Sokar et al. 2023; Dohare et al. 2024 — reset units are function-preserving and become trainable again")
    else:
        out("scan only · `--apply` stages it · basis: Sokar et al. 2023")


# ---------------------------------------------------------------------------
# transplant
# ---------------------------------------------------------------------------


@command("transplant", "copy one attention head between models of the same geometry: transplant src-model:layers.3.2 layers.5.1", "surgery", [arg("src", help="model:layers.L.H (or layers.L.H within the current model)"), arg("dst", help="layers.L.H")] + MODE, completes="model")
def cmd_transplant(sess, a):
    m = sess.model
    apply = mode(a)
    src_model, src_layer, src_head = _parse_head_ref(sess, a.src)
    _, dst_layer, dst_head = _parse_head_ref(sess, a.dst, current_only=True)
    s_sel = select_heads(src_layer, src_head, src_model.current_names(), src_model.config, src_model.current_shape)
    d_sel = select_heads(dst_layer, dst_head, m.current_names(), m.config, m.current_shape)
    rows = []
    cmd = argv_text(a)
    for si, di in zip(s_sel, d_sel):
        src = region(src_model, si)
        dst = region(m, di)
        if src.shape != dst.shape:
            raise UsageError(f"geometry differs: {si.text} is {src.shape}, {di.text} is {dst.shape}")
        rows.append([di.text.split(".self_attn.")[1], fmt_shape(src.shape), jnp.linalg.norm(src), jnp.linalg.norm(dst), jnp.linalg.norm(src.astype(jnp.float64) - dst.astype(jnp.float64))])
        if apply:
            stage_region(m, di, src.astype(jnp.float32), cmd, a.force)
    print_table(["slice", "shape", "‖src‖", "‖dst‖", "‖src − dst‖"], rows, title=f"transplant {src_model.name}:{src_layer} head {src_head} → {m.name}:{dst_layer} head {dst_head}" + (" (scan)" if not apply else ""))
    if apply:
        out(f"transplant  touched {touched_line(m)}  (k/v slices belong to the shared KV head under GQA)")
        footer(m, "— head-level grafting; compare `heads <layer> --score` before and after")
    else:
        out("scan only · `--apply` stages it")


def _parse_head_ref(sess, text: str, current_only: bool = False):
    model = sess.model
    ref = text
    if ":" in text and not current_only:
        mname, ref = text.split(":", 1)
        model = sess.get_model(mname)
    parts = ref.replace("layers.", "").split(".")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise UsageError(f"{text!r}: expected [model:]layers.L.H")
    return model, f"layers.{parts[0]}", int(parts[1])


# ---------------------------------------------------------------------------
# rank-one edit
# ---------------------------------------------------------------------------


@command("rank-one-edit", "ROME-style rank-one update of an MLP down projection so that key → value", "surgery", [arg("layer"), arg("--key", required=True, help="vector spec (intermediate-dim)"), arg("--value", required=True, help="vector spec (hidden-dim)"), arg("--keys-sample", default=None, help=".npy/.npz of sampled keys (n × intermediate) for the preservation term"), arg("--lam", type=float, default=1e-3)] + MODE, completes="layer")
def cmd_rank_one_edit(sess, a):
    m = sess.model
    apply = mode(a)
    name = find_layer_tensor(a.layer, "mlp.down_proj", m.current_names())
    w = m.current(name)
    key = load_vector(sess, a.key, m)
    value = load_vector(sess, a.value, m)
    sample = None
    if a.keys_sample:
        p = Path(a.keys_sample).expanduser()
        if p.suffix == ".npz":
            with np.load(p) as z:
                sample = from_host(z[z.files[0]])
        else:
            sample = from_host(np.load(p))
    try:
        new, st = S.rank_one_edit(w, key, value, sample, a.lam)
    except OpError as e:
        raise UsageError(str(e)) from e
    out(f"rank-one-edit  {name}  {fmt_shape(w.shape)}")
    out(f"  ‖v − Wk‖ before = {fmt(st['residual_before'])}  after = {fmt(float(jnp.linalg.norm(value - new.astype(jnp.float64) @ key)))}   ‖ΔW‖ = {fmt(st['update_norm'])}  ‖W‖ {fmt(st['norm_before'])} → {fmt(st['norm_after'])}" + (f"   drift on key sample {fmt_pct(st['sample_drift'])}" if "sample_drift" in st else "   (no key sample: preservation term is the identity)"))
    if apply:
        stage_region(m, sess.select(name).items[0], new, argv_text(a), a.force)
        out(f"  touched {touched_line(m)} (rank-one, dense)")
        footer(m, "Meng et al. 2022 (ROME) — W' k = v exactly; C-weighted least-squares keeps other keys' outputs")
    else:
        out("scan only · `--apply` stages it · basis: Meng et al. 2022")


# ---------------------------------------------------------------------------
# line-scale
# ---------------------------------------------------------------------------


@command("line-scale", "LiNeS: scale the staged edit (or a task vector) linearly with depth", "surgery", [arg("--start", type=float, default=0.0), arg("--end", type=float, default=1.0), arg("--task-vector", dest="tv", default=None, help="scale a named task vector and stage it instead of the staged edit")] + MODE, completes="none")
def cmd_line_scale(sess, a):
    m = sess.model
    apply = mode(a)
    n_layers = int(m.config.get("num_hidden_layers") or (1 + max([layer_number(n) or 0 for n in m.current_names()])))
    if a.tv:
        if a.tv not in m.task_vectors:
            raise UsageError(f"no task vector {a.tv!r}; have: {', '.join(m.task_vectors) or 'none'}")
        deltas = m.task_vectors[a.tv]
        base = {n: m.get(n) for n in deltas if n in m}
    else:
        if not m.staged:
            raise UsageError("nothing staged; stage an edit (or give --task-vector name) first")
        base = {}
        deltas = {}
        for n, v in m.staged.tensors.items():
            if v is None or n not in m or m.get(n).shape != v.shape:
                continue
            base[n] = m.get(n)
            deltas[n] = v.astype(jnp.float64) - base[n].astype(jnp.float64)
    scaled = S.line_scale({n: d for n, d in deltas.items() if n in base}, n_layers, a.start, a.end)
    rows = [[n, S.line_scale_factor(n, n_layers, a.start, a.end), jnp.linalg.norm(deltas[n]), jnp.linalg.norm(scaled[n])] for n in scaled]
    print_table(["tensor", "factor", "‖Δ‖ before", "‖Δ‖ after"], rows[:40], title=f"line-scale start={a.start:g} end={a.end:g} over {n_layers} layers" + (" (scan)" if not apply else ""))
    if apply:
        cmd = argv_text(a)
        for n, d in scaled.items():
            new = (base[n].astype(jnp.float64) + d.astype(jnp.float64)).astype(jnp.float32)
            from .common import check_pins

            check_pins(m, n, base[n], new, a.force)
            stage(m, n, new, cmd)
        footer(m, "Wang et al. 2024 (LiNeS) — shallow layers keep less of the change, deep layers more")
    else:
        out("scan only · `--apply` stages the scaled edit · basis: Wang et al. 2024")


__all__ = ["is_float_dtype", "alpha_of"]
