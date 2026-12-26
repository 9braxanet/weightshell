"""Diagnostic commands: doctor, super-weights, alpha, dormant, directions, massive, explain,
plus the activation-collection helper shared with the surgery recipes."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..address import find_layer_tensor, layer_index
from ..backend import Array, from_host, jnp, to_host
from ..explain import RECIPES, explain
from ..ops import diagnose as D
from ..ops.doctor import ModelView, doctor
from ..ops.engineer import parse_layer_range
from ..ops.heads import copy_score, head_table, ov_circuit, slice_head
from ..render import fmt, fmt_pct, get_console, out
from ..render.tables import print_table
from ..runners import RunnerUnavailable, get_runner
from ..store import is_float_dtype
from . import UsageError, arg, command
from .check import DEFAULT_PROMPTS, load_prompt_set
from .common import fmt_shape, model_names_2d

ACT_ARGS = [
    arg("--prompts", default=None, help="prompt file for activation scans (default: a built-in neutral set; needs a runner)"),
    arg("--acts", default=None, help="npz of activations: keys resid.<l> (tokens×hidden) and/or mlp.<l> (tokens×intermediate)"),
    arg("--runner", choices=["jax", "numpy", "mlx", "torch"], default=None),
]


# ---------------------------------------------------------------------------
# activations: from a file or a runner
# ---------------------------------------------------------------------------


class Acts:
    def __init__(self):
        self.resid: dict[int, Array] = {}
        self.mlp: dict[int, Array] = {}
        self.attn: list[Array] | None = None
        self.source = ""


def load_acts_file(path: str) -> Acts:
    p = Path(path).expanduser()
    if not p.exists():
        raise UsageError(f"{p} does not exist")
    acts = Acts()
    with np.load(p) as z:
        for key in z.files:
            kind, _, idx = key.replace("_", ".").partition(".")
            if not idx.isdigit():
                continue
            if kind == "resid":
                acts.resid[int(idx)] = from_host(z[key], dtype=jnp.float32)
            elif kind == "mlp":
                acts.mlp[int(idx)] = from_host(z[key], dtype=jnp.float32)
    if not acts.resid and not acts.mlp:
        raise UsageError(f"{p}: no resid.<l> / mlp.<l> arrays found")
    acts.source = f"activations from {p.name}"
    return acts


def collect_activations(sess, model, prompts_file: str | None, acts_file: str | None, runner_name: str | None, want_attn: bool = False, required: bool = True) -> Acts | None:
    if acts_file:
        return load_acts_file(acts_file)
    try:
        r = get_runner(model, runner_name)
    except RunnerUnavailable as e:
        if not required:
            return None
        raise UsageError(f"this recipe needs activations: pass --acts file.npz, or enable a runner.\n{e}") from e
    prompts = [p["prompt"] for p in load_prompt_set(prompts_file)] if prompts_file else DEFAULT_PROMPTS
    acts = Acts()
    resid: dict[int, list[Array]] = {}
    mlp: dict[int, list[Array]] = {}
    attn: list[list[Array]] = []
    note = None
    for text in prompts:
        a = r.forward(r.encode(text), want_attn=want_attn)
        note = note or a.loop_note()
        layers = sorted(set(a.layer_order()))
        # resid.<l> = residual after the final pass of layer l (resid.0 = embeddings); mlp.<l> = all passes of layer l
        resid.setdefault(0, []).append(a.resid[0])
        for li in layers:
            resid.setdefault(li + 1, []).append(a.resid_after(li))
        for li, h in a.mlp_by_layer().items():
            mlp.setdefault(li, []).append(h)
        if want_attn and a.attn:
            attn.append([a.attn_for(li) for li in layers])
    acts.resid = {li: jnp.concatenate([jnp.asarray(x) for x in v]) for li, v in resid.items()}
    acts.mlp = {li: jnp.concatenate([jnp.asarray(x) for x in v]) for li, v in mlp.items()}
    if attn:
        acts.attn = attn[0]  # patterns of the first prompt (per-prompt shapes differ)
    acts.source = f"{len(prompts)} prompts via the {r.name} runner" + (f" · {note}; per-layer values use the final pass (resid, attention) or all passes (mlp)" if note else "")
    return acts


def _view(model) -> ModelView:
    names = [n for n in model.current_names() if is_float_dtype(model.current_dtype(n))]
    n_layers = int(model.config.get("num_hidden_layers") or (1 + max([D.layer_number(n) or -1 for n in names] + [-1])))
    return ModelView(names, lambda n: jnp.asarray(model.current(n), dtype=jnp.float32), n_layers)


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------


@command("doctor", "scan the model and rank surgical opportunities (writes nothing)", "diagnose", [arg("--deep", action="store_true", help="α on every 2-D matrix and activation scans when a runner is available")] + ACT_ARGS, completes="none")
def cmd_doctor(sess, a):
    m = sess.model
    acts = None
    if a.acts or a.prompts or a.deep:
        acts = collect_activations(sess, m, a.prompts, a.acts, a.runner, want_attn=a.deep, required=bool(a.acts or a.prompts))
    findings = doctor(_view(m), deep=a.deep, resid=acts.resid if acts else None, mlp_acts=acts.mlp if acts else None, attn=acts.attn if acts else None)
    con = get_console()
    con.print(f"[bold]doctor {m.name}[/bold]  {len(m.names())} tensors, {m.total_params():,} params" + (f"  ·  {acts.source}" if acts else "  ·  weight-only (add --prompts/--acts for activation scans)"), markup=True)
    if not findings:
        out("no findings: no super-weight candidates, shared output directions, dormant units, α flags or outlier channels")
        return
    rows = [[i + 1, f.site, f.finding, f.recipe, f.effect, f"{f.confidence:.2f}"] for i, f in enumerate(findings)]
    print_table(["#", "site", "finding", "recipe", "expected effect", "conf"], rows)
    out("confidence is a heuristic ranking, not a probability · `explain <recipe>` for the method · nothing was written")


# ---------------------------------------------------------------------------
# individual diagnostics
# ---------------------------------------------------------------------------


@command("super-weights", "largest-magnitude entries of early mlp.down_proj matrices, ranked by z-score", "diagnose", [arg("--k", type=int, default=6)] + ACT_ARGS, completes="none")
def cmd_super_weights(sess, a):
    m = sess.model
    v = _view(m)
    mats = v.by_leaf("mlp.down_proj")
    if not mats:
        raise UsageError("no mlp.down_proj tensors in this model")
    cands = D.super_weights(mats, a.k)
    acts = collect_activations(sess, m, a.prompts, a.acts, a.runner, required=False) if (a.acts or a.prompts) else None
    if acts:
        cands = D.confirm_super_weights(cands, acts.resid)
    rows = [[f"{c.tensor}[{c.index[0]}, {c.index[1]}]", c.value, c.z, c.ratio_to_next, "-" if c.confirmed is None else ("yes" if c.confirmed else "no")] for c in cands]
    print_table(["weight", "value", "z = |w|/std", "× next entry", "activation spike"], rows, title=f"super-weight candidates (top {a.k} of {len(mats)} down projections)")
    out("basis: Yu et al. 2024 — protect with `pin`; z ≳ 10 and a large gap to the next entry are the weight-only signs")


@command("alpha", "per-matrix heavy-tailed exponent α; flags α < 2 and α > 6", "diagnose", [arg("path", nargs="?", default=None, help="selection (default: all 2-D float tensors)")], completes="sel")
def cmd_alpha(sess, a):
    m = sess.model
    names = [it.name for it in sess.select(a.path)] if a.path else model_names_2d(m)
    rows = D.alpha_scan({n: m.current(n) for n in names})
    table = [[r.tensor, fmt_shape(r.shape), r.fit.alpha, r.fit.sigma, r.fit.xmin, f"{r.fit.n_tail}/{r.fit.n_total}", r.fit.band, r.flag] for r in rows]
    print_table(["tensor", "shape", "α", "±", "xmin", "tail", "band", "flag"], table, title="ESD power-law exponent (CSN MLE, KS-minimised xmin) — heuristic bands: <2 over-correlated, 2–6 healthy, >6 under-trained")


@command("dormant", "MLP units whose normalised activation is ~0 on a prompt set", "diagnose", [arg("--tau", type=float, default=0.025), arg("--layers", default=None)] + ACT_ARGS, completes="none")
def cmd_dormant(sess, a):
    m = sess.model
    acts = collect_activations(sess, m, a.prompts, a.acts, a.runner)
    if not acts.mlp:
        raise UsageError("no MLP activations (mlp.<l> arrays) available")
    lo, hi = parse_layer_range(a.layers, m.config.get("num_hidden_layers")) if a.layers else (0, 10**6)
    rows = []
    total = 0
    for li in sorted(acts.mlp):
        if not lo <= li < hi:
            continue
        idx, scores = D.dormant_units(acts.mlp[li], a.tau)
        total += idx.size
        rows.append([f"layers.{li}", acts.mlp[li].shape[1], idx.size, fmt_pct(idx.size / acts.mlp[li].shape[1]), ", ".join(str(i) for i in idx[:12]) + (" …" if idx.size > 12 else ""), fmt(float(jnp.min(scores)))])
    print_table(["layer", "units", "dormant", "fraction", "indices", "min score"], rows, title=f"dormant units (score = mean|act| / layer mean ≤ {a.tau}) · {acts.source}")
    out(f"{total} dormant units in total · basis: Sokar et al. 2023 · `reinit-dormant --apply` resets them (function-preserving)")


@command("directions", "difference-of-means direction between two prompt sets at a layer, and which matrices write it", "diagnose", [arg("layer"), arg("--contrast", nargs=2, metavar=("A", "B"), required=True, help="two prompt files (runner) or two .npy/.npz activation sets (n×hidden)"), arg("--save", default=None, help="write the unit direction to a .npy file"), arg("--runner", choices=["jax", "numpy", "mlx", "torch"], default=None)], completes="layer")
def cmd_directions(sess, a):
    m = sess.model
    li = layer_index(a.layer)
    A, B = (_load_set(sess, m, p, li, a.runner) for p in a.contrast)
    try:
        d = D.contrast_direction(A, B)
    except ValueError as e:
        raise UsageError(str(e)) from e
    out(f"direction at the residual stream after layers.{li}: A ({A.shape[0]} rows) vs B ({B.shape[0]} rows)")
    out(f"  projection on v: A mean {fmt(d.mean_a)} ± {fmt(d.std_a)}, B mean {fmt(d.mean_b)} ± {fmt(d.std_b)}, separation d' = {fmt(d.separation)}")
    names = [n for n in model_names_2d(m) if n.endswith(("mlp.down_proj.weight", "self_attn.o_proj.weight"))]
    writers = D.writers_of(d.v, {n: m.current(n) for n in names})
    print_table(["tensor", "energy share along v", "‖vᵀW‖"], [[n, fmt_pct(s), r] for n, s, r in writers[:12]], title="matrices that write v (output axis)")
    if a.save:
        np.save(Path(a.save).expanduser(), to_host(d.v).astype(np.float32))
        out(f"saved unit direction → {a.save}  (use: remove-direction <sel> --dir {a.save} --axis out)")
    out("basis: Arditi et al. 2024; Takehi et al. 2026")


def _load_set(sess, model, spec: str, layer: int, runner_name: str | None) -> Array:
    p = Path(spec).expanduser()
    if p.suffix in (".npy", ".npz"):
        if p.suffix == ".npy":
            return from_host(np.load(p))
        with np.load(p) as z:
            key = f"resid.{layer + 1}" if f"resid.{layer + 1}" in z.files else z.files[0]
            return from_host(z[key])
    try:
        r = get_runner(model, runner_name)
    except RunnerUnavailable as e:
        raise UsageError(f"{spec}: prompt files need a runner (or give .npy/.npz activation sets).\n{e}") from e
    rows = []
    for item in load_prompt_set(str(p)):
        acts = r.forward(r.encode(item["prompt"]))
        rows.append(jnp.asarray(acts.resid_after(layer))[-1])  # last-token residual after the layer (final pass when looped)
    return jnp.stack(rows)


@command("massive", "massive activations and attention sinks on a prompt set", "diagnose", [arg("--k", type=float, default=100.0)] + ACT_ARGS, completes="none")
def cmd_massive(sess, a):
    m = sess.model
    acts = collect_activations(sess, m, a.prompts, a.acts, a.runner, want_attn=True)
    ms = D.massive_activations(acts.resid, a.k)
    if ms:
        print_table(["layer", "token", "channel", "value", "× median |act|"], [[f"layers.{x.layer}", x.token, x.channel, x.value, x.ratio] for x in ms], title=f"massive activations (> {a.k:g}× the layer median) · {acts.source}")
    else:
        out(f"no activation exceeds {a.k:g}× its layer's median |activation| · {acts.source}")
    if acts.attn:
        print_table(["layer", "attention to position 0"], [[f"layers.{li}", fmt_pct(f)] for li, f in D.attention_sinks(acts.attn)], title="attention sinks (mean over heads and later positions, first prompt)")
    out("basis: Sun et al. 2024; Xiao et al. 2023 — these are features of trained models, protect rather than remove")


@command("explain", "what a recipe does, the heuristic, the paper, when it helps and when it does not", "diagnose", [arg("recipe", nargs="*")], needs_model=False, completes="recipe")
def cmd_explain(sess, a):
    if not a.recipe:
        out("recipes: " + ", ".join(RECIPES))
        return
    try:
        out(explain(" ".join(a.recipe)))
    except KeyError as e:
        raise UsageError(str(e.args[0])) from e


# ---------------------------------------------------------------------------
# head behavioural scores (used by `heads --score`)
# ---------------------------------------------------------------------------


def head_scores(sess, model, layer: str, kind: str) -> list[float]:
    names = model.current_names()
    q = model.current(find_layer_tensor(layer, "self_attn.q_proj", names))
    k = model.current(find_layer_tensor(layer, "self_attn.k_proj", names))
    v = model.current(find_layer_tensor(layer, "self_attn.v_proj", names))
    o = model.current(find_layer_tensor(layer, "self_attn.o_proj", names))
    g, _ = head_table(q, k, v, o, model.config)
    if kind == "copy":
        emb = model.current("model.embed_tokens.weight") if "model.embed_tokens.weight" in names else None
        un = model.current("lm_head.weight") if "lm_head.weight" in names else emb
        return [copy_score(ov_circuit(slice_head(q, k, v, o, h, g)), emb, un) for h in range(g.n_heads)]
    try:
        r = get_runner(model)
    except RunnerUnavailable as e:
        raise UsageError(f"--score {kind} needs a runner.\n{e}") from e
    period = 16
    seq = D.synthetic_repeat_sequence(int(model.config.get("vocab_size", 256)), period, seed=0)
    acts = r.forward(seq, want_attn=True)
    li = layer_index(layer)
    if not acts.attn or li not in acts.layer_order():
        raise UsageError(f"the {r.name} runner returned no attention pattern for layer {li}")
    pat = acts.attn_for(li)  # final pass when looped
    return list(D.induction_scores(pat, period) if kind == "induction" else D.prev_token_scores(pat))
