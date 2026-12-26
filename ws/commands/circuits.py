"""Circuit-level commands: importance (per-weight scores from activations or gradients),
trace (causal tracing by activation patching) and bake-direction (compile a steering vector
into weights)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..address import Item, Selection, layer_index, select_heads
from ..backend import Array, jnp, to_host
from ..ops import trace as TR
from ..ops.read import layer_number
from ..render import fmt, fmt_pct, out
from ..render.hist import sparkline
from ..render.tables import print_table
from . import UsageError, arg, command
from .check import DEFAULT_PROMPTS, RUNNER_ARG, load_prompt_set, runner_for
from .common import argv_text, float_selection, load_vector, region, stage_region
from .surgery import MODE, footer, mode

# ---------------------------------------------------------------------------
# importance
# ---------------------------------------------------------------------------


@dataclass
class Importance:
    method: str
    scores: dict[str, Array]
    source: str
    prompts: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


def _jax_runner(sess, m, name):
    r = runner_for(sess, m, name)
    if not hasattr(r, "matrix_inputs"):
        raise UsageError(f"this command needs the built-in jax runner (got {r.name}); pass --runner jax")
    return r


def _prompt_tokens(r, prompts_file: str | None) -> list[list[int]]:
    items = load_prompt_set(prompts_file) if prompts_file else [{"prompt": p} for p in DEFAULT_PROMPTS]
    return [r.encode(it["prompt"]) for it in items]


@command(
    "importance",
    "per-weight importance from a prompt set: wanda (|W|·‖input‖) or fisher (squared gradients); stored for pin / merge",
    "diagnose",
    [
        arg("sel", nargs="?", default=None, help="tensors to score (default: every layer matrix for wanda, every float tensor for fisher)"),
        arg("--method", choices=["wanda", "fisher"], default="wanda"),
        arg("--prompts", default=None, help="prompt file (default: the built-in neutral set)"),
        arg("--top", type=int, default=0, help="also list the n most important single weights"),
        RUNNER_ARG,
    ],
    completes="sel",
)
def cmd_importance(sess, a):
    m = sess.model
    r = _jax_runner(sess, m, a.runner)
    prompts = _prompt_tokens(r, a.prompts)
    if a.sel:
        wanted = {it.name for it in sess.select(a.sel)}
    else:
        wanted = None
    scores: dict[str, Array] = {}
    if a.method == "fisher":
        fisher = r.fisher_diag(prompts)
        for n, f in fisher.items():
            if wanted is None or n in wanted:
                scores[n] = jnp.asarray(f, jnp.float64)
    else:
        sq: dict[str, Array] = {}
        for toks in prompts:
            acts = r.forward(toks)
            for n, x in r.matrix_inputs(acts).items():
                if wanted is not None and n not in wanted:
                    continue
                s = jnp.sum(jnp.square(jnp.asarray(x, jnp.float64)), axis=0)
                sq[n] = sq[n] + s if n in sq else s
        for n, s in sq.items():
            scores[n] = TR.wanda_scores(m.current(n), s)
    if not scores:
        raise UsageError("no tensors scored (wanda scores the 2-D matrices inside layers; fisher scores every float tensor)")
    total = float(sum(float(jnp.sum(s)) for s in scores.values()))
    rows = []
    for n in sorted(scores, key=lambda k: -float(jnp.sum(scores[k]))):
        s = scores[n]
        share = float(jnp.sum(s)) / total if total else 0.0
        (idx, top), = TR.top_entries(s, 1)
        rows.append([n, fmt_pct(share), fmt_pct(TR.concentration(s, 0.01)), f"[{', '.join(str(i) for i in idx)}]", fmt(top)])
    print_table(["tensor", "share of total", "in top 1% of entries", "top weight", "score"], rows[:40], title=f"importance ({a.method}) · {len(prompts)} prompts via the {r.name} runner" + (f" · {len(rows)} tensors, 40 shown" if len(rows) > 40 else ""))
    if a.top:
        flat = []
        for n, s in scores.items():
            flat += [(sc, n, idx) for idx, sc in TR.top_entries(s, a.top)]
        flat.sort(key=lambda t: -t[0])
        print_table(["weight", "score"], [[f"{n}[{', '.join(str(i) for i in idx)}]", fmt(sc)] for sc, n, idx in flat[: a.top]], title=f"top {a.top} weights")
    sess.importance[m.name] = Importance(a.method, scores, f"{len(prompts)} prompts via {r.name}", len(prompts))
    basis = "Sun et al. 2023 (Wanda) — arXiv:2306.11695" if a.method == "wanda" else "Kirkpatrick et al. 2017 (EWC); Matena & Raffel 2022 (Fisher merging) — arXiv:2111.09832"
    out(f"stored as importance[{m.name}] ({a.method}) · use: `pin --importance --top-frac 0.01`, `merge <models> --method fisher` · basis: {basis}")


# ---------------------------------------------------------------------------
# trace
# ---------------------------------------------------------------------------


@command(
    "trace",
    "causal tracing: corrupt a prompt, restore one activation at a time, rank what recovers the answer; saves @trace",
    "diagnose",
    [
        arg("text"),
        arg("--target", default=None, help="the answer token to track (default: the clean model's top next token)"),
        arg("--corrupt", default=None, help="token span a:b to corrupt with noise (default: every token but the last)"),
        arg("--against", default=None, help="instead of noise: a second prompt of the same length; positions where the tokens differ are swapped"),
        arg("--what", default="resid,attn,mlp", help="activations to restore: resid, attn, mlp (comma-separated)"),
        arg("--heads", default=None, help="layer: trace the individual attention heads of that layer instead"),
        arg("--positions", default="span,last", help="where to restore: span, last, or all (one column per token; a single --what)"),
        arg("--noise", type=float, default=3.0, help="noise std in units of the embedding std"),
        arg("--samples", type=int, default=1, help="noise draws to average"),
        arg("--seed", type=int, default=0),
        arg("--top", type=int, default=3, help="cells to turn into the @trace selection"),
        arg("--as", dest="as_name", default="trace", help="name of the saved selection"),
        RUNNER_ARG,
    ],
    completes="none",
)
def cmd_trace(sess, a):
    m = sess.model
    r = _jax_runner(sess, m, a.runner)
    toks = r.encode(a.text)
    T = len(toks)
    if T < 2:
        raise UsageError("the prompt must have at least two tokens")
    clean = r.forward(toks)
    if a.target:
        tid = r.encode(a.target)
        if not tid:
            raise UsageError("--target encodes to no token")
        target = int(tid[0])
    else:
        target = int(jnp.argmax(clean.logits[-1]))
    target_text = r.decode([target])
    p_clean = _prob(clean.logits, target)

    # corruption
    if a.against:
        toks2 = r.encode(a.against)
        if len(toks2) != T:
            raise UsageError(f"--against must encode to {T} tokens like the prompt (got {len(toks2)})")
        span = [i for i in range(T) if toks2[i] != toks[i]]
        if not span:
            raise UsageError("--against is identical to the prompt")
        deltas = [to_host(r.embed(toks2) - r.embed(toks))]
        how = f"swap for {a.against!r} at positions {span[0]}–{span[-1]}"
    else:
        if a.corrupt:
            lo, hi = _span(a.corrupt, T)
        else:
            lo, hi = 0, T - 1
        span = list(range(lo, hi))
        std = float(jnp.std(r.w("embed_tokens.weight")))
        rng = np.random.default_rng(a.seed)
        deltas = []
        for _ in range(max(1, a.samples)):
            d = np.zeros((T, r.h), np.float32)
            d[lo:hi] = rng.normal(0.0, a.noise * std, (hi - lo, r.h)).astype(np.float32)
            deltas.append(d)
        how = f"noise σ = {a.noise:g}× embedding std on tokens {lo}–{hi - 1}" + (f", {len(deltas)} draws" if len(deltas) > 1 else "")
    p_corr = float(np.mean([_prob(r.forward_patched(toks, emb_delta=d).logits, target) for d in deltas]))

    passes = clean.passes()
    values = {"resid": lambda pi: clean.resid[pi + 1], "attn": lambda pi: clean.head_out[pi], "mlp": lambda pi: clean.mlp_out[pi]}

    def patched_prob(kind, pi, positions, heads=None) -> float:
        ps = [_prob(r.forward_patched(toks, emb_delta=d, kind=kind, pass_index=pi, positions=positions, value=values[kind](pi), heads=heads).logits, target) for d in deltas]
        return float(np.mean(ps))

    cells: list[tuple[float, str, int, int | None, str]] = []  # (recovery, kind, layer, head, where)
    title = f"trace {a.text!r} → {target_text!r}  p(clean) {p_clean:.3f}  p(corrupt) {p_corr:.3f}  · {how}"
    if a.heads is not None:
        li = layer_index(a.heads)
        if li not in clean.layer_order():
            raise UsageError(f"layer {li} does not exist")
        pi = clean.final_pass(li)
        rows = []
        for h in range(r.nh):
            rs = patched_prob("attn", pi, span, [h])
            rl = patched_prob("attn", pi, [T - 1], [h])
            rec_s, rec_l = TR.recovery(p_clean, p_corr, rs), TR.recovery(p_clean, p_corr, rl)
            cells += [(rec_s, "heads", li, h, "span"), (rec_l, "heads", li, h, "last")]
            rows.append([h, _fmt_rec(rec_s), _fmt_rec(rec_l)])
        print_table(["head", "restore @ span", "restore @ last"], rows, title=title + f"  · heads of layers.{li}")
    else:
        kinds = [k.strip() for k in a.what.split(",") if k.strip()]
        bad = [k for k in kinds if k not in values]
        if bad:
            raise UsageError(f"--what accepts resid, attn, mlp (got {', '.join(bad)})")
        if a.positions == "all":
            if len(kinds) != 1:
                raise UsageError("--positions all needs a single --what")
            kind = kinds[0]
            rows = []
            for pi, li, _, _ in passes:
                recs = [TR.recovery(p_clean, p_corr, patched_prob(kind, pi, [t])) for t in range(T)]
                for t, rec in enumerate(recs):
                    cells.append((rec, kind, li, None, f"pos {t}"))
                rows.append([clean.pass_label(pi), sparkline(np.nan_to_num(np.clip(np.array(recs), 0, 1)), T), _fmt_rec(max(recs)), int(np.nanargmax(recs))])
            print_table(["pass", f"recovery per position (0–{T - 1})", "best", "at"], rows, title=title + f"  · restoring {kind}")
            out(f"  tokens: {' '.join(repr(r.decode([t])) for t in toks)}")
        else:
            wheres = [w.strip() for w in a.positions.split(",") if w.strip()]
            if any(w not in ("span", "last") for w in wheres):
                raise UsageError("--positions accepts span, last (comma-separated) or all")
            pos_sets = {"span": span, "last": [T - 1]}
            rows = []
            for pi, li, _, _ in passes:
                row = [clean.pass_label(pi)]
                for kind in kinds:
                    for w in wheres:
                        rec = TR.recovery(p_clean, p_corr, patched_prob(kind, pi, pos_sets[w]))
                        cells.append((rec, kind, li, None, w))
                        row.append(_fmt_rec(rec))
                rows.append(row)
            print_table(["pass"] + [f"{k} @ {w}" for k in kinds for w in wheres], rows, title=title)
    if clean.looped:
        out(f"  {clean.loop_note()}; cells name the layer whose final pass was restored")

    # selection from the top cells
    cells = [c for c in cells if c[0] == c[0]]  # drop NaN
    cells.sort(key=lambda c: -c[0])
    names = m.current_names()
    items: list[Item] = []
    seen: set[str] = set()
    for rec, kind, li, h, where in cells[: max(0, a.top)]:
        for it in _cell_items(m, names, kind, li, h):
            if it.text not in seen:
                seen.add(it.text)
                items.append(it)
    if items:
        sel = Selection(items, f"trace {a.text!r} → {target_text!r}: top {a.top} cells")
        sess.selections[a.as_name] = sel
        best = cells[0]
        out(f"@{a.as_name} = {', '.join(it.text for it in items[:6])}{' …' if len(items) > 6 else ''}  (best: {best[1]} layers.{best[2]}" + (f" head {best[3]}" if best[3] is not None else "") + f" @ {best[4]}, recovery {_fmt_rec(best[0])})")
    out("recovery = (p_patched − p_corrupt) / (p_clean − p_corrupt) · basis: Meng et al. 2022 (ROME causal tracing) — arXiv:2202.05262; Heimersheim & Nanda 2024 — arXiv:2404.15255")


def _bias_name(name: str) -> str | None:
    return name[: -len(".weight")] + ".bias" if name.endswith(".weight") else None


def _prob(logits, target: int) -> float:
    z = jnp.asarray(logits[-1], jnp.float64)
    z = z - jnp.max(z)
    p = jnp.exp(z) / jnp.sum(jnp.exp(z))
    return float(p[target])


def _span(text: str, T: int) -> tuple[int, int]:
    try:
        lo_s, hi_s = text.split(":")
        lo, hi = int(lo_s or 0), int(hi_s or T)
    except ValueError as e:
        raise UsageError(f"--corrupt takes a token span a:b (got {text!r})") from e
    if not 0 <= lo < hi <= T:
        raise UsageError(f"--corrupt span {text!r} outside tokens 0–{T - 1}")
    return lo, hi


def _fmt_rec(x: float) -> str:
    return "nan" if x != x else f"{x:+.2f}"


def _cell_items(m, names: list[str], kind: str, li: int, h: int | None) -> list[Item]:
    layer = f"layers.{li}"
    if kind == "heads" and h is not None:
        return list(select_heads(layer, h, names, m.config, m.current_shape).items)
    leafs = {"mlp": ["mlp.down_proj.weight"], "attn": ["self_attn.o_proj.weight"], "resid": ["self_attn.o_proj.weight", "mlp.down_proj.weight"]}[kind]
    out_items = []
    for leaf in leafs:
        for n in names:
            if layer_number(n) == li and n.endswith(leaf):
                out_items.append(Item(n))
                break
    return out_items


# ---------------------------------------------------------------------------
# bake-direction
# ---------------------------------------------------------------------------


@command(
    "bake-direction",
    "compile a steering vector into weights: add coef·v̂ to a matrix's output (via its bias, or a rank-one update on the mean input)",
    "surgery",
    [
        arg("sel", help="matrices whose output to shift, e.g. layers.12.mlp.down_proj"),
        arg("--dir", dest="dir_spec", required=True, help="direction: file.npy | file.npz[:key] | file.txt | @selection | tensor[slice]"),
        arg("--coef", type=float, required=True, help="shift size along v̂ in residual-stream units (negative to steer away)"),
        arg("--prompts", default=None, help="prompt file for the mean input (default: the built-in neutral set)"),
        arg("--mean", dest="mean_spec", default=None, help="use this vector as the mean input instead of running prompts"),
        RUNNER_ARG,
    ]
    + MODE,
    completes="sel",
)
def cmd_bake_direction(sess, a):
    m = sess.model
    apply = mode(a)
    sel = float_selection(sess, a.sel)
    v = load_vector(sess, a.dir_spec)
    cmd = argv_text(a)
    names = m.current_names()
    need_runner = not a.mean_spec and any(_bias_name(it.name) not in names for it in sel)
    inputs: dict[str, Array] | None = None
    r = None
    if need_runner:
        r = _jax_runner(sess, m, a.runner)
        acc: dict[str, list[Array]] = {}
        for toks in _prompt_tokens(r, a.prompts):
            for n, x in r.matrix_inputs(r.forward(toks)).items():
                acc.setdefault(n, []).append(x)
        inputs = {n: jnp.concatenate(v_) for n, v_ in acc.items()}
    rows = []
    for it in sel:
        if not it.is_whole():
            raise UsageError(f"{it.text}: bake-direction takes whole matrices")
        w = region(m, it)
        if w.ndim != 2:
            raise UsageError(f"{it.name} is {w.ndim}-D; bake-direction needs a matrix")
        if v.shape[0] != w.shape[0]:
            raise UsageError(f"{it.name} writes {w.shape[0]} channels but the direction has {v.shape[0]}")
        bias_name = _bias_name(it.name)
        if bias_name and bias_name in names:
            b = m.current(bias_name)
            shift = a.coef * (jnp.asarray(v, jnp.float64) / (jnp.linalg.norm(v) + 1e-12))
            rows.append([it.name, "bias", fmt(jnp.linalg.norm(shift)), fmt(float(jnp.linalg.norm(b))), "1.00 ± 0.00", "exact: every token shifts by coef·v̂"])
            if apply:
                stage_region(m, Item(bias_name), (jnp.asarray(b, jnp.float64) + shift).astype(jnp.float32), cmd, a.force)
            continue
        if a.mean_spec:
            mu = load_vector(sess, a.mean_spec)
            eff = None
        else:
            if inputs is None or it.name not in inputs:
                raise UsageError(f"no input activations for {it.name}; the jax runner knows the inputs of q/k/v/o/gate/up/down projections only (or give --mean v.npy)")
            x = inputs[it.name]
            mu = jnp.mean(jnp.asarray(x, jnp.float64), axis=0)
            eff = TR.effective_coefficients(x, mu)
        if mu.shape[0] != w.shape[1]:
            raise UsageError(f"{it.name} reads {w.shape[1]} inputs but the mean vector has {mu.shape[0]}")
        delta = TR.bake_delta(v, mu, a.coef)
        rel = float(jnp.linalg.norm(delta) / (jnp.linalg.norm(jnp.asarray(w, jnp.float64)) + 1e-12))
        if eff is not None:
            mean_e, std_e = float(jnp.mean(eff)), float(jnp.std(eff))
            spread = f"{mean_e:.2f} ± {std_e:.2f}"
            note = "uniform shift" if std_e < 0.25 * abs(mean_e) + 1e-9 else "shift varies by token (inputs are not aligned with their mean)"
        else:
            spread = "-"
            note = "from --mean; per-token spread unknown"
        rows.append([it.name, "rank-one", fmt(float(jnp.linalg.norm(delta))), fmt_pct(rel), spread, note])
        if apply:
            stage_region(m, it, (jnp.asarray(w, jnp.float64) + delta).astype(jnp.float32), cmd, a.force)
    print_table(["tensor", "path", "‖Δ‖", "‖Δ‖/‖W‖ or ‖b‖", "coef multiple per token", "note"], rows, title=f"bake-direction coef {a.coef:g}" + (" (scan)" if not apply else ""))
    if apply:
        footer(m, "Turner et al. 2023 (ActAdd) — arXiv:2308.10248; the rank-one form adds coef·v̂·(a·μ)/(μ·μ) per token, exact on the mean input")
    else:
        out("scan only · `--apply` stages it · `probe`/`check` to see the effect · basis: Turner et al. 2023 (ActAdd) — arXiv:2308.10248")


__all__ = ["Importance"]
