"""Read commands: tree, info, stats, top, hist, heat, outliers, spectrum, rank, heads, compare."""
from __future__ import annotations

import math
from statistics import fmean

from ..address import find_layer_tensor, module_tree, strip_prefix
from ..backend import jnp
from ..ops import read as R
from ..ops.heads import circuit_stats, head_table, ov_circuit, qk_circuit, slice_head
from ..ops.spectrum import spectrum as spectrum_of
from ..render import fmt, fmt_int, fmt_pct, get_console, human_bytes, out
from ..render.heat import print_heatmap
from ..render.hist import print_histogram, sparkline
from ..render.tables import print_kv, print_table
from ..store import ST_ITEMSIZE
from . import UsageError, arg, command
from .common import fmt_shape, region


@command("tree", "module hierarchy with shapes, dtype, parameter counts, % of total", "read", [arg("path", nargs="?", default=None), arg("--depth", type=int, default=None)], completes="sel")
def cmd_tree(sess, a):
    m = sess.model
    names = m.current_names()
    total = sum(m.numel(n) if n in m.shapes and n not in m.staged.tensors else int(math.prod(m.current_shape(n))) for n in names) or 1
    if a.path:
        try:
            keep = set(sess.select(a.path).names())
        except Exception:
            p = a.path.rstrip(".")
            keep = {n for n in names if n.startswith(p + ".") or n.startswith("model." + p + ".") or n in (p, "model." + p)}
        names = [n for n in names if n in keep]
        if not names:
            raise UsageError(f"{a.path}: no tensors")
    tree = module_tree(names, lambda n: int(math.prod(m.current_shape(n))) or 1)
    con = get_console()
    con.print(f"[bold]{m.name}[/bold]  {len(names):,} tensors  {fmt_int(total)} params", markup=True)
    _print_tree(con, m, tree, "", 0, a.depth, total)


def _print_tree(con, m, node, prefix, depth, max_depth, total):
    kids = node["__children__"]
    items = sorted(kids.items(), key=lambda kv: (not kv[0].isdigit(), int(kv[0]) if kv[0].isdigit() else 0, kv[0]))
    for i, (name, child) in enumerate(items):
        last = i == len(items) - 1
        branch = "└─ " if last else "├─ "
        params = child["__params__"]
        if "__leaf__" in child:
            full = child["__leaf__"]
            con.print(f"{prefix}{branch}{name}  {fmt_shape(m.current_shape(full))} {m.current_dtype(full)}  {fmt_int(params)} ({fmt_pct(params / total)})", markup=False, highlight=False)
        else:
            con.print(f"{prefix}{branch}{name}/  {fmt_int(params)} ({fmt_pct(params / total)})", markup=False, highlight=False)
            if max_depth is None or depth + 1 < max_depth:
                _print_tree(con, m, child, prefix + ("   " if last else "│  "), depth + 1, max_depth, total)


@command("info", "shape, dtype, storage, min/max/mean/std, norm, zeros, NaN/Inf count", "read", [arg("sel")])
def cmd_info(sess, a):
    m = sess.model
    sel = sess.select(a.sel)
    for it in sel:
        x = region(m, it)
        d = R.info(x)
        st = m.current_dtype(it.name)
        print_kv(
            [
                ("shape", fmt_shape(d["shape"]) + (f"  (of tensor {fmt_shape(m.current_shape(it.name))})" if not it.is_whole() else "")),
                ("dtype", st),
                ("elements", d["elements"]),
                ("storage", m.storage_of(it.name) + f", {human_bytes(d['elements'] * ST_ITEMSIZE[st])}"),
                ("min / max", f"{fmt(d['min'])} / {fmt(d['max'])}"),
                ("mean / std", f"{fmt(d['mean'])} / {fmt(d['std'])}"),
                ("norm", d["norm"]),
                ("zeros", f"{fmt_int(d['zeros'])} ({fmt_pct(d['zeros'] / max(1, d['elements']))})"),
                ("NaN / Inf", f"{d['nan']} / {d['inf']}"),
            ],
            title=it.text,
        )


@command("stats", "per-tensor or per-row/column table: norm, mean, std, kurtosis, sparsity", "read", [arg("sel"), arg("--by", choices=["row", "col"], default=None), arg("-n", type=int, default=32, help="rows to show with --by")])
def cmd_stats(sess, a):
    m = sess.model
    sel = sess.select(a.sel)
    if a.by is None:
        rows = []
        for it in sel:
            s = R.stats(region(m, it))
            rows.append([it.text, fmt_shape(region(m, it).shape), s["norm"], s["mean"], s["std"], s["kurtosis"], fmt_pct(s["sparsity"]), s["max_abs"]])
        print_table(["tensor", "shape", "norm", "mean", "std", "kurtosis", "sparsity", "max|x|"], rows)
        return
    for it in sel:
        x = region(m, it)
        rows = R.stats_by(x, a.by)
        shown = rows[: a.n]
        table = [[r["index"], r["norm"], r["mean"], r["std"], r["kurtosis"], fmt_pct(r["sparsity"]), r["max_abs"]] for r in shown]
        print_table([a.by, "norm", "mean", "std", "kurtosis", "sparsity", "max|x|"], table, title=f"{it.text} by {a.by}  ({len(rows)} {a.by}s{', first ' + str(a.n) if len(rows) > a.n else ''})")


@command("top", "largest entries or rows/columns with indices", "read", [arg("sel"), arg("-n", type=int, default=20), arg("--by", choices=["abs", "value", "rownorm", "colnorm"], default="abs")])
def cmd_top(sess, a):
    m = sess.model
    sel = sess.select(a.sel)
    for it in sel:
        x = region(m, it)
        res = R.top(x, a.n, a.by)
        label = {"abs": "|value|", "value": "value", "rownorm": "row norm", "colnorm": "col norm"}[a.by]
        rows = [[_idx(i), v] for i, v in res]
        print_table(["index", label], rows, title=f"{it.text}  top {len(res)} by {a.by}")


def _idx(i: tuple) -> str:
    return "[" + ", ".join(str(j) for j in i) + "]"


@command("hist", "terminal histogram", "read", [arg("sel"), arg("--bins", type=int, default=40), arg("--log", action="store_true")])
def cmd_hist(sess, a):
    m = sess.model
    sel = sess.select(a.sel)
    for it in sel:
        print_histogram(region(m, it), bins=a.bins, log=a.log, title=it.text)


@command("heat", "terminal heatmap of a (downsampled) slice, colour-scaled, with axis indices", "read", [arg("sel"), arg("--rows", type=int, default=48), arg("--cols", type=int, default=96), arg("--abs", dest="use_abs", action="store_true")])
def cmd_heat(sess, a):
    m = sess.model
    sel = sess.select(a.sel)
    for it in sel:
        x = region(m, it)
        ro = co = 0
        if it.index is not None:
            offs = [p.start or 0 if isinstance(p, slice) else (p if isinstance(p, int) else 0) for p in it.index]
            ro = offs[0] if len(offs) > 0 else 0
            co = offs[1] if len(offs) > 1 else 0
        print_heatmap(x, rows=a.rows, cols=a.cols, use_abs=a.use_abs, title=it.text, row_offset=ro, col_offset=co)


@command("outliers", "channels whose magnitude exceeds k× the median (salient-channel candidates)", "read", [arg("sel"), arg("--k", type=float, default=20.0), arg("--axis", choices=["row", "col"], default="col")])
def cmd_outliers(sess, a):
    m = sess.model
    sel = sess.select(a.sel)
    for it in sel:
        d = R.outliers(region(m, it), a.k, a.axis)
        chans = d["channels"]
        out(f"{it.text}: {len(chans)} of {d['n_channels']:,} {d['kind']}s exceed {fmt(a.k)}× median max|x| ({fmt(d['median'])} → threshold {fmt(d['threshold'])})")
        if chans:
            print_table([d["kind"], "max|x|", "× median"], [[i, v, r] for i, v, r in chans[:50]])


@command("spectrum", "singular values; --fit adds the ESD power-law exponent α and a verdict band", "read", [arg("sel"), arg("--fit", action="store_true"), arg("-n", type=int, default=12, help="singular values to list")])
def cmd_spectrum(sess, a):
    m = sess.model
    sel = sess.select(a.sel)
    for it in sel:
        x = region(m, it)
        if x.ndim != 2:
            raise UsageError(f"{it.text} has shape {x.shape}; spectrum needs a 2-D matrix (use a slice)")
        sp = spectrum_of(x, fit=a.fit)
        s = sp["sv"]
        out(f"[bold]{it.text}[/bold]  {fmt_shape(x.shape)}  {sp['n']} singular values  σ₁ = {fmt(sp['max'])}  σ_min = {fmt(sp['min'])}  cond = {fmt(sp['condition'])}", markup=True)
        out("  " + sparkline(s, 60) + "  (σ, largest → smallest)")
        out("  top: " + ", ".join(fmt(v) for v in s[: a.n]))
        if a.fit:
            f = sp["fit"]
            if math.isfinite(f.alpha):
                out(f"  ESD power-law tail (CSN MLE, KS-minimised xmin): α = {fmt(f.alpha)} ± {fmt(f.sigma)}  xmin = {fmt(f.xmin)}  tail n = {f.n_tail}/{f.n_total}  KS = {fmt(f.ks)}")
                out(f"  verdict: [bold]{f.band}[/bold] — {f.verdict}", markup=True)
            else:
                out(f"  ESD power-law tail: {f.verdict}")


@command("rank", "effective rank and energy curve", "read", [arg("sel"), arg("--energy", type=float, default=0.99)])
def cmd_rank(sess, a):
    m = sess.model
    sel = sess.select(a.sel)
    for it in sel:
        x = region(m, it)
        if x.ndim < 2:
            raise UsageError(f"{it.text} has shape {x.shape}; rank needs a matrix")
        r = R.rank(x, a.energy)
        out(f"[bold]{it.text}[/bold]  {fmt_shape(x.shape)}: effective rank (entropy) = {fmt(r['effective_rank'])}, stable rank = {fmt(r['stable_rank'])}, rank at {fmt_pct(a.energy)} energy = {r['rank_at_energy']} of {r['n']}", markup=True)
        out("  energy curve: " + "  ".join(f"{fmt_pct(lvl)}→{k}" for lvl, k in r["curve"]))
        out("  " + sparkline(r["cum"], 60) + "  (cumulative energy)")


@command("heads", "per-head norms of Q, K, V, O and the QK / OV circuit norms", "read", [arg("layer"), arg("--head", type=int, default=None), arg("--qk", action="store_true"), arg("--ov", action="store_true"), arg("--score", choices=["induction", "copy", "prev"], default=None, help="behavioural score on synthetic sequences (needs a runner)")], completes="layer")
def cmd_heads(sess, a):
    m = sess.model
    names = m.current_names()
    q = m.current(find_layer_tensor(a.layer, "self_attn.q_proj", names))
    k = m.current(find_layer_tensor(a.layer, "self_attn.k_proj", names))
    v = m.current(find_layer_tensor(a.layer, "self_attn.v_proj", names))
    o = m.current(find_layer_tensor(a.layer, "self_attn.o_proj", names))
    g, rows = head_table(q, k, v, o, m.config)
    if a.score:
        from .diagnose import head_scores

        scores = head_scores(sess, m, a.layer, a.score)
        print_table(["head", "kv", f"{a.score} score", "‖Q‖", "‖K‖", "‖V‖", "‖O‖"], [[r["head"], r["kv"], scores[r["head"]], r["q"], r["k"], r["v"], r["o"]] for r in rows], title=f"{a.layer}: {g.n_heads} heads × {g.head_dim} ({g.n_kv} KV heads)  score = {a.score}")
        return
    if a.head is not None:
        if not 0 <= a.head < g.n_heads:
            raise UsageError(f"head {a.head} out of range; heads 0–{g.n_heads - 1} exist")
        hs = slice_head(q, k, v, o, a.head, g)
        if not (a.qk or a.ov):
            a.qk = a.ov = True
        for label, mat in (("QK", qk_circuit(hs) if a.qk else None), ("OV", ov_circuit(hs) if a.ov else None)):
            if mat is None:
                continue
            c = circuit_stats(mat)
            print_kv(
                [("shape", fmt_shape(c["shape"])), ("‖·‖_F", c["norm"]), ("trace", c["trace"]), ("top σ", ", ".join(fmt(x) for x in c["top_sv"])), ("rank at 90%", c["rank90"]), ("stable rank", c["stable_rank"]), ("asymmetry ‖M−Mᵀ‖/‖M‖", c["symmetry"])],
                title=f"{a.layer} head {a.head} (kv {hs.kv}) {label} circuit = " + ("W_qᵀ W_k" if label == "QK" else "W_o W_v"),
            )
        return
    print_table(["head", "kv", "‖Q‖", "‖K‖", "‖V‖", "‖O‖", "‖QK‖", "‖OV‖"], [[r["head"], r["kv"], r["q"], r["k"], r["v"], r["o"], r["qk"], r["ov"]] for r in rows], title=f"{a.layer}: {g.n_heads} heads × {g.head_dim} ({g.n_kv} KV heads, hidden {g.hidden})")


@command("compare", "relative Frobenius change, cosine, changed-fraction per tensor or per layer; sorted", "read", [arg("a"), arg("b"), arg("path", nargs="?", default=None), arg("--by", choices=["tensor", "layer"], default="tensor"), arg("-n", type=int, default=40)], needs_model=False, completes="model")
def cmd_compare(sess, a):
    ma, mb = sess.get_model(a.a), sess.get_model(a.b)
    names_a, names_b = set(ma.current_names()), set(mb.current_names())
    names = sorted(names_a & names_b)
    if a.path:
        names = [n for n in names if n in set(sess.select(a.path, ma).names())]
    only_a, only_b = sorted(names_a - names_b), sorted(names_b - names_a)
    rows = []
    for n in names:
        x, y = ma.current(n), mb.current(n)
        if x.shape != y.shape:
            rows.append({"key": n, "rel_change": float("nan"), "cosine": float("nan"), "changed_fraction": 1.0, "l2_delta": float("nan"), "numel": 0, "note": f"shape {fmt_shape(x.shape)} vs {fmt_shape(y.shape)}"})
            continue
        c = R.compare_tensor(x, y)
        c["key"] = n
        c["numel"] = x.size
        c["note"] = ""
        rows.append(c)
    if a.by == "layer":
        groups: dict[str, list] = {}
        for r in rows:
            groups.setdefault(R.layer_of(r["key"]), []).append(r)
        agg = []
        for key, rs in groups.items():
            numel = sum(r["numel"] for r in rs) or 1
            l2 = math.sqrt(sum(r["l2_delta"] ** 2 for r in rs if math.isfinite(r["l2_delta"])))
            base = math.sqrt(sum(float(jnp.linalg.norm(jnp.asarray(ma.current(r["key"]), dtype=jnp.float64))) ** 2 for r in rs))
            cosines = [r["cosine"] for r in rs if math.isfinite(r["cosine"])]
            agg.append({"key": key, "rel_change": l2 / base if base else float("nan"), "cosine": fmean(cosines) if cosines else float("nan"), "changed_fraction": sum(r["changed_fraction"] * r["numel"] for r in rs) / numel, "l2_delta": l2, "note": ""})
        rows = agg
    rows.sort(key=lambda r: -(r["rel_change"] if math.isfinite(r["rel_change"]) else float("inf")))
    table = [[r["key"], r["rel_change"], r["cosine"], fmt_pct(r["changed_fraction"]), r["l2_delta"], r["note"]] for r in rows[: a.n]]
    print_table([a.by, "rel Δ‖·‖_F", "cosine", "changed", "‖Δ‖₂", "note"], table, title=f"{a.a} → {a.b}  ({len(rows)} {a.by}s{', top ' + str(a.n) if len(rows) > a.n else ''})")
    if only_a or only_b:
        out(f"only in {a.a}: {len(only_a)}  only in {a.b}: {len(only_b)}" + (f"  e.g. {', '.join((only_a + only_b)[:4])}" if only_a or only_b else ""))


__all__ = ["strip_prefix"]
