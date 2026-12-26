"""Engineer commands: new delete resize lora loop config (structural edits are staged too)."""
from __future__ import annotations

import json
import math

from ..backend import jnp
from ..ops import engineer as E
from ..ops.engineer import lora_names
from ..render import fmt, fmt_shape, out
from ..render.tables import print_kv, print_table
from ..staging import stage, stage_delete
from ..store import is_float_dtype
from . import UsageError, arg, command
from .common import argv_text, float_selection, print_staged, stage_region


@command("new", "add a tensor: new <path> <shape> [--init zeros|ones|normal|identity]", "engineer", [arg("path"), arg("shape"), arg("--init", choices=["zeros", "ones", "normal", "identity"], default="zeros"), arg("--std", type=float, default=None), arg("--seed", type=int, default=0), arg("--dtype", default="F32")], completes="none")
def cmd_new(sess, a):
    m = sess.model
    if a.path in m.current_names():
        raise UsageError(f"{a.path} already exists; use `delete` first or pick another name")
    shape = E.parse_shape(a.shape)
    arr = E.new_tensor(shape, a.init, a.seed, a.std)
    stage(m, a.path, arr, argv_text(a), dtype=a.dtype)
    out(f"new {a.path} {fmt_shape(shape)} {a.dtype} init={a.init}")
    print_staged(m)


@command("delete", "remove a tensor", "engineer", [arg("sel"), arg("--force", action="store_true")])
def cmd_delete(sess, a):
    m = sess.model
    sel = sess.select(a.sel)
    for it in sel:
        if not it.is_whole():
            raise UsageError("delete takes whole tensors (no slice)")
        if any(p.name == it.name for p in m.pins) and not a.force:
            raise UsageError(f"{it.name} is pinned; use --force")
        stage_delete(m, it.name, argv_text(a))
        out(f"delete {it.name}")
    print_staged(m)


@command("resize", "change a tensor's shape, padding with a value or cropping", "engineer", [arg("sel"), arg("shape"), arg("--pad", type=float, default=0.0), arg("--crop", action="store_true", help="(informational; cropping happens whenever the new shape is smaller)"), arg("--force", action="store_true")])
def cmd_resize(sess, a):
    m = sess.model
    shape = E.parse_shape(a.shape)
    for it in float_selection(sess, a.sel):
        if not it.is_whole():
            raise UsageError("resize takes whole tensors")
        x = m.current(it.name)
        new = E.resize(x, shape, a.pad)
        stage(m, it.name, new, argv_text(a))
        out(f"resize {it.name}: {fmt_shape(x.shape)} → {fmt_shape(shape)} (pad {fmt(a.pad)})")
    print_staged(m)


@command("lora attach", "add zero-initialised LoRA factors A (r×in) and B (out×r) for a tensor", "engineer", [arg("sel"), arg("--rank", type=int, required=True), arg("--alpha", type=float, default=None), arg("--seed", type=int, default=0)])
def cmd_lora_attach(sess, a):
    m = sess.model
    for it in float_selection(sess, a.sel):
        if not it.is_whole():
            raise UsageError("lora attach takes whole tensors")
        an, bn = lora_names(it.name)
        if an in m.current_names():
            raise UsageError(f"{it.name} already has an adapter ({an})")
        A, B = E.lora_init(m.current_shape(it.name), a.rank, a.seed)
        stage(m, an, A, argv_text(a))
        stage(m, bn, B, argv_text(a))
        lora = json.loads(m.metadata.get("weightshell.lora", "{}"))
        lora[it.name] = {"rank": a.rank, "alpha": a.alpha if a.alpha is not None else a.rank}
        m.metadata["weightshell.lora"] = json.dumps(lora)
        out(f"lora attach {it.name}: A {fmt_shape(A.shape)}, B {fmt_shape(B.shape)} (rank {a.rank}, alpha {lora[it.name]['alpha']})")
    print_staged(m)


def _adapters(m, sel_text, sess):
    lora = json.loads(m.metadata.get("weightshell.lora", "{}"))
    if sel_text:
        names = [it.name for it in sess.select(sel_text)]
        return {n: lora[n] for n in names if n in lora}, lora
    return dict(lora), lora


@command("lora merge", "fold B·A·(alpha/r) into the base weights and remove the factors", "engineer", [arg("sel", nargs="?", default=None)])
def cmd_lora_merge(sess, a):
    m = sess.model
    adapters, lora = _adapters(m, a.sel, sess)
    if not adapters:
        raise UsageError("no attached adapters" + (f" on {a.sel}" if a.sel else ""))
    for name, spec in adapters.items():
        an, bn = lora_names(name)
        w = m.current(name)
        new = E.lora_merge(w, m.current(an), m.current(bn), spec.get("alpha"))
        stage(m, name, new, argv_text(a))
        stage_delete(m, an, argv_text(a))
        stage_delete(m, bn, argv_text(a))
        lora.pop(name, None)
        out(f"lora merge {name}: ‖W‖ {fmt(jnp.linalg.norm(w))} → {fmt(jnp.linalg.norm(new))}, ‖BA‖·α/r = {fmt(jnp.linalg.norm(new.astype(jnp.float64) - w.astype(jnp.float64)))}")
    m.metadata["weightshell.lora"] = json.dumps(lora)
    print_staged(m)


@command("lora detach", "remove LoRA factors without merging", "engineer", [arg("sel", nargs="?", default=None)])
def cmd_lora_detach(sess, a):
    m = sess.model
    adapters, lora = _adapters(m, a.sel, sess)
    if not adapters:
        raise UsageError("no attached adapters" + (f" on {a.sel}" if a.sel else ""))
    for name in adapters:
        an, bn = lora_names(name)
        stage_delete(m, an, argv_text(a))
        stage_delete(m, bn, argv_text(a))
        lora.pop(name, None)
        out(f"lora detach {name}")
    m.metadata["weightshell.lora"] = json.dumps(lora)
    print_staged(m)


@command("loop", "record a repeat-block spec in checkpoint metadata (weightshell.loop = {start, end, k}); tensors unchanged; --clear removes it", "engineer", [arg("layers", nargs="?", default=None, help="layer range a:b (half-open) or a single layer"), arg("--k", type=int, default=None, help="how many times the block runs (≥ 1)"), arg("--clear", action="store_true", help="remove the loop spec")], completes="layer")
def cmd_loop(sess, a):
    m = sess.model
    if a.clear:
        if a.layers or a.k is not None:
            raise UsageError("--clear takes no layer range or --k")
        if "weightshell.loop" not in m.metadata:
            out("no loop spec set")
            return
        old = m.metadata.pop("weightshell.loop")
        out(f"weightshell.loop cleared (was {old}); recorded in the next `commit`")
        return
    if not a.layers or a.k is None:
        raise UsageError("usage: loop a:b --k K   |   loop --clear")
    n_layers = m.config.get("num_hidden_layers")
    start, end = E.parse_layer_range(a.layers, n_layers)
    spec = E.loop_spec(start, end, a.k)
    prev = m.metadata.get("weightshell.loop")
    m.metadata["weightshell.loop"] = json.dumps(spec)
    out(f"weightshell.loop = {json.dumps(spec)}  (layers {start}–{end - 1} run {a.k}×; metadata only, written by `save`; honoured by the jax runner)" + (f"  replaced {prev}" if prev and prev != json.dumps(spec) else ""))
    if a.k == 1:
        out("  note: --k 1 is the normal forward pass; `loop --clear` removes the spec instead")


@command("config show", "show config.json (or one key)", "engineer", [arg("key", nargs="?", default=None)], completes="none")
def cmd_config_show(sess, a):
    m = sess.model
    if not m.config and not a.key:
        out("no config.json loaded")
        return
    v = E.config_get(m.config, a.key)
    if isinstance(v, dict):
        print_kv([(k, json.dumps(val) if not isinstance(val, str) else val) for k, val in v.items()], title=a.key or "config.json")
    else:
        out(f"{a.key} = {json.dumps(v)}")


@command("config set", "set a config.json key (value parsed as JSON when possible)", "engineer", [arg("key"), arg("value")], completes="none")
def cmd_config_set(sess, a):
    m = sess.model
    m.config = E.config_set(m.config, a.key, E.parse_config_value(a.value))
    out(f"config {a.key} = {json.dumps(E.config_get(m.config, a.key))}  (written by `save`)")


@command("pin", "protect weights: later edits that would change them refuse unless --force; --importance pins the top-scored weights", "surgery", [arg("sel", nargs="?", default=None), arg("--unpin", action="store_true"), arg("--list", action="store_true"), arg("--importance", action="store_true", help="pin the most important weights from the last `importance` scan of this model"), arg("--top-frac", type=float, default=0.01, help="with --importance: fraction of scored weights to pin"), arg("--top", type=int, default=None, help="with --importance: number of weights to pin instead of a fraction")])
def cmd_pin(sess, a):
    m = sess.model
    if a.importance:
        _pin_by_importance(sess, m, a)
        return
    if a.list or not a.sel:
        if not m.pins:
            out("no pins")
        else:
            print_table(["pinned region"], [[p.text] for p in m.pins])
        return
    sel = sess.select(a.sel)
    if a.unpin:
        before = len(m.pins)
        gone = {it.text for it in sel.items}
        m.pins = [p for p in m.pins if p.text not in gone]
        out(f"unpinned {before - len(m.pins)} region(s)")
        return
    for it in sel:
        if it not in m.pins:
            m.pins.append(it)
    n = sum(int(math.prod(it.read_shape(m.current_shape(it.name)))) for it in sel)
    out(f"pinned {len(sel)} region(s), {n:,} weights: {', '.join(it.text for it in sel.items[:4])}{' …' if len(sel) > 4 else ''}")


def _pin_by_importance(sess, m, a) -> None:
    from ..address import Item
    from ..backend import to_host
    from ..ops.trace import threshold_for_top

    imp = sess.importance.get(m.name)
    if imp is None:
        raise UsageError(f"no importance scores for {m.name}; run `importance [sel] --method wanda|fisher` first")
    names = [it.name for it in sess.select(a.sel)] if a.sel else sorted(imp.scores)
    scores = {n: imp.scores[n] for n in names if n in imp.scores}
    if not scores:
        raise UsageError("the selection has no scored tensors")
    if a.unpin:
        before = len(m.pins)
        m.pins = [p for p in m.pins if not p.index_text.startswith("top ")]
        out(f"unpinned {before - len(m.pins)} importance region(s)")
        return
    thr = threshold_for_top(list(scores.values()), frac=a.top_frac, count=a.top)
    total = 0
    added = 0
    for n, s in scores.items():
        mask = to_host(jnp.asarray(s) >= thr)
        k = int(mask.sum())
        if k == 0:
            continue
        idx = tuple(jnp.asarray(ix) for ix in mask.nonzero())
        text = f"top {k} by {imp.method}"
        item = Item(n, idx, text)
        m.pins = [p for p in m.pins if not (p.name == n and p.index_text.startswith("top "))] + [item]
        total += k
        added += 1
    out(f"pinned {total:,} weights in {added} tensors (score ≥ {thr:.3g}, {imp.method}, {imp.source}); `pin --list` shows them, `pin --unpin --importance` removes them")


__all__ = ["is_float_dtype", "stage_region", "print_table"]
