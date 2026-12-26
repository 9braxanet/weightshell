"""Session commands: load / models / use / save / snapshot / rollback / history / undo / redo /
script / record / stop / help / quit / sel / select / commit / discard / diff / patches / patch."""
from __future__ import annotations

import json
from pathlib import Path

from ..address import select_heads, select_neuron
from ..patch import Patch, PatchError, patch_diff, stage_patch
from ..render import fmt, fmt_int, fmt_pct, get_console, out
from ..render.tables import print_kv, print_table
from ..staging import StagingError, commit, diff_rows, discard, pending_config_changes, redo, staging_summary, undo
from ..store import StoreError
from . import COMMANDS, GROUPS, ShellExit, UsageError, arg, build_subparser, command
from .common import fmt_shape


@command("load", "open a checkpoint (lazy); several models can be open, one is current", "session", [arg("path"), arg("--as", dest="name", help="name to refer to the model by")], needs_model=False, completes="path")
def cmd_load(sess, a):
    m = sess.load(a.path, a.name)
    out(f"loaded {m.name}: {m.store.format}, {len(m.names()):,} tensors, {fmt_int(m.total_params())} params" + (f", config.json ({m.config.get('model_type', '?')})" if m.config else ""))


@command("models", "list open models", "session", needs_model=False, completes="none")
def cmd_models(sess, a):
    if not sess.models:
        out("no models loaded")
        return
    rows = []
    for name, m in sess.models.items():
        rows.append([("* " if name == sess.current_name else "  ") + name, m.store.format, len(m.names()), m.total_params(), len(m.history), "yes" if m.staged else "-", m.store.path])
    print_table(["name", "format", "tensors", "params", "patches", "staged", "path"], rows)


@command("use", "switch the current model", "session", [arg("name")], needs_model=False, completes="model")
def cmd_use(sess, a):
    m = sess.use(a.name)
    out(f"current model: {m.name}")


@command("save", "write current state (original + committed patches) as a new checkpoint", "session", [arg("path"), arg("--patched-only", action="store_true", help="write only tensors touched by committed patches"), arg("--shard-size", type=str, default=None, help="split safetensors shards at this size, e.g. 2GB")], completes="path")
def cmd_save(sess, a):
    m = sess.model
    if m.staged:
        raise StagingError("there is a staged edit; `commit` or `discard` it before saving")
    shard = _parse_size(a.shard_size) if a.shard_size else None
    files = m.save(a.path, patched_only=a.patched_only, shard_size=shard)
    out(f"saved {m.name} → {a.path}  ({len(files)} file{'s' if len(files) != 1 else ''}, {len(m.history)} patch{'es' if len(m.history) != 1 else ''} applied" + (", patched tensors only" if a.patched_only else "") + ")")
    ws_meta = sorted(k for k in m.metadata if k.startswith("weightshell."))
    if ws_meta and a.path.lower().endswith((".npz", ".pt", ".pth")):
        out(f"warning: {a.path.rsplit('.', 1)[-1]} files carry no metadata; {', '.join(ws_meta)} not written (a reloaded model will not have them; save as .safetensors or a directory to keep them)")


def _parse_size(s: str) -> int:
    s = s.strip().upper()
    mult = 1
    for suf, k in (("GB", 1024**3), ("MB", 1024**2), ("KB", 1024), ("G", 1024**3), ("M", 1024**2), ("K", 1024), ("B", 1)):
        if s.endswith(suf):
            mult = k
            s = s[: -len(suf)]
            break
    return int(float(s) * mult)


@command("snapshot", "name the current state of the model", "session", [arg("name")], completes="none")
def cmd_snapshot(sess, a):
    sess.snapshot(a.name)
    out(f"snapshot {a.name!r}: {len(sess.model.history)} patches applied")


@command("rollback", "return the model to a named snapshot", "session", [arg("name")], completes="snapshot")
def cmd_rollback(sess, a):
    sess.rollback(a.name)
    out(f"rolled back to {a.name!r}: {len(sess.model.history)} patches applied")


@command("snapshots", "list snapshots of the current model", "session", completes="none")
def cmd_snapshots(sess, a):
    m = sess.model
    if not m.snapshots:
        out("no snapshots")
        return
    print_table(["name", "patches", "tensors in overlay"], [[n, len(s.history), len(s.overlay)] for n, s in m.snapshots.items()])


@command("history", "edit history (committed patches, undo/redo state)", "session", completes="none")
def cmd_history(sess, a):
    m = sess.model
    if not m.history and not m.redo:
        out("no edits")
        return
    rows = []
    for i, p in enumerate(m.history):
        rows.append([str(i + 1), p.id, p.stats["tensors"], p.stats["elements"], fmt_pct(p.stats["fraction"]), p.stats["l2_delta"], p.rationale or "-"])
    for p in reversed(m.redo):
        rows.append(["(redo)", p.id, p.stats["tensors"], p.stats["elements"], fmt_pct(p.stats["fraction"]), p.stats["l2_delta"], p.rationale or "-"])
    print_table(["#", "id", "tensors", "elements", "fraction", "‖Δ‖₂", "rationale"], rows)


@command("undo", "undo the last committed patch", "session", completes="none")
def cmd_undo(sess, a):
    p = undo(sess.model)
    out(f"undid {p.id}: {p.stats['tensors']} tensors, {fmt_int(p.stats['elements'])} elements restored" + (f"  ({p.rationale})" if p.rationale else ""))


@command("redo", "re-apply the last undone patch", "session", completes="none")
def cmd_redo(sess, a):
    p = redo(sess.model)
    out(f"redid {p.id}: {p.stats['tensors']} tensors, {fmt_int(p.stats['elements'])} elements" + (f"  ({p.rationale})" if p.rationale else ""))


@command("script", "run a command file (one command per line; # comments)", "session", [arg("file"), arg("--stop-on-error", action="store_true")], needs_model=False, completes="path")
def cmd_script(sess, a):
    from ..cli import run_line

    path = Path(a.file).expanduser()
    if not path.exists():
        raise UsageError(f"{path} does not exist")
    con = get_console()
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        con.print(f"[dim]> {line}[/dim]", markup=True, highlight=False)
        ok = run_line(sess, line)
        if not ok and a.stop_on_error:
            raise UsageError(f"script stopped at: {line}")


@command("record", "append every subsequent command to a file (until `stop`)", "session", [arg("file")], needs_model=False, completes="path")
def cmd_record(sess, a):
    if sess.recording is not None:
        raise UsageError(f"already recording to {sess.record_path}; `stop` first")
    sess.recording = open(Path(a.file).expanduser(), "a")
    sess.record_path = a.file
    out(f"recording to {a.file}")


@command("stop", "stop recording", "session", needs_model=False, completes="none")
def cmd_stop(sess, a):
    if sess.recording is None:
        raise UsageError("not recording")
    sess.recording.close()
    sess.recording = None
    out(f"stopped recording to {sess.record_path}")
    sess.record_path = None


@command("help", "list commands, or show one command's usage", "session", [arg("cmd", nargs="*")], needs_model=False, completes="command")
def cmd_help(sess, a):
    con = get_console()
    if a.cmd:
        name = " ".join(a.cmd)
        if name not in COMMANDS:
            raise UsageError(f"unknown command {name!r}; try `help`")
        con.print(build_subparser(COMMANDS[name]).format_help(), markup=False, highlight=False)
        return
    for g in GROUPS:
        cmds = [c for k, c in COMMANDS.items() if c.group == g and k == c.name]
        if not cmds:
            continue
        con.print(f"[bold]{g}[/bold]", markup=True)
        w = max(len(c.name) for c in cmds)
        for c in cmds:
            con.print(f"  {c.name:<{w}}  {c.help}", markup=False, highlight=False)
    con.print("[dim]help <cmd> shows usage; explain <recipe> explains a recipe; quit exits[/dim]", markup=True)


@command("quit", "exit the shell", "session", needs_model=False, completes="none")
def cmd_quit(sess, a):
    raise ShellExit()


COMMANDS["exit"] = COMMANDS["quit"]


# ---------------------------------------------------------------------------
# selections
# ---------------------------------------------------------------------------


@command("sel", "save a selection: sel name = <sel>; `sel` alone lists saved selections", "session", [arg("spec", nargs="*")], needs_model=False, completes="sel")
def cmd_sel(sess, a):
    if not a.spec:
        if not sess.selections:
            out("no saved selections")
            return
        print_table(["name", "selection", "regions"], [[f"@{k}", v.text, len(v)] for k, v in sess.selections.items()])
        return
    text = " ".join(a.spec)
    if "=" not in text:
        raise UsageError("usage: sel <name> = <selection>")
    name, expr = (s.strip() for s in text.split("=", 1))
    name = name.lstrip("@")
    sel = sess.select(expr)
    sess.selections[name] = sel
    out(f"@{name} = {expr}  ({len(sel)} region{'s' if len(sel) != 1 else ''}: {', '.join(i.text for i in sel.items[:4])}{' …' if len(sel) > 4 else ''})")


@command("select heads", "resolve one attention head to its q/k/v/o slices (saved as @heads)", "session", [arg("layer"), arg("h", help="h=<n>"), arg("--as", dest="name", default="heads")], completes="layer")
def cmd_select_heads(sess, a):
    m = sess.model
    h = _kv_int(a.h, "h")
    sel = select_heads(a.layer, h, m.current_names(), m.config, m.current_shape)
    sess.selections[a.name] = sel
    _print_selection(sess, sel, a.name)


@command("select neuron", "resolve one MLP unit to its gate/up rows and down column (saved as @neuron)", "session", [arg("layer"), arg("i", help="i=<n>"), arg("--as", dest="name", default="neuron")], completes="layer")
def cmd_select_neuron(sess, a):
    m = sess.model
    i = _kv_int(a.i, "i")
    sel = select_neuron(a.layer, i, m.current_names(), m.current_shape)
    sess.selections[a.name] = sel
    _print_selection(sess, sel, a.name)


def _kv_int(text: str, key: str) -> int:
    t = text.strip()
    if "=" in t:
        k, v = t.split("=", 1)
        if k.strip() != key:
            raise UsageError(f"expected {key}=<n>, got {text!r}")
        t = v
    try:
        return int(t)
    except ValueError as e:
        raise UsageError(f"expected {key}=<n>, got {text!r}") from e


def _print_selection(sess, sel, name):
    m = sess.model
    rows = []
    for it in sel:
        rows.append([it.text, fmt_shape(it.read_shape(m.current_shape(it.name)))])
    print_table(["region", "shape"], rows, title=f"@{name}")


# ---------------------------------------------------------------------------
# staged edit: diff / commit / discard
# ---------------------------------------------------------------------------


@command("diff", "the staged (uncommitted) edit, as a change summary", "read", completes="none")
def cmd_diff(sess, a):
    m = sess.model
    cfg, meta = pending_config_changes(m)
    if not m.staged and not cfg and not meta:
        out("nothing staged")
        return
    for key, (b, a_) in cfg.items():
        out(f"config {key}: {json.dumps(b)} → {json.dumps(a_)}")
    for key, (b, a_) in meta.items():
        out(f"metadata {key}: {b!r} → {a_!r}")
    if not m.staged:
        out("(config/metadata changes only; `commit` records them in a patch)")
        return
    rows = diff_rows(m)
    table = []
    for r in rows:
        table.append([r.name, r.kind, f"{fmt_shape(r.shape_before)} → {fmt_shape(r.shape_after)}" if r.kind == "reshaped" else fmt_shape(r.shape_after if r.shape_after else r.shape_before), r.elements, fmt_pct(r.fraction), r.l2, r.norm_before, r.norm_after, r.max_abs])
    print_table(["tensor", "kind", "shape", "elements", "of tensor", "‖Δ‖₂", "‖before‖", "‖after‖", "max|Δ|"], table)
    out("commands: " + "; ".join(m.staged.commands))
    out(staging_summary(m))


@command("commit", "apply the staged edit as a patch", "write", [arg("-m", "--message", default="", help="rationale recorded in the patch")], completes="none")
def cmd_commit(sess, a):
    p = commit(sess.model, a.message)
    extra = ""
    if p.config_changes or p.metadata_changes:
        extra = f", {len(p.config_changes)} config + {len(p.metadata_changes)} metadata key(s)"
    out(f"committed {p.id}: {p.stats['tensors']} tensors, {fmt_int(p.stats['elements'])} elements ({fmt_pct(p.stats['fraction'])} of weights), ‖Δ‖₂ = {fmt(p.stats['l2_delta'])}{extra}" + (f"  — {p.rationale}" if p.rationale else ""))


@command("discard", "drop the staged edit", "write", completes="none")
def cmd_discard(sess, a):
    m = sess.model
    cfg_p, meta_p = pending_config_changes(m)
    pending = len(cfg_p) + len(meta_p)
    n = discard(m)
    out(f"discarded staged edit ({n} tensor{'s' if n != 1 else ''}" + (f", {pending} config/metadata change{'s' if pending != 1 else ''}" if pending else "") + ")")


# ---------------------------------------------------------------------------
# patches
# ---------------------------------------------------------------------------


@command("patches", "list committed patches", "read", completes="none")
def cmd_patches(sess, a):
    m = sess.model
    if not m.history:
        out("no patches")
        return
    rows = [[p.id, p.created, p.stats["tensors"], p.stats["elements"], fmt_pct(p.stats["fraction"]), p.stats["l2_delta"], p.rationale or "-"] for p in m.history]
    print_table(["id", "created", "tensors", "elements", "fraction", "‖Δ‖₂", "rationale"], rows)


def _find_patch(sess, ref: str) -> Patch:
    m = sess.current
    if m is not None:
        if ref.lstrip("#").isdigit() and 1 <= int(ref.lstrip("#")) <= len(m.history):
            return m.history[int(ref.lstrip("#")) - 1]
        for p in m.history + m.redo:
            if p.id == ref or p.id.startswith(ref):
                return p
    path = Path(ref).expanduser()
    if path.exists():
        try:
            return Patch.load(path)
        except PatchError as e:
            raise UsageError(str(e)) from e
    raise UsageError(f"no patch {ref!r}" + (f"; committed: {', '.join(p.id for p in m.history) or 'none'}" if m else ""))


@command("patch show", "show one committed patch by id or history number (or a patch file)", "read", [arg("id")], needs_model=False, completes="patch")
def cmd_patch_show(sess, a):
    p = _find_patch(sess, a.id)
    print_kv(
        [
            ("id", p.id),
            ("created", p.created),
            ("rationale", p.rationale or "-"),
            ("model hash before", p.model_hash_before),
            ("model hash after", p.model_hash_after),
            ("tensors", p.stats["tensors"]),
            ("elements", p.stats["elements"]),
            ("fraction", fmt_pct(p.stats["fraction"])),
            ("‖Δ‖₂", p.stats["l2_delta"]),
            ("commands", "; ".join(p.commands) or "-"),
        ],
        title=f"patch {p.id}",
    )
    rows = [[n, t.kind, fmt_shape(t.shape), t.dtype, t.elements, t.l2] for n, t in p.tensors.items()]
    if rows:
        print_table(["tensor", "kind", "shape", "dtype", "elements", "‖Δ‖₂"], rows)
    for key, (b, a_) in p.config_changes.items():
        out(f"  config {key}: {json.dumps(b)} → {json.dumps(a_)}")
    for key, (b, a_) in p.metadata_changes.items():
        out(f"  metadata {key}: {b!r} → {a_!r}")


@command("patch export", "write a committed patch to a directory or .wsp zip", "read", [arg("id"), arg("file")], completes="patch")
def cmd_patch_export(sess, a):
    p = _find_patch(sess, a.id)
    where = p.export(a.file)
    out(f"exported {p.id} → {where}  ({p.stats['tensors']} tensors, {fmt_int(p.stats['elements'])} elements, fraction {fmt_pct(p.stats['fraction'])})")


@command("patch apply", "stage a patch file onto the current model (checks shapes first)", "write", [arg("file"), arg("--dry-run", action="store_true")], completes="path")
def cmd_patch_apply(sess, a):
    m = sess.model
    try:
        p = Patch.load(a.file)
    except PatchError as e:
        raise UsageError(str(e)) from e
    rep = stage_patch(m, p, dry_run=a.dry_run)
    out(f"patch {p.id}: {len(p.tensors)} tensors; model hash {'matches' if rep.hash_match else 'differs from'} the patch's model_hash_before")
    if rep.missing:
        out(f"  missing in {m.name}: {', '.join(rep.missing)}")
    for name, have, want in rep.shape_mismatch:
        out(f"  shape mismatch: {name} is {fmt_shape(have)} here, patch expects {fmt_shape(want)}")
    out(f"  overlap: {len(rep.ok)}/{len(p.tensors)} tensors ({fmt_pct(rep.overlap())})")
    if not rep.clean:
        out("  not applied: fix the mismatches or use a patch made for this geometry")
        return
    if a.dry_run:
        out("  dry run: nothing staged")
        return
    out(staging_summary(m))


@command("patch diff", "compare two patches (ids or files)", "read", [arg("a"), arg("b")], needs_model=False, completes="patch")
def cmd_patch_diff(sess, a):
    pa, pb = _find_patch(sess, a.a), _find_patch(sess, a.b)
    rows = patch_diff(pa, pb)
    table = [[r["tensor"], "yes" if r["in_a"] else "-", "yes" if r["in_b"] else "-", fmt_pct(r["overlap"]), r["l2_a"], r["l2_b"], r["l2_diff"], r["cosine"]] for r in rows]
    print_table(["tensor", f"in {pa.id}", f"in {pb.id}", "index overlap", "‖Δa‖", "‖Δb‖", "‖Δa−Δb‖", "cosine"], table)


__all__ = ["StoreError"]
