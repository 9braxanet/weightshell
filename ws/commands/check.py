"""Check commands (need a runner): run, probe, check, runners."""
from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path

from ..backend import jnp
from ..ops.engineer import parse_layer_range
from ..render import fmt, fmt_pct, get_console, out
from ..render.hist import sparkline
from ..render.tables import print_table
from ..runners import RunnerUnavailable, available_runners, get_runner
from ..staging import StagingError
from . import UsageError, arg, command

RUNNER_ARG = arg("--runner", choices=["jax", "numpy", "mlx", "torch"], default=None, help="which runner to use (default: mlx, torch, then the built-in jax runner; numpy is an alias for jax)")

DEFAULT_PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "Once upon a time, there was a",
    "To make a cup of tea, first",
    "The quick brown fox jumps over the",
    "In 1969, astronauts first landed on the",
    "A triangle has three",
    "The opposite of hot is",
]


def runner_for(sess, model, name: str | None):
    try:
        return get_runner(model, name)
    except RunnerUnavailable as e:
        raise UsageError(str(e)) from e


@command("runners", "show which runners are installed", "check", needs_model=False, completes="none")
def cmd_runners(sess, a):
    rows = []
    for name, err in available_runners().items():
        rows.append([name, "available" if err is None else "not installed", "honoured" if name == "jax" else "ignored (refuses to load a model that has one)", {"mlx": "pip install 'weightshell[mlx]'", "torch": "pip install 'weightshell[torch]'", "jax": "built in (tiny Llama/Qwen2-style models; `--runner numpy` is an alias)"}[name] if err else ""])
    print_table(["runner", "status", "loop spec", "how to enable"], rows)


@command("run", "generate with the current (patched) weights", "check", [arg("text"), arg("--max-tokens", type=int, default=32), RUNNER_ARG], completes="none")
def cmd_run(sess, a):
    r = runner_for(sess, sess.model, a.runner)
    text, n, limit = r.generate(a.text, a.max_tokens)
    out(f"[{r.name} runner] {a.text!r} → {text!r}  ({n} tokens{', hit token limit' if limit else ''})")


@command("probe", "activation norms per layer, attention patterns per head, or logit-lens top tokens", "check", [arg("text"), arg("--layers", default=None, help="a:b"), arg("--what", choices=["act", "attn", "logitlens"], default="act"), arg("-k", type=int, default=5), RUNNER_ARG], completes="none")
def cmd_probe(sess, a):
    m = sess.model
    r = runner_for(sess, m, a.runner)
    n_layers = m.config.get("num_hidden_layers")
    lo, hi = parse_layer_range(a.layers, n_layers) if a.layers else (0, n_layers or 10**6)
    if a.what == "act":
        acts = r.activations(a.text)
        rows = []
        for pi, li, _, _ in acts.passes():
            if not lo <= li < hi:
                continue
            h = acts.resid[pi + 1]
            norms = jnp.linalg.norm(jnp.asarray(h), axis=-1)
            mlp = jnp.asarray(acts.mlp[pi]) if pi < len(acts.mlp) else None
            rows.append([acts.pass_label(pi), fmt(norms.mean()), fmt(norms.max()), sparkline(norms, 24), fmt(float(jnp.abs(mlp).mean())) if mlp is not None else "-", fmt_pct(float((jnp.abs(mlp).max(axis=0) < 1e-6).mean())) if mlp is not None else "-"])
        print_table(["layer", "mean ‖resid‖", "max ‖resid‖", "per token", "mean |mlp act|", "silent units"], rows, title=f"[{r.name}] {len(acts.tokens)} tokens: {a.text!r}")
        _loop_note(acts)
        return
    if a.what == "attn":
        acts = r.attention(a.text)
        if not acts.attn:
            raise UsageError(f"the {r.name} runner does not return attention patterns")
        toks = [r.decode([t]) for t in acts.tokens]
        con = get_console()
        for pi, li, _, _ in acts.passes():
            if not lo <= li < hi:
                continue
            pat = jnp.asarray(acts.attn[pi])
            con.print(f"[bold]{acts.pass_label(pi)}[/bold]  attention from the last token ({toks[-1]!r}) — rows: heads, columns: positions", markup=True)
            rows = []
            for h in range(pat.shape[0]):
                last = pat[h, -1]
                rows.append([h, sparkline(last, min(40, len(last))), int(jnp.argmax(last)), fmt(float(last.max())), fmt(float(jnp.mean(jnp.diagonal(pat[h])))), fmt(float(jnp.mean(jnp.diagonal(pat[h], offset=-1)))) if pat.shape[1] > 1 else "-"])
            print_table(["head", "pattern", "argmax pos", "max", "self", "prev-token"], rows)
        _loop_note(acts)
        return
    acts, lens = r.logit_lens_acts(a.text, a.k)
    rows = []
    for pi, li, _, _ in acts.passes():
        if not lo <= li < hi:
            continue
        rows.append([acts.pass_label(pi), "  ".join(f"{t!r} {p:.2f}" for t, p in lens[pi])])
    print_table(["after layer", f"top-{a.k} next token (prob)"], rows, title=f"[{r.name}] logit lens for {a.text!r}")
    _loop_note(acts)


def _loop_note(acts) -> None:
    note = acts.loop_note()
    if note:
        out(f"  {note}; rows are per pass, in execution order")


@command("check", "run a prompt set before and after the current patch; accuracy / loss / token-limit hits", "check", [arg("--set", dest="prompt_set", default=None, help="file: one prompt per line, or JSONL {prompt, answer}"), arg("--before", default=None, help="snapshot to compare against (default: state before the last patch, or committed state if an edit is staged)"), arg("--max-tokens", type=int, default=16), RUNNER_ARG], completes="none")
def cmd_check(sess, a):
    m = sess.model
    prompts = load_prompt_set(a.prompt_set)
    after = evaluate(runner_for(sess, m, a.runner), prompts, a.max_tokens)
    with before_state(sess, m, a.before) as label:
        before = evaluate(runner_for(sess, m, a.runner), prompts, a.max_tokens)
    rows = [
        ["prompts", before["n"], after["n"]],
        ["mean loss (nats/token)", fmt(before["loss"]), fmt(after["loss"])],
        ["accuracy (answer prefix)", fmt_pct(before["acc"]) if before["acc"] is not None else "-", fmt_pct(after["acc"]) if after["acc"] is not None else "-"],
        ["token-limit hits", before["limit"], after["limit"]],
        ["identical completions", "-", f"{sum(1 for b, c in zip(before['outs'], after['outs']) if b == c)}/{after['n']}"],
    ]
    print_table(["metric", f"before ({label})", "after (current)"], rows, title="check")
    if after["n"] <= 8:
        print_table(["prompt", "before", "after"], [[p[:40], b[:30], c[:30]] for p, b, c in zip([p["prompt"] for p in prompts], before["outs"], after["outs"])])


def load_prompt_set(path: str | None) -> list[dict]:
    if not path:
        return [{"prompt": p, "answer": None} for p in DEFAULT_PROMPTS]
    p = Path(path).expanduser()
    if not p.exists():
        raise UsageError(f"{p} does not exist")
    items = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            d = json.loads(line)
            items.append({"prompt": d["prompt"], "answer": d.get("answer")})
        else:
            items.append({"prompt": line, "answer": None})
    return items


def evaluate(runner, prompts: list[dict], max_tokens: int) -> dict:
    losses, outs, limit, correct, answered = [], [], 0, 0, 0
    for item in prompts:
        text, n, hit = runner.generate(item["prompt"], max_tokens)
        outs.append(text)
        limit += int(hit)
        full = item["prompt"] + (" " + item["answer"] if item["answer"] else "")
        loss, _ = runner.loss(full)
        losses.append(loss)
        if item["answer"]:
            answered += 1
            correct += int(text.strip().lower().startswith(item["answer"].strip().lower()))
    finite = [l for l in losses if not math.isnan(l)]
    res = {"n": len(prompts), "loss": (sum(finite) / len(finite)) if finite else float("nan"), "limit": limit, "outs": outs, "acc": (correct / answered) if answered else None}
    return res


@contextlib.contextmanager
def before_state(sess, m, snapshot: str | None):
    """Temporarily put the model in its 'before' state (restored on exit)."""
    from ..staging import apply_patch

    saved = m.take_snapshot()
    staged = m.staged
    try:
        if snapshot:
            if snapshot not in m.snapshots:
                raise StagingError(f"no snapshot {snapshot!r}; snapshots: {', '.join(m.snapshots) or 'none'}")
            m.restore_snapshot(m.snapshots[snapshot])
            yield f"snapshot {snapshot}"
        elif staged:
            m.staged = type(staged)()
            yield "committed state"
        elif m.history:
            last = m.history[-1]
            apply_patch(m, last, -1)
            yield f"before patch {last.id}"
        else:
            yield "same (no patch)"
    finally:
        m.restore_snapshot(saved)
        m.staged = staged
