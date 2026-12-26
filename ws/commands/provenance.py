"""Provenance commands: blame (which patches touched a region) and bisect (which patch broke a metric)."""
from __future__ import annotations

import contextlib
import re
import shlex
import subprocess
import tempfile

from ..ops import trace as TR
from ..render import fmt, out
from ..render.tables import print_table
from ..staging import StagingError, apply_patch
from . import UsageError, arg, command
from .check import RUNNER_ARG, evaluate, load_prompt_set, runner_for


@command("blame", "which committed patches touched a region, how much, and why", "session", [arg("sel")], completes="sel")
def cmd_blame(sess, a):
    m = sess.model
    sel = sess.select(a.sel)
    if not m.history:
        out("no committed patches; nothing to blame")
        return
    for it in sel:
        rows = []
        touched_total = 0
        for n, p in enumerate(m.history, 1):
            if it.name not in p.tensors:
                continue
            ov = TR.region_overlap(p.tensors[it.name], it)
            if ov["elements"] == 0 and not ov["note"]:
                continue
            touched_total += ov["elements"]
            rows.append([n, p.id, f"{ov['elements']:,}", "-" if ov["l2"] != ov["l2"] else fmt(ov["l2"]), ov["kind"] + (f" · {ov['note']}" if ov["note"] else ""), p.rationale or "-", p.commands[0] if p.commands else "-"])
        try:
            size = 1
            for d in it.read_shape(m.current_shape(it.name)):
                size *= int(d)
        except Exception:
            size = 0
        if not rows:
            out(f"{it.text}: untouched by the {len(m.history)} committed patch{'es' if len(m.history) != 1 else ''}")
            continue
        print_table(["#", "patch", "elements in region", "‖Δ‖ in region", "delta", "rationale", "first command"], rows, title=f"blame {it.text}" + (f"  ({size:,} weights)" if size else ""))
        last = rows[-1]
        out(f"  {len(rows)} of {len(m.history)} patches touched it · last: #{last[0]} {last[1]} · `patch show {last[1]}` for the full record")


# ---------------------------------------------------------------------------
# bisect
# ---------------------------------------------------------------------------


@command(
    "bisect",
    "binary-search the patch history for the first patch that broke a metric",
    "session",
    [
        arg("--metric", default=None, help="shell command; the checkpoint path of each state is appended; last number on stdout is the score"),
        arg("--set", dest="prompt_set", default=None, help="instead of --metric: prompt file scored by mean loss with a runner (lower is better)"),
        arg("--good", type=int, default=0, help="state known good (0 = before any patch, n = after patch #n)"),
        arg("--bad", type=int, default=None, help="state known bad (default: the current state)"),
        arg("--threshold", type=float, default=None, help="score at or past which a state counts as bad (default: midpoint of the good and bad scores)"),
        arg("--lower-is-better", action="store_true", help="for --metric: smaller scores are better"),
        arg("--max-tokens", type=int, default=16),
        RUNNER_ARG,
    ],
    completes="none",
)
def cmd_bisect(sess, a):
    m = sess.model
    if m.staged:
        raise StagingError("there is a staged edit; `commit` or `discard` it before bisecting")
    H = len(m.history)
    if H == 0:
        raise UsageError("no committed patches to bisect")
    if not a.metric and not a.prompt_set:
        raise UsageError("give --metric \"<command>\" or --set <prompts>")
    bad = H if a.bad is None else a.bad
    good = a.good
    if not 0 <= good < bad <= H:
        raise UsageError(f"need 0 ≤ good < bad ≤ {H} (states: 0 = original, n = after patch #n); got good={good} bad={bad}")
    lower_better = bool(a.prompt_set) or a.lower_is_better
    prompts = load_prompt_set(a.prompt_set) if a.prompt_set else None
    runner_name = a.runner

    evaluations: list[tuple[int, float, str]] = []

    def score(state: int) -> float:
        with _at_state(m, state):
            if a.metric:
                val = _run_metric(m, a.metric)
            else:
                val = evaluate(runner_for(sess, m, runner_name), prompts, a.max_tokens)["loss"]
        return val

    g = score(good)
    b = score(bad)
    if g == b or (lower_better and g > b) or (not lower_better and g < b):
        raise UsageError(f"the metric does not separate the states: state {good} scores {fmt(g)}, state {bad} scores {fmt(b)} ({'lower' if lower_better else 'higher'} is better)")
    thr = a.threshold if a.threshold is not None else (g + b) / 2

    def is_bad(val: float) -> bool:
        return val >= thr if lower_better else val <= thr

    evaluations.append((good, g, "good"))
    evaluations.append((bad, b, "bad"))
    lo, hi = good, bad
    while hi - lo > 1:
        mid = (lo + hi) // 2
        val = score(mid)
        verdict = "bad" if is_bad(val) else "good"
        evaluations.append((mid, val, verdict))
        if verdict == "bad":
            hi = mid
        else:
            lo = mid
    evaluations.sort()
    rows = [[st, "original" if st == 0 else f"after #{st} {m.history[st - 1].id}", fmt(v), verdict] for st, v, verdict in evaluations]
    print_table(["state", "model", "score", "verdict"], rows, title=f"bisect  threshold {fmt(thr)} ({'lower' if lower_better else 'higher'} is better)")
    culprit = m.history[hi - 1]
    out(f"first bad patch: #{hi} {culprit.id}  — {culprit.rationale or '(no rationale)'}")
    out(f"  commands: {'; '.join(culprit.commands) or '-'}")
    out(f"  {len(evaluations)} evaluations for {H} patches · `patch show {culprit.id}` · `blame <sel>` to see what else touched its tensors")


@contextlib.contextmanager
def _at_state(m, state: int):
    """Temporarily revert the model to the state after `state` patches (restored on exit)."""
    snap = m.take_snapshot()
    try:
        for p in reversed(m.history[state:]):
            apply_patch(m, p, -1)
        yield
    finally:
        m.restore_snapshot(snap)


def _run_metric(m, metric: str) -> float:
    with tempfile.TemporaryDirectory(prefix="ws-bisect-") as td:
        m.save(td)
        r = subprocess.run(shlex.split(metric) + [td], capture_output=True, text=True, check=False)
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", r.stdout)
    if r.returncode != 0 or not nums:
        raise UsageError(f"metric command failed (exit {r.returncode}): {r.stderr.strip()[:200] or r.stdout.strip()[:200]}")
    return float(nums[-1])

