"""prompt_toolkit REPL: completion of commands, tensor paths and flags; persistent history;
prompt shows the current model and a `*` when an edit is staged."""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Some terminal panes (e.g. the Claude desktop app) cannot answer cursor-position requests;
# prompt_toolkit then prints a warning on every start. The shell never needs CPR.
os.environ.setdefault("PROMPT_TOOLKIT_NO_CPR", "1")

from prompt_toolkit import PromptSession  # noqa: E402
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import FileHistory

from .cli import run_line
from .commands import COMMANDS, ShellExit, build_subparser, first_words, split_command, subwords
from .render import get_console
from .staging import Session

HISTORY = Path(os.environ.get("WS_HISTORY", "~/.ws_history")).expanduser()


class WsCompleter(Completer):
    def __init__(self, sess: Session):
        self.sess = sess

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        words = text.split(" ")
        current = words[-1]
        if len(words) == 1:
            for w in first_words():
                if w.startswith(current):
                    yield Completion(w, start_position=-len(current))
            return
        cmd, rest = split_command([w for w in words[:-1] if w])
        if cmd is None and len(words) == 2 and subwords(words[0]):
            for w in subwords(words[0]):
                if w.startswith(current):
                    yield Completion(w, start_position=-len(current))
            return
        if cmd is None:
            return
        if current.startswith("-"):
            parser = build_subparser(cmd)
            for action in parser._actions:
                for flag in action.option_strings:
                    if flag.startswith(current):
                        yield Completion(flag, start_position=-len(current), display_meta=(action.help or "")[:40])
            return
        yield from self._complete_value(cmd, current)

    def _complete_value(self, cmd, current):
        kind = cmd.completes
        if kind == "model":
            for n in self.sess.models:
                if n.startswith(current):
                    yield Completion(n, start_position=-len(current))
            return
        if kind == "path":
            yield from self._complete_path(current)
            return
        if kind == "command":
            for n in COMMANDS:
                if n.startswith(current):
                    yield Completion(n, start_position=-len(current))
            return
        if kind == "recipe":
            from .explain import RECIPES

            for n in RECIPES:
                if n.startswith(current):
                    yield Completion(n, start_position=-len(current))
            return
        if kind == "snapshot" and self.sess.current is not None:
            for n in self.sess.current.snapshots:
                if n.startswith(current):
                    yield Completion(n, start_position=-len(current))
            return
        if kind == "patch" and self.sess.current is not None:
            for p in self.sess.current.history:
                if p.id.startswith(current):
                    yield Completion(p.id, start_position=-len(current), display_meta=p.rationale[:40])
            return
        if kind in ("sel", "layer") and self.sess.current is not None:
            m = self.sess.current
            if current.startswith("@"):
                for n in self.sess.selections:
                    if ("@" + n).startswith(current):
                        yield Completion("@" + n, start_position=-len(current))
                return
            seen = set()
            for name in m.current_names():
                for cand in (name, name[6:] if name.startswith("model.") else None):
                    if cand is None or not cand.startswith(current):
                        continue
                    # complete one dotted component at a time
                    tail = cand[len(current) :]
                    nxt = tail.split(".", 1)[0]
                    comp = current + nxt
                    if comp not in seen:
                        seen.add(comp)
                        if "." in tail:
                            yield Completion(comp + ".", start_position=-len(current))
                        else:
                            yield Completion(comp, start_position=-len(current), display_meta=str(m.current_shape(name)))

    @staticmethod
    def _complete_path(current):
        p = Path(current).expanduser()
        base = p if current.endswith("/") else p.parent
        prefix = "" if current.endswith("/") else p.name
        try:
            for child in sorted(base.iterdir()):
                if child.name.startswith(prefix):
                    yield Completion(str(child) + ("/" if child.is_dir() else ""), start_position=-len(current))
        except OSError:
            return


class Shell:
    def __init__(self, sess: Session | None = None):
        self.sess = sess or Session()

    def prompt_text(self) -> str:
        m = self.sess.current
        if m is None:
            return "ws> "
        return f"ws[{m.name}{'*' if m.staged else ''}]> "

    def run(self) -> int:
        if not sys.stdin.isatty():
            # piped input: run the lines like a script, no prompt rendering
            for line in sys.stdin:
                try:
                    self.run_line(line)
                except ShellExit:
                    break
            return 0
        try:
            HISTORY.parent.mkdir(parents=True, exist_ok=True)
            history = FileHistory(str(HISTORY))
        except OSError:
            history = None
        ps: PromptSession = PromptSession(history=history, completer=WsCompleter(self.sess), complete_while_typing=False)
        con = get_console()
        from . import __version__

        con.print(f"[bold]weightshell[/bold] {__version__} — `help` lists commands, `load <path>` opens a checkpoint, `quit` exits", markup=True)
        while True:
            try:
                line = ps.prompt(self.prompt_text())
            except KeyboardInterrupt:
                continue
            except EOFError:
                break
            try:
                self.run_line(line)
            except ShellExit:
                break
        return 0

    def run_line(self, line: str) -> bool:
        """Run one line exactly as the CLI would (shared implementation)."""
        return run_line(self.sess, line)


def main() -> int:  # pragma: no cover
    return Shell().run()
