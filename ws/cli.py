"""argparse front end.

    ws                       → interactive shell
    ws <cmd> [args]          → run one command (stateless; load models with -m)
    ws -m PATH [-m PATH2] <cmd> [args]
    ws script session.ws     → replay a recorded session

The shell and the CLI parse the same argv with the same argparse configuration and
call the same command function, so their output is identical (`run_argv`).
"""
from __future__ import annotations

import shlex
import sys
from typing import Sequence

from .commands import COMMANDS, HelpShown, Parser, ShellExit, UsageError, build_subparser, load_all, split_command
from .commands.common import Errors, print_error
from .render import get_console
from .staging import Session

load_all()


def run_argv(sess: Session, argv: list[str]) -> bool:
    """Run one command.  Returns True on success, False after printing an error."""
    cmd, rest = split_command(argv)
    if cmd is None:
        print_error(UsageError(f"unknown command {argv[0]!r}; try `help`" if argv else "empty command"))
        return False
    parser = build_subparser(cmd)
    try:
        ns = parser.parse_args(rest)
    except HelpShown:
        get_console().print(parser.format_help(), markup=False, highlight=False)
        return True
    except UsageError as e:
        print_error(e)
        return False
    ns._argv = list(argv)
    if cmd.needs_model and sess.current is None:
        print_error(UsageError("no model loaded; use `load <path>` (or `ws -m <path> …`)"))
        return False
    try:
        cmd.run(sess, ns)
    except ShellExit:
        raise
    except Errors as e:
        print_error(e)
        return False
    except KeyboardInterrupt:
        print_error(UsageError("interrupted"))
        return False
    if sess.recording is not None and cmd.name not in ("record", "stop"):
        sess.recording.write(shlex.join(argv) + "\n")
        sess.recording.flush()
    return True


def run_line(sess: Session, line: str) -> bool:
    line = line.strip()
    if not line or line.startswith("#"):
        return True
    try:
        argv = join_brackets(shlex.split(line))
    except ValueError as e:
        print_error(UsageError(f"cannot parse line: {e}"))
        return False
    return run_argv(sess, argv)


def join_brackets(tokens: list[str]) -> list[str]:
    """Re-join tokens split inside an unbalanced `[...]`, so `w[0:16, :]` is one argument."""
    out: list[str] = []
    depth = 0
    for tok in tokens:
        if depth > 0:
            out[-1] += " " + tok
        else:
            out.append(tok)
        depth += tok.count("[") - tok.count("]")
        depth = max(depth, 0)
    return out


def build_cli_parser() -> Parser:
    p = Parser(prog="ws", description="weightshell: read, write and engineer neural network weights", add_help=True)
    p.add_argument("-m", "--model", action="append", default=[], metavar="PATH", help="checkpoint(s) to load before running the command (first becomes current)")
    p.add_argument("--version", action="store_true", help="print the version and exit")
    p.add_argument("command", nargs="*", help="command and its arguments; omit for the shell")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # separate global options from the command: everything after the first non-option token is the command
    globals_, rest = [], []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in ("-m", "--model") and i + 1 < len(argv):
            globals_ += [tok, argv[i + 1]]
            i += 2
            continue
        if tok.startswith("--model=") or tok == "--version" or tok in ("-h", "--help"):
            globals_.append(tok)
            i += 1
            continue
        rest = argv[i:]
        break
    parser = build_cli_parser()
    try:
        ns = parser.parse_args(globals_)
    except HelpShown:
        get_console().print(parser.format_help(), markup=False, highlight=False)
        get_console().print("commands: " + ", ".join(sorted(COMMANDS)), markup=False, highlight=False)
        return 0
    except UsageError as e:
        print_error(e)
        return 2
    if ns.version:
        from . import __version__

        print(f"weightshell {__version__}")
        return 0
    sess = Session()
    for path in ns.model:
        try:
            sess.load(path)
        except Errors as e:
            print_error(e)
            return 1
    if len(ns.model) > 1:
        sess.current_name = next(iter(sess.models))
    if not rest:
        from .shell import Shell

        return Shell(sess).run()
    try:
        ok = run_argv(sess, rest)
    except ShellExit:
        return 0
    return 0 if ok else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
