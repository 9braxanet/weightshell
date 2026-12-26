"""Command registry shared by the CLI and the shell.

A command is a name, a help string, a group, a list of argparse argument specs and a
function `run(session, ns)`.  Both front ends parse the same argv with the same
argparse configuration and call the same function, so their output is identical.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Any, Callable


class UsageError(Exception):
    pass


class HelpShown(Exception):
    pass


class ShellExit(Exception):
    pass


class Parser(argparse.ArgumentParser):
    """argparse that raises instead of exiting."""

    def error(self, message: str) -> None:  # type: ignore[override]
        raise UsageError(f"{self.prog}: {message}\n{self.format_usage().rstrip()}")

    def print_help(self, file=None) -> None:  # type: ignore[override]
        pass  # the caller prints format_help() through the rich console after HelpShown

    def exit(self, status: int = 0, message: str | None = None) -> None:  # type: ignore[override]
        if message:
            raise UsageError(message.rstrip())
        raise HelpShown()


@dataclass
class Arg:
    flags: tuple[str, ...]
    kwargs: dict[str, Any] = field(default_factory=dict)


def arg(*flags: str, **kwargs: Any) -> Arg:
    return Arg(flags, kwargs)


@dataclass
class Command:
    name: str
    help: str
    group: str
    args: list[Arg]
    run: Callable[[Any, argparse.Namespace], Any]
    needs_model: bool = True
    completes: str = "sel"  # what the first positional completes to: sel | model | path | none | patch | recipe

    def configure(self, p: argparse.ArgumentParser) -> None:
        for a in self.args:
            p.add_argument(*a.flags, **a.kwargs)


COMMANDS: dict[str, Command] = {}
GROUPS = ["session", "read", "write", "engineer", "check", "diagnose", "surgery", "extrapolate"]


def command(name: str, help: str, group: str, args: list[Arg] | None = None, needs_model: bool = True, completes: str = "sel"):
    def deco(fn):
        COMMANDS[name] = Command(name, help, group, list(args or []), fn, needs_model, completes)
        return fn

    return deco


def build_subparser(cmd: Command, parent: argparse.ArgumentParser | None = None) -> Parser:
    p = Parser(prog=cmd.name, description=cmd.help, add_help=True)
    cmd.configure(p)
    return p


def split_command(argv: list[str]) -> tuple[Command | None, list[str]]:
    """Match the longest registered (possibly two-word) command at the start of argv."""
    if not argv:
        return None, argv
    if len(argv) >= 2 and f"{argv[0]} {argv[1]}" in COMMANDS:
        return COMMANDS[f"{argv[0]} {argv[1]}"], argv[2:]
    if argv[0] in COMMANDS:
        return COMMANDS[argv[0]], argv[1:]
    return None, argv


def first_words() -> list[str]:
    return sorted({c.split(" ")[0] for c in COMMANDS})


def subwords(first: str) -> list[str]:
    return sorted(c.split(" ", 1)[1] for c in COMMANDS if c.startswith(first + " "))


def load_all() -> None:
    """Import every command module (registration happens at import)."""
    from . import check, circuits, diagnose, engineer, extrapolate, provenance, read, session, surgery, write  # noqa: F401
