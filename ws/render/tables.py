"""rich tables for tensor statistics."""
from __future__ import annotations

from typing import Any, Iterable, Sequence

from rich import box
from rich.markup import escape
from rich.table import Table

from . import fmt, get_console


def make_table(columns: Sequence[str], rows: Iterable[Sequence[Any]], title: str | None = None, justify: dict[str, str] | None = None) -> Table:
    """Build a compact table; numeric cells are formatted with 4 significant figures."""
    t = Table(title=escape(title) if title else None, box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False, title_justify="left", header_style="bold")
    justify = justify or {}
    left = ("tensor", "name", "path", "site", "finding", "recipe", "kind", "why", "rationale", "id", "command", "verdict", "region", "note", "selection", "pinned region", "created")
    for c in columns:
        t.add_column(c, justify=justify.get(c, "left" if c in left or c.startswith("in ") else "right"), overflow="fold", no_wrap=(c in ("tensor", "region", "id", "created", "name", "kind", "layer", "head", "group")))
    for r in rows:
        t.add_row(*[escape(_cell(v)) for v in r])
    return t


def _cell(v: Any) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, (tuple, list)):
        return "(" + ", ".join(str(x) for x in v) + ")"
    return fmt(v)


NARROW_WIDTH = 100  # below this many columns a grid wraps into one-word cells; use a record layout instead


def print_table(columns: Sequence[str], rows: Iterable[Sequence[Any]], title: str | None = None, **kw: Any) -> None:
    con = get_console()
    rows = list(rows)
    if con.width < NARROW_WIDTH and len(columns) >= 4 and rows:
        print_records(columns, rows, title)
        return
    con.print(make_table(columns, rows, title, **kw))


def print_records(columns: Sequence[str], rows: Sequence[Sequence[Any]], title: str | None = None) -> None:
    """Narrow-terminal layout: one block per row, the first column as its heading, the rest as `name  value` lines."""
    con = get_console()
    if title:
        con.print(f"[bold]{escape(title)}[/bold]", markup=True)
    # a leading "#" (rank) column joins the next column in the heading: "#1  layers.0 mlp.down_proj"
    skip = 2 if columns[0] == "#" and len(columns) > 2 else 1
    w = max(len(c) for c in columns[skip:])
    for r in rows:
        cells = [_cell(v) for v in r]
        head = f"#{cells[0]}  {cells[1]}" if skip == 2 else cells[0]
        con.print(f"[bold]{escape(head)}[/bold]", markup=True)
        for name, val in zip(columns[skip:], cells[skip:]):
            con.print(f"  {name:<{w}}  {val}", markup=False, soft_wrap=True)
    n = len(rows)
    con.print(f"[dim]({n} row{'s' if n != 1 else ''}; widen the terminal past {NARROW_WIDTH} columns for a grid)[/dim]", markup=True)


def kv_lines(pairs: Iterable[tuple[str, Any]], indent: int = 2) -> str:
    pairs = list(pairs)
    w = max((len(k) for k, _ in pairs), default=0)
    return "\n".join(" " * indent + f"{k:<{w}}  {_cell(v)}" for k, v in pairs)


def print_kv(pairs: Iterable[tuple[str, Any]], title: str | None = None) -> None:
    con = get_console()
    if title:
        con.print(f"[bold]{escape(title)}[/bold]", markup=True)
    con.print(kv_lines(pairs), markup=False)
