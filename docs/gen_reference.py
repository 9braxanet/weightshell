"""Regenerate docs/REFERENCE.md from the shell's own `help` output.  Run: .venv/bin/python docs/gen_reference.py"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

WS = Path(sys.executable).parent / "ws"
HEADER = """# weightshell command reference

Generated from `ws help` and `ws help <command>` by `docs/gen_reference.py`; do not edit by hand.
Conventions: `<sel>` is any address (path, glob, slice, `@name`), see the manual §3. Commands marked
*scan/apply* write nothing unless `--apply` is given. `--force` overrides `pin`.
"""


def main() -> None:
    txt = subprocess.run([WS, "help"], capture_output=True, text=True).stdout
    groups: dict[str, list[tuple[str, str]]] = {}
    cur = None
    for line in txt.splitlines():
        if line and not line.startswith(" "):
            cur = line.strip()
            groups[cur] = []
        elif line.startswith("  ") and cur:
            m = re.match(r"\s+(\S+(?: \S+)?)\s{2,}(.*)", line)
            if m:
                groups[cur].append((m.group(1), m.group(2)))
    out = [HEADER]
    toc = ["\n## Contents\n"]
    for g, cmds in groups.items():
        if not cmds:
            continue
        toc.append(f"- **{g}**: " + ", ".join(f"[`{n}`](#{n.replace(' ', '-')})" for n, _ in cmds))
    out.extend(toc)
    for g, cmds in groups.items():
        if not cmds:
            continue
        out.append(f"\n## {g}\n")
        for name, summ in cmds:
            h = subprocess.run([WS, "help", name], capture_output=True, text=True).stdout.strip()
            out.append(f"\n### {name}\n\n{summ}\n\n```text\n{h}\n```\n")
    Path(__file__).with_name("REFERENCE.md").write_text("\n".join(out))
    print(f"REFERENCE.md: {sum(len(c) for c in groups.values())} commands in {sum(1 for c in groups.values() if c)} groups")


if __name__ == "__main__":
    main()
