"""`python -m ws` → shell;  `python -m ws <cmd> ...` → one command."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
