# Contributing

## Set up

```sh
git clone https://github.com/9braxanet/weightshell && cd weightshell
uv venv && uv pip install -e ".[dev]"      # or: python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q
```

Optional runners: `uv pip install -e ".[mlx]"` (Apple silicon) or `".[torch]"`.

## Generated files

Three files are generated and committed; regenerate them after changing what they describe:

| file | regenerate with | changes when |
|---|---|---|
| `docs/REFERENCE.md` | `python docs/gen_reference.py` | any command's help text |
| `docs/banner.svg` | `python docs/gen_banner.py` | banner design |
| `docs/fig-*.svg` | `python docs/gen_figures.py` | manual figures |

`fixtures/tiny-qwen` is a deterministic random model written by `tests/fixtures.py`; the tests build
their own copies under a temp directory and do not depend on it.

## Conventions

- Every command is address-then-verb; write commands stage, never write directly.
- Surgical recipes default to `--scan`; `--apply` stages; `--force` overrides pins.
- Numerical code goes in `ws/ops/`, argument handling in `ws/commands/`, JAX only via `ws/backend.py`
  (the one exception is `ws/runners/jax_runner.py`, which calls `jax.grad` for `importance --method fisher`).
- Commands that patch or differentiate the forward pass (`trace`, `importance`, `bake-direction`) target
  the jax runner; keep the mlx and torch runners read-only wrappers.
- Add a test under `tests/` for every behaviour change; the suite must stay runnable on CPU with no network.
