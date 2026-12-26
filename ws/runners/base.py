"""Runner interface: generate, activations, attention patterns, logit lens, loss.

A runner turns the current (patched) weights into a runnable model.  Three runners exist:

    jax     jitted JAX forward pass for Llama/Qwen2-style checkpoints (small models, tests);
            `numpy` is accepted as an alias for it (the name of the pre-JAX runner)
    mlx     mlx-lm (optional extra `mlx`)
    torch   transformers (optional extra `torch`)

`get_runner` picks the first one that can load the model (order: mlx, torch, jax, or the
one requested) and raises RunnerUnavailable with install instructions otherwise.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..backend import Array, jit, jnp
from ..store import Model


class RunnerUnavailable(Exception):
    pass


LOOP_KEY = "weightshell.loop"


def loop_spec(model: Model) -> dict | None:
    """The parsed `weightshell.loop` spec of `model`, or None."""
    import json

    raw = model.metadata.get(LOOP_KEY)
    if not raw:
        return None
    try:
        d = json.loads(raw)
        return {"start": int(d["start"]), "end": int(d["end"]), "k": int(d["k"])}
    except (ValueError, KeyError, TypeError) as e:
        raise RunnerUnavailable(f"{LOOP_KEY} metadata is malformed ({raw!r}); `loop --clear` removes it") from e


def refuse_loop(model: Model, runner: str) -> None:
    """Raise RunnerUnavailable when `model` carries a loop spec this runner would ignore."""
    if LOOP_KEY in model.metadata:
        raise RunnerUnavailable(f"the {runner} runner ignores {LOOP_KEY} (block repetition) and would run the un-looped model; use --runner jax, or `loop --clear`")


@dataclass
class Activations:
    """Activations of one forward pass, one entry per executed block (a *pass*).

    Without a `weightshell.loop` spec there is one pass per layer and pass i is layer i.
    With a loop, `order` says which layer ran at each pass, e.g. (0, 1, 0, 1) for
    `loop 0:2 --k 2`; use `passes()`, `resid_after()`, `mlp_by_layer()` and `attn_for()`
    rather than indexing by layer number.
    """

    tokens: list[int]
    resid: list[Array]  # P+1 arrays (T, hidden): embeddings, then after each pass
    mlp: list[Array]  # P arrays (T, intermediate): the MLP unit activations silu(gate)·up
    attn: list[Array] = field(default_factory=list)  # P arrays (H, T, T)
    logits: Array | None = None  # (T, vocab)
    order: tuple[int, ...] = ()  # layer executed at each pass; () means (0, 1, …, P-1)
    head_out: list[Array] = field(default_factory=list)  # P arrays (T, nh, d): per-head context before o_proj (jax runner)
    mlp_out: list[Array] = field(default_factory=list)  # P arrays (T, hidden): MLP output added to the residual (jax runner)

    def layer_order(self) -> tuple[int, ...]:
        return self.order or tuple(range(len(self.mlp)))

    @property
    def looped(self) -> bool:
        o = self.layer_order()
        return len(set(o)) != len(o)

    def passes(self) -> list[tuple[int, int, int, int]]:
        """(pass index, layer, repeat number 1-based, repeats of that layer) per pass."""
        o = self.layer_order()
        total = {li: o.count(li) for li in set(o)}
        seen: dict[int, int] = {}
        out = []
        for i, li in enumerate(o):
            seen[li] = seen.get(li, 0) + 1
            out.append((i, li, seen[li], total[li]))
        return out

    def pass_label(self, i: int) -> str:
        _, li, r, n = self.passes()[i]
        return f"layers.{li}" if n == 1 else f"layers.{li} (pass {r}/{n})"

    def final_pass(self, layer: int) -> int:
        """Index of the last pass that executed `layer` (ValueError if it never ran)."""
        o = self.layer_order()
        if layer not in o:
            raise ValueError(f"layer {layer} was not executed (order {o})")
        return len(o) - 1 - o[::-1].index(layer)

    def resid_after(self, layer: int) -> Array:
        """Residual stream after the final pass of `layer`."""
        return self.resid[self.final_pass(layer) + 1]

    def attn_for(self, layer: int) -> Array:
        return self.attn[self.final_pass(layer)]

    def mlp_by_layer(self) -> dict[int, Array]:
        """MLP activations per layer, all passes of a layer concatenated along tokens."""
        groups: dict[int, list[Array]] = {}
        for i, li in enumerate(self.layer_order()):
            groups.setdefault(li, []).append(self.mlp[i])
        return {li: (v[0] if len(v) == 1 else jnp.concatenate([jnp.asarray(x) for x in v])) for li, v in groups.items()}

    def loop_note(self) -> str | None:
        """One line describing the active loop, or None."""
        if not self.looped:
            return None
        o = self.layer_order()
        rep = sorted(li for li in set(o) if o.count(li) > 1)
        k = o.count(rep[0])
        span = f"layers.{rep[0]}" if len(rep) == 1 else f"layers.{rep[0]}–{rep[-1]}"
        return f"loop active: {span} run {k}× ({len(o)} passes over {len(set(o))} layers)"


class Runner(ABC):
    name = "base"
    honours_loop = False  # True when forward() follows the weightshell.loop spec

    def __init__(self, model: Model):
        self.model = model

    # -- tokens ----------------------------------------------------------------
    @abstractmethod
    def encode(self, text: str) -> list[int]: ...

    @abstractmethod
    def decode(self, tokens: list[int]) -> str: ...

    # -- core --------------------------------------------------------------------
    @abstractmethod
    def forward(self, tokens: list[int], want_attn: bool = False) -> Activations: ...

    @abstractmethod
    def generate(self, text: str, max_tokens: int = 32) -> tuple[str, int, bool]:
        """Returns (completion text, tokens generated, hit the token limit)."""

    # -- derived -----------------------------------------------------------------
    def activations(self, text: str) -> Activations:
        return self.forward(self.encode(text))

    def attention(self, text: str) -> Activations:
        return self.forward(self.encode(text), want_attn=True)

    def logit_lens(self, text: str, k: int = 5) -> list[list[tuple[str, float]]]:
        """Top-k next-token predictions read from the residual stream after each pass."""
        return self.logit_lens_acts(text, k)[1]

    def logit_lens_acts(self, text: str, k: int = 5) -> tuple[Activations, list[list[tuple[str, float]]]]:
        """The activations and, per pass, the top-k next tokens read from the residual stream."""
        acts = self.forward(self.encode(text))
        out = []
        for h in acts.resid[1:]:
            logits = jnp.asarray(self.unembed(h[-1:]))[0]
            idx = jnp.argsort(-logits)[:k]
            p = _softmax(logits)
            out.append([(self.decode([int(i)]), float(p[i])) for i in idx])
        return acts, out

    def unembed(self, h):  # pragma: no cover - overridden where supported
        raise RunnerUnavailable(f"{self.name} runner does not expose the unembedding")

    def loss(self, text: str) -> tuple[float, int]:
        """Mean next-token negative log-likelihood over the text and the number of predicted tokens."""
        toks = self.encode(text)
        if len(toks) < 2:
            return float("nan"), 0
        acts = self.forward(toks)
        if acts.logits is None:
            raise RunnerUnavailable(f"{self.name} runner does not return logits")
        return float(_mean_nll(jnp.asarray(acts.logits), jnp.asarray(toks))), len(toks) - 1


@jit
def _softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = jnp.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


@jit
def _log_softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    return x - jnp.log(jnp.exp(x).sum(axis=-1, keepdims=True))


@jit
def _mean_nll(logits, toks):
    logp = _log_softmax(logits[:-1])
    return -logp[jnp.arange(toks.shape[0] - 1), toks[1:]].mean()


RUNNER_ORDER = ["mlx", "torch", "jax"]
RUNNER_ALIASES = {"numpy": "jax"}  # the built-in runner's pre-JAX name


def available_runners() -> dict[str, str | None]:
    """{name: None if importable else the import error}."""
    out: dict[str, str | None] = {}
    for name in RUNNER_ORDER:
        try:
            if name == "mlx":
                import mlx.core  # noqa: F401
                import mlx_lm  # noqa: F401
            elif name == "torch":
                import torch  # noqa: F401
                import transformers  # noqa: F401
            out[name] = None
        except Exception as e:  # pragma: no cover - environment dependent
            out[name] = f"{type(e).__name__}: {e}"
    return out


def get_runner(model: Model, name: str | None = None) -> Runner:
    """Build a runner for `model`.  Tries the requested runner, or mlx → torch → jax."""
    names = [RUNNER_ALIASES.get(name, name)] if name else RUNNER_ORDER
    errors: list[str] = []
    for n in names:
        try:
            if n == "jax":
                from .jax_runner import JaxRunner

                return JaxRunner(model)
            if n == "mlx":
                from .mlx_runner import MlxRunner

                return MlxRunner(model)
            if n == "torch":
                from .torch_runner import TorchRunner

                return TorchRunner(model)
            errors.append(f"{n}: unknown runner (jax | mlx | torch; numpy = jax)")
        except ImportError as e:
            errors.append(f"{n}: not installed ({e.name or e})")
        except RunnerUnavailable as e:
            errors.append(f"{n}: {e}")
        except Exception as e:  # pragma: no cover - third-party failure modes
            errors.append(f"{n}: {type(e).__name__}: {e}")
    raise RunnerUnavailable(
        "no runner can load this model:\n  " + "\n  ".join(errors) + "\n  "
        "enable one with: pip install 'weightshell[mlx]' (Apple silicon) or pip install 'weightshell[torch]'; "
        "the built-in jax runner needs a Llama/Qwen2-style config.json. Everything except run / probe / check / ▲ recipes works without a runner."
    )


__all__ = ["Runner", "Activations", "RunnerUnavailable", "get_runner", "available_runners", "loop_spec", "refuse_loop", "LOOP_KEY", "RUNNER_ORDER", "RUNNER_ALIASES", "Any"]
