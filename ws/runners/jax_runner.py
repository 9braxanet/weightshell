"""Jitted JAX forward pass for Llama / Qwen2-style decoder checkpoints.

Supports: RMSNorm, rotary embeddings, grouped-query attention with optional q/k/v biases
and q/k norms, SwiGLU MLP, tied or separate lm_head, and the `weightshell.loop` metadata
(repeat a block range k times).  Intended for tiny models and tests — it is O(T²)
attention in float32 with no KV cache.  Tokenisation uses `tokenizers` when a
tokenizer.json sits next to the checkpoint, otherwise a byte-level fallback (token = byte
value mod vocab).

The whole forward (embedding → every block → logits) is one `jax.jit` function.  Weights
are passed in as a pytree each call, so staged edits are seen without re-tracing; the
token sequence is padded to a power-of-two bucket so that generation (where T grows by
one each step) re-traces only when it crosses a bucket boundary.  Padding sits after the
real tokens and the mask is causal, so real positions never see it; outputs are sliced
back to T.
"""
from __future__ import annotations

from functools import partial
from typing import Any
from pathlib import Path

import jax

from ..backend import Array, jit, jnp
from ..store import Model
from .base import Activations, Runner, RunnerUnavailable, _softmax, loop_spec

SUPPORTED = {"qwen2", "qwen3", "llama", "mistral", "gemma", "qwen2_moe"}


def _rms(x, w, eps):
    v = jnp.mean(x * x, axis=-1, keepdims=True)
    return x / jnp.sqrt(v + eps) * w


def _silu(x):
    return x / (1.0 + jnp.exp(-x))


def _rope(x, theta):
    """x: (T, H, d) → rotated (HF half-split convention)."""
    T, H, d = x.shape
    half = d // 2
    inv = theta ** (-jnp.arange(0, half, dtype=jnp.float64) / half)
    ang = jnp.arange(T, dtype=jnp.float64)[:, None] * inv[None, :]  # (T, half)
    cos, sin = jnp.cos(ang)[:, None, :].astype(jnp.float32), jnp.sin(ang)[:, None, :].astype(jnp.float32)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(jnp.float32)


def _bucket(t: int) -> int:
    return max(8, 1 << (t - 1).bit_length())


def _forward(weights: dict, tokens: Array, emb_delta: Array, pos_mask: Array, head_mask: Array, patch_value: Array, patch_pass: Array, *, order: tuple, patch_kind: str, nh: int, nkv: int, d: int, eps: float, theta: float):
    """One jitted forward over a padded token vector.

    `weights` keys: embed, norm, lm_head (optional) and per layer `layer<L>` dicts (None leaves
    when absent).  `emb_delta` (T, hidden) is added to the embeddings (zeros normally; noise or a
    swap for causal tracing).  `patch_kind` (static) selects what is replaced at pass
    `patch_pass` (traced int, -1 = nothing) at the positions where `pos_mask` is true:
      resid  the residual stream after the pass            patch_value (T, hidden)
      attn   the attention output of the heads in head_mask patch_value (T, nh, d) (per-head context)
      mlp    the MLP output                                  patch_value (T, hidden)
    Returns resid (P+1), mlp_acts (P), attn_pats (P), head_out (P: (T, nh, d) per-head context),
    mlp_out (P: (T, hidden)) and logits.
    """
    T = tokens.shape[0]
    x = weights["embed"][tokens] + emb_delta
    resid = [x]
    mlp_acts, attn_pats, head_outs, mlp_outs = [], [], [], []
    mask = jnp.triu(jnp.full((T, T), -jnp.inf, dtype=jnp.float32), k=1)
    group = max(1, nh // nkv)
    scale = 1.0 / (d**0.5)
    pm = pos_mask[:, None]
    for pi, li in enumerate(order):
        here = patch_pass == pi
        L = weights[f"layer{li}"]
        hn = _rms(x, L["input_layernorm"], eps)
        q = hn @ L["q_proj"].T
        k = hn @ L["k_proj"].T
        v = hn @ L["v_proj"].T
        if L["q_bias"] is not None:
            q = q + L["q_bias"]
        if L["k_bias"] is not None:
            k = k + L["k_bias"]
        if L["v_bias"] is not None:
            v = v + L["v_bias"]
        q = q.reshape(T, nh, d)
        k = k.reshape(T, nkv, d)
        v = v.reshape(T, nkv, d)
        if L["q_norm"] is not None:
            q = _rms(q, L["q_norm"], eps)
        if L["k_norm"] is not None:
            k = _rms(k, L["k_norm"], eps)
        q, k = _rope(q, theta), _rope(k, theta)
        k = jnp.repeat(k, group, axis=1)
        v = jnp.repeat(v, group, axis=1)
        scores = jnp.einsum("thd,shd->hts", q, k) * scale + mask[None]
        pat = _softmax(scores)
        attn_pats.append(pat)
        ctx = jnp.einsum("hts,shd->thd", pat, v)  # (T, nh, d)
        if patch_kind == "attn":
            sel = (pm & head_mask[None, :].astype(bool))[:, :, None] & here
            ctx = jnp.where(sel, patch_value, ctx)
        head_outs.append(ctx)
        x = x + ctx.reshape(T, nh * d) @ L["o_proj"].T
        hn2 = _rms(x, L["post_attention_layernorm"], eps)
        up = hn2 @ L["up_proj"].T
        act = _silu(hn2 @ L["gate_proj"].T) * up if L["gate_proj"] is not None else _silu(up)
        mlp_acts.append(act)
        mo = act @ L["down_proj"].T
        if patch_kind == "mlp":
            mo = jnp.where(pm & here, patch_value, mo)
        mlp_outs.append(mo)
        x = x + mo
        if patch_kind == "resid":
            x = jnp.where(pm & here, patch_value, x)
        resid.append(x)
    logits = _rms(x, weights["norm"], eps) @ weights["lm_head"].T
    return resid, mlp_acts, attn_pats, head_outs, mlp_outs, logits


def _nll(logits, toks):
    logp = logits[:-1] - jax.scipy.special.logsumexp(logits[:-1], axis=-1, keepdims=True)
    return -logp[jnp.arange(toks.shape[0] - 1), toks[1:]].mean()


@jit
def _unembed(h, norm_w, lm, eps):
    return _rms(h, norm_w, eps) @ lm.T


class JaxRunner(Runner):
    name = "jax"
    honours_loop = True

    def __init__(self, model: Model):
        super().__init__(model)
        cfg = model.config
        if not cfg or "hidden_size" not in cfg:
            raise RunnerUnavailable("the jax runner needs a config.json with hidden_size / num_attention_heads (Llama or Qwen2 layout)")
        mt = cfg.get("model_type", "")
        if mt and mt not in SUPPORTED:
            raise RunnerUnavailable(f"model_type {mt!r} is not supported by the jax runner ({', '.join(sorted(SUPPORTED))})")
        self.cfg = cfg
        names = set(model.current_names())
        self.prefix = "model." if "model.embed_tokens.weight" in names else ""
        if self.prefix + "embed_tokens.weight" not in names:
            raise RunnerUnavailable("no embed_tokens.weight tensor; the jax runner needs a Llama/Qwen2-style checkpoint")
        self.n_layers = int(cfg.get("num_hidden_layers", 0))
        if self.n_layers == 0:
            self.n_layers = 1 + max(int(n.split(".")[2 if self.prefix else 1]) for n in names if ".layers." in n or n.startswith("layers."))
        self.h = int(cfg["hidden_size"])
        self.nh = int(cfg["num_attention_heads"])
        self.nkv = int(cfg.get("num_key_value_heads", self.nh))
        self.d = int(cfg.get("head_dim", self.h // self.nh))
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.theta = float(cfg.get("rope_theta", 10000.0))
        self.vocab = int(cfg.get("vocab_size", model.current_shape(self.prefix + "embed_tokens.weight")[0]))
        self.tokenizer = self._load_tokenizer()
        self.loop = loop_spec(model)
        if self.loop:
            s_, e_, k_ = self.loop["start"], self.loop["end"], self.loop["k"]
            if not (0 <= s_ < e_ <= self.n_layers) or k_ < 1:
                raise RunnerUnavailable(f"weightshell.loop repeats layers {s_}–{e_ - 1} ×{k_} but the model has layers 0–{self.n_layers - 1}; re-issue `loop a:b --k K` or `loop --clear`")
        self._static = dict(order=tuple(self._layer_order()), nh=self.nh, nkv=self.nkv, d=self.d, eps=self.eps, theta=self.theta)
        self._fwds: dict[str, Any] = {}
        self._grad_fn = None

    # -- weights (read through the model so staged edits are seen) ---------------
    def w(self, name: str) -> Array:
        full = self.prefix + name
        if full not in self.model.current_names():
            raise RunnerUnavailable(f"missing tensor {full}")
        return jnp.asarray(self.model.current(full), dtype=jnp.float32)

    def opt(self, name: str) -> Array | None:
        full = self.prefix + name
        return jnp.asarray(self.model.current(full), dtype=jnp.float32) if full in self.model.current_names() else None

    def _layer_order(self) -> list[int]:
        order = list(range(self.n_layers))
        if self.loop:
            s, e, k = int(self.loop["start"]), int(self.loop["end"]), int(self.loop["k"])
            order = order[:s] + order[s:e] * k + order[e:]
        return order

    def _weights(self) -> dict:
        ws: dict = {"embed": self.w("embed_tokens.weight"), "norm": self.w("norm.weight"), "lm_head": self.opt_lm_head()}
        for li in sorted(set(self._layer_order())):
            p = f"layers.{li}."
            ws[f"layer{li}"] = {
                "input_layernorm": self.w(p + "input_layernorm.weight"),
                "post_attention_layernorm": self.w(p + "post_attention_layernorm.weight"),
                "q_proj": self.w(p + "self_attn.q_proj.weight"),
                "k_proj": self.w(p + "self_attn.k_proj.weight"),
                "v_proj": self.w(p + "self_attn.v_proj.weight"),
                "o_proj": self.w(p + "self_attn.o_proj.weight"),
                "q_bias": self.opt(p + "self_attn.q_proj.bias"),
                "k_bias": self.opt(p + "self_attn.k_proj.bias"),
                "v_bias": self.opt(p + "self_attn.v_proj.bias"),
                "q_norm": self.opt(p + "self_attn.q_norm.weight"),
                "k_norm": self.opt(p + "self_attn.k_norm.weight"),
                "up_proj": self.w(p + "mlp.up_proj.weight"),
                "gate_proj": self.opt(p + "mlp.gate_proj.weight"),
                "down_proj": self.w(p + "mlp.down_proj.weight"),
            }
        return ws

    # -- tokenizer ---------------------------------------------------------------
    def _load_tokenizer(self):
        d = self.model.store.dir
        if d and (Path(d) / "tokenizer.json").exists():
            try:
                from tokenizers import Tokenizer  # type: ignore

                return Tokenizer.from_file(str(Path(d) / "tokenizer.json"))
            except Exception:
                return None
        return None

    def encode(self, text: str) -> list[int]:
        if self.tokenizer is not None:
            return list(self.tokenizer.encode(text).ids)
        return [b % self.vocab for b in text.encode("utf-8")]

    def decode(self, tokens: list[int]) -> str:
        if self.tokenizer is not None:
            return self.tokenizer.decode(tokens)
        return bytes(int(t) % 256 for t in tokens).decode("utf-8", errors="replace")

    # -- forward -----------------------------------------------------------------
    def unembed(self, h) -> Array:
        return _unembed(jnp.asarray(h, dtype=jnp.float32), self.w("norm.weight"), self.opt_lm_head(), self.eps)

    def opt_lm_head(self) -> Array:
        lm = None
        if "lm_head.weight" in self.model.current_names():
            lm = jnp.asarray(self.model.current("lm_head.weight"), dtype=jnp.float32)
        if lm is None:
            lm = self.w("embed_tokens.weight")
        return lm

    def _fwd(self, kind: str = "none"):
        if kind not in self._fwds:
            self._fwds[kind] = jit(partial(_forward, patch_kind=kind, **self._static))
        return self._fwds[kind]

    def _padded(self, tokens: list[int]) -> tuple[Array, int, int]:
        T = len(tokens)
        B = _bucket(T)
        toks = jnp.zeros(B, dtype=jnp.int32).at[:T].set(jnp.asarray([int(t) for t in tokens], dtype=jnp.int32))
        return toks, T, B

    def _no_patch(self, B: int):
        return (jnp.zeros((B, self.h), jnp.float32), jnp.zeros(B, bool), jnp.ones(self.nh, jnp.float32), jnp.zeros((B, self.h), jnp.float32), jnp.int32(-1))

    def _pack(self, tokens, T, outs, want_attn: bool) -> Activations:
        resid, mlp_acts, attn_pats, head_outs, mlp_outs, logits = outs
        acts = Activations(list(tokens), [r[:T] for r in resid], [a[:T] for a in mlp_acts], [p[:, :T, :T] for p in attn_pats] if want_attn else [], logits[:T], order=tuple(self._layer_order()))
        acts.head_out = [h[:T] for h in head_outs]
        acts.mlp_out = [o[:T] for o in mlp_outs]
        return acts

    def forward(self, tokens: list[int], want_attn: bool = False) -> Activations:
        toks, T, B = self._padded(tokens)
        outs = self._fwd()(self._weights(), toks, *self._no_patch(B))
        return self._pack(tokens, T, outs, want_attn)

    # -- causal tracing ---------------------------------------------------------
    def forward_patched(self, tokens: list[int], emb_delta=None, kind: str = "none", pass_index: int = -1, positions=None, value=None, heads=None) -> Activations:
        """Forward with an embedding perturbation and/or one activation patch (see `_forward`).
        `positions` is an iterable of token positions, `value` the clean activation to splice in
        ((T, hidden), or (T, nh, d) for kind attn), `heads` an iterable of head indices (attn only;
        default all)."""
        toks, T, B = self._padded(tokens)
        ed = jnp.zeros((B, self.h), jnp.float32)
        if emb_delta is not None:
            ed = ed.at[:T].set(jnp.asarray(emb_delta, jnp.float32))
        pm = jnp.zeros(B, bool)
        if positions is not None:
            pm = pm.at[jnp.asarray(list(positions), jnp.int32)].set(True)
        hm = jnp.ones(self.nh, jnp.float32)
        if heads is not None:
            hm = jnp.zeros(self.nh, jnp.float32).at[jnp.asarray(list(heads), jnp.int32)].set(1.0)
        if kind == "none" or value is None:
            pv = jnp.zeros((B, self.h), jnp.float32)
            kind = "none"
        elif kind == "attn":
            pv = jnp.zeros((B, self.nh, self.d), jnp.float32).at[:T].set(jnp.asarray(value, jnp.float32))
        else:
            pv = jnp.zeros((B, self.h), jnp.float32).at[:T].set(jnp.asarray(value, jnp.float32))
        outs = self._fwd(kind)(self._weights(), toks, ed, pm, hm, pv, jnp.int32(pass_index))
        return self._pack(tokens, T, outs, False)

    def embed(self, tokens: list[int]) -> Array:
        return self.w("embed_tokens.weight")[jnp.asarray([int(t) for t in tokens], jnp.int32)]

    # -- importance -----------------------------------------------------------------
    def fisher_diag(self, prompts: list[list[int]]) -> dict[str, Array]:
        """Diagonal empirical Fisher: mean over prompts of the squared gradient of the mean
        next-token NLL with respect to every weight.  Keys are tensor names (with prefix)."""
        if self._grad_fn is None:
            st = self._static

            def loss(weights, toks, T):
                outs = _forward(weights, toks, *self._no_patch(toks.shape[0]), patch_kind="none", **st)
                return _nll(outs[-1][:T], toks[:T])

            self._grad_fn = jit(jax.grad(loss), static_argnums=(2,))
        total: dict[str, Array] = {}
        n = 0
        ws = self._weights()
        for tokens in prompts:
            if len(tokens) < 2:
                continue
            toks, T, _ = self._padded(tokens)
            g = self._grad_fn(ws, toks, T)
            for key, val in self._leaves(g):
                sq = jnp.square(val)
                total[key] = total[key] + sq if key in total else sq
            n += 1
        if n == 0:
            raise RunnerUnavailable("fisher needs prompts with at least two tokens")
        return {k: v / n for k, v in total.items()}

    def _leaves(self, tree: dict):
        """(tensor name, array) pairs of a weights-shaped pytree."""
        p = self.prefix
        yield p + "embed_tokens.weight", tree["embed"]
        yield p + "norm.weight", tree["norm"]
        if "lm_head.weight" in self.model.current_names():
            yield "lm_head.weight", tree["lm_head"]
        leaf_names = {"input_layernorm": "input_layernorm.weight", "post_attention_layernorm": "post_attention_layernorm.weight", "q_proj": "self_attn.q_proj.weight", "k_proj": "self_attn.k_proj.weight", "v_proj": "self_attn.v_proj.weight", "o_proj": "self_attn.o_proj.weight", "q_bias": "self_attn.q_proj.bias", "k_bias": "self_attn.k_proj.bias", "v_bias": "self_attn.v_proj.bias", "q_norm": "self_attn.q_norm.weight", "k_norm": "self_attn.k_norm.weight", "up_proj": "mlp.up_proj.weight", "gate_proj": "mlp.gate_proj.weight", "down_proj": "mlp.down_proj.weight"}
        for key, L in tree.items():
            if not key.startswith("layer"):
                continue
            li = key[len("layer"):]
            for leaf, arr in L.items():
                if arr is not None:
                    yield f"{p}layers.{li}.{leaf_names[leaf]}", arr

    def matrix_inputs(self, acts: Activations) -> dict[str, Array]:
        """Input activations (T, in) of every layer matrix for one forward pass, keyed by
        tensor name; passes of a looped layer are concatenated along tokens."""
        out: dict[str, list[Array]] = {}
        p = self.prefix
        for pi, li in enumerate(acts.layer_order()):
            x_in = jnp.asarray(acts.resid[pi])
            lp = f"{p}layers.{li}."
            hn = _rms(x_in, self.w(f"layers.{li}.input_layernorm.weight"), self.eps)
            for leaf in ("q_proj", "k_proj", "v_proj"):
                out.setdefault(f"{lp}self_attn.{leaf}.weight", []).append(hn)
            ctx = jnp.asarray(acts.head_out[pi]).reshape(x_in.shape[0], self.nh * self.d)
            out.setdefault(f"{lp}self_attn.o_proj.weight", []).append(ctx)
            x_mid = x_in + ctx @ self.w(f"layers.{li}.self_attn.o_proj.weight").T
            hn2 = _rms(x_mid, self.w(f"layers.{li}.post_attention_layernorm.weight"), self.eps)
            for leaf in ("gate_proj", "up_proj"):
                if f"{lp}mlp.{leaf}.weight" in self.model.current_names():
                    out.setdefault(f"{lp}mlp.{leaf}.weight", []).append(hn2)
            out.setdefault(f"{lp}mlp.down_proj.weight", []).append(jnp.asarray(acts.mlp[pi]))
        return {k: (v[0] if len(v) == 1 else jnp.concatenate(v)) for k, v in out.items()}

    def generate(self, text: str, max_tokens: int = 32) -> tuple[str, int, bool]:
        toks = self.encode(text)
        eos = self.cfg.get("eos_token_id")
        eos_set = set(eos) if isinstance(eos, list) else ({int(eos)} if eos is not None else set())
        out: list[int] = []
        for _ in range(max_tokens):
            acts = self.forward(toks + out)
            nxt = int(jnp.argmax(acts.logits[-1]))
            if nxt in eos_set:
                return self.decode(out), len(out), False
            out.append(nxt)
        return self.decode(out), len(out), True
