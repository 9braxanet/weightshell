"""mlx-lm runner (optional extra `mlx`).  Best effort: the committed state is written to a
temporary directory (with the checkpoint's tokenizer files) and loaded with mlx_lm.load.

Not exercised by the test-suite (it needs a real tokenizer and an mlx-supported
architecture); failures surface as RunnerUnavailable with the underlying message.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from ..backend import to_host
from ..store import Model
from .base import Activations, Runner, RunnerUnavailable, refuse_loop


class MlxRunner(Runner):
    name = "mlx"

    def __init__(self, model: Model):
        super().__init__(model)
        refuse_loop(model, "mlx")
        try:
            import mlx.core as mx  # type: ignore
            import mlx_lm  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ImportError("mlx") from e
        self.mx = mx
        self.mlx_lm = mlx_lm
        if not model.store.dir or not (Path(model.store.dir) / "tokenizer.json").exists():
            raise RunnerUnavailable("mlx-lm needs tokenizer.json next to the checkpoint")
        if model.staged:
            raise RunnerUnavailable("commit or discard the staged edit first; the mlx runner loads the committed state")
        self.tmp = tempfile.TemporaryDirectory(prefix="ws-mlx-")
        model.save(self.tmp.name)
        try:
            self.lm, self.tok = mlx_lm.load(self.tmp.name)
        except Exception as e:
            raise RunnerUnavailable(f"mlx_lm.load failed: {e}") from e

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text))

    def decode(self, tokens: list[int]) -> str:
        return self.tok.decode(list(tokens))

    def generate(self, text: str, max_tokens: int = 32) -> tuple[str, int, bool]:
        out = self.mlx_lm.generate(self.lm, self.tok, prompt=text, max_tokens=max_tokens, verbose=False)
        n = len(self.encode(out))
        return out, n, n >= max_tokens

    def unembed(self, h) -> np.ndarray:
        mx = self.mx
        inner = getattr(self.lm, "model", self.lm)
        x = inner.norm(mx.array(to_host(h)))
        if hasattr(self.lm, "lm_head"):
            logits = self.lm.lm_head(x)
        else:
            logits = inner.embed_tokens.as_linear(x)
        return np.asarray(logits.astype(mx.float32))

    def forward(self, tokens: list[int], want_attn: bool = False) -> Activations:
        """Layer-by-layer pass through mlx_lm's module tree (Llama/Qwen2 layouts)."""
        mx = self.mx
        inner = getattr(self.lm, "model", self.lm)
        try:
            x = inner.embed_tokens(mx.array([tokens]))
            T = len(tokens)
            mask = mx.triu(mx.full((T, T), float("-inf")), k=1).astype(x.dtype)
            resid = [np.asarray(x[0].astype(mx.float32))]
            mlp_acts = []
            for layer in inner.layers:
                h = layer.input_layernorm(x)
                r = layer.self_attn(h, mask=mask, cache=None)
                x = x + r
                h2 = layer.post_attention_layernorm(x)
                mlp = layer.mlp
                act = mx.multiply(mx.sigmoid(mlp.gate_proj(h2)) * mlp.gate_proj(h2), mlp.up_proj(h2)) if hasattr(mlp, "gate_proj") else mlp.up_proj(h2)
                mlp_acts.append(np.asarray(act[0].astype(mx.float32)))
                x = x + mlp.down_proj(act)
                resid.append(np.asarray(x[0].astype(mx.float32)))
            logits = self.unembed(resid[-1])
        except Exception as e:
            raise RunnerUnavailable(f"mlx forward failed ({type(e).__name__}: {e}); attention patterns are not available from mlx_lm modules") from e
        return Activations(list(tokens), resid, mlp_acts, [], logits)
