"""transformers runner (optional extra `torch`).  Best effort: the committed state is
written to a temporary directory and loaded with AutoModelForCausalLM.  Not exercised by
the test-suite."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from ..backend import to_host
from ..store import Model
from .base import Activations, Runner, RunnerUnavailable, refuse_loop


class TorchRunner(Runner):
    name = "torch"

    def __init__(self, model: Model):
        super().__init__(model)
        refuse_loop(model, "torch")
        try:
            import torch  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ImportError("torch") from e
        self.torch = torch
        if not model.store.dir or not (Path(model.store.dir) / "tokenizer.json").exists():
            raise RunnerUnavailable("transformers needs tokenizer.json next to the checkpoint")
        if model.staged:
            raise RunnerUnavailable("commit or discard the staged edit first; the torch runner loads the committed state")
        self.tmp = tempfile.TemporaryDirectory(prefix="ws-torch-")
        model.save(self.tmp.name)
        try:
            self.tok = AutoTokenizer.from_pretrained(self.tmp.name)
            self.lm = AutoModelForCausalLM.from_pretrained(self.tmp.name, torch_dtype=torch.float32, attn_implementation="eager")
            self.lm.eval()
        except Exception as e:
            raise RunnerUnavailable(f"transformers failed to load: {e}") from e

    def encode(self, text: str) -> list[int]:
        return list(self.tok(text)["input_ids"])

    def decode(self, tokens: list[int]) -> str:
        return self.tok.decode(list(tokens))

    def generate(self, text: str, max_tokens: int = 32) -> tuple[str, int, bool]:
        torch = self.torch
        ids = torch.tensor([self.encode(text)])
        with torch.no_grad():
            out = self.lm.generate(ids, max_new_tokens=max_tokens, do_sample=False)
        new = out[0, ids.shape[1] :].tolist()
        return self.decode(new), len(new), len(new) >= max_tokens

    def unembed(self, h) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            x = torch.tensor(to_host(h))
            x = self.lm.model.norm(x)
            return self.lm.lm_head(x).float().numpy()

    def forward(self, tokens: list[int], want_attn: bool = False) -> Activations:
        torch = self.torch
        ids = torch.tensor([tokens])
        with torch.no_grad():
            out = self.lm(ids, output_hidden_states=True, output_attentions=want_attn)
        resid = [h[0].float().numpy() for h in out.hidden_states]
        attn = [a[0].float().numpy() for a in (out.attentions or [])] if want_attn else []
        mlp_acts: list[np.ndarray] = []
        return Activations(list(tokens), resid, mlp_acts, attn, out.logits[0].float().numpy())
