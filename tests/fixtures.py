"""Synthetic tiny models for the test-suite (and the README quick start).

    build_mlp(dir)          fc1 (128×64) + fc2 (10×128) with biases, saved as mlp.npz / mlp.safetensors
    build_transformer(dir)  2-layer Qwen2-style transformer: hidden 64, 4 heads, 2 KV heads,
                            head_dim 16, intermediate 128, vocab 256, with config.json; saved as
                            a single-file safetensors directory, a sharded directory, an npz, and a
                            .pt when torch is importable.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ws.store import write_safetensors

CONFIG = {
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "vocab_size": 256,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "tie_word_embeddings": False,
    "hidden_act": "silu",
    "max_position_embeddings": 512,
}


def mlp_tensors(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "fc1.weight": rng.normal(0, 0.1, (128, 64)).astype(np.float32),
        "fc1.bias": rng.normal(0, 0.01, (128,)).astype(np.float32),
        "fc2.weight": rng.normal(0, 0.1, (10, 128)).astype(np.float32),
        "fc2.bias": np.zeros((10,), dtype=np.float32),
    }


def transformer_tensors(seed: int = 0, config: dict | None = None, scale: float = 1.0) -> dict[str, np.ndarray]:
    cfg = config or CONFIG
    rng = np.random.default_rng(seed)
    h, inter, vocab = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    nh, nkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    s = 0.05 * scale

    def n(*shape):
        return rng.normal(0, s, shape).astype(np.float32)

    t: dict[str, np.ndarray] = {"model.embed_tokens.weight": n(vocab, h)}
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        t[p + "input_layernorm.weight"] = np.ones((h,), dtype=np.float32)
        t[p + "post_attention_layernorm.weight"] = np.ones((h,), dtype=np.float32)
        t[p + "self_attn.q_proj.weight"] = n(nh * d, h)
        t[p + "self_attn.q_proj.bias"] = n(nh * d) * 0.1
        t[p + "self_attn.k_proj.weight"] = n(nkv * d, h)
        t[p + "self_attn.k_proj.bias"] = n(nkv * d) * 0.1
        t[p + "self_attn.v_proj.weight"] = n(nkv * d, h)
        t[p + "self_attn.v_proj.bias"] = n(nkv * d) * 0.1
        t[p + "self_attn.o_proj.weight"] = n(h, nh * d)
        t[p + "mlp.gate_proj.weight"] = n(inter, h)
        t[p + "mlp.up_proj.weight"] = n(inter, h)
        t[p + "mlp.down_proj.weight"] = n(h, inter)
    t["model.norm.weight"] = np.ones((h,), dtype=np.float32)
    t["lm_head.weight"] = n(vocab, h)
    return t


def save_dir(path: Path, tensors: dict[str, np.ndarray], config: dict | None = None, shards: int = 1, dtypes: dict[str, str] | None = None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    dtypes = dtypes or {}
    if config is not None:
        (path / "config.json").write_text(json.dumps(config, indent=2))
    names = sorted(tensors)
    if shards == 1:
        write_safetensors(path / "model.safetensors", {n: (tensors[n], dtypes.get(n, "F32")) for n in names}, {"format": "pt"})
        return path
    groups = [names[i::shards] for i in range(shards)]
    weight_map = {}
    for i, g in enumerate(groups):
        fn = f"model-{i + 1:05d}-of-{shards:05d}.safetensors"
        write_safetensors(path / fn, {n: (tensors[n], dtypes.get(n, "F32")) for n in g}, {"format": "pt"})
        for n in g:
            weight_map[n] = fn
    (path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2))
    return path


def build_mlp(root: Path) -> dict[str, Path]:
    t = mlp_tensors()
    root.mkdir(parents=True, exist_ok=True)
    out = {}
    np.savez(root / "mlp.npz", **t)
    out["npz"] = root / "mlp.npz"
    write_safetensors(root / "mlp.safetensors", {n: (a, "F32") for n, a in t.items()}, {"format": "pt"})
    out["safetensors"] = root / "mlp.safetensors"
    return out


def build_transformer(root: Path, seed: int = 0) -> dict[str, Path]:
    t = transformer_tensors(seed)
    root.mkdir(parents=True, exist_ok=True)
    out = {"single": save_dir(root / "tiny-qwen", t, CONFIG, shards=1), "sharded": save_dir(root / "tiny-qwen-sharded", t, CONFIG, shards=2)}
    np.savez(root / "tiny-qwen.npz", **t)
    out["npz"] = root / "tiny-qwen.npz"
    try:
        import torch  # type: ignore

        torch.save({n: torch.from_numpy(a) for n, a in t.items()}, root / "tiny-qwen.pt")
        out["pt"] = root / "tiny-qwen.pt"
    except ImportError:
        pass
    return out


def build_all(root: Path) -> dict[str, Path]:
    out = build_mlp(root / "mlp")
    out.update({"tf_" + k: v for k, v in build_transformer(root / "tf").items()})
    return out


if __name__ == "__main__":
    import sys

    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "fixtures_out")
    for k, v in build_all(dest).items():
        print(k, v)
