"""The JAX backend: ops are pure jnp functions, 64-bit mode keeps patches bit-exact, the jitted
runner matches a pure-NumPy reference, randomness is determined by the seed.

(e) "CLI and shell produce identical output" is tests/test_cli.py::test_cli_and_shell_identical,
which runs on the same backend; it is not duplicated here.
"""
import re
from pathlib import Path

import numpy as np
import pytest

from ws import backend
from ws.backend import from_host, jax, jnp, key, to_host
from ws.ops import diagnose as D
from ws.ops import engineer as E
from ws.ops import extrapolate as X
from ws.ops import read as R
from ws.ops import surgery as S
from ws.ops import write as W
from ws.patch import Patch, stage_patch
from ws.runners.jax_runner import JaxRunner
from ws.staging import commit, stage, undo
from ws.store import f32_to_bf16_bytes, open_model, round_to_bf16

from fixtures import CONFIG

rng = np.random.default_rng(0)
N = "model.layers.0.mlp.down_proj.weight"


# ---------------------------------------------------------------------------
# (a) ops return jax arrays and never mutate their inputs
# ---------------------------------------------------------------------------


def _ops():
    w = rng.normal(size=(24, 40)).astype(np.float32)
    v_in = rng.normal(size=40)
    v_out = rng.normal(size=24)
    b1 = (w + rng.normal(0, 0.1, w.shape)).astype(np.float32)
    b2 = (w + rng.normal(0, 0.1, w.shape)).astype(np.float32)
    q, sc = W.quantize(w, 8, 8)
    g, u, d = rng.normal(size=(16, 8)).astype(np.float32), rng.normal(size=(16, 8)).astype(np.float32), rng.normal(size=(8, 16)).astype(np.float32)
    return [
        ("set_value", lambda: W.set_value(w, "x * 2"), [w]),
        ("scale", lambda: W.scale(w, 0.5), [w]),
        ("add", lambda: W.add(w, b1), [w, b1]),
        ("zero", lambda: W.zero(w), [w]),
        ("noise", lambda: W.noise(w, 0.1, seed=1), [w]),
        ("clip", lambda: W.clip(w, -0.1, 0.1), [w]),
        ("project_out", lambda: W.project_out(w, v_in, "in"), [w, v_in]),
        ("project_out_many", lambda: W.project_out_many(w, np.stack([v_out, v_out * 2]), "out"), [w, v_out]),
        ("principal_directions", lambda: W.principal_directions(w, 2, "in"), [w]),
        ("lowrank", lambda: W.lowrank(w, 3), [w]),
        ("fit_shape", lambda: W.fit_shape(w, (30, 30)), [w]),
        ("merge_linear", lambda: W.merge_linear(w, b1, 0.3), [w, b1]),
        ("ties_merge", lambda: W.ties_merge(w, [b1, b2], 1.0, 0.5), [w, b1, b2]),
        ("dare_merge", lambda: W.dare_merge(w, [b1, b2], 1.0, 0.5, seed=0), [w, b1, b2]),
        ("stock_merge", lambda: W.stock_merge(w, [b1, b2]), [w, b1, b2]),
        ("soup_merge", lambda: W.soup_merge([w, b1, b2]), [w, b1, b2]),
        ("quantize", lambda: W.quantize(w, 4, 8)[0], [w]),
        ("dequantize", lambda: W.dequantize(q, sc, 8), [q, sc]),
        ("remove_direction", lambda: S.remove_direction(w, v_in, "in"), [w, v_in]),
        ("laser_apply", lambda: S.laser_apply(w, 0.5), [w]),
        ("rank_one_edit", lambda: S.rank_one_edit(w, v_in, v_out)[0], [w, v_in, v_out]),
        ("line_scale", lambda: S.line_scale({"model.layers.1.x": w}, 3)["model.layers.1.x"], [w]),
        ("reinit_dormant", lambda: S.reinit_dormant(g, u, d, np.array([1, 5]), seed=0)[1], [g, u, d]),
        ("mlp_forward", lambda: S.mlp_forward(rng.normal(size=(4, 8)), g, u, d), [g, u, d]),
        ("expo", lambda: X.expo(w, b1, 0.5), [w, b1]),
        ("apply_task_vector", lambda: X.apply_task_vector(w, b1, 2.0), [w, b1]),
        ("task_vector", lambda: X.task_vector({"a": w}, {"a": b1})["a"], [w, b1]),
        ("merge_with_coefficients", lambda: X.merge_with_coefficients(w, [b1, b2], np.array([0.2, 0.3])), [w, b1, b2]),
        ("lora_merge", lambda: E.lora_merge(w, *E.lora_init(w.shape, 2)), [w]),
        ("grow_width_mlp", lambda: E.grow_width_mlp(g, u, d, 20, seed=0)[2], [g, u, d]),
        ("singular_values", lambda: R.singular_values(w), [w]),
        ("top_output_directions", lambda: D.top_output_directions(w, 2)[0], [w]),
        ("dormant_scores", lambda: D.dormant_scores(np.abs(w)), [w]),
        ("contrast_direction", lambda: D.contrast_direction(w, b1).v, [w, b1]),
    ]


@pytest.mark.parametrize("name,fn,inputs", _ops(), ids=lambda x: x if isinstance(x, str) else "")
def test_ops_return_jax_arrays_and_do_not_mutate_inputs(name, fn, inputs):
    before = [to_host(x).tobytes() for x in inputs]
    out = fn()
    assert isinstance(out, jax.Array), f"{name} returned {type(out)}"
    assert [to_host(x).tobytes() for x in inputs] == before, f"{name} mutated an input"
    # jax inputs work too and are left alone (they are immutable; this checks the conversion path)
    jin = [from_host(x) for x in inputs]
    assert all(isinstance(j, jax.Array) for j in jin)


def test_item_write_is_functional(tf_dir):
    from ws.address import AddressError, parse_selection

    m = open_model(tf_dir)
    it = parse_selection("layers.0.mlp.down_proj[0, 0:4]", m.names()).items[0]
    base = m.get(it.name)
    new = it.write(base, 0.0)
    assert isinstance(new, jax.Array) and new is not base
    assert np.all(to_host(new)[0, :4] == 0) and not np.all(to_host(base)[0, :4] == 0)
    with pytest.raises(AddressError, match="index out of range"):
        parse_selection("layers.0.mlp.down_proj[70, 0]", m.names()).items[0].read(base)


# ---------------------------------------------------------------------------
# (b) x64 is on; a patch round trip on an F32 tensor is bit-exact
# ---------------------------------------------------------------------------


def test_x64_enabled_and_patch_round_trip_bit_exact(tf_dir, tmp_path):
    assert backend.x64_enabled() and jnp.zeros(1).dtype == np.float64
    assert jnp.asarray(np.float64(1.0) / 3).dtype == np.float64
    m = open_model(tf_dir)
    before = to_host(m.get(N)).tobytes()
    w = m.get(N)
    w = w.at[:, 3:7].multiply(1.7).at[2, 2].set(0.123456789)
    stage(m, N, w, "edit")
    p = commit(m, "bit-exact")
    assert p.tensors[N].delta.dtype == np.float64  # float64 deltas for F32 tensors
    after = to_host(m.get(N)).tobytes()
    p.export(tmp_path / "e.wsp")
    fresh = open_model(tf_dir)
    rep = stage_patch(fresh, Patch.load(tmp_path / "e.wsp"))
    assert rep.clean and rep.hash_match
    commit(fresh, "replay")
    assert to_host(fresh.get(N)).tobytes() == after
    assert fresh.content_hash() == p.model_hash_after
    undo(fresh)
    assert to_host(fresh.get(N)).tobytes() == before
    assert fresh.content_hash() == p.model_hash_before


def test_bf16_rounding_matches_round_to_nearest_even():
    x = np.concatenate([rng.normal(size=4096).astype(np.float32), rng.normal(size=4096).astype(np.float32) * np.float32(1e-38), np.array([0.0, -0.0, np.inf, -np.inf], np.float32)])
    u = x.view(np.uint32).astype(np.uint64)
    manual = ((((u >> 16) & 1) + 0x7FFF + u) >> 16).astype(np.uint16)
    manual_f32 = (manual.astype(np.uint32) << 16).view(np.float32)
    assert np.array_equal(to_host(round_to_bf16(x)), manual_f32)
    assert f32_to_bf16_bytes(round_to_bf16(x)) == manual.tobytes()


def test_only_backend_and_runners_import_jax():
    root = Path(__file__).resolve().parents[1] / "ws"
    offenders = []
    for p in root.rglob("*.py"):
        rel = p.relative_to(root).as_posix()
        if rel == "backend.py" or rel.startswith("runners/"):
            continue
        if re.search(r"^\s*(import jax|from jax)", p.read_text(), re.M):
            offenders.append(rel)
    assert offenders == []


# ---------------------------------------------------------------------------
# (c) the jitted forward matches a pure-NumPy reference
# ---------------------------------------------------------------------------


def reference_forward(t: dict, cfg: dict, tokens: list[int], loop: dict | None = None) -> np.ndarray:
    """Independent float64 NumPy forward of the tests' Qwen2-style transformer (RMSNorm, RoPE,
    GQA with q/k/v biases, SwiGLU, separate lm_head, optional weightshell.loop)."""
    nh, nkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    eps, theta = cfg["rms_norm_eps"], cfg["rope_theta"]

    def f(name):
        return t[name].astype(np.float64)

    def rms(x, w):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w

    def rope(x):
        T, H, dd = x.shape
        half = dd // 2
        inv = theta ** (-np.arange(half) / half)
        ang = np.arange(T)[:, None] * inv[None, :]
        c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        x1, x2 = x[..., :half], x[..., half:]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)

    def softmax(z):
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)

    T = len(tokens)
    x = f("model.embed_tokens.weight")[np.asarray(tokens)]
    mask = np.triu(np.full((T, T), -np.inf), 1)
    order = list(range(cfg["num_hidden_layers"]))
    if loop:
        s, e, k = loop["start"], loop["end"], loop["k"]
        order = order[:s] + order[s:e] * k + order[e:]
    for li in order:
        p = f"model.layers.{li}."
        hn = rms(x, f(p + "input_layernorm.weight"))
        q = hn @ f(p + "self_attn.q_proj.weight").T + f(p + "self_attn.q_proj.bias")
        k = hn @ f(p + "self_attn.k_proj.weight").T + f(p + "self_attn.k_proj.bias")
        v = hn @ f(p + "self_attn.v_proj.weight").T + f(p + "self_attn.v_proj.bias")
        q, k, v = rope(q.reshape(T, nh, d)), rope(k.reshape(T, nkv, d)), v.reshape(T, nkv, d)
        k, v = np.repeat(k, nh // nkv, axis=1), np.repeat(v, nh // nkv, axis=1)
        pat = softmax(np.einsum("thd,shd->hts", q, k) / np.sqrt(d) + mask)
        x = x + np.einsum("hts,shd->thd", pat, v).reshape(T, nh * d) @ f(p + "self_attn.o_proj.weight").T
        hn2 = rms(x, f(p + "post_attention_layernorm.weight"))
        g = hn2 @ f(p + "mlp.gate_proj.weight").T
        act = g / (1 + np.exp(-g)) * (hn2 @ f(p + "mlp.up_proj.weight").T)
        x = x + act @ f(p + "mlp.down_proj.weight").T
    return rms(x, f("model.norm.weight")) @ f("lm_head.weight").T


def test_jax_runner_matches_numpy_reference(tf_dir):
    m = open_model(tf_dir)
    t = {n: to_host(m.get(n)) for n in m.names()}
    r = JaxRunner(m)
    for toks in ([3, 1, 4, 1, 5], list(range(1, 14))):  # inside one padding bucket and across one
        got = to_host(r.forward(toks).logits)
        want = reference_forward(t, CONFIG, toks)
        assert got.shape == want.shape and got.dtype == np.float32
        assert np.allclose(got, want, atol=1e-5, rtol=1e-5), np.abs(got - want).max()
    m.metadata["weightshell.loop"] = '{"start": 0, "end": 2, "k": 2}'
    looped = JaxRunner(m).forward([3, 1, 4, 1, 5])
    assert len(looped.resid) == 5
    assert np.allclose(to_host(looped.logits), reference_forward(t, CONFIG, [3, 1, 4, 1, 5], {"start": 0, "end": 2, "k": 2}), atol=1e-5, rtol=1e-5)
    # the forward reads staged weights
    stage(m, N, jnp.zeros((64, 128), jnp.float32), "zero")
    t[N] = np.zeros((64, 128), np.float32)
    assert np.allclose(to_host(JaxRunner(m).forward([3, 1, 4]).logits), reference_forward(t, CONFIG, [3, 1, 4], {"start": 0, "end": 2, "k": 2}), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# (d) randomness is determined by the seed
# ---------------------------------------------------------------------------


def test_rng_determinism_per_seed():
    x = rng.normal(size=(8, 12)).astype(np.float32)
    base, b1 = rng.normal(size=(8, 12)), rng.normal(size=(8, 12))
    g, u, d = rng.normal(size=(16, 8)).astype(np.float32), rng.normal(size=(16, 8)).astype(np.float32), rng.normal(size=(8, 16)).astype(np.float32)
    cases = {
        "noise": lambda s: W.noise(x, 0.1, seed=s),
        "dare": lambda s: W.dare_merge(base, [b1], 1.0, 0.5, seed=s),
        "new_normal": lambda s: E.new_tensor((5, 6), "normal", seed=s),
        "lora_init": lambda s: E.lora_init((8, 12), 3, seed=s)[0],
        "grow_width": lambda s: E.grow_width_mlp(g, u, d, 24, seed=s)[3],
        "reinit_dormant": lambda s: S.reinit_dormant(g, u, d, np.array([2, 9]), seed=s)[1],
        "mutate": lambda s: X.mutate(np.full((3, 2), 0.3), key(s)),
        "repeat_sequence": lambda s: np.asarray(D.synthetic_repeat_sequence(256, 16, seed=s)),
    }
    for name, fn in cases.items():
        a, b, c = to_host(fn(7)), to_host(fn(7)), to_host(fn(8))
        assert np.array_equal(a, b), f"{name}: same seed, different values"
        assert not np.array_equal(a, c), f"{name}: different seeds gave the same values"
    assert key(5) is not None and not np.array_equal(to_host(jax.random.key_data(key(1))), to_host(jax.random.key_data(key(2))))
