import json

import numpy as np
import pytest
from safetensors.numpy import load_file

from ws.store import Store, StoreError, bf16_bytes_to_f32, f32_to_bf16_bytes, open_model, round_to_bf16, write_safetensors

from fixtures import transformer_tensors


def test_open_formats(tf_paths):
    single = open_model(tf_paths["single"])
    sharded = open_model(tf_paths["sharded"])
    npz = open_model(tf_paths["npz"])
    assert single.store.format == "safetensors"
    assert sharded.store.format == "safetensors-sharded"
    assert npz.store.format == "npz"
    assert single.names() == sharded.names() == npz.names()
    assert single.content_hash() == sharded.content_hash() == npz.content_hash()
    assert single.config["num_attention_heads"] == 4
    assert single.total_params() == 107072
    n = "model.layers.1.mlp.down_proj.weight"
    assert np.array_equal(single.get(n), sharded.get(n))
    assert single.shape(n) == (64, 128) and single.dtype(n) == "F32"
    assert "model.safetensors" in single.storage_of(n)


def test_pt_requires_torch(tmp_path, tf_paths):
    try:
        import torch  # noqa: F401
    except ImportError:
        (tmp_path / "x.pt").write_bytes(b"not really")
        with pytest.raises(StoreError) as e:
            Store(tmp_path / "x.pt")
        assert "torch" in str(e.value)
    else:
        m = open_model(tf_paths["pt"])
        assert m.store.format == "pt"
        assert m.content_hash() == open_model(tf_paths["single"]).content_hash()


def test_lazy_access(tf_dir):
    m = open_model(tf_dir)
    # the store knows shapes without reading data
    assert m.store.infos["lm_head.weight"].shape == (256, 64)
    assert m.store._st_files[next(iter(m.store._st_files))]._mm is None
    m.get("lm_head.weight")
    assert m.store._st_files[next(iter(m.store._st_files))]._mm is not None


def test_bf16_roundtrip(tmp_path):
    x = np.random.default_rng(0).normal(size=(5, 7)).astype(np.float32)
    rb = round_to_bf16(x)
    assert np.allclose(rb, x, rtol=1e-2)
    assert np.array_equal(bf16_bytes_to_f32(f32_to_bf16_bytes(rb), rb.shape), rb)
    write_safetensors(tmp_path / "b.safetensors", {"w": (x, "BF16"), "i": (np.arange(6, dtype=np.int8).reshape(2, 3), "I8")}, {"note": "t"})
    m = open_model(tmp_path / "b.safetensors")
    assert m.dtype("w") == "BF16"
    assert np.array_equal(m.get("w"), rb)
    assert m.get("i").dtype == np.int8
    assert m.metadata["note"] == "t"


def test_save_new_location_and_never_in_place(tmp_path, tf_dir):
    m = open_model(tf_dir)
    with pytest.raises(StoreError):
        m.save(tf_dir)
    with pytest.raises(StoreError):
        m.save(tf_dir / "model.safetensors")
    out = tmp_path / "copy"
    files = m.save(out)
    assert (out / "config.json").exists() and (out / "model.safetensors").exists()
    assert len(files) == 2
    loaded = load_file(str(out / "model.safetensors"))  # readable by the safetensors library
    assert set(loaded) == set(m.names())
    assert open_model(out).content_hash() == m.content_hash()
    # single-file and npz targets
    m.save(tmp_path / "copy.safetensors")
    m.save(tmp_path / "copy.npz")
    assert open_model(tmp_path / "copy.safetensors").content_hash() == m.content_hash()
    assert open_model(tmp_path / "copy.npz").content_hash() == m.content_hash()


def test_save_sharded_keeps_layout(tmp_path, tf_sharded):
    m = open_model(tf_sharded)
    out = tmp_path / "sharded-copy"
    m.save(out)
    idx = json.loads((out / "model.safetensors.index.json").read_text())
    assert set(idx["weight_map"].values()) == {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
    assert open_model(out).content_hash() == m.content_hash()
    # explicit shard size
    m.save(tmp_path / "small-shards", shard_size=64 * 1024)
    idx = json.loads((tmp_path / "small-shards" / "model.safetensors.index.json").read_text())
    assert len(set(idx["weight_map"].values())) > 2


def test_patched_only_save(tmp_path, tf_dir):
    from ws.staging import commit, stage

    m = open_model(tf_dir)
    n = "model.norm.weight"
    stage(m, n, m.get(n) * 2, "scale")
    commit(m, "x")
    m.save(tmp_path / "p.safetensors", patched_only=True)
    assert load_file(str(tmp_path / "p.safetensors")).keys() == {n}


def test_transformer_tensors_deterministic():
    a = transformer_tensors(0)
    b = transformer_tensors(0)
    assert all(np.array_equal(a[k], b[k]) for k in a)
