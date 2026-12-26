import numpy as np
import pytest

from ws.address import AddressError, parse_index, parse_selection, resolve_names, select_heads, select_neuron
from ws.store import open_model

from fixtures import CONFIG


def test_prefix_and_weight_optional(tf_dir):
    m = open_model(tf_dir)
    names = m.names()
    assert resolve_names("layers.0.mlp.down_proj", names) == ["model.layers.0.mlp.down_proj.weight"]
    assert resolve_names("model.layers.0.mlp.down_proj.weight", names) == ["model.layers.0.mlp.down_proj.weight"]
    assert resolve_names("layers.0.mlp.down_proj.weight", names) == ["model.layers.0.mlp.down_proj.weight"]
    assert resolve_names("lm_head", names) == ["lm_head.weight"]
    # bias must be explicit
    assert resolve_names("layers.0.self_attn.q_proj.bias", names) == ["model.layers.0.self_attn.q_proj.bias"]


def test_globs(tf_dir):
    m = open_model(tf_dir)
    names = m.names()
    got = resolve_names("layers.*.self_attn.q_proj", names)
    assert got == ["model.layers.0.self_attn.q_proj.weight", "model.layers.1.self_attn.q_proj.weight"]
    got = resolve_names("layers.[01].mlp.*", names)
    assert len(got) == 6
    assert resolve_names("layers.1.*", names) and all(".layers.1." in n for n in resolve_names("layers.1.*", names))


def test_not_found_message(tf_dir):
    m = open_model(tf_dir)
    with pytest.raises(AddressError) as e:
        resolve_names("layers.99", m.names())
    assert "layers.99 not found; layers.0–1 exist" in str(e.value)
    with pytest.raises(AddressError) as e:
        resolve_names("layers.0.mlp.nope", m.names())
    assert "layers.0.mlp has: down_proj, gate_proj, up_proj" in str(e.value)


def test_slices(tf_dir):
    m = open_model(tf_dir)
    sel = parse_selection("layers.0.mlp.down_proj[:, 100:120]", m.names())
    assert len(sel) == 1
    it = sel.items[0]
    assert it.read(m.get(it.name)).shape == (64, 20)
    assert it.text == "model.layers.0.mlp.down_proj.weight[:, 100:120]"
    sel = parse_selection("embed_tokens[0:10]", m.names())
    assert sel.items[0].read(m.get(sel.items[0].name)).shape == (10, 64)
    assert parse_index("1, ::2, ...") == (1, slice(None, None, 2), Ellipsis)
    with pytest.raises(AddressError):
        parse_index("a:b")


def test_item_write_returns_copy(tf_dir):
    m = open_model(tf_dir)
    sel = parse_selection("layers.0.mlp.down_proj[0, 0:4]", m.names())
    it = sel.items[0]
    base = m.get(it.name)
    new = it.write(base, np.zeros(4))
    assert new is not base
    assert np.all(new[0, 0:4] == 0)
    assert not np.all(base[0, 0:4] == 0)


def test_saved_selection(tf_dir):
    m = open_model(tf_dir)
    saved = {"loopdir": parse_selection("layers.1.mlp.down_proj[:, 10:20]", m.names())}
    sel = parse_selection("@loopdir", m.names(), saved)
    assert sel is saved["loopdir"]
    with pytest.raises(AddressError):
        parse_selection("@nothing", m.names(), saved)


def test_select_heads_and_neuron(tf_dir):
    m = open_model(tf_dir)
    sel = select_heads("layers.1", 3, m.names(), m.config, m.shape)
    texts = [i.text for i in sel]
    assert texts == [
        "model.layers.1.self_attn.q_proj.weight[48:64, :]",
        "model.layers.1.self_attn.k_proj.weight[16:32, :]",
        "model.layers.1.self_attn.v_proj.weight[16:32, :]",
        "model.layers.1.self_attn.o_proj.weight[:, 48:64]",
    ]
    for it in sel:
        assert it.read(m.get(it.name)).shape in ((16, 64), (64, 16))
    with pytest.raises(AddressError) as e:
        select_heads("layers.1", 4, m.names(), m.config, m.shape)
    assert "heads 0–3 exist" in str(e.value)
    sel = select_neuron("layers.0", 42, m.names(), m.shape)
    texts = [i.text for i in sel]
    assert texts == [
        "model.layers.0.mlp.gate_proj.weight[42, :]",
        "model.layers.0.mlp.up_proj.weight[42, :]",
        "model.layers.0.mlp.down_proj.weight[:, 42]",
    ]
    assert CONFIG["num_attention_heads"] == 4


def test_module_prefix_selects_everything_beneath(tf_dir):
    from ws.store import open_model
    from ws.address import resolve_names
    m = open_model(tf_dir)
    names = m.names()
    under = resolve_names("layers.1", names)
    assert under and all(n.startswith("model.layers.1.") for n in under)
    assert set(resolve_names("layers.1.mlp", names)) == {n for n in names if ".layers.1.mlp." in n}
    assert resolve_names("layers.1.mlp.down_proj", names) == ["model.layers.1.mlp.down_proj.weight"]
