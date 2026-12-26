"""The `loop` spec: pass-aware activations, runner support, --clear, save warning, grow-depth remap."""
import numpy as np
import pytest

from ws.cli import run_line
from ws.runners import RunnerUnavailable, get_runner, refuse_loop
from ws.runners.jax_runner import JaxRunner
from ws.staging import Session
from ws.store import open_model

LOOP = '{"start": 0, "end": 2, "k": 2}'


def test_loop_activations_are_pass_aware(tf_dir):
    m = open_model(tf_dir)
    plain = JaxRunner(m).forward([1, 2, 3], want_attn=True)
    assert plain.order == (0, 1) and not plain.looped and plain.loop_note() is None
    assert plain.pass_label(1) == "layers.1"
    m.metadata["weightshell.loop"] = LOOP
    acts = JaxRunner(m).forward([1, 2, 3], want_attn=True)
    assert acts.order == (0, 1, 0, 1) and acts.looped
    assert [p[1:] for p in acts.passes()] == [(0, 1, 2), (1, 1, 2), (0, 2, 2), (1, 2, 2)]
    assert acts.pass_label(2) == "layers.0 (pass 2/2)"
    assert acts.final_pass(1) == 3
    assert np.array_equal(np.asarray(acts.resid_after(1)), np.asarray(acts.resid[-1]))
    assert np.array_equal(np.asarray(acts.attn_for(0)), np.asarray(acts.attn[2]))
    by_layer = acts.mlp_by_layer()
    assert set(by_layer) == {0, 1} and by_layer[0].shape == (6, 128)  # both passes, concatenated along tokens
    assert acts.loop_note().startswith("loop active: layers.0–1 run 2×")
    with pytest.raises(ValueError):
        acts.final_pass(7)


def test_stale_or_malformed_loop_spec_is_refused(tf_dir):
    m = open_model(tf_dir)
    m.metadata["weightshell.loop"] = '{"start": 0, "end": 5, "k": 2}'
    with pytest.raises(RunnerUnavailable, match="layers 0–1"):
        JaxRunner(m)
    m.metadata["weightshell.loop"] = "not json"
    with pytest.raises(RunnerUnavailable, match="malformed"):
        JaxRunner(m)
    m.metadata["weightshell.loop"] = LOOP
    with pytest.raises(RunnerUnavailable, match="ignores weightshell.loop"):
        refuse_loop(m, "mlx")
    assert get_runner(m).name == "jax"  # auto-selection still finds a runner that honours it


def test_probe_and_dormant_label_passes(tf_dir, capsys):
    sess = Session()
    sess.load(str(tf_dir))
    assert run_line(sess, "loop 0:2 --k 2")
    capsys.readouterr()
    assert run_line(sess, 'probe "hi" --what act --runner jax')
    text = capsys.readouterr().out
    assert text.count("pass 1/2") == 2 and text.count("pass 2/2") == 2 and "loop active" in text
    assert run_line(sess, 'probe "hi" --what logitlens --runner jax')
    assert "layers.1 (pass 2/2)" in capsys.readouterr().out
    assert run_line(sess, "dormant --runner jax")
    text = capsys.readouterr().out
    assert "layers.2" not in text and "layers.3" not in text and "all passes" in text


def test_loop_clear_and_commit(tf_dir, capsys):
    sess = Session()
    m = sess.load(str(tf_dir))
    assert not run_line(sess, "loop 0:2")  # --k required unless --clear
    assert run_line(sess, "loop 0:2 --k 2") and "weightshell.loop" in m.metadata
    assert run_line(sess, "loop --clear") and "weightshell.loop" not in m.metadata
    assert run_line(sess, "loop --clear")
    assert "no loop spec" in capsys.readouterr().out
    assert run_line(sess, "loop 0:2 --k 2") and run_line(sess, "commit -m spec")
    assert run_line(sess, "loop --clear") and run_line(sess, "commit -m clear")
    assert m.history[-1].metadata_changes == {"weightshell.loop": [LOOP, None]}
    assert run_line(sess, "undo") and m.metadata["weightshell.loop"] == LOOP


def test_save_warns_when_format_drops_metadata(tf_dir, tmp_path, capsys):
    sess = Session()
    sess.load(str(tf_dir))
    assert run_line(sess, "loop 0:2 --k 2") and run_line(sess, "commit -m spec")
    capsys.readouterr()
    assert run_line(sess, f"save {tmp_path / 'm.npz'}")
    assert "weightshell.loop not written" in capsys.readouterr().out
    assert run_line(sess, f"save {tmp_path / 'm.safetensors'}")
    assert "not written" not in capsys.readouterr().out
    assert open_model(str(tmp_path / "m.safetensors")).metadata["weightshell.loop"] == LOOP


def test_grow_depth_remaps_or_refuses_loop(tf_dir, capsys):
    sess = Session()
    m = sess.load(str(tf_dir))
    assert run_line(sess, "loop 0:2 --k 2")
    assert not run_line(sess, "grow depth --copy 0:1 --at 1 --apply")  # would split the block
    assert "would split the loop" in capsys.readouterr().out and not m.staged
    assert run_line(sess, "grow depth --copy 0:1 --at 2 --apply")
    assert m.metadata["weightshell.loop"] == LOOP  # insertion after the block
    assert run_line(sess, "discard")
    m.metadata["weightshell.loop"] = LOOP
    assert run_line(sess, "grow depth --copy 0:1 --at 0 --apply")
    assert m.metadata["weightshell.loop"] == '{"start": 1, "end": 3, "k": 2}'
    assert run_line(sess, "commit -m grow")
    acts = JaxRunner(m).forward([1, 2, 3])
    assert acts.order == (0, 1, 2, 1, 2)
