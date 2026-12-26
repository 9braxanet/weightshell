"""numpy runner and the check commands; helpful failure without a runner."""
import numpy as np
import pytest

from ws.runners import RunnerUnavailable, get_runner
from ws.runners.numpy_runner import NumpyRunner
from ws.staging import Session
from ws.store import open_model


def test_numpy_runner_forward_and_generate(tf_dir):
    m = open_model(tf_dir)
    r = NumpyRunner(m)
    toks = r.encode("hello")
    assert toks == list(b"hello")
    acts = r.forward(toks, want_attn=True)
    assert len(acts.resid) == 3 and acts.resid[0].shape == (5, 64)
    assert len(acts.mlp) == 2 and acts.mlp[0].shape == (5, 128)
    assert len(acts.attn) == 2 and acts.attn[0].shape == (4, 5, 5)
    assert np.allclose(acts.attn[0].sum(-1), 1.0)
    assert np.all(np.triu(acts.attn[0][0], 1) == 0)  # causal
    assert acts.logits.shape == (5, 256)
    text, n, hit = r.generate("ab", max_tokens=3)
    assert n == 3 and hit
    loss, cnt = r.loss("hello world")
    assert cnt == 10 and 0 < loss < 20
    lens = r.logit_lens("hi", k=3)
    assert len(lens) == 2 and len(lens[0]) == 3


def test_loop_metadata_changes_forward(tf_dir):
    m = open_model(tf_dir)
    base = NumpyRunner(m).forward([1, 2, 3]).logits
    m.metadata["weightshell.loop"] = '{"start": 0, "end": 2, "k": 2}'
    looped = NumpyRunner(m).forward([1, 2, 3])
    assert len(looped.resid) == 5 and not np.allclose(looped.logits, base)


def test_no_runner_message(mlp_paths):
    m = open_model(mlp_paths["npz"])
    with pytest.raises(RunnerUnavailable) as e:
        get_runner(m, "numpy")
    assert "config.json" in str(e.value)
    with pytest.raises(RunnerUnavailable) as e:
        get_runner(m)
    assert "pip install" in str(e.value) and "run / probe / check" in str(e.value)


def test_check_commands(tf_dir, mlp_paths, capsys):
    from ws.cli import run_line
    from ws.render import set_console

    set_console(None)
    sess = Session()
    sess.load(str(tf_dir))
    assert run_line(sess, 'run "hi" --max-tokens 2 --runner numpy')
    assert run_line(sess, 'probe "hi" --what act --runner numpy')
    assert run_line(sess, 'probe "hi" --what attn --runner numpy')
    assert run_line(sess, 'probe "hi" --what logitlens --runner numpy')
    assert run_line(sess, "scale layers.1.mlp.down_proj 0.5")
    assert run_line(sess, "commit -m damp")
    assert run_line(sess, "check --runner numpy --max-tokens 2")
    out = capsys.readouterr().out
    assert "hit token limit" in out and "logit lens" in out and "before patch" in out
    sess.load(str(mlp_paths["npz"]))
    assert not run_line(sess, 'run "hi"')
    assert "no runner can load this model" in capsys.readouterr().out
