"""CLI and shell produce identical output for a command script."""
import io
import subprocess
import sys
from pathlib import Path

from rich.console import Console

from ws import cli
from ws.render import set_console
from ws.shell import Shell
from ws.staging import Session

SCRIPT = """
tree --depth 2
stats layers.0.mlp.down_proj
stats layers.0.self_attn.q_proj --by row -n 3
info layers.0.mlp.down_proj[:, 0:8]
top layers.1.mlp.up_proj -n 3
hist layers.0.mlp.down_proj --bins 5
heat layers.0.mlp.down_proj --rows 4 --cols 16
spectrum layers.0.mlp.down_proj --fit
rank layers.0.mlp.down_proj
heads layers.0
select heads layers.0 h=1
stats @heads
project-out layers.0.mlp.down_proj --pca 1
diff
commit -m "remove top direction"
scale layers.1.mlp.up_proj[0:4, :] 0.5
commit -m "half rows"
history
undo
patches
stats layers.99
"""


def capture_shell(model_path: str, lines: list[str]) -> str:
    buf = io.StringIO()
    set_console(Console(file=buf, width=160, highlight=False, emoji=False, force_terminal=False, color_system=None))
    try:
        sess = Session()
        sess.load(model_path)
        shell = Shell(sess)
        for line in lines:
            shell.run_line(line)
    finally:
        set_console(None)
    return buf.getvalue()


def capture_cli_script(model_path: str, script: Path) -> str:
    env = {"PYTHONPATH": str(Path(__file__).resolve().parents[1]), "COLUMNS": "160", "TERM": "dumb", "NO_COLOR": "1", "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, "-m", "ws", "-m", model_path, "script", str(script)], capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 0, r.stderr
    return r.stdout


def strip_echo(text: str) -> str:
    return "\n".join(l for l in text.splitlines() if not l.startswith("> "))


def normalise(text: str) -> str:
    """patch ids and timestamps differ between runs."""
    import re

    text = re.sub(r"\b[0-9a-f]{8}\b", "ID", text)
    text = re.sub(r"\d{4}-\d\d-\d\dT[\d:+]+", "TIME", text)
    return "\n".join(l.rstrip() for l in text.splitlines())


def test_cli_and_shell_identical(tmp_path, tf_dir):
    lines = [l for l in SCRIPT.strip().splitlines() if l.strip()]
    script = tmp_path / "session.ws"
    script.write_text("\n".join(lines) + "\n")
    shell_out = capture_shell(str(tf_dir), lines)
    cli_out = strip_echo(capture_cli_script(str(tf_dir), script))
    assert normalise(shell_out) == normalise(cli_out)
    assert "layers.99 not found; layers.0–1 exist" in shell_out
    assert "staged:" in shell_out and "committed" in shell_out


def test_one_shot_cli_matches_shell(tf_dir, capsys):
    set_console(None)
    rc = cli.main(["-m", str(tf_dir), "stats", "layers.0.mlp.down_proj"])
    assert rc == 0
    one = capsys.readouterr().out
    shell_out = capture_shell(str(tf_dir), ["stats layers.0.mlp.down_proj"])
    assert normalise(one.replace("\n", "\n")) .strip() == normalise(shell_out).strip()


def test_cli_errors_and_help(tf_dir, capsys):
    set_console(None)
    assert cli.main(["stats", "x"]) == 1
    assert "no model loaded" in capsys.readouterr().out
    assert cli.main(["-m", str(tf_dir), "bogus"]) == 1
    assert "unknown command" in capsys.readouterr().out
    assert cli.main(["-m", str(tf_dir), "help", "spectrum"]) == 0
    assert "--fit" in capsys.readouterr().out
    assert cli.main(["--version"]) == 0


def test_record_and_replay(tmp_path, tf_dir):
    rec = tmp_path / "rec.ws"
    out = capture_shell(str(tf_dir), [f"record {rec}", "scale layers.0.mlp.down_proj 2", "commit -m x", "stop", "history"])
    assert "recording" in out
    assert rec.read_text().splitlines() == ["scale layers.0.mlp.down_proj 2", "commit -m x"]
    replay = capture_shell(str(tf_dir), [f"script {rec}", "history"])
    assert "committed" in replay and "x" in replay


def test_bracket_join():
    assert cli.join_brackets(["info", "w[0:4,", ":]", "--x"]) == ["info", "w[0:4, :]", "--x"]


def test_shell_completer(tf_dir):
    from prompt_toolkit.document import Document
    from ws.shell import WsCompleter

    sess = Session()
    sess.load(str(tf_dir))
    sess.selections["mine"] = sess.select("layers.0.mlp.down_proj")
    comp = WsCompleter(sess)

    def complete(text):
        return sorted(c.text for c in comp.get_completions(Document(text, len(text)), None))

    assert "stats" in complete("st") and "spectrum" in complete("sp")
    assert complete("patch ") == ["apply", "diff", "export", "show"]
    assert "layers." in complete("stats la") and "model." in complete("stats mo")
    assert complete("stats layers.0.mlp.") == ["layers.0.mlp.down_proj.", "layers.0.mlp.gate_proj.", "layers.0.mlp.up_proj."]
    assert complete("stats layers.0.mlp.down_proj.") == ["layers.0.mlp.down_proj.weight"]
    assert "--fit" in complete("spectrum w --f")
    assert complete("stats @") == ["@mine"]
    assert "quit" in complete("help q")


def test_prompt_shows_model_and_staged(tf_dir):
    from ws.shell import Shell

    sess = Session()
    sh = Shell(sess)
    assert sh.prompt_text() == "ws> "
    sess.load(str(tf_dir))
    assert sh.prompt_text() == "ws[tiny-qwen]> "
    sh.run_line("zero layers.0.mlp.down_proj")
    assert sh.prompt_text() == "ws[tiny-qwen*]> "



def test_record_quotes_tokens_shlex_cannot_reread(tmp_path, tf_dir):
    """A token with a quote but no space (as the CLI can pass it) must be recorded so `script` reads it back."""
    import shlex

    from ws.cli import run_argv

    rec = tmp_path / "rec.ws"
    sess = Session()
    sess.load(str(tf_dir))
    set_console(Console(file=io.StringIO(), width=160, force_terminal=False, color_system=None))
    try:
        assert run_argv(sess, ["record", str(rec)])
        assert run_argv(sess, ["scale", "layers.0.mlp.down_proj", "1.5"])
        assert run_argv(sess, ["commit", "-m", "it's"])
        assert run_argv(sess, ["stop"])
    finally:
        set_console(None)
    lines = rec.read_text().splitlines()
    assert [shlex.split(l) for l in lines] == [["scale", "layers.0.mlp.down_proj", "1.5"], ["commit", "-m", "it's"]]
    assert sess.model.history[-1].commands == ["scale layers.0.mlp.down_proj 1.5"]
