import re

from bondengine import __version__
from bondengine.cli import main


def test_version_is_semver():
    assert len(__version__.split(".")) == 3


def test_demo_runs_end_to_end(tmp_path, capsys):
    data, out = tmp_path / "data", tmp_path / "out"
    assert main(["demo", "--data", str(data), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "quotes priced" in text
    for name in ("valuations.csv", "elasticity.csv", "rejections.csv", "summary.json"):
        assert (out / name).exists()


def test_generate_then_run(tmp_path, capsys):
    data, out = tmp_path / "small", tmp_path / "out"
    assert main(["generate", "--out", str(data), "--bonds", "40", "--seed", "3"]) == 0
    assert main(["run", str(data), "--out", str(out)]) == 0
    assert re.search(r"bonds loaded\s+40\b", capsys.readouterr().out)


def test_missing_input_folder_is_a_clean_error(tmp_path, capsys):
    assert main(["run", str(tmp_path / "nowhere")]) == 2
    assert "missing input file" in capsys.readouterr().err