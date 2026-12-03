from bondengine import __version__
from bondengine.cli import main


def test_version_is_semver():
    assert len(__version__.split(".")) == 3


def test_demo_command_runs(capsys):
    assert main(["demo"]) == 0
    assert "ready" in capsys.readouterr().out