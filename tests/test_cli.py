import pytest

from swarmrib import cli


def test_demo_creates_the_folder_of_out(tmp_path, monkeypatch):
    class Viewer:
        def __init__(self, path):
            self.path = path

        def call_later(self, start):
            pass

        def run(self):
            assert self.path == str(out) and out.is_file()

    monkeypatch.setattr(cli, "_viewer", Viewer)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    out = tmp_path / "new" / "events.jsonl"
    cli.cmd_demo(0, "~/new/events.jsonl")
    with pytest.raises(SystemExit, match="exists"):
        cli.cmd_demo(0, str(out))
