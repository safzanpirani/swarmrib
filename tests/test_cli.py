import os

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


def test_events_variable_is_the_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    ours, other = tmp_path / "a" / "events.jsonl", tmp_path / "runs" / "events.jsonl"
    for p in (ours, other):
        p.parent.mkdir()
        p.touch()
    for value in (str(ours), "~/a/events.jsonl", str(ours.parent)):
        monkeypatch.setenv("SWARMRIB_EVENTS", value)
        assert os.path.samefile(cli._resolve(None), ours)
    assert cli._resolve(str(other)) == str(other)
    monkeypatch.setenv("SWARMRIB_EVENTS", "")
    assert os.path.samefile(cli._resolve(None), other)


def test_a_folder_that_does_not_exist_yet_is_not_a_file_to_wait_for(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="no events file"):
        cli._resolve(f"runs{os.sep}")
    assert cli._resolve("events.jsonl") == "events.jsonl"
