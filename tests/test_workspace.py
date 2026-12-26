import ntpath
import os
import shutil
import subprocess
import sys
import uuid

import pytest

import swarmrib as sr


def test_parse_metrics_matches_autoresearch_lines():
    m, asi = sr.parse_metrics('noise\nMETRIC ms=12.5\nMETRIC ms=11\nMETRIC bad=nan\nMETRIC junk=abc\nASI note={"a": 1}\nASI raw=hello\n')
    assert m == {"ms": 11.0}
    assert asi == {"note": {"a": 1}, "raw": "hello"}


def test_copy_fork_isolates_branches_and_nests(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "f.txt").write_text("base\n")
    root = sr.Workspace(str(repo))
    a = root.fork("branch-a", use="copy")
    a.write("f.txt", "changed\n")
    r = a.run("cat f.txt; echo METRIC score=3")
    assert r.ok and r.metrics == {"score": 3.0} and "changed" in r.output
    assert (repo / "f.txt").read_text() == "base\n"
    b = a.fork("branch-b", use="copy")
    assert b.read("f.txt") == "changed\n"  # a child starts from its parent branch
    a.drop()
    b.drop()
    assert not os.path.exists(a.path) and not os.path.exists(b.path)
    assert repo.exists()


def test_read_and_write_stay_inside_the_branch(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "f.txt").write_text("base\n")
    branch = sr.Workspace(str(repo)).fork("a", use="copy")
    for rel in (str(repo / "f.txt"), "../f.txt", "sub/../../f.txt"):
        with pytest.raises(ValueError, match="inside the workspace"):
            branch.write(rel, "changed\n")
        with pytest.raises(ValueError, match="inside the workspace"):
            branch.read(rel)
    assert (repo / "f.txt").read_text() == "base\n"
    assert branch.read("./f.txt") == "base\n"
    branch.drop()


def test_write_does_not_follow_a_link_out_of_the_branch(tmp_path):
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    (repo / "f.txt").write_text("base\n")
    (repo / "link.txt").symlink_to(repo / "f.txt")
    (repo / "dir").symlink_to(repo / "sub", target_is_directory=True)
    (repo / "near.txt").symlink_to("f.txt")
    branch = sr.Workspace(str(repo)).fork("a", use="copy")
    for rel in ("link.txt", "dir/new.txt"):
        with pytest.raises(ValueError, match="through a link"):
            branch.write(rel, "changed\n")
    assert (repo / "f.txt").read_text() == "base\n" and not list((repo / "sub").iterdir())
    assert branch.read("link.txt") == "base\n"
    branch.write("near.txt", "changed\n")
    assert branch.read("f.txt") == "changed\n" and (repo / "f.txt").read_text() == "base\n"
    branch.drop()


def test_windows_paths_on_a_drive_are_refused(tmp_path, monkeypatch):
    ws = sr.Workspace(str(tmp_path))
    with monkeypatch.context() as m:
        m.setattr(os, "path", ntpath)
        m.setattr(os, "sep", "\\")
        for rel in ("C:f.txt", "C:\\f.txt", "\\f.txt", "..\\f.txt"):
            with pytest.raises(ValueError, match="inside the workspace"):
                ws._inside(rel)
        assert ws._inside("sub/f.txt").endswith("sub/f.txt")


def test_fork_copies_when_ovnfs_is_not_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    branch = sr.Workspace(str(tmp_path)).fork("a")
    assert branch.kind == "copy"
    branch.drop()


def test_copy_fork_refuses_a_temp_directory_inside_the_workspace(tmp_path, monkeypatch):
    repo, beside = tmp_path / "repo", tmp_path / "repo-tmp"
    (repo / "tmp").mkdir(parents=True)
    beside.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(repo / "tmp"))
    with pytest.raises(ValueError, match="into itself"):
        sr.Workspace(str(repo)).fork("a", use="copy")
    assert not list((repo / "tmp").iterdir())
    monkeypatch.setattr("tempfile.tempdir", str(beside))
    sr.Workspace(str(repo)).fork("a", use="copy").drop()


def test_drop_only_removes_the_copy_created_by_fork(tmp_path):
    repo = tmp_path / "parent" / "repo"
    repo.mkdir(parents=True)
    root = sr.Workspace(str(repo))
    with pytest.raises(ValueError):
        sr.Workspace(str(repo), kind="copy", origin=root).drop()
    branch = root.fork("copy", use="copy")
    original = branch.path
    branch.path = root.path
    branch.drop()
    assert repo.is_dir() and not os.path.exists(original)


def test_a_failed_run_keeps_stderr_and_a_metric_without_a_newline(tmp_path):
    r = sr.Workspace(str(tmp_path)).run("printf 'METRIC ms=12'; echo 5 warnings >&2; exit 7")
    assert r.code == 7 and not r.ok
    assert "5 warnings" in r.output
    assert r.metrics == {"ms": 12.0}


def test_timeout_is_reported(tmp_path):
    r = sr.Workspace(str(tmp_path)).run("echo started; echo error >&2; sleep 2", timeout=0.2)
    assert r.timed_out and not r.ok
    assert "started" in r.output and "error" in r.output


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
@pytest.mark.parametrize("ctrl_c", [False, True])
def test_timeout_and_ctrl_c_stop_shell_children(tmp_path, monkeypatch, ctrl_c):
    import shlex
    import sys

    script = "import fcntl, time; f=open('lock', 'w'); fcntl.flock(f, fcntl.LOCK_EX); print('ready', flush=True); time.sleep(5)"
    cmd = f"{shlex.quote(sys.executable)} -c {shlex.quote(script)} & wait"
    ws = sr.Workspace(str(tmp_path))
    if ctrl_c:

        def communicate(self, **kwargs):
            assert self.stdout.readline() == "ready\n"
            raise KeyboardInterrupt

        with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
            m.setattr(subprocess.Popen, "communicate", communicate)
            ws.run(cmd)
    else:
        result = ws.run(cmd, timeout=0.5)
        assert result.timed_out and "ready" in result.output
    # Allow a child that received SIGKILL to finish exiting after its shell.
    acquire = "import fcntl; f=open('lock'); fcntl.flock(f, fcntl.LOCK_EX)"
    subprocess.run([sys.executable, "-c", acquire], cwd=tmp_path, check=True, timeout=1)


def test_run_times_out_when_only_a_detached_child_holds_the_output(tmp_path):
    child = "import os, time; os.setsid(); time.sleep(4)"
    result = sr.Workspace(str(tmp_path)).run(f"{sys.executable} -c '{child}' & sleep 0.3; echo ready", timeout=1.5)
    assert result.timed_out and "ready" in result.output


def test_a_path_spelled_out_with_the_workspace_folder_is_inside(tmp_path):
    ws = sr.Workspace(str(tmp_path))
    ws.write(os.path.join(ws.path, "a.txt"), "x")
    assert ws.read("a.txt") == "x"


@pytest.mark.skipif(shutil.which("ovnfs") is None, reason="ovnfs not installed")
def test_ovnfs_fork_of_a_subfolder_lands_in_that_subfolder_and_nests(tmp_path):
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "f.txt").write_text("base\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    tag = uuid.uuid4().hex[:8]
    alias = tmp_path / "alias"
    alias.symlink_to(repo, target_is_directory=True)
    a = sr.Workspace(str(alias / "pkg")).fork(f"srtest-{tag}-a", use="ovnfs")
    try:
        assert a.read("f.txt") == "base\n"
        a.write("f.txt", "edited\n")
        b = a.fork(f"srtest-{tag}-b")
        try:
            assert b.read("f.txt") == "edited\n"
        finally:
            b.drop()
        assert (repo / "pkg" / "f.txt").read_text() == "base\n"
    finally:
        a.drop()
