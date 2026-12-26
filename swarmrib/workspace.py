"""Branch workspaces and metric parsing, so a context branch can own a checkout.

`Workspace(repo).fork(name)` gives each branch its own copy of the repository:
an ovnfs copy-on-write checkout when `ovnfs` is installed (about a second,
uncommitted edits included), else a plain copy of the folder.

`run()` executes a benchmark and parses the omp autoresearch line format:

    METRIC <name>=<number>
    ASI <key>=<value>
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any

_METRIC = re.compile(r"^METRIC\s+([\w.µ-]+)=(\S+)\s*$", re.MULTILINE)
_ASI = re.compile(r"^ASI\s+([\w.µ-]+)=(.*)$", re.MULTILINE)


def parse_metrics(text: str) -> tuple[dict[str, float], dict[str, Any]]:
    """Parse `METRIC name=value` and `ASI key=value` lines; later lines win."""
    metrics: dict[str, float] = {}
    for name, value in _METRIC.findall(text):
        try:
            v = float(value)
        except ValueError:
            continue
        if not math.isnan(v) and v not in (float("inf"), float("-inf")):
            metrics[name] = v
    asi: dict[str, Any] = {}
    for key, raw in _ASI.findall(text):
        raw = raw.strip()
        try:
            asi[key] = json.loads(raw)
        except ValueError:
            asi[key] = raw
    return metrics, asi


@dataclass
class RunResult:
    code: int
    output: str
    metrics: dict[str, float] = field(default_factory=dict)
    asi: dict[str, Any] = field(default_factory=dict)
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.code == 0 and not self.timed_out


class Workspace:
    def __init__(self, path: str, *, name: str | None = None, kind: str = "root", origin: Workspace | None = None, sub: str = ""):
        self.path = os.path.abspath(os.path.expanduser(path))
        self.name = name
        self.kind = kind
        self.origin = origin
        #: where this workspace sits inside its ovnfs checkout ("" = the checkout root)
        self.sub = sub
        # Only fork() owns a directory or checkout. Never infer ownership from path.
        self._copy_dir: str | None = None
        self._checkout_id: str | None = None

    def fork(self, name: str, *, use: str | None = None) -> Workspace:
        """Make a private copy of this workspace for one branch.

        `use` forces "ovnfs" or "copy"; by default ovnfs is used when installed.
        ovnfs opens a copy-on-write view in about a second, and forking an ovnfs
        branch snapshots it, so a child starts from its parent branch's edits.
        "copy" copies the folder (without `.git`) into a temp directory."""
        if name in (".", "..") or name.startswith("-") or not re.fullmatch(r"[a-z0-9._-]+", name):
            raise ValueError("workspace names use lowercase a-z, 0-9, '.', '_' and '-'")
        use = use or ("ovnfs" if self.kind == "ovnfs" or shutil.which("ovnfs") else "copy")
        if use == "ovnfs":
            if self.kind == "ovnfs":
                argv, cwd, sub = ["ovnfs", "fork", self.name or "", "--name", name, "--json"], None, self.sub
            else:
                argv, cwd, sub = ["ovnfs", "new", "--name", name, "--json"], self.path, None
            out = subprocess.run(argv, cwd=cwd, check=True, capture_output=True, text=True)
            co = json.loads(out.stdout)["checkout"]
            if sub is None:  # ovnfs checks out the whole repository the folder belongs to
                sub = os.path.relpath(os.path.realpath(self.path), os.path.realpath(co["source"]))
                sub = "" if sub == "." else sub
            branch = Workspace(os.path.join(co["path"], sub), name=name, kind="ovnfs", origin=self, sub=sub)
            branch._checkout_id = co["id"]
            checkout = os.path.realpath(co["path"])
            if os.path.commonpath([checkout, os.path.realpath(branch.path)]) != checkout:
                branch.drop()
                raise ValueError("workspace subfolder escapes its checkout")
            return branch
        if use == "copy":
            directory = os.path.realpath(tempfile.mkdtemp(prefix="swarmrib-"))
            dest = os.path.join(directory, name)
            try:
                source = os.path.realpath(self.path)
                if directory.startswith(os.path.join(source, "")):
                    raise ValueError("cannot copy a workspace into itself")
                shutil.copytree(self.path, dest, symlinks=True, ignore=shutil.ignore_patterns(".git"))
            except BaseException:
                shutil.rmtree(directory)
                raise
            branch = Workspace(dest, name=name, kind="copy", origin=self)
            branch._copy_dir = directory
            return branch
        raise ValueError(f"unknown workspace kind {use!r}")

    def _inside(self, rel: str) -> str:
        if os.path.normpath(rel).startswith(os.path.join(self.path, "")):  # spelled out with ws.path
            rel = os.path.relpath(rel, self.path)
        # join() would follow an absolute path or another drive out of the branch, into the original repository
        if os.path.splitdrive(rel)[0] or os.path.normpath(rel).split(os.sep)[0] in ("", ".."):
            raise ValueError(f"use a path inside the workspace and relative to it, not {rel!r}")
        return os.path.join(self.path, rel)

    def read(self, rel: str) -> str:
        with open(self._inside(rel)) as f:
            return f.read()

    def write(self, rel: str, text: str) -> None:
        # a copy keeps the links of its repository, and one can point back into it
        root, path = os.path.realpath(self.path), os.path.realpath(self._inside(rel))
        if os.path.commonpath([root, path]) != root:
            raise ValueError(f"{rel!r} leads out of the workspace through a link, write to a file inside it")
        with open(path, "w") as f:
            f.write(text)

    def run(self, cmd: str, *, timeout: float = 600.0) -> RunResult:
        posix = os.name == "posix"
        with subprocess.Popen(
            cmd,
            shell=True,
            cwd=self.path,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=posix,
        ) as p:
            try:
                stdout, stderr = p.communicate(timeout=timeout)
            except BaseException as exc:
                if posix:
                    # Killing only the shell leaves benchmark children running, and
                    # Ctrl-C does not reach the command in its own session.
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):  # macOS says EPERM when only the dead shell is left
                        pass
                else:
                    p.kill()
                if not isinstance(exc, subprocess.TimeoutExpired):
                    raise
                # A detached descendant can still hold the pipes open.
                output = (exc.stdout or b"") + (exc.stderr or b"")
                return RunResult(code=-1, output=output.decode(errors="replace"), timed_out=True)
            output = stdout + stderr
            metrics, asi = parse_metrics(f"{stdout}\n{stderr}")
            return RunResult(code=p.returncode, output=output, metrics=metrics, asi=asi)

    def drop(self) -> None:
        """Delete this branch copy. The root workspace is never deleted."""
        if self._checkout_id is not None:
            subprocess.run(["ovnfs", "rm", "--force", "--if-id", self._checkout_id, self.name], check=True, capture_output=True, text=True)
            self._checkout_id = None
        elif self._copy_dir is not None:
            shutil.rmtree(self._copy_dir)
            self._copy_dir = None
        else:
            raise ValueError("refusing to delete the root workspace or an unowned checkout")

    def __repr__(self) -> str:
        return f"<Workspace {self.kind} {self.path}>"
