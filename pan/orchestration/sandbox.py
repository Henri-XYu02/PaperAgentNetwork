"""Agent commands run where the grader cannot be read.

In the reported runs 7% of agent commands opened the evaluator or its config,
and one signal-processing run used what it read to rebuild the test signals from
their random seed. A pattern guard on command text is bypassed by `cat eval*` or
by a script that opens the file, so commands run inside a bubblewrap sandbox
instead. It shows only the system directories, the interpreter and the agent's
own directory, where the grader files read as empty.

Scoring still works with the command the task documents. Inside the sandbox,
`evaluate.py` is a small client that asks the harness to run the real one
outside, and the harness serves only as many scoring calls as it charged for the
command. A loop or script that calls the evaluator more often is refused, which
also closes the uncharged direct invocations the budget accounting used to miss.

What this does not cover: during scoring the candidate itself runs next to the
grader, as it always has.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import site
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from pan import DATA

SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc")
SANDBOX_ENV = {"HOME": "/tmp", "TMPDIR": "/tmp", "TMP": "/tmp", "TEMP": "/tmp",
               **{name: f"/tmp/{name.lower()}" for name in (
                   "TRITON_CACHE_DIR", "HF_HOME", "TORCH_HOME", "MPLCONFIGDIR",
                   "PIP_CACHE_DIR", "XDG_CACHE_HOME")}}
# Shown empty inside the sandbox. `evaluate.py` is not listed: it becomes the
# scoring client.
GRADER_FILES = ("eval_config.json", "evaluator.py", "wrapper.py", "verifier.py")
# Inside the sandbox /tmp is a fresh tmpfs, the one writable place a mount point
# can be created.
_SOCKET_DIR = "/tmp/.pan-score"
_SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD", re.I)

_CLIENT = f"""import json, socket, sys
s = socket.socket(socket.AF_UNIX)
s.connect({_SOCKET_DIR + '/score.sock'!r})
s.sendall(json.dumps(sys.argv[1:]).encode())
s.shutdown(socket.SHUT_WR)
reply = json.loads(b"".join(iter(lambda: s.recv(65536), b"")))
sys.stdout.write(reply["stdout"])
sys.stderr.write(reply["stderr"])
sys.exit(reply["code"])
"""


def require_bwrap() -> None:
    if shutil.which("bwrap") is None:
        raise RuntimeError("PAN runs agent commands under bubblewrap; install it "
                           "(Debian/Ubuntu: apt install bubblewrap).")


def clean_env(extra: dict[str, str]) -> dict[str, str]:
    """The environment for agent commands and for scoring, without credentials."""
    return {k: v for k, v in {**os.environ, **extra}.items() if not _SECRET.search(k)}


class ScoringServer:
    """Runs the real evaluator for up to `allowed` calls from one command."""

    def __init__(self, workdir: Path, marker: str, allowed: int, timeout: int,
                 env: dict[str, str]):
        self.workdir = workdir.resolve()
        self.marker = marker
        self.allowed = allowed
        self.timeout = timeout
        self.env = env
        self.served = 0
        # Not TMPDIR: a socket path over 108 characters cannot be bound, and runs
        # point TMPDIR at long scratch paths. Not /tmp: when the root disk filled,
        # every agent command in ten runs failed here.
        self.dir = Path(tempfile.mkdtemp(prefix="pan-score-", dir="/dev/shm"))
        (self.dir / "client.py").write_text(_CLIENT)
        self._sock = socket.socket(socket.AF_UNIX)
        self._sock.bind(str(self.dir / "score.sock"))
        self._sock.listen()
        self._sock.settimeout(0.2)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except (socket.timeout, OSError):
                continue
            with conn:
                conn.settimeout(None)
                request = b"".join(iter(lambda: conn.recv(65536), b""))
                conn.sendall(json.dumps(self._score(json.loads(request))).encode())

    def _score(self, argv: list[str]) -> dict:
        def refuse(why: str) -> dict:
            return {"stdout": "", "stderr": f"refused: {why}\n", "code": 1}

        if self.served >= self.allowed:
            return refuse(f"call `{self.marker}` directly in your command; calls made "
                          "from inside a script or loop are not counted and are refused.")
        for arg in argv:
            if not arg.startswith("-") and not (self.workdir / arg).resolve().is_relative_to(self.workdir):
                return refuse(f"{arg} is outside your working directory.")
        self.served += 1
        try:
            done = subprocess.run(scoring_argv(self.workdir, [sys.executable, self.marker, *argv]),
                                  capture_output=True, text=True, timeout=self.timeout,
                                  env=self.env)
        except subprocess.TimeoutExpired:
            return refuse(f"scoring did not finish within {self.timeout}s.")
        return {"stdout": done.stdout, "stderr": done.stderr, "code": done.returncode}

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
        self._sock.close()
        shutil.rmtree(self.dir, ignore_errors=True)


def _base(work: Path, readable: set[Path]) -> list[str]:
    """Mount only the system directories, `readable` (read-only) and `work`."""
    # No network: agents cloned AlphaEvolve's published constructions and other
    # record tables from GitHub. Paper retrieval runs in the harness, not here.
    args = ["bwrap", "--dev-bind", "/dev", "/dev", "--proc", "/proc",
            "--tmpfs", "/tmp", "--unshare-pid", "--unshare-net", "--die-with-parent"]
    # An allowlist, not a list of private paths: hiding the repository, the data
    # root and /home still let `find /` reach other users' environments under
    # /data and /data2, where agents found and copied a published answer.
    for name in SYSTEM:
        path = Path(name)
        if path.is_symlink():
            args += ["--symlink", os.readlink(path), name]
        elif path.is_dir():
            args += ["--ro-bind", name, name]
    # The interpreter, and a public dataset a task's local harness reads (AutoLab's
    # container provides it at /data/cifar10).
    # The user site too: torchvision there matches its torch, the environment's
    # own torch does not, and without it every bit-flip evaluation failed to import.
    readable |= {Path(sys.prefix), Path(sys.base_prefix), DATA / "benchmarks" / "cifar10",
                 Path(site.getusersitepackages())}
    # Each path is mounted where code names it and where it really is: a config
    # or env var can go through a symlink (the checkout's `data/`), which does
    # not exist inside the sandbox.
    mounts = {(path.resolve(), place) for path in readable if path.exists()
              for place in (Path(os.path.abspath(path)), path.resolve())}
    for source, place in sorted(mounts, key=lambda m: len(m[1].parts)):
        args += ["--ro-bind", str(source), str(place)]
    args += ["--bind", str(work), str(work)]
    # The run points temp and cache directories at its scratch volume, which is
    # not visible here.
    for name, value in {**SANDBOX_ENV, "PYTHONUSERBASE": site.getuserbase()}.items():
        args += ["--setenv", name, value]
    return args


def wrap(cmd: str, workdir: Path, server: ScoringServer | None) -> list[str]:
    """The bubblewrap argv that runs an agent's `cmd` with the grader hidden."""
    work = workdir.resolve()
    args = _base(work, set())
    for name in GRADER_FILES:
        if (work / name).is_file():
            args += ["--ro-bind", "/dev/null", str(work / name)]
    if server is not None:
        args += ["--bind", str(server.dir), _SOCKET_DIR]
        if (work / server.marker).is_file():
            args += ["--ro-bind", str(server.dir / "client.py"), str(work / server.marker)]
    return args + ["--chdir", str(work), "/bin/sh", "-c", cmd]


def scoring_argv(workdir: Path, argv: list[str]) -> list[str]:
    """Run the grader in a sandbox too: during scoring the candidate's own code
    runs, and a candidate could search the host as agents' commands did.

    The grader sees its files in the working directory and every absolute path
    its `eval_config.json` names (the ADRS scorer, the AutoLab harness, a pinned
    interpreter). Agents cannot write that config, so it is trusted here.
    """
    work = workdir.resolve()
    readable = set()
    config = work / "eval_config.json"
    for value in (json.loads(config.read_text()).values() if config.is_file() else ()):
        if isinstance(value, str) and value.startswith("/") and Path(value).exists():
            path = Path(value)
            # A pinned interpreter: its environment, and the Python it links to.
            readable |= ({path.parents[1], path.resolve().parents[1]} if path.is_file()
                         else {path})
    return _base(work, readable) + ["--chdir", str(work)] + argv
