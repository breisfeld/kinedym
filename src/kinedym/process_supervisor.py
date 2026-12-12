"""Linux process-tree ownership in dedicated, responsive supervisor processes.

Subreaper and parent-death settings belong only to these private processes;
importing this module never changes the embedding Python/Qt application's state.
"""

from __future__ import annotations

import ctypes
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Protocol


class SupervisedChild(Protocol):
    @property
    def pid(self) -> int: ...

    def poll(self) -> int | None: ...

    def close(self) -> None: ...


def direct_python_command(
    command: Sequence[str],
) -> tuple[Sequence[str], dict[str, str] | None]:
    """Keep the virtualenv while giving the parent the real Windows process."""
    if (
        sys.platform == "win32"
        and sys.prefix != sys.base_prefix
        and command
        and command[0] == sys.executable
    ):
        base = getattr(sys, "_base_executable", None)
        if isinstance(base, str) and base and base != sys.executable:
            env = dict(os.environ)
            env["__PYVENV_LAUNCHER__"] = sys.executable
            return (base, *command[1:]), env
    return command, None


def terminate_windows_tree(
    process: subprocess.Popen[str] | subprocess.Popen[bytes],
) -> None:
    """Terminate a Windows process tree, using the owned handle as a fallback."""
    if process.poll() is not None:
        return
    try:
        outcome = subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass
    else:
        if outcome.returncode == 0:
            return
    if process.poll() is None:
        process.kill()


@dataclass(frozen=True, slots=True)
class _ProcessIdentity:
    pid: int
    parent: int
    started: int


def _identity(pid: int) -> _ProcessIdentity | None:
    try:
        # comm is parenthesized and can itself contain spaces or parentheses.
        fields = Path(f"/proc/{pid}/stat").read_bytes().rpartition(b")")[2].split()
        return _ProcessIdentity(pid, int(fields[1]), int(fields[19]))
    except (FileNotFoundError, ProcessLookupError):
        return None


def _children(pid: int) -> list[_ProcessIdentity]:
    children: list[_ProcessIdentity] = []
    try:
        tasks = tuple(Path(f"/proc/{pid}/task").iterdir())
    except (FileNotFoundError, ProcessLookupError):
        return children
    for task in tasks:
        try:
            identifiers = (task / "children").read_text().split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        for identifier in identifiers:
            child = _identity(int(identifier))
            if child is not None and child.parent == pid:
                children.append(child)
    return children


def _descendants() -> list[_ProcessIdentity]:
    pending = [os.getpid()]
    found: dict[int, _ProcessIdentity] = {}
    while pending:
        for child in _children(pending.pop()):
            if child.pid not in found:
                found[child.pid] = child
                pending.append(child.pid)
    return list(found.values())


def _signal_process(process: _ProcessIdentity, signum: signal.Signals) -> None:
    # Pin the recipient with pidfd, then revalidate the snapshot. A recycled
    # numeric PID must never redirect a signal to an unrelated process.
    with suppress(ProcessLookupError):
        descriptor = os.pidfd_open(process.pid)
        try:
            current = _identity(process.pid)
            if current is not None and current.started == process.started:
                signal.pidfd_send_signal(descriptor, signum)
        finally:
            os.close(descriptor)


def _prctl(option: int, value: int) -> None:
    library = ctypes.CDLL(None, use_errno=True)
    function = library.prctl
    function.argtypes = [ctypes.c_int, *([ctypes.c_ulong] * 4)]
    function.restype = ctypes.c_int
    status: object = function(option, value, 0, 0, 0)
    if not isinstance(status, int) or status != 0:
        raise OSError(ctypes.get_errno(), "could not configure process supervision")


def _reap_adopted(main_pid: int) -> None:
    # The Popen/multiprocessing owner retains the main child's exit status.
    # Every other direct child is an orphan adopted by this private subreaper.
    for process in _children(os.getpid()):
        if process.pid != main_pid:
            with suppress(ChildProcessError):
                os.waitpid(process.pid, os.WNOHANG)


def supervise(
    start: Callable[[], SupervisedChild],
    *,
    parent_pid: int,
    terminate_grace: float = 0.3,
    kill_grace: float = 0.7,
) -> int:
    """Start one computation and reap its entire owned tree before returning."""
    if sys.platform != "linux":
        raise RuntimeError(
            "dedicated process-tree supervision currently requires Linux"
        )
    # Reject missing pidfds before starting any computation or changing signals.
    descriptor = os.pidfd_open(os.getpid())
    try:
        signal.pidfd_send_signal(descriptor, 0)
    finally:
        os.close(descriptor)
    stop_signals: set[int] = set()

    def stop(_signum: int, _frame: FrameType | None) -> None:
        stop_signals.add(_signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    _prctl(36, 1)  # PR_SET_CHILD_SUBREAPER: orphaned grandchildren become ours.
    _prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG: abrupt owner death cancels too.
    if os.getppid() != parent_pid or stop_signals:
        return 128 + signal.SIGTERM
    child = start()
    try:
        while child.poll() is None and not stop_signals:
            _reap_adopted(child.pid)
            time.sleep(0.01)
        result = child.poll()
        for signum, grace in (
            (signal.SIGTERM, terminate_grace),
            (signal.SIGKILL, kill_grace),
        ):
            deadline = time.monotonic() + grace
            while True:
                child.poll()
                _reap_adopted(child.pid)
                descendants = _descendants()
                if not descendants:
                    break
                # Snapshot descendants before parents, including helpers that
                # created their own process group/session. Adoption catches
                # descendants created or orphaned while this snapshot is used.
                for process in reversed(descendants):
                    _signal_process(process, signum)
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.01)
            if not descendants:
                break
        child.poll()
        _reap_adopted(child.pid)
        if _descendants():
            raise RuntimeError("process supervision could not reap all descendants")
        if stop_signals:
            return 128 + min(stop_signals)
        return result if result is not None else 1
    finally:
        child.close()


@dataclass(frozen=True, slots=True)
class _CommandChild:
    process: subprocess.Popen[bytes]

    @property
    def pid(self) -> int:
        return self.process.pid

    def poll(self) -> int | None:
        return self.process.poll()

    def close(self) -> None:
        if self.process.poll() is not None:
            self.process.wait()


def supervisor_command(command: list[str]) -> list[str]:
    """Preserve stdin/stdout/stderr while adding the dedicated Linux owner."""
    if sys.platform != "linux":
        return command
    payload = json.dumps({"command": command, "parent_pid": os.getpid()})
    if hasattr(sys, "_MEIPASS"):
        return [
            sys.executable,
            "--internal-worker",
            "kinedym.process_supervisor",
            payload,
        ]
    # Direct script execution keeps the source supervisor stdlib-only instead
    # of importing the scientific package merely to wait for descendants.
    return [sys.executable, str(Path(__file__).resolve()), payload]


def main(arguments: list[str] | None = None) -> int:
    supplied = sys.argv[1:] if arguments is None else arguments
    if len(supplied) != 1:
        raise ValueError("process supervisor requires one request")
    request: object = json.loads(supplied[0])
    if not isinstance(request, dict) or set(request) != {"command", "parent_pid"}:
        raise ValueError("invalid process supervisor request")
    raw_command: object = request["command"]
    parent_pid: object = request["parent_pid"]
    if (
        not isinstance(raw_command, list)
        or not raw_command
        or isinstance(parent_pid, bool)
        or not isinstance(parent_pid, int)
        or parent_pid <= 0
    ):
        raise ValueError("invalid process supervisor command or parent")
    command: list[str] = []
    for argument in raw_command:
        if not isinstance(argument, str):
            raise ValueError("process supervisor arguments must be text")
        command.append(argument)

    def start() -> _CommandChild:
        return _CommandChild(subprocess.Popen(command))

    return supervise(start, parent_pid=parent_pid)


if __name__ == "__main__":
    raise SystemExit(main())
