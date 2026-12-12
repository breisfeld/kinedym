"""Process isolation for independent sampler chains.

Sampler adapters own their seeds, targets, and result assembly. This module
only dispatches top-level worker functions with ``spawn`` so a child does not
inherit a live native solver context from the parent process.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from time import monotonic
from traceback import format_exc
from typing import Protocol, Self, cast

import cloudpickle

from kinedym.process_supervisor import SupervisedChild, supervise


class ChainWorker(Protocol):
    """Process-owned handler; native resources never leave the child."""

    def __call__(self, request: bytes, /) -> bytes: ...

    def close(self) -> None: ...


def _serve_chain_requests(
    connection: Connection, factory: Callable[[], ChainWorker]
) -> None:
    worker: ChainWorker | None = None
    try:
        worker = factory()
        connection.send_bytes(b"\x02" + str(os.getpid()).encode("ascii"))
        while True:
            try:
                request = connection.recv_bytes()
            except EOFError:
                break
            connection.send_bytes(b"\x00" + worker(request))
    except BaseException as error:
        error.add_note("Chain worker traceback:\n" + format_exc(limit=12)[-8192:])
        with suppress(OSError):
            connection.send_bytes(b"\x01" + cloudpickle.dumps(error))
    finally:
        try:
            if worker is not None:
                worker.close()
        finally:
            connection.close()


@dataclass(frozen=True, slots=True)
class _ComputationChild:
    process: BaseProcess

    @property
    def pid(self) -> int:
        pid = self.process.pid
        if pid is None:
            raise RuntimeError("chain computation did not start")
        return pid

    def poll(self) -> int | None:
        return self.process.exitcode

    def close(self) -> None:
        if self.process.exitcode is not None:
            self.process.join()
            self.process.close()


def _supervise_chain_requests(
    connection: Connection,
    factory: Callable[[], ChainWorker],
    parent_pid: int,
    shutdown_timeout: float,
) -> None:
    def start() -> SupervisedChild:
        process = get_context("spawn").Process(
            target=_serve_chain_requests, args=(connection, factory)
        )
        try:
            process.start()
        finally:
            connection.close()
        return _ComputationChild(process)

    raise SystemExit(
        supervise(
            start,
            parent_pid=parent_pid,
            terminate_grace=shutdown_timeout / 4,
            kill_grace=shutdown_timeout / 2,
        )
    )


def _worker_reply(connection: Connection) -> bytes:
    try:
        response = connection.recv_bytes()
    except EOFError as error:
        raise RuntimeError("chain worker exited without a reply") from error
    if not response:
        raise RuntimeError("invalid chain worker reply")
    if response[0] == 1:
        error_value: object = cloudpickle.loads(response[1:])
        if not isinstance(error_value, BaseException):
            raise RuntimeError("invalid chain worker failure")
        raise error_value
    return response


@dataclass(frozen=True, slots=True)
class _ChainWorkerProcess:
    process: BaseProcess
    connection: Connection


class ChainProcessSession:
    """Keep deterministic chain lanes alive across coordinator-owned rounds.

    Each logical chain always goes to ``chain_id % workers``. Only one request
    per lane is in flight, bounding pipe buffering even for large results.
    Linux lanes have a private responsive subreaper that owns and reaps their
    computation/compiler descendants. Other platforms retain direct workers.
    Closing gives handlers time to release resources, then escalates with shared,
    bounded phase deadlines. Optional fresh-job mode reaps a used lane before
    replacing it, without waiting for other lanes to finish their work.
    """

    def __init__(
        self,
        factory: Callable[[], ChainWorker],
        *,
        workers: int,
        shutdown_timeout: float = 1.0,
        fresh_process_per_job: bool = False,
    ) -> None:
        if workers < 1:
            raise ValueError("workers must be positive")
        if not 0 < shutdown_timeout < float("inf"):
            raise ValueError("shutdown_timeout must be positive and finite")
        self._factory = factory
        self._workers = workers
        self._shutdown_timeout = shutdown_timeout
        self._fresh_process_per_job = fresh_process_per_job
        self._used_lanes: set[int] = set()
        self._children: list[_ChainWorkerProcess] = []
        self._process_ids: list[int] = []
        self._supervisor_ids: list[int] = []
        self._closed = False

    @property
    def process_ids(self) -> tuple[int, ...]:
        return tuple(self._process_ids)

    @property
    def supervisor_process_ids(self) -> tuple[int, ...]:
        return tuple(self._supervisor_ids)

    def _start_worker(self, lane: int | None = None) -> None:
        context = get_context("spawn")
        parent, child = context.Pipe()
        if sys.platform == "linux":
            process = context.Process(
                target=_supervise_chain_requests,
                args=(child, self._factory, os.getpid(), self._shutdown_timeout),
            )
        else:
            process = context.Process(
                target=_serve_chain_requests, args=(child, self._factory)
            )
        if lane is None:
            self._children.append(_ChainWorkerProcess(process, parent))
        else:
            self._children[lane] = _ChainWorkerProcess(process, parent)
        try:
            process.start()
            if process.pid is not None:
                if lane is None:
                    self._process_ids.append(process.pid)
                else:
                    self._process_ids[lane] = process.pid
                self._supervisor_ids.append(process.pid)
        finally:
            child.close()

    def _startup_reply(self, connection: Connection, lane: int) -> None:
        response = _worker_reply(connection)
        if response[0] != 2 or not response[1:].isdigit():
            raise RuntimeError("invalid chain worker startup reply")
        self._process_ids[lane] = int(response[1:])

    def _start(self) -> None:
        for _ in range(self._workers):
            self._start_worker()
        waiting = {
            child.connection: index for index, child in enumerate(self._children)
        }
        sentinels = [child.process.sentinel for child in self._children]
        while waiting:
            ready = wait([*waiting, *sentinels])
            for connection in tuple(waiting):
                if connection in ready:
                    self._startup_reply(connection, waiting.pop(connection))
            if any(sentinel in ready for sentinel in sentinels):
                raise RuntimeError("chain worker exited during startup")

    def map(self, requests: Sequence[tuple[int, bytes]]) -> list[bytes]:
        if self._closed:
            raise RuntimeError("chain process session is closed")
        if not requests:
            raise ValueError("at least one chain job is required")
        identifiers = [identifier for identifier, _ in requests]
        if any(identifier < 0 for identifier in identifiers) or len(
            set(identifiers)
        ) != len(identifiers):
            raise ValueError("chain identifiers must be unique and nonnegative")
        try:
            if not self._children:
                self._start()
            return self._map(requests)
        except BaseException:
            self.close()
            raise

    def _map(self, requests: Sequence[tuple[int, bytes]]) -> list[bytes]:
        from collections import deque

        lanes = [deque[tuple[int, bytes]]() for _ in self._children]
        for ordinal, (identifier, payload) in enumerate(requests):
            lanes[identifier % self._workers].append((ordinal, payload))
        pending: dict[Connection, tuple[int, int]] = {}
        starting: dict[Connection, int] = {}
        results: list[bytes | None] = [None] * len(requests)

        def dispatch(lane: int) -> None:
            if self._fresh_process_per_job and lane in self._used_lanes:
                self._close_workers((self._children[lane],))
                self._used_lanes.remove(lane)
                self._start_worker(lane)
                starting[self._children[lane].connection] = lane
                return
            ordinal, payload = lanes[lane].popleft()
            connection = self._children[lane].connection
            connection.send_bytes(payload)
            pending[connection] = lane, ordinal
            self._used_lanes.add(lane)

        for lane, jobs in enumerate(lanes):
            if jobs:
                dispatch(lane)
        while pending or starting:
            sentinels = [child.process.sentinel for child in self._children]
            ready = wait([*pending, *starting, *sentinels])
            # Drain error replies before handling process-exit notification.
            for connection in tuple(pending):
                if connection not in ready:
                    continue
                lane, ordinal = pending.pop(connection)
                response = _worker_reply(connection)
                if response[0] != 0:
                    raise RuntimeError("invalid chain worker reply")
                results[ordinal] = response[1:]
                if lanes[lane]:
                    dispatch(lane)
            for connection in tuple(starting):
                if connection in ready:
                    lane = starting.pop(connection)
                    self._startup_reply(connection, lane)
                    dispatch(lane)
            if any(child.process.sentinel in ready for child in self._children):
                raise RuntimeError("chain worker exited before session shutdown")
        return [result for result in results if result is not None]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_workers(self._children)

    def _close_workers(self, children: Sequence[_ChainWorkerProcess]) -> None:
        for child in children:
            child.connection.close()
        for action in ("join", "terminate", "kill"):
            deadline = monotonic() + self._shutdown_timeout
            # Give every supervisor the shared cleanup window. Waiting on an
            # earlier lane before signaling the others can exhaust that window
            # and kill a later supervisor before it reaps its computation.
            for child in children:
                process = child.process
                if process.pid is None:
                    continue
                if action != "join" and process.is_alive():
                    with suppress(ProcessLookupError):
                        if action == "terminate":
                            process.terminate()
                        else:
                            process.kill()
            for child in children:
                process = child.process
                if process.pid is None:
                    continue
                process.join(max(0.0, deadline - monotonic()))
        for child in children:
            if child.process.is_alive():
                raise RuntimeError("could not reap chain worker")
            child.process.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class _FunctionCall:
    """A trusted callable transported by the internal bytes-only worker protocol."""

    invoke: Callable[[], object]


class _FunctionWorker:
    def __call__(self, payload: bytes) -> bytes:
        call: object = cloudpickle.loads(payload)
        if not isinstance(call, _FunctionCall):
            raise TypeError("function worker received an invalid call")
        return cloudpickle.dumps(call.invoke())

    def close(self) -> None:
        pass


def map_chain_processes[RequestT, ResultT](
    worker: Callable[[RequestT], ResultT],
    requests: Sequence[RequestT],
    *,
    workers: int,
    fresh_process_per_chain: bool = True,
) -> list[ResultT]:
    """Run independent chain jobs in process isolation, preserving job order.

    Each chain gets a fresh child by default to isolate process-global native
    state. Callers with self-contained targets can explicitly reuse children.
    Both policies use bounded session teardown and Linux descendant ownership;
    a failing job does not wait for a resistant sibling to complete normally.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    if not requests:
        raise ValueError("at least one chain job is required")
    payloads = [
        (index, cloudpickle.dumps(_FunctionCall(partial(worker, request))))
        for index, request in enumerate(requests)
    ]
    with ChainProcessSession(
        _FunctionWorker,
        workers=min(workers, len(requests)),
        fresh_process_per_job=fresh_process_per_chain,
    ) as session:
        replies = session.map(payloads)
    # These private pipe replies contain exactly the return values of the typed
    # worker above. Pickle erases ResultT; there is no external result reader or
    # alternative producer. Restore that established type only at this boundary.
    return [cast(ResultT, cloudpickle.loads(reply)) for reply in replies]
