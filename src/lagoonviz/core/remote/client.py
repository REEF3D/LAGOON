# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The connection to a LAGOON on another computer.

:func:`connect` starts ``lagoon serve --stdio`` there with the user's own ``ssh`` (its
keys, its ``~/.ssh/config``: jump hosts, a shared ControlMaster connection), one per
computer and session. Any number of threads may ask at the same time
(:meth:`Connection.call`): answers are matched to requests by their number.

``LAGOON_SSH`` names another ssh program (with arguments); ``LAGOON_REMOTE_COMMAND``
what starts LAGOON there when it is not ``lagoon`` on the PATH or in ``~/.local/bin``,
e.g. ``module load Python && ~/venv/bin/lagoon``.
"""

from __future__ import annotations

import atexit
import collections
import logging
import os
import shlex
import subprocess
import threading
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, BinaryIO

import lagoonviz
from lagoonviz.core.remote import Address, RemoteError, protocol

log = logging.getLogger(__name__)

#: seconds for ssh to reach the computer
CONNECT_SECONDS = 20
#: errors of the server raised here as what they were there
_ERRORS = {
    e.__name__: e
    for e in (
        ValueError,
        KeyError,
        IndexError,
        OSError,
        FileNotFoundError,
        NotADirectoryError,
        PermissionError,
        MemoryError,
    )
}


class Connection:
    """Requests to one server over a pair of streams (ssh's, or a pipe's)."""

    def __init__(
        self,
        reader: BinaryIO,
        writer: BinaryIO,
        name: str,
        stop: Callable[[], None] | None = None,
        why: Callable[[], str] | None = None,
    ):
        self.name = name
        self._reader, self._writer = reader, writer
        self._stop, self._why = stop, why
        self._waiting: dict[int, Future] = {}
        self._number = 0
        self._lock = threading.Lock()
        self._writing = threading.Lock()
        self._ended: str | None = None
        #: bytes that came and went, and requests answered
        self.received = self.sent = self.answers = 0
        self.server: dict = {}
        try:
            chatter = protocol.skip_to_greeting(reader)
        except (OSError, ValueError) as error:
            self.close()
            raise RemoteError(self._explain(str(error))) from None
        if chatter.strip():
            log.info("%s says: %s", name, chatter.decode(errors="replace").strip())
        threading.Thread(target=self._listen, name="lagoon-remote", daemon=True).start()
        self._greet()

    def _greet(self) -> None:
        mine = {"version": lagoonviz.__version__, "protocol": protocol.PROTOCOL}
        self.server = theirs = self.call("hello", **mine)
        if any(theirs.get(k) != v for k, v in mine.items()):
            self.close()
            there = theirs.get("version", "?")
            raise RemoteError(
                f"{self.name} has LAGOON {there}, this computer {mine['version']}: both must "
                f"be the same. On {self.name}: uv tool install --force "
                f'"lagoon-viz=={mine["version"]}"'
                + (" (the versions agree, but not their build)" if there == mine["version"] else "")
            )
        log.info("connected to LAGOON %s on %s", theirs["version"], theirs.get("host", self.name))

    # ------------------------------------------------------------- asking
    @property
    def alive(self) -> bool:
        return self._ended is None

    def request(self, what: str, **arguments: Any) -> Future:
        """Ask; the answer comes into the future."""
        future: Future = Future()
        with self._lock:
            if self._ended is not None:
                raise RemoteError(self._ended)
            self._number += 1
            number = self._number
            self._waiting[number] = future
        future.number = number  # type: ignore[attr-defined]
        try:
            chunks = protocol.encode({"id": number, "do": what, **arguments})
            with self._writing:
                protocol.write(self._writer, chunks)
                self.sent += protocol.size(chunks)
        except (OSError, ValueError) as error:
            self._end(str(error))
            raise RemoteError(self._ended) from None
        except Exception:
            with self._lock:
                self._waiting.pop(number, None)
            raise
        return future

    def call(self, what: str, timeout: float | None = None, **arguments: Any) -> Any:
        """Ask and wait for the answer. What went wrong there is raised here."""
        future = self.request(what, **arguments)
        try:
            return future.result(timeout)
        except FutureTimeout:
            self.cancel(future)
            raise RemoteError(f"{self.name} did not answer within {timeout:g} s") from None

    def cancel(self, future: Future) -> None:
        """The answer is not needed any more: not worked on there if not begun."""
        number = getattr(future, "number", 0)
        with self._lock:
            if self._waiting.pop(number, None) is None or self._ended is not None:
                return
        try:
            with self._writing:
                protocol.write(self._writer, protocol.encode({"do": "cancel", "of": number}))
        except (OSError, ValueError):
            pass

    # ------------------------------------------------------------- listening
    def _listen(self) -> None:
        why = ""
        known: dict[int, Any] = {}  # arrays kept of the frames before
        try:
            while (came := protocol.read(self._reader, known)) is not None:
                answer, count = came
                for number in answer.get("forget", ()):
                    known.pop(number, None)
                with self._lock:
                    future = self._waiting.pop(int(answer.get("id", 0)), None)
                    self.received += count
                    self.answers += 1
                if future is None:
                    continue
                if "error" in answer:
                    future.set_exception(_error(answer["error"], self.name))
                else:
                    future.set_result(answer.get("ok"))
        except Exception as error:  # noqa: BLE001 (nobody may wait for ever)
            why = str(error)
        self._end(why)

    def _end(self, why: str) -> None:
        said = self._explain(why)
        with self._lock:
            if self._ended is None:
                self._ended = said
            waiting = list(self._waiting.values())
            self._waiting.clear()
        for future in waiting:
            if not future.done():
                future.set_exception(RemoteError(self._ended))

    def _explain(self, why: str) -> str:
        said = self._why() if self._why is not None else ""
        said = said or why
        return f"no connection to LAGOON on {self.name}" + (f": {said}" if said else "")

    def close(self) -> None:
        with self._lock:
            open_still, self._ended = self._ended is None, self._ended or "closed"
        if open_still:
            try:
                if self._writing.acquire(timeout=1.0):
                    try:
                        protocol.write(self._writer, protocol.encode({"do": "bye"}))
                    finally:
                        self._writing.release()
            except (OSError, ValueError):
                pass
        self._end("closed")
        if self._stop is not None:
            self._stop()


def _error(problem: dict, name: str) -> Exception:
    kind, message = str(problem.get("type", "")), str(problem.get("message", ""))
    known = _ERRORS.get(kind)
    if known is not None:
        return known(message)
    return RemoteError(f"{name}: {kind}: {message}" if message else f"{name}: {kind}")


# ------------------------------------------------------------------ over ssh
def ssh_command(address: Address) -> list[str]:
    """What starts the server on another computer."""
    program = shlex.split(os.environ.get("LAGOON_SSH", "")) or ["ssh"]
    lagoon = os.environ.get("LAGOON_REMOTE_COMMAND", "").strip() or "exec lagoon"
    # (~/.local/bin, where uv and pip put programs, is not on every PATH; sh, whatever
    # the user's own shell is there)
    script = f'PATH="$HOME/.local/bin:$PATH"; export PATH; {lagoon} serve --stdio'
    options = [
        "-T",
        "-o",
        f"ConnectTimeout={CONNECT_SECONDS}",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=4",
    ]
    if address.port:
        options += ["-p", str(address.port)]
    return [*program, *options, address.target, f"exec sh -c {shlex.quote(script)}"]


def _over_ssh(address: Address) -> Connection:
    command = ssh_command(address)
    log.info("starting LAGOON on %s", address.target)
    hidden = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **hidden,
        )
    except OSError as error:
        raise RemoteError(f"ssh does not start: {error}") from None
    last: collections.deque[str] = collections.deque(maxlen=12)

    def errors() -> None:
        assert process.stderr is not None
        for raw in process.stderr:
            line = raw.decode(errors="replace").rstrip()
            if line:
                last.append(line)
                log.info("%s: %s", address.host, line)

    listener = threading.Thread(target=errors, name="lagoon-remote-log", daemon=True)
    listener.start()

    def why() -> str:
        try:
            code = process.wait(2.0)
        except subprocess.TimeoutExpired:
            return ""
        listener.join(1.0)
        said = [line for line in last if not line.startswith("lagoonviz.")]
        text = "\n".join(said[-3:])
        if code in (126, 127):  # the shell there: not found
            return (
                f"LAGOON is not installed there ({text or 'command not found'}). On "
                f'{address.host}: uv tool install "lagoon-viz=={lagoonviz.__version__}"'
            )
        if code == 255:  # ssh's own
            return text or "ssh could not connect"
        return text or f"it ended ({code})"

    def stop() -> None:
        try:
            if process.stdin is not None:
                process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(2.0)
        except subprocess.TimeoutExpired:
            process.terminate()

    assert process.stdin is not None and process.stdout is not None
    return Connection(process.stdout, process.stdin, address.host, stop, why)


#: starts a server and returns the connection to it (tests: over a pipe)
start: Callable[[Address], Connection] = _over_ssh

_CONNECTIONS: dict[Address, Connection] = {}
_LOCKS: dict[Address, threading.Lock] = {}
_LOCK = threading.Lock()


def connect(address: Address) -> Connection:
    """The session's connection to a computer, made if there is none (or it broke)."""
    computer = address.computer
    with _LOCK:
        making = _LOCKS.setdefault(computer, threading.Lock())
    with making:  # (one sign-in, however many ask)
        found = _CONNECTIONS.get(computer)
        if found is None or not found.alive:
            found = _CONNECTIONS[computer] = start(computer)
        return found


def close_all() -> None:
    """The session ends: so do the servers."""
    with _LOCK:
        found = list(_CONNECTIONS.values())
        _CONNECTIONS.clear()
    for connection in found:
        connection.close()


atexit.register(close_all)
