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

What goes wrong on the way is expected here:

* **Nobody waits for ever.** Signing in and starting have :data:`START_SECONDS`. After
  that both sides say something every :data:`PING_SECONDS`; when nothing came for
  :data:`SILENT_SECONDS` (or :data:`AWAKE_SECONDS` after this computer slept) the
  connection is given up, whatever ssh still hopes for.
* **A lost connection is made again** by the next one who asks
  (:class:`~lagoonviz.core.remote.case._Link`), with growing pauses while the computer
  does not answer, and not at all when it keeps breaking (:func:`connect`).
* **The window's thread does not wait** (:func:`window_is_here`): it gets an answer
  within :data:`WINDOW_SECONDS` or an error, and the answer when it asks again.
"""

from __future__ import annotations

import atexit
import collections
import logging
import os
import re
import shlex
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import lagoonviz
from lagoonviz.core.remote import Address, RemoteError, askpass, protocol

log = logging.getLogger(__name__)

#: seconds for ssh to reach the computer
CONNECT_SECONDS = 20
#: seconds until LAGOON there has said hello, the user's typing of a password not
#: counted (a first start from a cluster's disks reads thousands of small files)
START_SECONDS = 180.0
#: seconds between two signs of life, and without any until the connection is given up
PING_SECONDS = 15.0
SILENT_SECONDS = 60.0
#: ... after this computer slept: what was open then has mostly gone
AWAKE_SECONDS = 10.0
#: seconds for one answer (a hung disk there: the others go on)
ANSWER_SECONDS = 900.0
#: seconds the window's thread waits for one
WINDOW_SECONDS = 2.0
#: seconds until a computer that did not answer is tried again by itself: twice as long
#: each time, up to the second
RETRY_SECONDS = (5.0, 120.0)
#: a connection made again so many times within so many seconds is left broken
BREAKS, BREAKS_SECONDS = 4, 300.0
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


#: the thread that draws the window, if there is one
_WINDOW: int | None = None
#: told what the user should know: a connection lost, made again (any thread)
tell: Callable[[str], None] | None = None
#: told the address of a case the window asked for that is open now (any thread)
opened: Callable[[str], None] | None = None
#: told when something the window's thread did not wait for has come (any thread)
arrived: Callable[[], None] | None = None


def window_is_here(yes: bool = True) -> None:
    """The calling thread draws a window: it must not wait for another computer."""
    global _WINDOW
    _WINDOW = threading.get_ident() if yes else None


def in_window() -> bool:
    return _WINDOW is not None and threading.get_ident() == _WINDOW


def say(text: str) -> None:
    log.info("%s", text)
    if tell is not None:
        tell(text)


def came() -> None:
    if arrived is not None:
        arrived()


class _Heard:
    """The stream from there; when anything last came is noted. Reads give what there
    is, not only whole messages: a large frame on a slow line is a sign of life."""

    def __init__(self, stream: BinaryIO):
        self._stream = stream
        self._readinto = getattr(stream, "readinto1", None) or stream.readinto  # type: ignore[attr-defined]
        self.last = time.monotonic()

    def read(self, count: int) -> bytes:
        found = self._stream.read(count)
        self.last = time.monotonic()
        return found

    def readinto(self, view: memoryview) -> int:
        count = self._readinto(view)
        self.last = time.monotonic()
        return count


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
        self._reader, self._writer = _Heard(reader), writer
        self._stop, self._why = stop, why
        self._waiting: dict[int, Future] = {}
        #: what the window's thread asked for and did not wait for
        self._later: dict[str, Future] = {}
        self._number = 0
        self._lock = threading.Lock()
        self._writing = threading.Lock()
        self._ended: str | None = None
        self._over = threading.Event()
        #: it broke (not: it was closed), so it may be made again
        self.lost = False
        #: bytes that came and went, and requests answered
        self.received = self.sent = self.answers = 0
        self.server: dict = {}
        try:
            chatter = protocol.skip_to_greeting(self._reader)
        except (OSError, ValueError) as error:
            said = self._explain(str(error))
            self.close()
            raise RemoteError(said) from None
        if chatter.strip():
            log.info("%s says: %s", name, chatter.decode(errors="replace").strip())
        threading.Thread(target=self._listen, name="lagoon-remote", daemon=True).start()
        self._greet()
        threading.Thread(target=self._pulse, name="lagoon-remote-pulse", daemon=True).start()

    def _greet(self) -> None:
        mine = {"version": lagoonviz.__version__, "protocol": protocol.PROTOCOL}
        try:
            self.server = theirs = self.call("hello", timeout=START_SECONDS, **mine)
        except RemoteError:
            self.close()
            raise
        if any(theirs.get(k) != v for k, v in mine.items()):
            self.close()
            there = theirs.get("version", "?")
            raise RemoteError(
                f"{self.name} has LAGOON {there}, this computer {mine['version']}"
                + (", but of another day" if there == mine["version"] else "")
                + f": both must be the same.\n{how_to_install(self.name)}"
            )
        log.info("connected to LAGOON %s on %s", theirs["version"], theirs.get("host", self.name))

    # ------------------------------------------------------------- asking
    @property
    def alive(self) -> bool:
        return self._ended is None

    @property
    def ended(self) -> str:
        """Why it ended."""
        return self._ended or ""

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
        if in_window():
            return self._call_from_window(what, timeout, arguments)
        future = self.request(what, **arguments)
        limit = ANSWER_SECONDS if timeout is None else timeout
        try:
            return future.result(limit)
        except FutureTimeout:
            self.cancel(future)
            raise RemoteError(f"{self.name} did not answer within {limit:g} s") from None

    def _call_from_window(self, what: str, timeout: float | None, arguments: dict) -> Any:
        """The answer if it comes at once. If not, an error now, and the answer when
        the same is asked for again (``arrived`` says when that is worth it)."""
        key = f"{what} {arguments!r}"
        with self._lock:
            future = self._later.get(key)
        if future is None:
            future = self.request(what, **arguments)
            try:
                return future.result(min(WINDOW_SECONDS, timeout or WINDOW_SECONDS))
            except FutureTimeout:
                with self._lock:
                    while len(self._later) >= 64:
                        self._later.pop(next(iter(self._later)))
                    self._later[key] = future
                future.add_done_callback(lambda _f: came())
        if not future.done():
            raise RemoteError(f"{self.name} has not answered yet")
        with self._lock:
            self._later.pop(key, None)
        return future.result()

    def cancel(self, future: Future) -> None:
        """The answer is not needed any more: not worked on there if not begun."""
        number = getattr(future, "number", 0)
        with self._lock:
            if self._waiting.pop(number, None) is None or self._ended is not None:
                return
        self._send_if_free({"do": "cancel", "of": number})

    def _send_if_free(self, message: dict) -> None:
        """Say something short, unless the line is stuck."""
        if not self._writing.acquire(timeout=1.0):
            return
        try:
            protocol.write(self._writer, protocol.encode(message))
        except (OSError, ValueError):
            pass  # (the listener sees it too)
        finally:
            self._writing.release()

    # ------------------------------------------------------------- listening
    def _listen(self) -> None:
        why = ""
        known: dict[int, Any] = {}  # arrays kept of the frames before
        try:
            while (came_in := protocol.read(self._reader, known)) is not None:
                answer, count = came_in
                for number in answer.get("forget", ()):
                    known.pop(number, None)
                number = int(answer.get("id", 0))
                if not number:
                    continue  # (a sign of life)
                with self._lock:
                    future = self._waiting.pop(number, None)
                    self.received += count
                    self.answers += 1
                if future is None:
                    continue
                if "error" in answer:
                    future.set_exception(_error(answer["error"], self.name))
                else:
                    future.set_result(answer.get("ok"))
        except Exception as error:  # noqa: BLE001 (nobody may wait for ever)
            why = str(error) or type(error).__name__
        self._end(why)

    def _pulse(self) -> None:
        """Say something now and then; notice when nothing comes back any more."""
        wall, tick = time.time(), min(5.0, PING_SECONDS / 3)
        pinged, limit, since = time.monotonic(), SILENT_SECONDS, 0.0
        while not self._over.wait(tick):
            now, slept = time.monotonic(), time.time() - wall > tick + 20.0
            wall = time.time()
            if slept:
                limit, since = AWAKE_SECONDS, now
            elif limit == AWAKE_SECONDS and self._reader.last > since:
                limit = SILENT_SECONDS  # still there
            if slept or now - pinged >= PING_SECONDS:
                self._send_if_free({"do": "ping"})
                pinged = now
            if now - max(self._reader.last, since) > limit:
                self.give_up(f"nothing heard from there for {now - self._reader.last:.0f} s")
                return

    def give_up(self, why: str) -> None:
        """It is as good as broken."""
        self._end(why, sure=True)
        if self._stop is not None:
            self._stop()

    def _end(self, why: str, sure: bool = False) -> None:
        lost = False
        with self._lock:
            if self._ended is not None:
                said = self._ended
            else:
                said = None
        if said is None:
            said = f"no connection to LAGOON on {self.name}: {why}" if sure else self._explain(why)
        with self._lock:
            if self._ended is None:
                self._ended, self.lost = said, True
                log.warning("%s", said)
                lost = True
            waiting = list(self._waiting.values())
            self._waiting.clear()
            self._later.clear()
        if lost:
            say(
                f"The connection to {self.name} was lost; "
                "LAGOON connects again when it needs something new from there"
            )
        self._over.set()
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
            self.lost = False
        if open_still:
            self._send_if_free({"do": "bye"})
        self._end("closed")
        if self._stop is not None:
            self._stop()


def how_to_install(name: str) -> str:
    """The commands that put this LAGOON on another computer."""
    branch = _branch()
    source = "git+https://github.com/REEF3D/LAGOON" + (f"@{branch}" if branch else "")
    return (
        f"On {name}:\nuv venv --allow-existing ~/lagoon\n"
        "uv pip install --python ~/lagoon numpy scipy "
        f'"lagoon-format @ {source}#subdirectory=lagoon-format"\n'
        f'uv pip install --python ~/lagoon --no-deps "lagoon-viz @ {source}"\n'
        "mkdir -p ~/.local/bin && ln -sf ~/lagoon/bin/lagoon ~/.local/bin/lagoon"
    )


def _branch() -> str:
    """The branch this LAGOON runs from, when it runs from its repository and the
    branch is on GitHub too."""
    try:
        git = Path(lagoonviz.__file__).resolve().parents[2] / ".git"
        head = (git / "HEAD").read_text().strip()
        name = head.removeprefix("ref: refs/heads/")
        there = f"refs/remotes/origin/{name}"
        packed = git / "packed-refs"
        if name != head and (
            (git / there).is_file() or (packed.is_file() and f" {there}\n" in packed.read_text())
        ):
            return name
    except (OSError, IndexError):
        pass
    return ""


def _error(problem: dict, name: str) -> Exception:
    kind, message = str(problem.get("type", "")), str(problem.get("message", ""))
    known = _ERRORS.get(kind)
    if known is not None:
        return known(message)
    return RemoteError(f"{name}: {kind}: {message}" if message else f"{name}: {kind}")


# ------------------------------------------------------------------ over ssh
def ssh_command(address: Address, alone: bool = False) -> list[str]:
    """What starts the server on another computer. ``alone``: nobody is there to type
    a password."""
    program = shlex.split(os.environ.get("LAGOON_SSH", "")) or ["ssh"]
    lagoon = os.environ.get("LAGOON_REMOTE_COMMAND", "").strip() or "exec lagoon"
    # (~/.local/bin, where uv and pip put programs, is not on every PATH; sh, whatever
    # the user's own shell is there; the linear algebra library starts a thread for
    # every core of the computer when NumPy is loaded, which a login node may refuse)
    script = (
        'PATH="$HOME/.local/bin:$PATH"; export PATH; '
        'OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"; export OPENBLAS_NUM_THREADS; '
        f"{lagoon} serve --stdio"
    )
    options = [
        "-T",
        "-o",
        f"ConnectTimeout={CONNECT_SECONDS}",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=4",
    ]
    if alone:
        options += ["-o", "BatchMode=yes"]
    if address.port:
        options += ["-p", str(address.port)]
    return [*program, *options, address.target, f"exec sh -c {shlex.quote(script)}"]


#: what a server says on the way that is not why it ended: its log, and what Python's
#: helper process says about the memory shared with the cutting processes of a killed one,
#: and a shell's bare "Killed"
_NOT_WHY = re.compile(r"^lagoonviz\.|resource_tracker|^\s*warnings\.warn\(|\bKilled\b")


class _Ssh:
    """The ssh a connection runs through: started, watched and ended."""

    def __init__(self, address: Address, alone: bool):
        self.host = address.host
        self._last: collections.deque[str] = collections.deque(maxlen=12)
        self._stopped = ""  # why it was ended from here
        self.met = threading.Event()
        self.desk = None if alone else askpass.desk(address.target)
        hidden = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        try:
            self.process = subprocess.Popen(
                ssh_command(address, alone),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=None if self.desk is None else {**os.environ, **self.desk.environment()},
                # (Ctrl+C in LAGOON's terminal is LAGOON's; a terminal is needed when
                # the password is asked for there)
                start_new_session=self.desk is not None and os.name != "nt",
                **hidden,
            )
        except OSError as error:
            if self.desk is not None:
                self.desk.close()
            raise RemoteError(f"ssh does not start: {error}") from None
        self._listener = threading.Thread(
            target=self._errors, name="lagoon-remote-log", daemon=True
        )
        self._listener.start()
        threading.Thread(target=self._until_met, name="lagoon-remote-start", daemon=True).start()

    def _errors(self) -> None:
        assert self.process.stderr is not None
        for raw in self.process.stderr:
            line = raw.decode(errors="replace").rstrip()
            if line:
                self._last.append(line)
                log.info("%s: %s", self.host, line)

    def _until_met(self) -> None:
        """Give up when LAGOON there does not say hello in time."""
        waited = 0.0
        while not self.met.wait(0.25):
            if self.process.poll() is not None:
                return
            if self.desk is None or not self.desk.asking:
                waited += 0.25
            if waited > START_SECONDS:
                self.end(f"LAGOON did not start there within {START_SECONDS:.0f} s")
                return

    def why(self) -> str:
        """Why it ended, for the user."""
        try:
            code = self.process.wait(2.0)
        except subprocess.TimeoutExpired:
            return self._stopped
        self._listener.join(1.0)
        said = [line for line in self._last if not _NOT_WHY.search(line)]
        text = "\n".join(said[-3:])
        if self._stopped:
            return self._stopped + (f" ({text})" if text else "")
        if code in (126, 127):  # the shell there: not found
            return (
                f"LAGOON is not installed there ({text or 'command not found'}).\n"
                + how_to_install(self.host)
            )
        if self.met.is_set():  # it was there, then not
            # (by a signal: 128 + its number from a shell, 255 without a word from ssh)
            if code in (137, 9, -9) or (code == 255 and not text):
                return (
                    "LAGOON there was stopped, or the line broke. A login node stops "
                    "programs that take too much memory: a coarser view or a smaller "
                    "output needs less"
                )
            return text or f"LAGOON there ended ({code})"
        if code == 255:  # ssh's own
            return text or "ssh could not connect"
        return text or f"it ended ({code})"

    def end(self, why: str = "") -> None:
        self._stopped = self._stopped or why
        if not why:  # (told goodbye, the server ends by itself)
            try:
                self.process.wait(2.0)
            except subprocess.TimeoutExpired:
                pass
        for stop in (self.process.terminate, self.process.kill):
            if self.process.poll() is not None:
                break
            try:
                stop()
                self.process.wait(1.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        try:  # (only now: what is still to be written could hold this up)
            if self.process.stdin is not None:
                self.process.stdin.close()
        except (OSError, ValueError):
            pass
        if self.desk is not None:
            self.desk.close()


def _over_ssh(address: Address, alone: bool = False) -> Connection:
    log.info("starting LAGOON on %s", address.target)
    ssh = _Ssh(address, alone)
    with _LOCK:
        _STARTING[address] = ssh
        closed = _CLOSED
    if closed:
        ssh.end("LAGOON is closing")
    process = ssh.process
    assert process.stdin is not None and process.stdout is not None
    try:
        made = Connection(process.stdout, process.stdin, address.host, ssh.end, ssh.why)
        ssh.met.set()
        return made
    finally:
        with _LOCK:
            _STARTING.pop(address, None)
        if ssh.desk is not None:
            ssh.desk.close()


#: starts a server and returns the connection to it (tests: over a pipe)
start: Callable[..., Connection] = _over_ssh

_CONNECTIONS: dict[Address, Connection] = {}
_STARTING: dict[Address, _Ssh] = {}
_LOCKS: dict[Address, threading.Lock] = {}
_LOCK = threading.Lock()
#: the session ended: nothing is started any more
_CLOSED = False


@dataclass
class _Trouble:
    """A computer that did not answer when it was tried again."""

    why: str = ""
    until: float = 0.0
    wait: float = 0.0
    made: list[float] = field(default_factory=list)  # when it was made again


_TROUBLE: dict[Address, _Trouble] = {}


def connect(address: Address, again: bool = False) -> Connection:
    """The session's connection to a computer, made if there is none (or it broke).

    ``again``: a lost one, made by itself. Then nobody is asked for a password, a
    computer that did not answer is left alone for a while, and so is one whose
    connection keeps breaking, until the user opens or reloads a case there."""
    computer = address.computer
    with _LOCK:
        making = _LOCKS.setdefault(computer, threading.Lock())
    with making:  # (one sign-in, however many ask)
        found = _CONNECTIONS.get(computer)
        if found is not None and found.alive:
            return found
        now = time.monotonic()
        if not again:
            _TROUBLE.pop(computer, None)
        trouble = _TROUBLE.setdefault(computer, _Trouble())
        if again:
            if now < trouble.until:
                raise RemoteError(trouble.why)
            trouble.made = [t for t in trouble.made if now - t < BREAKS_SECONDS]
            if len(trouble.made) >= BREAKS:
                raise RemoteError(
                    f"the connection to {address.host} keeps breaking; "
                    "Reload case tries it again" + (f" ({trouble.why})" if trouble.why else "")
                )
        try:
            made = start(computer, alone=True) if again else start(computer)
        except RemoteError as error:
            first, longest = RETRY_SECONDS
            trouble.wait = min(max(2 * trouble.wait, first), longest)
            trouble.until = time.monotonic() + trouble.wait
            trouble.why = str(error)
            if again and "ermission denied" in trouble.why:
                trouble.why += "\nReload case signs in again"
            raise RemoteError(trouble.why) from None
        trouble.why, trouble.wait, trouble.until = "", 0.0, 0.0
        if again:
            trouble.made.append(now)
            say(f"Connected to {address.host} again")
        _CONNECTIONS[computer] = made
        return made


def stop_connecting(address: Address) -> None:
    """The user does not want to wait for it any more."""
    with _LOCK:
        found = _STARTING.get(address.computer)
    if found is not None:
        found.end("stopped")


def close_all(for_good: bool = False) -> None:
    """The session ends: so do the servers. ``for_good``: LAGOON itself ends."""
    global _CLOSED
    with _LOCK:
        _CLOSED = _CLOSED or for_good
        found, begun = list(_CONNECTIONS.values()), list(_STARTING.values())
        _CONNECTIONS.clear()
        _TROUBLE.clear()
    for ssh in begun:
        ssh.end("LAGOON is closing")
    for connection in found:
        connection.close()


# before the threads that read frames are waited for (atexit comes after that): one that
# waits for an answer would keep LAGOON from ending
getattr(threading, "_register_atexit", atexit.register)(close_all, True)
