# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What ssh asks the user while it signs in: a password, a code, the passphrase of a
key, whether to trust a computer seen for the first time.

Started from the Dock LAGOON has no terminal ssh could ask in. ssh then runs a program
(``SSH_ASKPASS``) with its question and reads the answer from it. That program is this
file run as a script: it hands the question to the LAGOON that started ssh, over a
socket in a folder only the user can enter, and prints what the user typed there. LAGOON
passes the answer on: it is not kept, logged or written anywhere.
"""

from __future__ import annotations

import logging
import os
import socket
import sys

if __name__ != "__main__":
    import secrets
    import shlex
    import shutil
    import tempfile
    import threading
    from collections.abc import Callable
    from pathlib import Path

log = logging.getLogger(__name__)

_SOCKET, _TOKEN = "LAGOON_ASKPASS_SOCKET", "LAGOON_ASKPASS_TOKEN"
_END = b"\0"


def main() -> int:
    """As ssh's program: the question in, the answer out."""
    question = sys.argv[1] if len(sys.argv) > 1 else ""
    line = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    line.connect(os.environ[_SOCKET])
    said = [os.environ[_TOKEN], os.environ.get("SSH_ASKPASS_PROMPT", ""), question]
    line.sendall(_END.join(s.encode(errors="replace").replace(_END, b" ") for s in said))
    line.shutdown(socket.SHUT_WR)
    answer = _all(line)
    if not answer.startswith(b"+"):
        return 1  # the user does not want to
    sys.stdout.buffer.write(answer[1:] + b"\n")
    return 0


def _all(line: socket.socket) -> bytes:
    found = b""
    while part := line.recv(4096):
        found += part
        if len(found) > 1 << 16:
            break
    return found


if __name__ != "__main__":
    #: asks the user: (computer, question, kind) -> the answer, or None. ``kind`` is
    #: ssh's: "confirm" (yes or no), "none" (only to be told), "" (type something).
    #: None: nobody to ask here; ssh asks in the terminal, if there is one
    ask: Callable[[str, str, str], str | None] | None = None


#: said with a question that is asked again
REFUSED = "That was not accepted. Please try again."


def desk(computer: str) -> Desk | None:
    """Where the questions of one ssh arrive; None when nobody here answers them."""
    if ask is None or not hasattr(socket, "AF_UNIX"):
        return None
    try:
        return Desk(computer)
    except OSError as error:
        log.info("ssh asks in the terminal: %s", error)
        return None


class Desk:
    """Listens for the questions of one ssh, and has them answered."""

    def __init__(self, computer: str):
        self.computer = computer
        #: the user is being asked: the time this takes is the user's
        self.asking = False
        self._closed = False
        self._asked: set[str] = set()
        self._token = secrets.token_hex(16)
        # (a socket's path may have some hundred characters: not $TMPDIR on macOS)
        base = "/tmp" if os.path.isdir("/tmp") else None
        self._folder = Path(tempfile.mkdtemp(prefix="lagoon-", dir=base))  # 0700
        try:
            self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._socket.bind(str(self._folder / "ask"))
            self._socket.listen(4)
            self._socket.settimeout(0.5)  # (closing it does not wake accept everywhere)
            program = self._folder / "askpass"
            program.write_text(
                f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -I -S "
                f'{shlex.quote(os.path.abspath(__file__))} "$1"\n'
            )
            program.chmod(0o700)
        except OSError:
            shutil.rmtree(self._folder, ignore_errors=True)
            raise
        threading.Thread(target=self._listen, name="lagoon-askpass", daemon=True).start()

    def environment(self) -> dict[str, str]:
        return {
            "SSH_ASKPASS": str(self._folder / "askpass"),
            "SSH_ASKPASS_REQUIRE": "force",
            "DISPLAY": os.environ.get("DISPLAY") or ":0",  # (older ones ask for it)
            _SOCKET: str(self._folder / "ask"),
            _TOKEN: self._token,
        }

    def _listen(self) -> None:
        while not self._closed:
            try:
                line, _who = self._socket.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with line:
                try:
                    line.settimeout(10.0)
                    token, kind, question = _all(line).decode(errors="replace").split("\0", 2)
                    if not secrets.compare_digest(token.encode(), self._token.encode()):
                        continue
                    line.settimeout(None)
                    # (ssh asks the same again when the answer was wrong, and says so only
                    # where nobody sees it)
                    known = question in self._asked and kind != "none"
                    self._asked.add(question)
                    log.info("%s asks%s: %s", self.computer, " again" * known, question.strip())
                    if known:
                        question = f"{REFUSED}\n\n{question}"
                    self.asking = True
                    try:
                        answer = ask(self.computer, question, kind) if ask is not None else None
                    finally:
                        self.asking = False
                    line.sendall(b"-" if answer is None else b"+" + answer.encode())
                except (OSError, ValueError):
                    continue
        self._socket.close()

    def close(self) -> None:
        self._closed = True
        shutil.rmtree(self._folder, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
