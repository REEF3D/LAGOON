# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Results that stay on another computer (an HPC cluster), shown here.

A case there is opened by its address, as a local one by its folder::

    ssh://user@host/cluster/work/flume       the folder /cluster/work/flume
    ssh://host/~/runs/flume                  a folder in the home folder there

LAGOON starts ``lagoon serve --stdio`` on that computer through the user's own SSH and
talks to it over that connection's stdin and stdout: no port, no tunnel, and nothing
runs there once the session ends. The server (:mod:`~lagoonviz.core.remote.server`)
reads the frames next to the data and sends the surfaces the views draw; the case
here (:mod:`~lagoonviz.core.remote.case`) looks like any other, its datasets asking
the server (:mod:`~lagoonviz.core.remote.client`) instead of reading files.

The small input files of the case (ctrl.txt, control.txt, the run log, ...) are copied
into a folder of the session (:mod:`~lagoonviz.core.remote.mirror`), so what reads them
does so as for a local case. Nothing is written on the other computer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

#: ``ssh:/`` with one slash too: what a Path makes of an address
_ADDRESS = re.compile(
    r"^ssh:/{1,2}"
    r"(?:(?P<user>[A-Za-z0-9_.][A-Za-z0-9_.+-]*)@)?"
    r"(?P<host>[A-Za-z0-9][A-Za-z0-9_.-]*)"
    r"(?::(?P<port>[0-9]{1,5}))?"
    r"(?P<path>/.*)?$"
)
#: as scp and rsync write it: [user@]host:folder
_SCP = re.compile(
    r"^(?:(?P<user>[A-Za-z0-9_.][A-Za-z0-9_.+-]*)@)?"
    r"(?P<host>[A-Za-z0-9][A-Za-z0-9_.-]+):(?P<path>[^:]*)$"
)


class RemoteError(OSError):
    """The other computer cannot be reached, or its LAGOON does not answer."""


@dataclass(frozen=True)
class Address:
    """A folder on another computer."""

    host: str
    path: str
    user: str = ""
    port: int | None = None

    @property
    def computer(self) -> Address:
        """The computer alone (one connection serves all its cases)."""
        return replace(self, path="/")

    @property
    def target(self) -> str:
        """What ssh is told to connect to."""
        return f"{self.user}@{self.host}" if self.user else self.host

    @property
    def folder(self) -> str:
        """The folder as the other computer knows it: ``/~/runs`` is ``~/runs``,
        ``/~ida/runs`` is ``~ida/runs``."""
        return self.path[1:] if self.path.startswith("/~") else self.path

    @property
    def name(self) -> str:
        return self.path.rstrip("/").rpartition("/")[2] or self.host

    def __str__(self) -> str:
        port = f":{self.port}" if self.port else ""
        return f"ssh://{self.target}{port}{self.path}"


def is_remote(path: object) -> bool:
    """Whether a case's path is an address on another computer."""
    return str(path).startswith("ssh:/")


def parse(text: object) -> Address:
    """The address ``ssh://[user@]host[:port]/folder``; also ``[user@]host:folder``,
    as scp and rsync write it (a folder without ``/`` in front: in the home folder)."""
    text = str(text).strip()
    found = _ADDRESS.match(text)
    if found is not None:
        path = found["path"] or ""
    else:
        found = _SCP.match(text)
        if found is None or text.startswith("ssh:"):
            raise ValueError(
                f"{text!r} is no address of a case on another computer: "
                "ssh://user@host/folder/of/the/case"
            )
        path = found["path"] or "~"
        path = path if path.startswith("/") else ("/" + path if path[0] == "~" else "/~/" + path)
    path = "/" + path.strip("/") if path.strip("/") else ""
    if not path:
        raise ValueError(f"{text!r} names no folder: ssh://user@host/folder/of/the/case")
    if any(ord(c) < 32 for c in path):
        raise ValueError(f"{text!r}: not a folder's name")
    groups = found.groupdict()
    port = int(groups["port"]) if groups.get("port") else None
    if port is not None and not 0 < port < 65536:
        raise ValueError(f"{text!r}: {port} is no port")
    return Address(found["host"], path, found["user"] or "", port)


def case_key(path: object) -> str:
    """The name an open case goes by: its folder resolved, or its address."""
    if is_remote(path):
        return str(parse(path))
    return str(Path(str(path)).expanduser().resolve())


def refuse_to_write(path: object) -> None:
    """Raise if ``path`` lies in the copy of a remote case's input files: what is
    written there would never reach the case."""
    from lagoonviz.core.remote.mirror import address_of

    where = address_of(path)
    if where is not None:
        raise PermissionError(
            f"this case is on {where.host}: LAGOON shows it but does not change it. "
            f"Edit {Path(str(path)).name} there, or copy the case to this computer"
        )
