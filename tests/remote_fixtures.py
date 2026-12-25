# Architect: Hans Bihs
"""A LAGOON server for tests: in a thread of the test's process, over a pair of pipes
(no SSH), or as the program ``lagoon serve --stdio`` a fake ssh starts."""

import os
import stat
import sys
import threading
from pathlib import Path

import numpy as np

from lagoonviz.core.remote import client
from lagoonviz.core.remote.server import Server


def over_pipes(address, alone: bool = False, workers: int = 4):
    """As ``client.start``: a server in this process at the other end of two pipes."""
    here_out, there_in = os.pipe()
    there_out, here_in = os.pipe()
    server = Server(os.fdopen(there_out, "rb"), os.fdopen(there_in, "wb"), workers)

    def run() -> None:
        try:
            server.run()
        except OSError:
            pass
        server.writer.close()  # (as a process that ends)

    threading.Thread(target=run, daemon=True).start()
    reader, writer = os.fdopen(here_out, "rb"), os.fdopen(here_in, "wb")
    made = client.Connection(reader, writer, address.host)
    made.its_server = server  # for the tests to look at
    return made


def fake_ssh(folder: Path, body: str) -> Path:
    """A program that stands for ssh: ``$command`` is what it is told to run there."""
    path = folder / "fake-ssh"
    path.write_text(
        "#!/bin/sh\n"
        f'echo "$@" >> "{folder}/asked.txt"\n'
        'for command in "$@"; do :; done\n'  # the last argument
        f"{body}\n"
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


#: LAGOON as this test runs it, for LAGOON_REMOTE_COMMAND
THIS_LAGOON = f'"{sys.executable}" -m lagoonviz'


def files_of(folder: Path) -> dict:
    """Every file below a folder, its size and time: to see that nothing was written."""
    return {
        p.relative_to(folder).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(folder.rglob("*"))
    }


def same_mesh(a, b) -> None:
    """Two surfaces are the same, to the bit."""
    assert (a is None) == (b is None)
    if a is None:
        return
    for name in ("points", "triangles", "normals", "segments", "outlines"):
        one, two = getattr(a, name), getattr(b, name)
        assert (one is None) == (two is None), name
        if one is not None:
            assert one.dtype == two.dtype, name
            np.testing.assert_array_equal(one, two, err_msg=name)
    # (their order is that of a set where a process of its own cut them)
    assert set(a.point_data) == set(b.point_data)
    for name, values in a.point_data.items():
        other = b.point_data[name]
        assert np.asarray(values).dtype == np.asarray(other).dtype, name
        np.testing.assert_array_equal(values, other, err_msg=name)
