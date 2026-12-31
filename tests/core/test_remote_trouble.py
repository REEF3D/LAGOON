# Architect: Hans Bihs
"""A case on another computer when things go wrong: nobody waits for ever, a lost
connection is made again, the window is not held up, nothing is left behind."""

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from reef3d_fixtures import make_run
from remote_fixtures import THIS_LAGOON, fake_ssh, over_pipes, same_mesh

from lagoonviz.core import Session
from lagoonviz.core.remote import (
    RemoteError,
    askpass,
    case,
    client,
    mirror,
    parse,
    protocol,
    server,
)

unix = pytest.mark.skipif(os.name == "nt", reason="a shell script stands for ssh")


@pytest.fixture(autouse=True)
def alone():
    client.close_all()
    client.window_is_here(False)
    yield
    client.window_is_here(False)
    client.tell = client.arrived = client.opened = askpass.ask = None
    client.close_all()


@pytest.fixture
def cluster(monkeypatch):
    monkeypatch.setattr(client, "start", over_pipes)


@pytest.fixture
def program(monkeypatch, tmp_path):
    """``lagoon serve`` as a process of its own, started by a script in place of ssh."""
    ssh = fake_ssh(tmp_path, 'exec sh -c "$command"')
    monkeypatch.setenv("LAGOON_SSH", str(ssh))
    monkeypatch.setenv("LAGOON_REMOTE_COMMAND", f"cd {Path.cwd()} && exec {THIS_LAGOON}")
    return ssh


@pytest.fixture
def run(tmp_path):
    return make_run(tmp_path / "flume", frames=4, print_interval=0.5, series=True, profiles=True)


def at(session, time_):
    session.set_time(time_)
    return session.data.load("free_surface-1")


def here(folder):
    session = Session()
    session.open_case(folder)
    return session


def link_of(session):
    return session.data.case("case-1").link


def gone(pid, seconds=8.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            if Path(f"/proc/{pid}/stat").exists():
                if Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] == "Z":
                    return True
            os.kill(pid, 0)
        except OSError:
            return True
        time.sleep(0.05)
    return False


# ------------------------------------------------------------------ nobody waits for ever
@unix
def test_it_says_nothing(tmp_path, run, monkeypatch):
    """A shell that hangs before LAGOON starts (a module that does not load)."""
    monkeypatch.setenv("LAGOON_SSH", str(fake_ssh(tmp_path, "echo $$ > pid.txt; exec sleep 60")))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(client, "START_SECONDS", 0.6)
    start = time.monotonic()
    with pytest.raises(RemoteError, match="did not start there within"):
        Session().open_case(f"ssh://idun{run}")
    assert time.monotonic() - start < 6
    assert gone(int((tmp_path / "pid.txt").read_text()))


@unix
def test_not_waited_for_any_more(tmp_path, run, monkeypatch):
    """Cancel while it connects."""
    monkeypatch.setenv("LAGOON_SSH", str(fake_ssh(tmp_path, "exec sleep 60")))
    end = time.monotonic() + 0.5

    def check():
        if time.monotonic() > end:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        case.prepare(f"ssh://idun{run}", check)
    assert time.monotonic() - end < 4
    while client._STARTING and time.monotonic() - end < 5:
        time.sleep(0.01)
    assert not client._STARTING


@unix
def test_the_server_stands_still(program, run, monkeypatch):
    """No sign of life: given up, and the frame comes over a new connection."""
    monkeypatch.setattr(client, "PING_SECONDS", 0.2)
    monkeypatch.setattr(client, "SILENT_SECONDS", 1.0)
    session = Session()
    session.open_case(f"ssh://idun{run}")
    pid = link_of(session).connection.server["pid"]
    time.sleep(1.5)  # nobody asks: still there
    assert link_of(session).connection.alive
    os.kill(pid, signal.SIGSTOP)
    try:
        start = time.monotonic()
        same_mesh(at(session, 1.0), at(here(run), 1.0))
        assert time.monotonic() - start < 15
        assert link_of(session).connection.server["pid"] != pid
    finally:
        os.kill(pid, signal.SIGKILL)


@unix
def test_after_this_computer_slept(program, run, monkeypatch):
    session = Session()
    session.open_case(f"ssh://idun{run}")
    connection = link_of(session).connection
    monkeypatch.setattr(client, "AWAKE_SECONDS", 0.5)
    os.kill(connection.server["pid"], signal.SIGSTOP)
    real = time.time
    monkeypatch.setattr(client.time, "time", lambda: real() + 3600)
    end = time.monotonic() + 14
    while connection.alive and time.monotonic() < end:
        time.sleep(0.05)
    assert connection.lost and "nothing heard" in connection.ended
    os.kill(connection.server["pid"], signal.SIGKILL)


# ------------------------------------------------------------------ made again
@unix
def test_the_server_is_killed(program, run):
    told = []
    client.tell = told.append
    session = Session()
    session.open_case(f"ssh://idun{run}")
    session.data.load("free_surface-1")
    local = here(run)
    for time_ in (0.5, 1.0):
        os.kill(link_of(session).connection.server["pid"], signal.SIGKILL)
        same_mesh(at(session, time_), at(local, time_))
    assert [t.split(";")[0] for t in told] == [
        "The connection to idun was lost",
        "Connected to idun again",
    ] * 2


def cut(connection) -> None:
    """The line breaks."""
    connection.its_server.writer.close()
    end = time.monotonic() + 5
    while connection.alive and time.monotonic() < end:
        time.sleep(0.01)
    assert connection.lost


def test_made_again_for_many_at_once(cluster, run, monkeypatch):
    session, made = Session(), []

    def counted(address, alone=False):
        made.append(alone)
        return over_pipes(address)

    session.open_case(f"ssh://idun{run}")
    monkeypatch.setattr(client, "start", counted)
    cut(link_of(session).connection)
    data = session.data.case("case-1").datasets
    found, errors = [], []

    def read(key, index):
        try:
            found.append(data[key].read(index))
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=read, args=(k, i)) for k in data for i in range(4)]
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    assert not errors and len(found) == len(threads)
    assert made == [True]  # once, and nobody asked for a password


def test_the_case_changed_meanwhile(cluster, run):
    session = Session()
    session.open_case(f"ssh://idun{run}")
    make_run(run, frames=6, print_interval=0.5, series=True, profiles=True)
    cut(link_of(session).connection)
    assert at(session, 1.0) is not None  # grown: the outputs known are where they were
    for file in sorted((run / "REEF3D_NHFLOW_VTP_FSF").glob("*"))[:3]:
        file.unlink()
    cut(link_of(session).connection)
    with pytest.raises(RemoteError, match="flume has changed on idun.*Reload case"):
        at(session, 1.5)
    session.reload()
    assert at(session, 1.5) is not None


def test_another_origin_there(cluster, run, monkeypatch):
    """What is taken off the coordinates there must be what was when it was opened."""
    session = Session()
    session.open_case(f"ssh://idun{run}")
    link_of(session).origin = [600000.0, 6640000.0]
    cut(link_of(session).connection)
    with pytest.raises(RemoteError, match="has changed on idun"):
        at(session, 1.0)


def test_a_computer_that_does_not_answer(cluster, run, monkeypatch):
    """Tried again after growing pauses, not by everyone who asks; Reload does at once."""
    session, tries = Session(), []
    session.open_case(f"ssh://idun{run}")
    shown = session.data.load("free_surface-1")

    def down(address, alone=False):
        tries.append(alone)
        raise RemoteError("ssh: connect to host idun: timed out")

    monkeypatch.setattr(client, "start", down)
    cut(link_of(session).connection)
    same_mesh(session.data.load("free_surface-1"), shown)  # what is here stays
    for _ in range(4):
        with pytest.raises(OSError, match="timed out"):
            at(session, 1.0)
    assert tries == [True]
    trouble = client._TROUBLE[parse("ssh://idun/x").computer]
    waits = []
    for _ in range(7):
        trouble.until = 0.0
        waits.append(trouble.wait)
        with pytest.raises(OSError, match="timed out"):
            at(session, 1.0)
    assert waits[:3] == [5.0, 10.0, 20.0] and trouble.wait == 120.0
    session.reload()  # asked for by the user: at once, but once, not at every redraw
    for _ in range(5):
        assert session.data.case("case-1") is None
    assert tries.count(False) == 1 and "timed out" in session.data.error("case-1")
    monkeypatch.setattr(client, "start", over_pipes)
    session.reload()
    same_mesh(at(session, 1.0), at(here(run), 1.0))


def test_a_connection_that_keeps_breaking(cluster, run):
    session = Session()
    session.open_case(f"ssh://idun{run}")
    data = session.data.case("case-1").datasets["nhflow_free_surface"]
    for _ in range(client.BREAKS):
        cut(link_of(session).connection)
        data.read(1)
    cut(link_of(session).connection)
    with pytest.raises(RemoteError, match="keeps breaking.*Reload case"):
        data.read(1)
    session.reload()
    assert at(session, 1.0) is not None


def test_closed_is_not_lost(cluster, run):
    session = Session()
    session.open_case(f"ssh://idun{run}")
    data = session.data.case("case-1").datasets["nhflow_free_surface"]
    client.close_all()
    with pytest.raises(RemoteError, match="closed"):
        data.read(1)
    assert not client._CONNECTIONS


# ------------------------------------------------------------------ the window's thread
def test_the_window_does_not_wait(cluster, run, monkeypatch):
    monkeypatch.setattr(client, "WINDOW_SECONDS", 0.2)
    session, go, came = Session(), threading.Event(), threading.Event()
    session.open_case(f"ssh://idun{run}")
    real = server.Server.do_series
    monkeypatch.setattr(
        server.Server, "do_series", lambda self, asked: (go.wait(10), real(self, asked))[1]
    )
    gauges = next(iter(session.data.case("case-1").series.values()))
    client.window_is_here()
    client.arrived = came.set
    start = time.monotonic()
    for _ in range(5):  # drawn five times: waited for once
        with pytest.raises(OSError, match="not answered yet"):
            gauges.read_own()
    assert time.monotonic() - start < 1.0
    assert at(session, 1.0) is not None  # the others go on
    go.set()
    assert came.wait(5)
    assert len(gauges.read_own().time)


def test_the_window_does_not_connect(cluster, run, monkeypatch):
    session, came, opened = Session(), threading.Event(), []
    session.open_case(f"ssh://idun{run}")
    slow = threading.Event()

    def slowly(address, alone=False):
        slow.wait(10)
        return over_pipes(address)

    monkeypatch.setattr(client, "start", slowly)
    cut(link_of(session).connection)
    client.window_is_here()
    client.arrived, client.opened = came.set, opened.append
    start = time.monotonic()
    with pytest.raises(OSError, match="Connecting again"):
        at(session, 1.0)
    with pytest.raises(OSError, match="connecting to saga"):
        Session().open_case(f"ssh://saga{run}")
    assert time.monotonic() - start < 1.0
    slow.set()
    assert came.wait(5)
    assert at(session, 1.0) is not None
    end = time.monotonic() + 5
    while not opened and time.monotonic() < end:
        time.sleep(0.01)
    assert opened == [f"ssh://saga{run}"]
    assert Session().open_case(opened[0]) == "case-1"  # at once


def test_read_ahead(cluster, run, monkeypatch):
    """What a window draws at once was asked for before it is opened."""
    address = case.prepare(f"ssh://idun{run}")
    session = Session()
    client.window_is_here()
    session.open_case(address)
    there = session.data.case("case-1")
    asked = []
    monkeypatch.setattr(there.link, "ask", lambda what, **_m: asked.append(what) or there.heard)
    assert all(len(s.read_own().time) for s in there.series.values())
    for lines in there.profiles.values():
        lines.value_range(1)
    assert there.by_role("free_surface").bounds(0)
    assert there.signature() and set(asked) <= {"signature"}


# ------------------------------------------------------------------ nothing left behind
SCRIPT = """
import os, signal, sys, threading, time
from lagoonviz.core import Session
from lagoonviz.core.data.manager import BackgroundLoader
from lagoonviz.core.remote import client
s = Session(); s.open_case(sys.argv[1])
pid = s.data.case("case-1").link.connection.server["pid"]
print(pid, flush=True)
if sys.argv[2] == "still":
    key = s.data.frame_key("free_surface-1", 1.0)
    os.kill(pid, signal.SIGSTOP)
    BackgroundLoader(s.data).request(key)
    time.sleep(0.3)
elif sys.argv[2] == "killed":
    os.kill(os.getpid(), signal.SIGKILL)
"""


@unix
@pytest.mark.parametrize("how", ["still", "killed", "end"])
def test_lagoon_ends(program, run, how):
    """It ends whatever its reading threads wait for, and the server with it."""
    start = time.monotonic()
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, f"ssh://idun{run}", how],
        capture_output=True,
        text=True,
        timeout=40,
    )
    assert time.monotonic() - start < 20, done.stderr
    pid = int(done.stdout.split()[0])
    assert gone(pid), done.stderr


@unix
def test_the_server_ends_when_nobody_is_there(tmp_path):
    """The line broke without a word (a laptop closed): its end stays open there."""
    code = textwrap.dedent(
        """
        from lagoonviz.core.remote import server
        server.SILENT_SECONDS = 1.0
        real = server.Server.watch
        server.Server.watch = lambda self, end: real(self, end, 0.1)
        server.main(["--stdio"])
        """
    )
    started = subprocess.Popen(
        [sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    try:
        assert started.wait(30) == 0
    finally:
        started.kill()


CUTS = """
import os, signal, time
from lagoonviz.core.data import cutters
if __name__ == "__main__":
    pool = cutters._pool(2)
    found = {f.result() for f in [pool.submit(os.getpid) for _ in range(20)]}
    print(*found, flush=True)
    os.kill(os.getpid(), signal.SIGKILL)
"""


@unix
def test_the_processes_that_cut_end_with_a_killed_server(tmp_path):
    (tmp_path / "cuts.py").write_text(CUTS)
    with (tmp_path / "said.txt").open("w") as said:  # (a pipe would wait for them)
        subprocess.run([sys.executable, str(tmp_path / "cuts.py")], stdout=said, timeout=60)
    pids = [int(p) for p in (tmp_path / "said.txt").read_text().split()]
    assert pids and all(gone(pid) for pid in pids)


def test_the_memory_is_let_go(monkeypatch, tmp_path):
    made = server.Server.__new__(server.Server)
    from lagoonviz.core.data.manager import FrameCache

    made.cache = before = FrameCache(100)
    made.heard, made.asked = time.monotonic(), time.monotonic() - 2 * server.IDLE_SECONDS
    monkeypatch.setattr(server, "SILENT_SECONDS", 0.1)
    made.watch(lambda why: None, 0.05)
    assert made.cache is not before


# ------------------------------------------------------------------ what it says
def test_too_large_for_the_memory_there(cluster, run, monkeypatch):
    session = Session()
    session.open_case(f"ssh://idun{run}")

    def full(self, request):
        raise MemoryError

    monkeypatch.setattr(server.Server, "do_read", full)
    with pytest.raises(MemoryError, match="not enough memory"):
        at(session, 1.0)
    assert link_of(session).connection.alive


@unix
@pytest.mark.parametrize(
    ("body", "said"),
    [
        ("kill -9 $$", "too much memory"),
        (
            'echo "/x/resource_tracker.py:254: UserWarning: resource_tracker: There appear to be '
            '5 leaked semaphore objects to clean up at shutdown" >&2; '
            "echo \"  warnings.warn('resource_tracker: There appear to be %d '\" >&2; exit 255",
            "too much memory",
        ),
        ('echo "Connection to idun closed by remote host." >&2; exit 255', "closed by remote"),
    ],
)
def test_why_it_was_lost(tmp_path, run, monkeypatch, body, said):
    """ssh goes on a moment after LAGOON there ended, and says why, or nothing."""
    ssh = fake_ssh(tmp_path, f'exec 3<&0; sh -c "$command" <&3 & wait $!; {body}')
    monkeypatch.setenv("LAGOON_SSH", str(ssh))
    monkeypatch.setenv("LAGOON_REMOTE_COMMAND", f"cd {Path.cwd()} && exec {THIS_LAGOON}")
    session = Session()
    session.open_case(f"ssh://idun{run}")
    connection = link_of(session).connection
    os.kill(connection.server["pid"], signal.SIGKILL)
    end = time.monotonic() + 10
    while connection.alive and time.monotonic() < end:
        time.sleep(0.05)
    assert said in connection.ended


def test_folders_as_they_are_known_there(cluster, run, monkeypatch):
    monkeypatch.setenv("SCRATCH", str(run.parent))
    session = Session()
    session.open_case(str(parse("idun:$SCRATCH/flume")))
    same_mesh(at(session, 1.0), at(here(run), 1.0))
    with pytest.raises(OSError, match=r"\$NOWHERE is not set"):
        Session().open_case(str(parse("idun:$NOWHERE/flume")))
    with pytest.raises(OSError, match="there is no"):
        Session().open_case(f"ssh://idun{run}2")


def test_a_coupled_run_there(cluster, monkeypatch, tmp_path):
    from lagoonviz.core import coupling

    (tmp_path / "both").mkdir()
    monkeypatch.setattr(coupling, "model_folders", lambda _f: [Path("x/fnpf"), Path("x/cfd")])
    with pytest.raises(ValueError, match="one by one.*fnpf.*cfd"):
        Session().open_case(f"ssh://idun{tmp_path}/both")


# ------------------------------------------------------------------ the copies here
def test_odd_names_do_not_stop_it(tmp_path):
    files = [
        ("ctrl.txt", 1.0, b"one"),
        ("ctrl.txt", 1.0, b"the same name on a Mac: Ctrl.txt"),
        ("a\udcffb.txt", 1.0, b"not UTF-8"),
        ("x" * 300 + ".txt", 1.0, b"too long"),
        ("late.txt", 1e30, b"no such time"),
        ("control.txt", 1.0, b"two"),
    ]
    root = mirror.lay(parse("ssh://idun/x"), "case", files)
    assert (root / "ctrl.txt").read_bytes() == b"one"
    assert (root / "control.txt").read_bytes() == b"two"


def test_the_temporary_folder_was_tidied_up():
    first = mirror.lay(parse("ssh://idun/x"), "case", [("ctrl.txt", 1.0, b"one")])
    mirror._delete(first.parent.parent)
    second = mirror.lay(parse("ssh://idun/x"), "case", [("ctrl.txt", 1.0, b"one")])
    assert (second / "ctrl.txt").is_file()


def test_files_are_packed():
    import io

    text = b"N 41 1200.0\n" * 5000
    chunks = protocol.encode({"files": [text, b"", b"small"], "noise": np.random.bytes(5000)})
    assert protocol.size(chunks) < 0.2 * len(text) + 5000
    raw = b"".join(bytes(c) for c in chunks)
    found, _count = protocol.read(io.BytesIO(raw))
    assert found["files"] == [text, b"", b"small"] and len(found["noise"]) == 5000
    assert b"60000" in raw
    with pytest.raises(protocol.ProtocolError):  # it says less than there is
        protocol.read(io.BytesIO(raw.replace(b"60000", b"50000")))


# ------------------------------------------------------------------ signing in
@unix
def test_ssh_asks(tmp_path, run, monkeypatch, caplog):
    """A password asked for by ssh is typed in LAGOON, and only passed on."""
    body = """
    said=$("$SSH_ASKPASS" "hans@idun's password: ") || exit 255
    [ "$said" = "sesam öffne" ] || { echo "Permission denied (password)." >&2; exit 255; }
    exec sh -c "$command"
    """
    monkeypatch.setenv("LAGOON_SSH", str(fake_ssh(tmp_path, body)))
    monkeypatch.setenv("LAGOON_REMOTE_COMMAND", f"cd {Path.cwd()} && exec {THIS_LAGOON}")
    monkeypatch.setattr(client, "START_SECONDS", 8.0)
    asked, answers = [], [None, "wrong", "sesam öffne"]
    before = set(Path("/tmp").glob("lagoon-*/askpass"))

    def ask(computer, question, kind):
        asked.append((computer, question, kind))
        return answers.pop(0)

    askpass.ask = ask
    caplog.set_level("DEBUG")
    for said in ("no connection", "Permission denied"):
        with pytest.raises(RemoteError, match=said):
            Session().open_case(f"ssh://hans@idun{run}")
    session = Session()
    session.open_case(f"ssh://hans@idun{run}")
    assert at(session, 1.0) is not None
    assert asked == [("hans@idun", "hans@idun's password: ", "")] * 3
    assert "sesam" not in caplog.text
    assert "sesam" not in (tmp_path / "asked.txt").read_text()
    assert set(Path("/tmp").glob("lagoon-*/askpass")) <= before  # nothing left
    # made again by itself: nobody is asked
    os.kill(link_of(session).connection.server["pid"], signal.SIGKILL)
    with pytest.raises(OSError):
        at(session, 1.5)
    assert len(asked) == 3
    assert "BatchMode=yes" in (tmp_path / "asked.txt").read_text().splitlines()[-1]


@unix
def test_a_wrong_password_is_said(tmp_path, run, monkeypatch, caplog):
    """ssh asks the same again: that the answer was wrong must be seen."""
    body = """
    for try in 1 2 3; do
        said=$("$SSH_ASKPASS" "hans@idun's password: ") || exit 255
        [ "$said" = "sesam" ] && exec sh -c "$command"
    done
    exit 255
    """
    monkeypatch.setenv("LAGOON_SSH", str(fake_ssh(tmp_path, body)))
    monkeypatch.setenv("LAGOON_REMOTE_COMMAND", f"cd {Path.cwd()} && exec {THIS_LAGOON}")
    asked, answers = [], ["my own", "sesam"]
    askpass.ask = lambda _c, question, _k: (asked.append(question), answers.pop(0))[1]
    caplog.set_level("INFO")
    Session().open_case(f"ssh://hans@idun{run}")
    first, second = asked
    assert first == "hans@idun's password: "
    assert second == f"{askpass.REFUSED}\n\n{first}"
    assert "asks again" in caplog.text and "my own" not in caplog.text


@unix
def test_only_ssh_may_ask():
    askpass.ask = lambda *_a: "secret"
    desk = askpass.desk("idun")
    try:
        given = {**os.environ, **desk.environment()}
        program = given["SSH_ASKPASS"]
        told = subprocess.run([program, "Password:"], env=given, capture_output=True, text=True)
        assert told.stdout == "secret\n"
        given["LAGOON_ASKPASS_TOKEN"] = "0" * 32
        told = subprocess.run([program, "Password:"], env=given, capture_output=True, text=True)
        assert told.returncode and not told.stdout
        assert Path(program).parent.stat().st_mode & 0o77 == 0
    finally:
        desk.close()
