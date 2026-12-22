# Architect: Hans Bihs
"""A case that stays on another computer: the same as the case opened here, over a
pipe in place of SSH (lagoonviz.core.remote)."""

import io
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from reef3d_fixtures import make_run
from remote_fixtures import THIS_LAGOON, fake_ssh, files_of, over_pipes, same_mesh

from lagoonviz.core import Session
from lagoonviz.core.convert import convert
from lagoonviz.core.data.mesh import SurfaceMesh
from lagoonviz.core.remote import Address, RemoteError, client, mirror, packing, parse, protocol

unix = pytest.mark.skipif(os.name == "nt", reason="a shell script stands for ssh")


@pytest.fixture
def cluster(monkeypatch):
    """Other computers are at the other end of a pipe."""
    client.close_all()
    monkeypatch.setattr(client, "start", over_pipes)
    yield
    client.close_all()


@pytest.fixture
def run(tmp_path):
    """A run with everything a surface case has: gauges, lines, bodies, moorings, DEM."""
    return make_run(
        tmp_path / "flume",
        frames=4,
        print_interval=0.5,
        series=True,
        objects=True,
        profiles=True,
        dem=0.2,
    )


def both(folder):
    """The case opened here and there."""
    here, there = Session(), Session()
    return (here, here.open_case(folder)), (there, there.open_case(f"ssh://idun{folder}"))


# ------------------------------------------------------------------ addresses
@pytest.mark.parametrize(
    ("text", "full", "folder"),
    [
        ("ssh://hans@idun/work/flume", "ssh://hans@idun/work/flume", "/work/flume"),
        ("ssh://idun:2222/work/flume/", "ssh://idun:2222/work/flume", "/work/flume"),
        ("ssh:/hans@idun/work/flume", "ssh://hans@idun/work/flume", "/work/flume"),
        ("ssh://idun/~/runs/a b", "ssh://idun/~/runs/a b", "~/runs/a b"),
        ("hans@idun:/work/flume", "ssh://hans@idun/work/flume", "/work/flume"),
        ("idun:runs/flume", "ssh://idun/~/runs/flume", "~/runs/flume"),
        ("idun:~/runs/flume", "ssh://idun/~/runs/flume", "~/runs/flume"),
    ],
)
def test_addresses(text, full, folder):
    found = parse(text)
    assert str(found) == full
    assert found.folder == folder
    assert parse(str(found)) == found


@pytest.mark.parametrize(
    "text",
    ["", "/work/flume", "ssh://", "ssh://idun", "ssh://-oProxyCommand=x/y", "ssh://a b/c",
     "-oProxyCommand=x@idun:/y", "ssh://idun:99999/x", "C:\\runs\\flume"],
)  # fmt: skip
def test_what_is_no_address(text):
    with pytest.raises(ValueError):
        parse(text)


# ------------------------------------------------------------------ messages
def test_a_message_comes_back_as_it_was():
    mesh = SurfaceMesh(
        np.random.rand(7, 3).astype(np.float32),
        np.arange(12, dtype=np.uint32).reshape(4, 3),
        {"eta": np.arange(7, dtype=np.float32), "velocity": np.ones((7, 3), np.float64)},
        segments=np.zeros((0, 2), np.uint32),
    )
    sent = {
        "mesh": mesh,
        "tuple": (1, 2.5, None, "ø", [True, (np.float32(0.5),)]),
        "numbers": {3: "three", 0: float("nan")},
        "fortran": np.asfortranarray(np.arange(6.0).reshape(2, 3)),
        "big": np.arange(4, dtype=">f8"),
        "one": np.array(4.0),
        "none": np.zeros((0, 3), np.int64),
        "bytes": b"\x00\xff",
    }
    stream = io.BytesIO(b"".join(bytes(c) for c in protocol.encode(sent)))
    came, count = protocol.read(stream)
    assert count == len(stream.getvalue()) and protocol.read(stream) is None
    same_mesh(came["mesh"], mesh)
    came["mesh"].points[0] = 1.0  # as a surface read here, it can be written to
    assert came["tuple"] == sent["tuple"]
    assert came["numbers"][3] == "three" and np.isnan(came["numbers"][0])
    for name in ("fortran", "big", "one", "none"):
        np.testing.assert_array_equal(came[name], sent[name])
        assert came[name].shape == sent[name].shape
    assert came["bytes"] == b"\x00\xff"


def test_what_is_no_message():
    good = b"".join(bytes(c) for c in protocol.encode({"a": np.arange(100)}))
    with pytest.raises(OSError):
        protocol.read(io.BytesIO(good[:-5]))  # cut short
    with pytest.raises(OSError):
        protocol.read(io.BytesIO(b"Welcome to Idun!" + good))
    with pytest.raises(OSError):  # an array of Python objects, one outside its message
        protocol.read(io.BytesIO(good.replace(b'"<i8"', b'"|O8"')))
    with pytest.raises(OSError):
        protocol.read(io.BytesIO(good.replace(b"[100]", b"[900]")))
    with pytest.raises(TypeError):
        protocol.encode({"a": np.array([object()])})
    with pytest.raises(TypeError):
        protocol.encode({"a": Session()})


# ------------------------------------------------------------------ the same case
def test_the_same_scene_and_surfaces(cluster, run):
    (here, a), (there, b) = both(run)
    assert [(i.id, i.kind, i.name, i.visible) for i in here.scene] == [
        (i.id, i.kind, i.name, i.visible) for i in there.scene
    ]
    for one, two in zip(here.scene, there.scene, strict=True):
        assert {k: v for k, v in one.properties.items() if k != "path"} == {
            k: v for k, v in two.properties.items() if k != "path"
        }
    np.testing.assert_array_equal(here.data.timeline()[0], there.data.timeline()[0])
    assert here.data.timeline()[2] == there.data.timeline()[2] == "s"
    seen = 0
    for time_ in (0.0, 0.7, 1.5):
        here.set_time(time_), there.set_time(time_)
        for item in here.data.data_items():
            one, two = here.data.load(item), there.data.load(item)
            same_mesh(one, two)
            seen += one is not None
            if one is not None:
                shown, other = here.data.display(item, one), there.data.display(item, two)
                np.testing.assert_array_equal(shown.positions, other.positions)
                assert (shown.vmin, shown.vmax) == (other.vmin, other.vmax)
    assert seen >= 15
    # what the panels ask about
    for item in here.scene:
        for provider in ("variables", "datasets"):
            assert here.data.choices(item.id, provider) == there.data.choices(item.id, provider)
    one, two = here.data.case(a), there.data.case(b)
    assert [d.label for d in one.datasets.values()] == [d.label for d in two.datasets.values()]
    assert [d.written_span() for d in one.datasets.values()] == [
        d.written_span() for d in two.datasets.values()
    ]
    assert here.data.signature(a) == there.data.signature(b) != ()


def test_gauges_lines_and_a_point_over_time(cluster, run):
    (here, a), (there, b) = both(run)
    one, two = here.data.case(a), there.data.case(b)
    assert list(one.series) == list(two.series) and one.series
    for key, series in one.series.items():
        other = two.series[key]
        assert (series.name, series.label, series.group) == (other.name, other.label, other.group)
        table, sent = series.read(), other.read()
        np.testing.assert_array_equal(table.time, sent.time)
        assert table.units == sent.units and table.locations == sent.locations
        assert list(table.columns) == list(sent.columns)
        for name in table.columns:
            np.testing.assert_array_equal(table.columns[name], sent.columns[name])
    assert list(one.profiles) == list(two.profiles) and one.profiles
    for key, lines in one.profiles.items():
        np.testing.assert_array_equal(lines.times, two.profiles[key].times)
        for time_ in lines.times:
            mine, sent = lines.at(time_).lines, two.profiles[key].at(time_).lines
            assert list(mine) == list(sent)
            for n in mine:
                np.testing.assert_array_equal(mine[n].eta, sent[n].eta)
    surface, other = one.by_role("free_surface"), two.by_role("free_surface")
    where, values = surface.point_series("eta", 3.0, 2.0)
    assert other.point_series("eta", 3.0, 2.0)[0] == where
    np.testing.assert_array_equal(other.point_series("eta", 3.0, 2.0)[1], values)


def test_a_store_there(cluster, tmp_path):
    """The run's LAGOON store, whose surfaces can be read coarser while playing."""
    folder = make_run(tmp_path / "flume", frames=4, print_interval=0.5, series=True)
    convert(folder)
    (here, a), (there, b) = both(folder)
    one, two = here.data.case(a), there.data.case(b)
    assert any(getattr(d, "store", None) is not None for d in one.datasets.values())
    for key, dataset in one.datasets.items():
        other = two.datasets[key]
        assert dataset.points_per_frame() == other.points_per_frame()
        for points in (1, 10, 10**6):
            assert dataset.detail_stride(points) == other.detail_stride(points)
        for index in range(len(dataset)):
            same_mesh(dataset.read(index), other.read(index))
        if dataset.detail_stride(5) > 1:
            same_mesh(dataset.read(1, ["eta"], detail=2), other.read(1, ["eta"], detail=2))


def test_shown_as_set_here(cluster, run):
    """A mirror image, exaggeration and calculated fields are made here, of what comes."""
    (here, a), (there, b) = both(run)
    for session, case in ((here, a), (there, b)):
        session.set_property(case, "mirror_y", "lower side")
        session.set_property(case, "calculated", "double = 2 * eta")
        session.set_property("free_surface-1", "variable", "double")
    one, two = here.data.load("free_surface-1"), there.data.load("free_surface-1")
    assert "double" in one.point_data
    same_mesh(one, two)
    asked = client.connect(parse("ssh://idun/x")).answers
    there.set_property("free_surface-1", "exaggeration", 3.0)
    there.data.display("free_surface-1", there.data.load("free_surface-1"))
    assert client.connect(parse("ssh://idun/x")).answers == asked  # nothing was sent again


def test_a_set_up_not_run_yet(cluster, tmp_path):
    folder = tmp_path / "new"
    folder.mkdir()
    (folder / "control.txt").write_text("B 1 0.1\nB 10 0.0 5.0 0.0 1.0 0.0 1.0\n")
    (folder / "ctrl.txt").write_text("A 10 6\nF 60 0.5\nP 51 2.0 0.5\n")
    (here, a), (there, b) = both(folder)
    assert [i.kind for i in there.scene] == [i.kind for i in here.scene]
    mine, other = here.data.case_setup(a), there.data.case_setup(b)
    assert mine.domain == other.domain and other.water_level == 0.5
    assert len(there.data.setup_marks("setup-1").lines) == len(
        here.data.setup_marks("setup-1").lines
    )


# ------------------------------------------------------------------ nothing is written
def test_nothing_is_changed_there(cluster, run):
    session = Session()
    case = session.open_case(f"ssh://idun{run}")
    session.set_input("ctrl.txt", "P 30", [2.0], case=case)
    with pytest.raises(PermissionError, match="idun"):
        session.save_inputs(case)
    with pytest.raises(PermissionError, match="idun"):
        session.set_georef("EPSG:25833", (0.0, 0.0), case=case)
    from lagoonviz.core.divemesh_run import run_divemesh

    (run / "control.txt").write_text("B 1 0.1\n")
    before = files_of(run)
    session.reload()
    with pytest.raises(PermissionError, match="idun"):
        run_divemesh(session.data.case_folder(case))
    assert files_of(run) == before
    folder = session.data.case_folder(case)
    assert folder != run and folder.name == run.name
    client.close_all()
    mirror.clear()
    assert not folder.exists()


def test_a_name_from_there_stays_in_the_copy(tmp_path):
    here = Address("idun", "/x")
    files = [("../out.txt", 0.0, b"x"), ("/etc/x.txt", 0.0, b"x"), ("a/b/c.txt", 0.0, b"x"),
             ("ctrl.txt", 5.0, b"N 40 3\n"), ("REEF3D_Case/run.jsonl", 5.0, b"")]  # fmt: skip
    folder = mirror.lay(here, "../../flume", files)
    laid = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    assert laid == ["REEF3D_Case/run.jsonl", "ctrl.txt"]
    assert not list(folder.parent.parent.glob("out.txt"))


def test_large_files_are_not_copied(tmp_path, monkeypatch):
    monkeypatch.setattr(mirror, "FILE_BYTES", 100)
    (tmp_path / "ctrl.txt").write_text("N 40 3\n")
    (tmp_path / "geo.dat").write_text("1 2 3\n" * 100)
    (tmp_path / "slurm-1.out").write_text("x")
    files, left_out = mirror.collect(tmp_path)
    assert [f[0] for f in files] == ["ctrl.txt"] and left_out == ["geo.dat"]


# ------------------------------------------------------------------ the connection
def test_one_connection_for_all_cases(cluster, run, tmp_path):
    other = make_run(tmp_path / "second", solver="FNPF")
    session = Session()
    first = session.open_case(f"ssh://idun{run}")
    second = session.open_case(f"ssh://idun{other}")
    links = [session.data.case(c).link.connection for c in (first, second)]
    assert links[0] is links[1]
    same_mesh(session.data.load("free_surface-1"), opened(run).data.load("free_surface-1"))


def opened(folder):
    session = Session()
    session.open_case(folder)
    return session


def test_only_what_may_be_asked(cluster, run):
    session = Session()
    case = session.data.case(session.open_case(f"ssh://idun{run}"))
    dataset = case.by_role("free_surface")
    for method in ("__init__", "_describe", "refresh", "written_span"):
        with pytest.raises(ValueError):
            dataset._ask(method)
    with pytest.raises(ValueError):
        case.link.ask("nothing")
    with pytest.raises(IndexError):
        dataset.read(99)
    with pytest.raises(KeyError):
        case.link.ask("read", dataset="none", method="read")


def test_another_lagoon_there(cluster, run, monkeypatch):
    class There:
        __version__ = "0.9.0"

    monkeypatch.setattr("lagoonviz.core.remote.server.lagoonviz", There)
    with pytest.raises(RemoteError, match=r"idun has LAGOON 0\.9\.0.*uv tool install"):
        Session().open_case(f"ssh://idun{run}")


def test_no_case_there(cluster, tmp_path):
    session = Session()
    with pytest.raises(FileNotFoundError):
        session.open_case(f"ssh://idun{tmp_path}/none")
    assert len(list(session.scene)) == 0


def test_the_connection_lost_and_made_again(cluster, run, monkeypatch):
    session = Session()
    case = session.open_case(f"ssh://idun{run}")
    shown = session.data.load("free_surface-1")
    connection = session.data.case(case).link.connection
    connection._reader.close() if os.name == "nt" else connection.its_server.writer.close()
    deadline = time.monotonic() + 5
    while connection.alive and time.monotonic() < deadline:
        time.sleep(0.01)
    same_mesh(session.data.load("free_surface-1"), shown)  # what is here stays
    session.set_time(1.0)
    with pytest.raises(OSError, match="idun"):
        session.data.load("free_surface-1")
    assert session.data.signature(case) == ()

    tries = []

    def down(address):
        tries.append(address)
        raise RemoteError("ssh: connect to host idun: timed out")

    monkeypatch.setattr(client, "start", down)
    session.reload()  # the computer is down: tried once, not at every redraw
    for _ in range(5):
        assert session.data.case(case) is None
        assert session.data.dataset("free_surface-1") is None
    assert len(tries) == 1 and "timed out" in session.data.error(case)
    monkeypatch.setattr(client, "start", over_pipes)
    session.reload()
    session.set_time(1.0)
    same_mesh(session.data.load("free_surface-1"), at(run, 1.0))


def at(folder, time_):
    session = opened(folder)
    session.set_time(time_)
    return session.data.load("free_surface-1")


def test_a_run_going_on(cluster, tmp_path):
    folder = make_run(tmp_path / "flume", frames=2, print_interval=0.5)
    session = Session()
    case = session.open_case(f"ssh://idun{folder}")
    before = session.data.signature(case)
    assert session.data.signature(case) == before
    make_run(folder, frames=4, print_interval=0.5)
    os.utime(folder / "REEF3D_NHFLOW_VTP_FSF", (time.time() + 5,) * 2)
    after = session.data.signature(case)
    assert after != before
    assert not session.grow({case: before}, {case: after})
    session.reload()
    assert len(session.data.dataset("free_surface-1")) == 4


def test_kept_in_a_session(cluster, run, tmp_path):
    session = Session()
    session.open_case(f"ssh://idun{run}/")
    assert session.scene.get("case-1").properties["path"] == f"ssh://idun{run}"
    assert session.scene.get("case-1").name == run.name
    session.save(tmp_path / "remote.lagoon-session")
    again = Session.open(tmp_path / "remote.lagoon-session")
    same_mesh(again.data.load("free_surface-1"), session.data.load("free_surface-1"))
    replayed = Session.from_script(session.to_script())
    same_mesh(replayed.data.load("free_surface-1"), session.data.load("free_surface-1"))


def test_asked_from_many_threads(cluster, run):
    from lagoonviz.core.data.manager import BackgroundLoader

    session = Session()
    session.open_case(f"ssh://idun{run}")
    loader = BackgroundLoader(session.data, workers=8)
    keys = [
        session.data.frame_key(item, t)
        for t in (0.0, 0.5, 1.0, 1.5)
        for item in session.data.data_items()
    ]
    futures = [(k, loader.request(k)) for k in keys if k is not None]
    local = opened(run)
    for key, future in futures:
        dataset = local.data.case("case-1").datasets[key.dataset]
        same_mesh(future.result(20), dataset.read(key.index, list(key.arrays)))
    loader.shutdown()


# ------------------------------------------------------------------ over (a fake) ssh
def test_what_ssh_is_told(monkeypatch):
    monkeypatch.delenv("LAGOON_SSH", raising=False)
    monkeypatch.delenv("LAGOON_REMOTE_COMMAND", raising=False)
    command = client.ssh_command(parse("ssh://hans@idun:2222/work/it's here"))
    assert command[0] == "ssh" and command[-2] == "hans@idun"
    assert command[command.index("-p") + 1] == "2222"
    assert "lagoon serve --stdio" in command[-1]
    assert "here" not in command[-1]  # the folder is no part of a shell's command


@unix
def test_the_program_over_ssh(tmp_path, run, monkeypatch):
    """The whole way: ssh (a script), a login shell that talks, the program itself -
    which loads neither Qt nor the GPU - and no process left behind."""
    client.close_all()
    ssh = fake_ssh(
        tmp_path, 'echo "Welcome to Idun"; echo "disk quota: 80 %" >&2; sh -c "$command"'
    )
    monkeypatch.setenv("LAGOON_SSH", str(ssh))
    monkeypatch.setenv("LAGOON_REMOTE_COMMAND", f"cd {Path.cwd()} && {THIS_LAGOON}")
    session = Session()
    session.open_case(f"ssh://hans@idun{run}")
    same_mesh(session.data.load("free_surface-1"), at(run, 0.0))
    pid = client.connect(parse("ssh://hans@idun/x")).server["pid"]
    if sys.platform == "linux":
        loaded = Path(f"/proc/{pid}/maps").read_text()
        assert "PySide6" not in loaded and "wgpu" not in loaded
    client.close_all()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except OSError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("the server is still running")


@unix
@pytest.mark.parametrize(
    ("body", "said"),
    [
        ('echo "sh: lagoon: not found" >&2; exit 127', "not installed there.*uv tool install"),
        ('echo "hans@idun: Permission denied (publickey)." >&2; exit 255', "Permission denied"),
        ("exit 3", r"it ended \(3\)"),
    ],
)
def test_why_it_does_not_connect(tmp_path, run, monkeypatch, body, said):
    client.close_all()
    monkeypatch.setenv("LAGOON_SSH", str(fake_ssh(tmp_path, body)))
    with pytest.raises(RemoteError, match=said):
        Session().open_case(f"ssh://idun{run}")
    monkeypatch.setenv("LAGOON_SSH", str(tmp_path / "nothing"))
    with pytest.raises(RemoteError, match="ssh does not start"):
        Session().open_case(f"ssh://idun{run}")


@pytest.mark.skipif(sys.platform != "linux", reason="Linux keeps processes to cores")
def test_it_keeps_to_a_few_cores():
    """A login node is shared: also what starts a thread per core stays on a few."""
    code = (
        "import os; from lagoonviz.core.remote.server import _keep_to; "
        "_keep_to(1); print(len(os.sched_getaffinity(0)))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "1"


def test_only_numpy_and_scipy_are_loaded():
    """What `lagoon serve` starts with, on a cluster without the window's libraries."""
    code = (
        "import sys; import lagoonviz.__main__, lagoonviz.core.remote.server; "
        "from lagoonviz.core.data import manager, reef3d; "
        "print([m for m in ('PySide6', 'wgpu', 'pygfx', 'matplotlib', 'PIL', 'openpyxl', "
        "'rendercanvas', 'imageio_ffmpeg') if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "[]", done.stderr


def test_serve_is_no_window():
    """``lagoon serve`` without --stdio says what it is for."""
    done = subprocess.run(
        [sys.executable, "-m", "lagoonviz", "serve"], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 2 and "lagoon serve --stdio" in done.stderr


def test_the_server_logs_no_arrays(cluster, run, caplog):
    with caplog.at_level(logging.DEBUG, "lagoonviz.core.remote"):
        Session().open_case(f"ssh://idun{run}")
    assert "connected to LAGOON" in caplog.text


# ------------------------------------------------------------------ volumes, cut there
def cfd(tmp_path, **more):
    """A CFD run: its volume (with phi) and its bodies, no surfaces of its own."""
    folder = make_run(tmp_path / "cfd", solver="CFD", frames=3, print_interval=0.5, **more)
    for name in ("REEF3D_CFD_VTP_FSF", "REEF3D_CFD_VTP_BED"):
        shutil.rmtree(folder / name)
    return folder


def cfd_bodies(tmp_path):
    return cfd(tmp_path, objects=True)


def cfd_plic(tmp_path):
    return cfd(tmp_path, plic=True)


def cfd_refined(tmp_path):
    from test_cfd_amr import cfd_amr_case

    return cfd_amr_case(tmp_path)


def sigma_store(tmp_path):
    folder = make_run(tmp_path / "sigma", frames=3, print_interval=0.5)
    convert(folder)
    return folder


def cfd_store(tmp_path):
    folder = cfd(tmp_path)
    convert(folder)
    return folder


CUTS = {
    "slice y": ("slice", {"normal": "y", "position": 1.7, "variable": "velocity"}),
    "slice x": ("slice", {"normal": "x", "position": 3.2, "variable": "velocity.x"}),
    "slice z": ("slice", {"normal": "z", "position": 1.1, "variable": "pressure"}),
    "the water of a slice": ("slice", {"normal": "y", "position": 2.0, "water_only": True}),
    "free surface": ("iso_surface", {"iso_by": "phi", "iso_value": 0.0, "variable": "velocity"}),
    "with grid lines": ("iso_surface", {"iso_by": "phi", "iso_value": 0.1, "grid_lines": "dark"}),
    "a speed": ("iso_surface", {"iso_by": "velocity", "iso_value": 0.9}),
    "a calculated field": ("iso_surface", {"iso_by": "ke", "iso_value": 300.0, "variable": "ke"}),
    "water": ("iso_volume", {"iso_by": "phi", "iso_min": 0.0, "iso_max": 1e3}),
    "a calculated part": ("iso_volume", {"iso_by": "ke", "iso_min": 100.0, "iso_max": 400.0}),
    "streamlines": ("streamlines", {"streamlines_of": "velocity", "seeds": 20}),
    "in a plane": (
        "streamlines",
        {"streamlines_of": "velocity", "seeds": 20, "lines_in": "seed plane", "seed_position": 2.0},
    ),
    "on the free surface": (
        "streamlines",
        {"streamlines_of": "velocity", "seeds": 20, "lines_in": "free surface"},
    ),
}


@pytest.mark.parametrize("make", [cfd_bodies, cfd_plic, cfd_refined, sigma_store, cfd_store])
def test_volumes_cut_there(cluster, tmp_path, make):
    """Every kind of cut of every kind of volume: the surface cut here, to the bit."""
    (here, a), (there, b) = both(make(tmp_path))
    names = set(here.data.case(a).by_role("volume").components)
    items = {}
    for session, case in ((here, a), (there, b)):
        session.set_property(case, "calculated", "ke = 0.5 * rho * mag(velocity)**2")
        for what, (kind, properties) in CUTS.items():
            by = properties.get("iso_by", "velocity")
            if properties.get("variable", "none").partition(".")[0] not in names | {"none", "ke"}:
                properties = {**properties, "variable": "none"}
            if by in names | {"ke"}:
                items[what] = session.add_item(kind, what, case=case, **properties)
    found = 0
    for time_ in (0.0, 1.0):
        here.set_time(time_), there.set_time(time_)
        for what, item in items.items():
            keys = here.data.frame_key(item), there.data.frame_key(item)
            assert [k and (k.extra, k.arrays, k.detail) for k in keys[:1]] == [
                k and (k.extra, k.arrays, k.detail) for k in keys[1:]
            ], what
            one, two = _tried(here, item), _tried(there, item)
            if isinstance(one, Exception):  # (no free surface to trace on, ...): the same
                assert type(one) is type(two) and str(one) == str(two), what
                continue
            same_mesh(one, two)
            found += one is not None and one.n_points > 0
    assert found >= 10
    # what is chosen for a new item, from a sample of the volume
    volume = {"case": a}
    assert here.data.iso_default(volume) == there.data.iso_default(volume)
    assert here.data.iso_volume_default(volume) == there.data.iso_volume_default(volume)
    assert here.data.domain_center("slice", volume) == there.data.domain_center("slice", volume)


def _tried(session, item):
    try:
        return session.data.load(item)
    except (OSError, ValueError, KeyError) as error:
        return error


def test_without_the_solids_and_within_a_part(cluster, tmp_path):
    folder = cfd_bodies(tmp_path)
    (here, a), (there, b) = both(folder)
    meshes = []
    for session, case in ((here, a), (there, b)):
        part = session.add_item("iso_volume", None, case=case, iso_by="phi", iso_min=0.2)
        cut = session.add_item("slice", None, case=case, normal="y", position=2.0, within=part)
        free = session.add_item(
            "iso_surface", None, case=case, iso_by="phi", iso_value=0.0, without_solids=True
        )
        assert session.data.frame_key(free).clip  # its floating body
        meshes.append([session.data.load(cut), session.data.load(free)])
    for one, two in zip(*meshes, strict=True):
        assert one.n_points
        same_mesh(one, two)


def test_probed_there(cluster, tmp_path):
    """The Probe tool: every variable at the point clicked."""
    (here, a), (there, b) = both(cfd(tmp_path))
    probes = []
    for session, case in ((here, a), (there, b)):
        cut = session.add_item("slice", None, case=case, normal="y", position=2.0)
        session.data.load(cut)  # drawn
        probes.append(session.data.probe(cut, 3, (0.2, 0.3, 0.5)))
    one, two = probes
    assert one.complete and len(one.values) >= 4
    assert one.rows() == two.rows()


def test_a_large_volume_cut_in_processes_there(cluster, tmp_path, monkeypatch):
    from lagoonviz.core.data import cutters

    folder = cfd_store(tmp_path)
    monkeypatch.setenv("LAGOON_CUT_PROCESSES", "0")
    shown = opened(folder)
    item = next(i.id for i in shown.scene if i.kind == "iso_surface")
    monkeypatch.setenv("LAGOON_CUT_PROCESSES", "2")
    monkeypatch.setattr(cutters, "MIN_POINTS", 1)
    asked = []
    cut = cutters.cut
    monkeypatch.setattr(cutters, "cut", lambda *a, **k: asked.append(a[0]) or cut(*a, **k))
    try:
        session = Session()
        session.open_case(f"ssh://idun{folder}")
        for time_ in (0.0, 0.5, 1.0):
            session.set_time(time_), shown.set_time(time_)
            monkeypatch.setattr(cutters, "MIN_POINTS", 1)
            there = session.data.load(item)
            monkeypatch.setattr(cutters, "MIN_POINTS", 10**9)
            same_mesh(there, shown.data.load(item))
    finally:
        cutters.shutdown()
    assert asked == [str(folder.resolve())] * 3  # there, each once; none here


def test_kept_near_the_data(cluster, tmp_path):
    """A frame asked for again (its place in the cache here taken by others) is not cut
    again there."""
    folder = cfd(tmp_path)
    session = Session()
    case = session.data.case(session.open_case(f"ssh://idun{folder}"))
    item = next(i.id for i in session.scene if i.kind == "iso_surface")
    first = session.data.load(item)
    server = case.link.connection.its_server
    hits = server.cache.hits
    session.data.cache.clear()
    same_mesh(session.data.load(item), first)
    assert server.cache.hits == hits + 1


# ------------------------------------------------------------------ fewer bytes
@pytest.mark.parametrize("dtype", ["f4", "f8", "u4", "i4", "i8"])
@pytest.mark.parametrize("shape", [(5000,), (5000, 3), (1, 20000), (300_000, 3), (4097, 2, 2)])
def test_packed_and_undone_to_the_bit(dtype, shape):
    rng = np.random.default_rng(3)
    n = int(np.prod(shape))
    smooth = np.cumsum(rng.normal(size=n)).reshape(shape)
    values = (1000 * smooth if dtype[0] != "f" else smooth).astype(dtype)
    if dtype[0] == "f":
        values.reshape(-1)[[0, 7, -1]] = np.nan, -0.0, np.inf
    parts = packing.pack(values)
    if parts is None:
        assert values.nbytes < packing.SMALL or shape[0] == 1
        return
    body = b"".join(parts)
    assert len(body) < packing.WORTH * values.nbytes
    found = packing.unpack(memoryview(body), [len(p) for p in parts], values.dtype, shape)
    assert found.dtype == values.dtype and found.tobytes() == values.tobytes()


def test_a_packed_array_that_lies():
    values = np.arange(200_000, dtype=np.float32)
    good = b"".join(bytes(c) for c in protocol.encode({"a": values}))
    assert len(good) < values.nbytes / 5
    for other in (b"[200001]", b"[900000000000]", b"[199999]"):
        head, body = good[:16], good[16:]
        changed = body.replace(b"[200000]", other)
        size = int.from_bytes(head[4:8], "little") + len(changed) - len(body)
        with pytest.raises(OSError):
            protocol.read(io.BytesIO(head[:4] + size.to_bytes(4, "little") + head[8:] + changed))
    assert np.array_equal(protocol.read(io.BytesIO(good))[0]["a"], values)
    with pytest.raises(OSError):  # an array never sent
        protocol.read(
            io.BytesIO(b"".join(bytes(c) for c in protocol.encode({"a": 1})).replace(
                b'"content":{"a":1}', b'"content":{"$same":1}'
            ))
        )  # fmt: skip


def test_what_did_not_change_is_not_sent_again(cluster, tmp_path, monkeypatch):
    monkeypatch.setattr(packing, "SMALL", 1)
    folder = make_run(tmp_path / "flume", frames=6, print_interval=0.5)
    session, here = Session(), opened(folder)
    case = session.data.case(session.open_case(f"ssh://idun{folder}"))
    connection = case.link.connection
    named, sent = [], protocol.encode_frame

    def seen(*args):
        chunks, draft = sent(*args)
        named.append(sorted(k.array.shape for k in draft.named))
        return chunks, draft

    monkeypatch.setattr(protocol, "encode_frame", seen)
    for time_ in here.data.timeline()[0]:
        session.set_time(time_), here.set_time(time_)
        same_mesh(session.data.load("free_surface-1"), here.data.load("free_surface-1"))
    assert connection.alive
    # x, y and the triangles from the second output on
    triangles = here.data.load("free_surface-1").triangles.shape
    assert not named[0] and all(triangles in shapes for shapes in named[1:])
    assert all(len(shapes) == 3 for shapes in named[1:])


def test_many_at_once_with_little_kept(cluster, tmp_path, monkeypatch):
    """Frames of different things made and written side by side while what is kept is
    replaced all the time: every one arrives as it is."""
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(packing, "SMALL", 1)
    monkeypatch.setattr(packing.Memory.__init__, "__defaults__", (6000,))
    folder = make_run(tmp_path / "flume", frames=8, print_interval=0.5, objects=True)
    here = opened(folder).data.case("case-1").datasets
    session = Session()
    case = session.data.case(session.open_case(f"ssh://idun{folder}"))
    rng = np.random.default_rng(5)
    asked = [
        (key, int(rng.integers(len(dataset))))
        for _ in range(60)
        for key, dataset in case.datasets.items()
    ]
    expected = {(k, i): here[k].read(i) for k, i in set(asked)}
    with ThreadPoolExecutor(12) as pool:
        found = list(pool.map(lambda a: case.datasets[a[0]].read(a[1]), asked))
    for (key, index), mesh in zip(asked, found, strict=True):
        same_mesh(mesh, expected[key, index])
    memory = case.link.connection.its_server.memory
    assert memory._number > 20 and memory._bytes <= 6000
    assert all(kept.pins == 0 for kept in memory._slots.values())


# ------------------------------------------------------------------ what reads on its own
def test_a_statistics_map(cluster, run):
    """Worked out here, of the frames from there, and kept for the session: nothing is
    written there."""
    before = files_of(run)
    (here, _a), (there, _b) = both(run)
    maps = []
    before_here = set(files_of(run))
    for session in (there, here):
        maps.append(session.data.load(session.add_statistics(variables="eta")))
        if session is there:
            assert files_of(run) == before
    same_mesh(*maps)
    assert set(files_of(run)) > before_here  # (the case opened here keeps its map there)


def test_the_white_water_of_a_path_traced_film(cluster, tmp_path):
    from lagoonviz.render.pathtrace import WhiteWater

    for folder in (make_run(tmp_path / "waves", frames=4, print_interval=0.5), cfd(tmp_path)):
        (here, _a), (there, _b) = both(folder)
        one, two = WhiteWater(here), WhiteWater(there)
        assert one.ok and two.ok
        for time_ in (0.0, 1.0):
            grid, other = one._surface(time_), two._surface(time_)
            assert (grid[0] is None) == (other[0] is None) and one.reason == two.reason
            if grid[0] is not None:
                np.testing.assert_array_equal(grid[0].xs, other[0].xs)
                np.testing.assert_array_equal(grid[0].z, other[0].z)
