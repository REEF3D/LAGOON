# Architect: Hans Bihs
"""The batch post-processing (lagoon-post): numbers, figures, pictures and the table for
one case and a folder of them; one bad case does not stop the rest."""

import csv
import json
import os
import time

import pytest
from nwt_fixtures import irregular_tank, regular_tank
from openpyxl import load_workbook
from reef3d_fixtures import make_run

from lagoonviz.core.nwt import POST_FOLDER, Recipe
from lagoonviz.render.post import case_folders, main, picture_times, post_process, summary


def _gpu() -> bool:
    try:
        import wgpu

        request = getattr(wgpu.gpu, "request_adapter_sync", None) or wgpu.gpu.request_adapter
        return request(power_preference="high-performance") is not None
    except Exception:  # noqa: BLE001
        return False


gpu = pytest.mark.skipif(not _gpu(), reason="no GPU adapter")


def test_the_times_of_the_pictures():
    assert picture_times([5, "end"], 20.0) == ([5.0, 20.0], [])
    assert picture_times(["10:12:0.5"], 20.0)[0] == [10.0, 10.5, 11.0, 11.5, 12.0]
    assert picture_times(["18:end:1"], 20.0)[0] == [18.0, 19.0, 20.0]
    assert picture_times([5, 30], 20.0) == ([5.0], [30.0])
    for wrong in ("a", "1:2", "1:2:0"):
        with pytest.raises(ValueError):
            picture_times([wrong], 20.0)


def test_the_cases_of_a_folder(tmp_path):
    for name in ("b", "a"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "ctrl.txt").write_text("N 41 1\n")
    (tmp_path / "other").mkdir()
    assert [p.name for p in case_folders([tmp_path])] == ["a", "b"]
    assert [p.name for p in case_folders([tmp_path / "b", tmp_path])] == ["b", "a"]


def test_a_batch_of_cases(tmp_path, capsys):
    runs = tmp_path / "runs"
    regular_tank(runs / "stokes", free=0.0)
    regular_tank(runs / "linear", free=0.04)
    irregular_tank(runs / "sea", duration=300.0)
    (runs / "empty").mkdir()
    (runs / "empty" / "ctrl.txt").write_text("B 92 2\nB 93 0.1 2\nF 60 1\n")
    table = tmp_path / "nwt.csv"
    assert main([str(runs), "--skip", "pictures", "--table", str(table)]) == 1  # one failed
    said = capsys.readouterr()
    assert "linear: H 0.1" in said.out and "free 2nd harmonic 4.0%" in said.out
    assert "empty: " in said.err
    rows = {r["case"]: r for r in csv.DictReader(table.open(encoding="utf-8-sig"))}
    assert set(rows) == {"stokes", "linear", "sea"}
    assert float(rows["linear"]["free 2nd harmonic / H"]) == pytest.approx(0.04, abs=0.002)
    assert rows["linear"]["free long waves / Hs"] == ""
    assert float(rows["sea"]["Kr"]) == pytest.approx(0.1, abs=0.04)
    for case in ("linear", "sea"):
        files = {p.name for p in (runs / case / POST_FOLDER).iterdir()}
        assert files == {"nwt.json", "gauges.csv", "spectra.png", "reflection.png", "spurious.png"}


def test_the_settings_on_the_command_line(tmp_path):
    case = regular_tank(tmp_path / "tank")
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"figures": "pdf", "depth": 2.0, "times": []}))
    options = ["--recipe", str(recipe), "--depth", "1", "--from", "50", "--to", "70"]
    assert main([str(case), *options, "--gauges", "P1,P2,P4", "--skip", "spurious"]) == 0
    data = json.loads((case / POST_FOLDER / "nwt.json").read_text())
    assert data["recipe"]["depth"] == 1.0 and data["recipe"]["figures"] == "pdf"
    assert data["reflection"]["gauges"] == ["P1", "P2", "P4"] and data["window"] == [50.0, 70.0]
    assert not data["spurious"] and "reflection.pdf" in data["files"]
    for wrong in (["--skip", "all"], ["--time", "x"], ["--size", "big"]):
        with pytest.raises(SystemExit):
            main([str(case), *wrong])
    assert main([str(tmp_path / "nothing")]) == 1


def test_only_the_cases_new_since(tmp_path, capsys):
    runs, table = tmp_path / "runs", tmp_path / "nwt.xlsx"
    for name in ("a", "b", "c"):
        regular_tank(runs / name)
    options = [str(runs), "--skip", "pictures,spurious,spectra", "--new", "--table", str(table)]
    assert main([*options, "--jobs", "2"]) == 0  # two at a time
    out = capsys.readouterr().out
    assert all(f"{name}: H 0.1" in out for name in "abc")
    assert main(options) == 0
    out = capsys.readouterr().out
    assert "3 of 3 cases are up to date" in out and "a: H" not in out
    # run again: its gauges are newer
    later = time.time() + 5
    os.utime(runs / "b" / "REEF3D_FNPF_WSF" / "REEF3D-FNPF-WSF-HG.dat", (later, later))
    assert main(options) == 0
    out = capsys.readouterr().out
    assert "2 of 3" in out and "b: H" in out and "a: H" not in out
    assert load_workbook(table).active.max_row == 4  # all of them in the table
    # asked for otherwise; a figure gone
    assert main([*options, "--gauges", "P1,P2,P3"]) == 0
    assert "up to date" not in capsys.readouterr().out


def test_a_case_that_breaks_the_analysis_does_not_stop_the_rest(tmp_path, capsys, monkeypatch):
    from lagoonviz.render import post

    analyse = post.analyse

    def breaks(folder, recipe):
        if folder.name == "a":
            raise RuntimeError("a bug")
        return analyse(folder, recipe)

    monkeypatch.setattr(post, "analyse", breaks)
    for name in ("a", "b"):
        regular_tank(tmp_path / "runs" / name)
    assert main([str(tmp_path / "runs"), "--skip", "pictures"]) == 1
    said = capsys.readouterr()
    assert "a: no wave analysis: a bug" in said.err and "b: H 0.1" in said.out


def test_what_was_not_found_has_a_figure_that_says_so(tmp_path):
    result = post_process(regular_tank(tmp_path / "tank", kr=1.6), Recipe(times=[]))
    assert "reflection.png" in result.files and "spurious.png" not in result.files
    assert "Kr" not in summary(result)


def test_an_earlier_run_s_files_go(tmp_path):
    case = regular_tank(tmp_path / "tank")
    post_process(case, Recipe(times=[]))
    mine = case / POST_FOLDER / "my notes.txt"
    mine.write_text("kept")
    post_process(case, Recipe(times=[], spurious=False))
    names = {p.name for p in (case / POST_FOLDER).iterdir()}
    assert "spurious.png" not in names and "reflection.png" in names and mine.exists()


@gpu
def test_pictures_at_the_times_asked_for(tmp_path):
    from PIL import Image

    case = make_run(tmp_path / "run", frames=5, print_interval=2.0)  # no waves in ctrl.txt
    recipe = Recipe(times=[2, "end", 50], size="320x180")
    result = post_process(case, recipe)
    assert [f for f in result.files if f.startswith("view")] == [
        "view-t2.00s.png",
        "view-t8.00s.png",
    ]
    assert any("no picture at 50 s" in n for n in result.notes)
    # no waves to analyse, which goes without saying: its land is looked at instead
    assert not any("no wave analysis" in n for n in result.notes) and "area" in result.flood
    images = [Image.open(case / POST_FOLDER / f) for f in result.files if f.startswith("view")]
    assert images[0].size == (320, 180)
    assert len(images[0].convert("RGB").getcolors(1 << 20)) > 200
    assert images[0].tobytes() != images[1].tobytes()


@gpu
def test_outputs_without_known_times(tmp_path):
    case = make_run(tmp_path / "run", frames=3)
    (case / "ctrl.txt").write_text("N 41 1\n")
    result = post_process(case, Recipe(times=[1.0], size="160x90"))
    assert result.files == ["view-output2.png"]  # not output 1 taken for 1 s
    assert any("times of the outputs are not known" in n for n in result.notes)
    # the free surface at its own interval (P 182), the volume at P 30: each at its times
    (case / "ctrl.txt").write_text("P 30 0.25\nP 182 0.5\n")
    result = post_process(case, Recipe(times=[0.5, "end"], size="160x90"))
    assert result.files == ["view-t0.50s.png", "view-t1.00s.png"]


@gpu
def test_every_case_as_a_saved_session_shows_its_own(tmp_path):
    from PIL import Image

    from lagoonviz.core import Session

    first = make_run(tmp_path / "first", frames=3, print_interval=1.0)
    second = make_run(tmp_path / "second", frames=4, print_interval=1.0)
    session = Session()
    session.open_case(first)
    session.set_property("free_surface-1", "colormap", "viridis")
    session.save(tmp_path / "look.lagoon-session")
    look = Recipe(times=["end"], size="320x180", session=str(tmp_path / "look.lagoon-session"))
    result = post_process(second, look)
    assert result.files == ["view-t3.00s.png"]  # the second case's own last output
    plain = post_process(second, Recipe(times=["end"], size="320x180"), tmp_path / "plain")
    a = Image.open(second / POST_FOLDER / result.files[0]).tobytes()
    assert a != Image.open(tmp_path / "plain" / plain.files[0]).tobytes()


def test_a_cfd_flume_shows_its_water(tmp_path):
    """A 2D CFD flume from its side: the water, not the air's velocities over it."""
    from lagoonviz.render.post import _case_session

    case = make_run(tmp_path / "run", solver="CFD", frames=2, print_interval=1.0)
    (case / "control.txt").write_text("B 2 20 1 10\nB 10 0 10 0 0.5 0 2\n")
    session, view, _scale = _case_session(case, Recipe())
    assert view == "2d-right"
    shown = {i.kind: i for i in session.scene if i.visible}
    assert shown["iso_volume"].name == "Water" and shown["iso_volume"].properties["iso_by"] == "phi"
    assert "volume" not in shown and "iso_surface" not in shown


def test_a_series_of_floods(tmp_path, capsys):
    """The lines of one run through all, GIS maps, one table; wave tanks among them."""
    from flood_fixtures import rising

    from lagoonviz.core import Session

    runs = tmp_path / "runs"
    for name, top in (("a", 1.2), ("b", 1.4)):
        rising(runs / name, top, solver="SFLOW")
    regular_tank(runs / "tank")
    command = [str(runs), "--lines", str(runs / "a"), "--balance", "--gis", "--depths", "0.1,0.2"]
    command += ["--skip", "pictures", "--table", str(tmp_path / "all.csv")]
    with pytest.raises(SystemExit):
        main(command)  # no line there yet
    assert "no discharge line" in capsys.readouterr().err
    session = Session()
    session.open_case(str(runs / "a"))
    session.add_discharge([(2, 2), (2, 0)], name="Weir")
    assert main(command) == 0
    said = capsys.readouterr().out
    assert "a: Weir" in said and "m² of land flooded" in said and "no wave analysis" not in said
    assert "all.csv" in said and "all-flood.csv" in said
    rows = list(csv.DictReader((tmp_path / "all-flood.csv").open(encoding="utf-8-sig")))
    assert [r["case"] for r in rows if r["flooded land [m2]"]][:2] == ["a", "b"]
    files = {p.name for p in (runs / "b" / POST_FOLDER).iterdir()}
    assert {"discharge.png", "balance.png", "flood.png", "flood-area.png"} <= files
    assert {"b_max_depth.tif", "b_max_depth.qml", "b.gpkg", "nwt.json"} <= files
    # again: nothing to do; then without maps: those of before are gone
    assert main([*command, "--new"]) == 0
    assert "3 of 3 cases are up to date" in capsys.readouterr().out
    assert main([str(runs / "b"), "--skip", "pictures,discharge,flood"]) == 1  # nothing left
    assert not (runs / "b" / POST_FOLDER / "b_max_depth.tif").exists()
