# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The view of a run for another run (lagoonviz.core.same_view)."""

import json

import numpy as np
import pytest
import reef3d_fixtures
from reef3d_fixtures import make_run

from lagoonviz.core import Session, same_view
from lagoonviz.core.commands import SetVisible

CAMERA = {
    "position": [4.0, -9.0, 6.0],
    "rotation": [0.5, 0.0, 0.0, 0.866],
    "fov": 50.0,
    "width": 10.0,
    "height": 6.0,
}


def kinds(session, kind, case=None):
    return [
        i for i in session.scene
        if i.kind == kind and (case is None or session.data.case_item(i.id).id == case)
    ]  # fmt: skip


def one(session, kind, case=None):
    (item,) = kinds(session, kind, case)
    return item


def plain(session):
    """What is undone by an undo step (the ids that were given stay given)."""
    return json.loads(json.dumps({k: v for k, v in session.scene.to_dict().items()
                                  if k != "counters"}))  # fmt: skip


@pytest.fixture
def first(tmp_path):
    """A run as someone has set it up: other colours, a cut, the bed away, a camera."""
    session = Session()
    session.open_case(str(make_run(tmp_path / "run_1", frames=5, print_interval=0.5, series=True)))
    session.set_property("case-1", "calculated", "speed = mag(velocity)")
    session.set_property("case-1", "exaggeration", 3.0)
    session.set_properties("free_surface-1", colormap="viridis", opacity=0.5)
    session.rename("free_surface-1", "Water")
    session.set_visible("bathymetry-1", False)
    session.add_slice("y", variable="speed")
    session.set_time(1.5)
    session.set_camera(CAMERA)
    session.set_sun(120.0, 30.0)
    return session


def test_another_run_in_its_place(first, tmp_path):
    other = make_run(tmp_path / "run_2", frames=5, print_interval=0.5, series=True)
    before = plain(first)
    done = len(first.stack.done)
    shown = first.data.automatic_range("free_surface-1")
    applied = first.show_run(str(other))
    assert applied.notes == [] and applied.work is None
    assert [i.name for i in kinds(first, "case")] == ["run_2"]
    assert all(first.data.case_item(i.id).id == applied.case for i in first.scene)
    water, bed = one(first, "free_surface"), one(first, "bathymetry")
    assert (water.name, water.properties["colormap"]) == ("Water", "viridis")
    assert water.properties["opacity"] == 0.5 and not bed.visible
    # equal colours are equal values: the range as it was
    assert not water.properties["auto_range"]
    assert water.properties["vmin"] == pytest.approx(shown[0], rel=1e-5)
    cut = one(first, "slice")
    assert cut.properties["position"] == 2.0 and cut.properties["variable"] == "speed"
    assert first.data.load(cut.id).scalar("speed") is not None
    assert first.scene.get(applied.case).properties["exaggeration"] == 3.0
    assert first.scene.time == 1.5 and first.scene.camera == CAMERA
    # one step, there and back
    assert len(first.stack.done) == done + 1
    after = plain(first)
    first.undo()
    assert plain(first) == before
    first.redo()
    assert plain(first) == after
    # and one line of a script
    again = Session.from_script(first.to_script())
    assert plain(again)["items"] == after["items"]


def test_beside_it_with_the_same_ranges(first, tmp_path):
    other = make_run(tmp_path / "run_2", frames=3, print_interval=0.5)
    applied = first.show_run(str(other), beside=True)
    assert [i.name for i in kinds(first, "case")] == ["run_1", "run_2"]
    for kind in ("free_surface", "slice"):
        a, b = one(first, kind, "case-1"), one(first, kind, applied.case)
        for key in ("auto_range", "vmin", "vmax", "colormap"):
            assert a.properties[key] == b.properties[key], key
        assert not a.properties["auto_range"]
    assert first.scene.time == 1.0  # the shorter run ends there
    first.undo()
    assert one(first, "free_surface").properties["auto_range"] and len(kinds(first, "case")) == 1


def test_each_its_own_colours(first, tmp_path):
    other = make_run(tmp_path / "run_2", frames=5, print_interval=0.5)
    first.show_run(str(other), colours="own")
    assert one(first, "free_surface").properties["auto_range"]
    with pytest.raises(ValueError, match="colours"):
        first.show_run(str(tmp_path / "run_1"), colours="red")
    assert [i.name for i in kinds(first, "case")] == ["run_2"]  # nothing half done


def test_what_is_open_already(first, tmp_path):
    other = first.open_case(str(make_run(tmp_path / "run_2", frames=5, print_interval=0.5)))
    first.add_slice("x", case=other)
    assert [i.id for i in first.scene if i.kind == "case"] == ["case-1", other]
    first.same_view("case-1", other)
    assert one(first, "free_surface", other).properties["colormap"] == "viridis"
    cuts = {i.properties["normal"]: i.visible for i in kinds(first, "slice", other)}
    assert cuts == {"y": True, "x": False}  # its own cut, off
    with pytest.raises(ValueError, match="its own view"):
        first.same_view(other, other)


def test_a_saved_view(first, tmp_path):
    path = first.save_view(tmp_path / "flume", look="sea")
    assert path.name == "flume.lagoonview"
    session = Session()
    session.open_case(str(make_run(tmp_path / "run_2", frames=5, print_interval=0.5)))
    applied = session.use_view(path)
    assert applied.look == "sea" and session.scene.camera == CAMERA
    assert session.scene.sun == (120.0, 30.0)
    assert one(session, "slice").properties["variable"] == "speed"
    assert len(session.stack.done) == 2  # opened, the view
    (tmp_path / "no.lagoonview").write_text("{}")
    with pytest.raises(ValueError, match="not a saved view"):
        session.use_view(tmp_path / "no.lagoonview")
    newer = json.loads(path.read_text()) | {"version": 99}
    with pytest.raises(ValueError, match="newer LAGOON"):
        session.use_view(newer)


def test_a_view_of_another_version(first, tmp_path):
    """Properties and kinds this version does not know are passed over."""
    view = first.view_of()
    view["cases"][0]["items"].append({"id": "x-1", "kind": "hologram", "visible": True})
    for item in view["cases"][0]["items"]:
        item.setdefault("properties", {})["unheard_of"] = 1
        if item["kind"] == "free_surface":
            item["properties"]["colormap"] = "octarine"
    view["scene"]["sky"] = "plaid"
    first.show_run(str(make_run(tmp_path / "run_2", frames=2)))
    first.use_view(view)
    assert one(first, "free_surface").properties["colormap"] == "viridis"


def test_another_solver(first, tmp_path):
    """NHFLOW's view for a CFD run: the same by what the outputs are."""
    other = make_run(tmp_path / "cfd", solver="CFD", frames=5, print_interval=0.5)
    applied = first.show_run(str(other))
    water = [i for i in first.scene if i.visible and same_view._is_water(i.kind, i.properties)]
    assert water and water[0].properties["colormap"] == "viridis"
    cut = one(first, "slice")
    assert cut.visible and first.data.dataset(cut.id).solver == "CFD"
    assert not one(first, "bathymetry").visible
    assert applied.cases


def test_cfd_water_as_fnpfs_surface(tmp_path):
    """An iso-surface of phi and a free surface output both are the water."""
    session = Session()
    store = make_run(tmp_path / "cfd", solver="CFD", frames=3, print_interval=0.5)
    for folder in ("REEF3D_CFD_VTP_FSF", "REEF3D_CFD_VTP_BED"):
        import shutil

        shutil.rmtree(store / folder)
    session.open_case(str(store))
    water = one(session, "iso_surface")
    session.set_properties(water.id, colormap="ocean", variable="velocity")
    applied = session.show_run(str(make_run(tmp_path / "fnpf", solver="FNPF", volume=False)))
    surface = one(session, "free_surface")
    assert surface.visible and surface.properties["colormap"] == "ocean"
    assert surface.properties["variable"] == "velocity"
    assert not [n for n in applied.notes if "no such" in n]


def test_a_folder_that_was_run_in_twice(first, tmp_path):
    """The last run's output, not the one that has the same key (found with real runs)."""
    view = first.view_of()
    for item in view["cases"][0]["items"]:
        if item["of"] and item["of"]["role"]:
            assert item["of"]["main"]
            item["of"]["key"] += "_earlier2"  # as it is called in such a folder
            item["properties"]["dataset"] = item["of"]["key"]
    first.use_view(view)
    key = first.data.case("case-1").main_datasets()["free_surface"].key
    water = one(first, "free_surface")
    assert water.properties["dataset"] in ("", key) and first.data.dataset(water.id).key == key


def test_what_does_not_fit_is_said(first, tmp_path):
    lines = first.add_streamlines()
    first.set_property("free_surface-1", "variable", "eta")
    first.add_iso_surface("pressure", 2000.0)
    other = make_run(tmp_path / "run_2", volume=False, objects=True, frames=5, print_interval=0.5)
    applied = first.show_run(str(other))
    said = "\n".join(applied.notes)
    assert "Slice: this run has no 3D output" in said and "Streamlines" in said
    assert "Only in this run, shown as it opened" in said and "Bodies" in said
    assert one(first, "body").visible  # new: not hidden without a word
    assert lines not in first.scene and not kinds(first, "slice")


def test_an_item_taken_away_stays_away(first, tmp_path):
    first.remove_item("bathymetry-1")
    applied = first.show_run(str(make_run(tmp_path / "run_2", frames=5, print_interval=0.5)))
    assert not one(first, "bathymetry").visible and applied.notes == []


def test_a_larger_run_elsewhere(first, tmp_path, monkeypatch):
    """Cuts at the same share of the domain, the camera as far off as the run is large."""
    first.add_slice("x", 2.0)  # a quarter of 8 m
    monkeypatch.setattr(reef3d_fixtures, "DX", 3.0)
    other = make_run(tmp_path / "large", frames=5, print_interval=0.5)
    applied = first.show_run(str(other))
    places = {i.properties["normal"]: i.properties["position"] for i in kinds(first, "slice")}
    assert places == pytest.approx({"x": 6.0, "y": 6.0})
    camera = first.scene.camera
    off = np.subtract(CAMERA["position"][:2], [4.0, 2.0])
    assert np.subtract(camera["position"][:2], [12.0, 6.0]) == pytest.approx(3 * off)
    assert camera["width"] == pytest.approx(30.0) and camera["rotation"] == CAMERA["rotation"]
    assert any("camera" in n for n in applied.notes)


def test_free_cuts_go_over_too(first, tmp_path, monkeypatch):
    first.add_slice_along([(1.0, 1.0), (6.0, 3.0)], variable="velocity across")
    first.add_slice_at_an_angle(30.0, 20.0, through=(2.0, 1.0, 1.0))
    first.show_run(str(make_run(tmp_path / "run_2", frames=5, print_interval=0.5)))
    found = {i.properties["normal"]: i.properties for i in kinds(first, "slice")}
    assert found["along a line"]["line"] == "1 1; 6 3"
    assert found["along a line"]["variable"] == "velocity across"
    assert found["at an angle"]["through_x"] == 2.0
    monkeypatch.setattr(reef3d_fixtures, "DX", 3.0)
    first.show_run(str(make_run(tmp_path / "large", frames=5, print_interval=0.5)))
    found = {i.properties["normal"]: i.properties for i in kinds(first, "slice")}
    assert found["along a line"]["line"] == "3 3; 18 9"
    assert found["at an angle"]["through_x"] == pytest.approx(6.0)


def test_sections_and_statistics_are_read_again(first, tmp_path):
    first.add_section([(1.0, 1.0), (6.0, 1.0)], name="Along")
    first.add_gauges([(2.0, 2.0)], name="Mine")
    first.add_vertical_profiles([(2.0, 2.0)], name="Up", counted="above the bed")
    first.add_statistics(variable="Hs")
    other = make_run(tmp_path / "run_2", frames=5, print_interval=0.5)
    done = len(first.stack.done)
    applied = first.show_run(str(other), compute=False)
    assert set(applied.work.names()) == {"Along", "Mine", "Up", "Statistics"}
    told = []
    applied.work.run(lambda fraction, text: told.append(fraction))
    applied.work.finish()
    assert applied.notes == [] and max(told) <= 1.0 and applied.work is None
    assert len(first.stack.done) == done + 1  # still one step
    section, chart = one(first, "profile"), one(first, "statistics")
    assert first.sampling_recipe(section.id).points == [(1.0, 1.0), (6.0, 1.0)]
    assert first.sampling_file(section.id).is_relative_to(other)
    upright = one(first, "vertical")
    assert upright.properties["counted"] == "above the bed"
    assert first.sampling_file(upright.id).is_relative_to(other)
    assert len(first.data.vertical_curves(upright.id)) == 1
    assert first.data.load(chart.id) is not None and chart.properties["variable"] == "Hs"
    first.undo()
    assert [i.name for i in kinds(first, "case")] == ["run_1"]
    # there by now: nothing is read again
    assert {t.name for t in _fit_tasks(first, other)} == {"Statistics"}


def _fit_tasks(session, path):
    applied = session.show_run(str(path), compute=False)
    return applied.work.tasks


def test_reading_cancelled(first, tmp_path):
    first.add_statistics()
    other = make_run(tmp_path / "run_2", frames=5, print_interval=0.5)
    applied = first.show_run(str(other), compute=False)
    applied.work.drop()
    assert not kinds(first, "statistics") and "Not read" in applied.notes[0]
    first.undo()
    assert one(first, "statistics")


def test_undone_while_it_reads(first, tmp_path):
    first.add_statistics()
    first.add_section([(1.0, 1.0), (6.0, 1.0)])
    before = plain(first)
    other = make_run(tmp_path / "run_2", frames=5, print_interval=0.5)
    applied = first.show_run(str(other), compute=False)
    applied.work.run()
    first.undo()
    applied.work.finish()
    assert plain(first) == before and not [c for c in first.stack.done if c.label == "Same view"]
    # something else done since: a step of its own, and a script that reads once
    applied = first.show_run(str(other), compute=False)
    applied.work.run()
    first.set_property(one(first, "free_surface").id, "opacity", 0.2)
    applied.work.finish()
    assert one(first, "profile") and first.to_script().count("show_run") == 1
    first.undo()
    assert one(first, "free_surface").properties["opacity"] == 0.2


def test_shots_go_with_the_items(first, tmp_path):
    first.add_shot(0.0, 1.0, view=CAMERA, shows="now", captions={"title": "Run 1"})
    first.set_captions(title="H = 0.1 m")
    applied = first.show_run(str(make_run(tmp_path / "run_2", frames=5, print_interval=0.5)))
    (shot,) = first.scene.shots
    assert shot["shows"]["items"] and all(i in first.scene for i in shot["shows"]["items"])
    assert any("captions" in n for n in applied.notes)
    first.undo()
    assert all(i in first.scene for i in first.scene.shots[0]["shows"]["items"])


def test_no_results_no_view(first, tmp_path):
    empty = tmp_path / "new"
    empty.mkdir()
    (empty / "ctrl.txt").write_text("A 10 5\n")
    (empty / "control.txt").write_text("B 1 1.0\nB 10 0 8 0 4 0 3\n")
    before = plain(first)
    with pytest.raises(ValueError, match="no results"):
        first.show_run(str(empty))
    assert plain(first) == before  # all taken back
    with pytest.raises(ValueError, match="no case is open"):
        Session().view_of()


def test_models_of_a_coupled_run_go_together(tmp_path):
    def coupled(name):
        root = tmp_path / name
        for solver, ctrl in (("FNPF", "A 10 3\n"), ("CFD", "A 10 6\nB 90 1\nB 92 62\nI 241 0.0\n")):
            run = make_run(root / solver.lower(), solver=solver, frames=3, volume=solver == "CFD")
            (run / "ctrl.txt").write_text(ctrl)
        return root

    session = Session()
    session.open_case(str(coupled("a")))
    for case in [i.id for i in kinds(session, "case")]:
        solver = session.data.case(case).by_role("free_surface").solver
        water = one(session, "free_surface", case)
        session.set_property(water.id, "colormap", "greys" if solver == "FNPF" else "ocean")
    applied = session.show_run(str(coupled("b")))
    assert len(applied.cases) == 2 and len(kinds(session, "case")) == 2
    for case in applied.cases:
        water = one(session, "free_surface", case)
        solver = session.data.dataset(water.id).solver
        assert water.properties["colormap"] == {"FNPF": "greys", "CFD": "ocean"}[solver]


def test_runs_beside(first, tmp_path):
    for name in ("run_10", "run_2"):
        make_run(tmp_path / name, frames=1, volume=False)
    (tmp_path / "notes").mkdir()
    (tmp_path / "waits").mkdir()
    (tmp_path / "waits" / "ctrl.txt").write_text("A 10 5\n")
    assert [p.name for p in same_view.runs_beside(first, "case-1")] == ["run_2", "run_10"]


def test_several_commands_as_one(first):
    with pytest.raises(RuntimeError), first.stack.as_one("x", "X"):
        first.stack.execute(SetVisible(first.scene, "free_surface-1", False))
        raise RuntimeError("no")
    assert first.scene.get("free_surface-1").visible
