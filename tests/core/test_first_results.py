# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A case set up in LAGOON and then run: its results are there once it is read again."""

import shutil

import pytest
from reef3d_fixtures import make_run

from lagoonviz.core import Session
from lagoonviz.core.scenarios import WaveFlume


def kinds(session):
    return [i.kind for i in session.scene]


@pytest.fixture
def ran(tmp_path):
    """A session with a case that has run since it was opened."""
    session = Session()
    case = session.new_case_from_scenario(WaveFlume(), tmp_path / "flume")
    assert session.mode == "setup" and "free_surface" not in kinds(session)

    def run():
        made = make_run(tmp_path / "other", frames=3, series=True, print_interval=0.5)
        for folder in made.iterdir():
            if folder.is_dir():
                shutil.copytree(folder, tmp_path / "flume" / folder.name)

    return session, case, run


def test_its_results_are_shown_when_it_is_read_again(ran, tmp_path):
    session, case, run = ran
    session.reload()
    assert "free_surface" not in kinds(session)  # nothing yet
    run()
    session.reload()
    fresh = Session()
    fresh.open_case(str(tmp_path / "flume"))
    found = kinds(session)
    assert {k: found.count(k) for k in found} | {"grid": 0} == {
        k: kinds(fresh).count(k) for k in kinds(fresh)
    } | {"grid": 0}
    water = next(i for i in session.scene if i.kind == "free_surface")
    assert water.visible and session.data.load(water.id).n_points
    assert session.data.case_item(water.id).id == case
    # once: what is taken away stays away, and an undo takes them away together
    session.undo()
    assert "free_surface" not in kinds(session)
    session.reload()
    assert "free_surface" not in kinds(session)
    session.redo()
    assert kinds(session) == found


def test_the_script_of_it_makes_the_same_scene(ran):
    session, _case, run = ran
    run()
    session.reload()
    again = Session.from_script(session.to_script())
    ids = {i.id for i in session.scene if i.kind != "grid"}
    assert {i.id for i in again.scene if i.kind != "grid"} == ids


def test_a_session_saved_before_the_run(ran, tmp_path):
    session, _case, run = ran
    session.save(tmp_path / "s.lagoon-session")
    run()
    later = Session.open(tmp_path / "s.lagoon-session")
    assert "free_surface" in kinds(later)


def test_a_case_with_results_gets_nothing_back(tmp_path):
    session = Session()
    session.open_case(str(make_run(tmp_path / "run", frames=2)))
    session.remove_item(next(i.id for i in session.scene if i.kind == "free_surface"))
    before = kinds(session)
    session.reload()
    assert kinds(session) == before
