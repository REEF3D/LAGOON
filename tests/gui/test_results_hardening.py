"""The results side, hardened: every item kind added to a run and its properties used
as a person might (at their least and most, text that is no number), the item drawn
after each change as the 3D view does, and every menu action; the bugs this found."""

import shutil
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from reef3d_fixtures import make_run

from lagoonviz.core import Session
from lagoonviz.core.kinds import KINDS
from lagoonviz.gui.main_window import MainWindow


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = MainWindow(Session(), settings=settings)
    win.ask_before_discard = False
    qtbot.addWidget(win)
    win.show()
    return win


@pytest.fixture
def no_dialogs(monkeypatch, tmp_path):
    """Every dialog answered at once (no), nothing fetched, no DIVEMesh."""
    from PySide6.QtWidgets import QDialog, QFileDialog, QInputDialog, QMenu, QMessageBox

    for name in ("question", "warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.No))
    for name in ("about", "aboutQt"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.Cancel)
    monkeypatch.setattr(QDialog, "exec", lambda self: 0)
    monkeypatch.setattr(QMenu, "exec", lambda self, *a, **k: None)
    for name in ("getSaveFileName", "getOpenFileName"):
        monkeypatch.setattr(QFileDialog, name, staticmethod(lambda *a, **k: ("", "")))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: ([], "")))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: ""))
    for name in ("getText", "getDouble", "getInt", "getItem"):
        monkeypatch.setattr(QInputDialog, name, staticmethod(lambda *a, **k: (None, False)))

    def offline(*args, **kwargs):
        raise urllib.error.URLError("no network in the test")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    monkeypatch.setenv("LAGOON_DIVEMESH", str(tmp_path / "no-DiveMESH"))


def _run(tmp_path, solver):
    run = make_run(
        tmp_path / solver, solver=solver, frames=4, print_interval=0.5, series=True, objects=True
    )
    if solver == "CFD":  # CFD writes a volume only: its free surface is cut from it
        for name in ("REEF3D_CFD_VTP_FSF", "REEF3D_CFD_VTP_BED"):
            shutil.rmtree(run / name)
    return run


def _draw(session, item_id) -> None:
    """What the 3D view does with an item's frame: read it, display it, its lines."""
    if item_id not in session.scene:
        return
    if session.scene.get(item_id).kind in ("case", "series", "profile", "gauge", "setup"):
        return
    data = session.data
    mesh = data.load(item_id)
    if mesh is None:
        return
    shown = data.display(item_id, mesh)
    data.contour_lines(item_id, mesh, shown)
    data.iso_line(item_id, mesh, shown)
    data.vector_arrows(item_id, mesh, shown)
    data.particle_trails(item_id, mesh)
    item = session.scene.get(item_id)
    if int(item.properties.get("lic_size", 0)) <= 600:  # (made beside the window: no hurry)
        data.lic_texture(item_id, mesh, shown)


def _use(control, top, qtbot) -> bool:
    import shiboken6
    from PySide6.QtWidgets import (
        QAbstractButton,
        QAbstractSlider,
        QComboBox,
        QDoubleSpinBox,
        QLineEdit,
        QSpinBox,
    )

    if not shiboken6.isValid(control) or not shiboken6.isValid(top):
        return False
    if not (control.isVisibleTo(top) and control.isEnabled()):
        return False
    if isinstance(control, QAbstractButton):
        control.click()
        if shiboken6.isValid(control) and control.isCheckable() and control.isChecked():
            control.click()
    elif isinstance(control, QComboBox):
        count = control.count()
        for index in range(count) if count <= 8 else (0, 1, count // 2, count - 1):
            if not shiboken6.isValid(control) or index >= control.count():
                break
            control.setCurrentIndex(index)
            control.activated.emit(index)
    elif isinstance(control, QSpinBox | QDoubleSpinBox):
        for value in (control.minimum(), control.maximum(), control.value()):
            control.setValue(value)
            control.editingFinished.emit()
    elif isinstance(control, QAbstractSlider):
        for value in (control.minimum(), control.maximum()):
            control.setValue(value)
            control.sliderReleased.emit()
    elif isinstance(control, QLineEdit) and not control.isReadOnly():
        for text in ("", "abc", "1e999", "-5", "nan"):
            control.setText(text)
            control.editingFinished.emit()
    qtbot.wait(1)
    return True


def _controls(top):
    from PySide6.QtWidgets import (
        QAbstractButton,
        QAbstractSlider,
        QComboBox,
        QDoubleSpinBox,
        QLineEdit,
        QSpinBox,
    )

    found = []
    for kind in (QAbstractButton, QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QAbstractSlider):
        found += top.findChildren(kind)
    return found


@pytest.mark.parametrize("solver", ["NHFLOW", "CFD"])
def test_every_item_and_control_of_the_results_can_be_used(
    window, tmp_path, qtbot, no_dialogs, solver
):
    """Every item kind on a run, every control of its Properties used as a person
    might, the item drawn after each change as the 3D view does; the timeline's
    controls, and every menu action: nothing raises, nothing holds the window."""
    window.open_case(_run(tmp_path, solver))
    window.act_mode_results.trigger()
    session = window.session
    skip = {"case", "setup", "corridor", "multiblock", "grid", "basemap", "geodat"}
    for kind in KINDS:
        if kind not in skip:
            session.add_item(kind)
    # the case last: its path typed as nonsense leaves every item without data
    items = [i.id for i in session.scene if i.kind != "case"]
    items += [i.id for i in session.scene if i.kind == "case"]
    used, slow = 0, []
    with qtbot.capture_exceptions() as raised:
        for item_id in items:
            if item_id not in session.scene:
                continue
            window.scene_tree.select(item_id)
            window.properties.show_item(item_id)
            for control in _controls(window.properties):
                started = time.monotonic()
                if _use(control, window.properties, qtbot):
                    used += 1
                    _draw(session, item_id)
                if time.monotonic() - started > 10.0:
                    slow.append((session.scene.get(item_id).kind, control.toolTip()[:50]))
        for control in _controls(window.timeline):
            used += _use(control, window.timeline, qtbot)
    problems = [f"{e[0].__name__}: {e[1]}" for e in raised]
    assert not problems, "\n".join(problems)
    assert not slow and used > 500


def test_every_menu_action_in_the_results(window, tmp_path, qtbot, no_dialogs):
    """Bug: Add → River corridor (or Multi-block grid) on a case with no domain
    raised out of the menu; now the status bar says why."""
    run = _run(tmp_path, "NHFLOW")
    case = window.open_case(run)
    window.session.set_property(case, "path", str(tmp_path / "gone"))  # moved away
    assert window.add_item("corridor") == ""  # no domain to lay it in
    assert "River corridor not added" in window.statusBar().currentMessage()
    window.session.set_property(case, "path", str(run))
    actions = []

    def walk(menu):
        for action in menu.actions():
            if action.menu():
                walk(action.menu())
            elif not action.isSeparator():
                actions.append(action)

    for top in window.menuBar().actions():
        if top.menu():
            walk(top.menu())
    ending = ("quit", "exit", "close", "new session", "revert", "remove", "delete", "clear")
    first = [a for a in actions if not any(w in a.text().lower() for w in ending)]
    last = [a for a in actions if a not in first and "quit" not in a.text().lower()]
    with qtbot.capture_exceptions() as raised:
        for action in first + last:
            if action.isEnabled():
                action.trigger()
                if action.isCheckable() and action.isChecked():
                    action.trigger()
                qtbot.wait(1)
    assert not raised, "\n".join(f"{e[0].__name__}: {e[1]}" for e in raised)


# ------------------------------------------------------------------ the bugs
def test_streamlines_choose_among_vector_fields(tmp_path):
    """Bug: Streamlines of offered the arrows' choices (velocity (white), ...), which
    are no fields: chosen, every frame failed."""
    session = Session()
    session.open_case(_run(tmp_path, "NHFLOW"))
    item = session.add_item("streamlines")
    choices = session.data.choices(item, "vector_fields")
    assert choices == ["none", "velocity"]
    session.set_property(item, "streamlines_of", "velocity")
    assert session.data.load(item) is not None


def test_another_dataset_keeps_what_the_item_is_coloured_by_valid(tmp_path):
    """Bug: an iso-surface of phi moved to the bed (elevation only) failed at every
    frame ("no variable 'phi'"); what it is cut, coloured and drawn by is fitted to
    the new output, in one undo step."""
    session = Session()
    session.open_case(_run(tmp_path, "CFD"))
    free = next(i for i in session.scene if i.kind == "iso_surface")
    assert free.properties["iso_by"] == "phi"
    session.set_property(free.id, "dataset", "cfd_volume_bed")
    props = session.scene.get(free.id).properties
    assert props["iso_by"] == "elevation" and props["variable"] in ("none", "elevation", "depth")
    _draw(session, free.id)
    session.stack.undo()
    props = session.scene.get(free.id).properties
    assert props["iso_by"] == "phi" and props["dataset"] == ""


def test_an_amr_item_of_another_output(tmp_path):
    """Bug: an AMR item shown without its patches, of an output that is no AMR
    surface (all are offered), raised at every frame (max_level)."""
    session = Session()
    session.open_case(_run(tmp_path, "NHFLOW"))
    amr = session.add_item("amr", patches=False, dataset="nhflow_free_surface")
    _draw(session, amr)
    assert session.data.load(amr) is not None


def test_a_statistics_map_is_written_whole(tmp_path):
    """A statistics map is written beside and put in place: read meanwhile, it was
    half a file (BadZipFile); a broken one is no map, not an error."""
    from lagoonviz.core import statistics
    from lagoonviz.core.data.mesh import SurfaceMesh

    session = Session()
    session.open_case(_run(tmp_path, "NHFLOW"))
    item = session.add_item("statistics")
    path = session.data.statistics_file(item)
    mesh = SurfaceMesh(np.zeros((3, 3), np.float32), np.array([[0, 1, 2]], np.uint32), {})
    statistics.save(path, mesh, {}, statistics.Recipe("nhflow_free_surface"))
    assert path.is_file() and not list(path.parent.glob("*.part"))
    path.write_bytes(b"not a map")
    assert session.data.dataset_for("statistics", session.scene.get(item).properties) is None


def test_the_properties_say_why_an_item_is_not_shown(window, tmp_path):
    window.open_case(_run(tmp_path, "NHFLOW"))
    surface = next(i for i in window.session.scene if i.kind == "free_surface")
    window.properties.show_item(surface.id)
    assert not window.properties.problem.isVisibleTo(window.properties)
    window.session.data.problems[surface.id] = "frame 2 not read: a broken file"
    window.properties.show_problem(surface.id)
    assert window.properties.problem.text() == "Not shown: frame 2 not read: a broken file"
    assert window.properties.problem.isVisibleTo(window.properties)
    del window.session.data.problems[surface.id]
    window.properties.show_problem(surface.id)
    assert not window.properties.problem.isVisibleTo(window.properties)


def test_a_list_emptied_sets_nothing(window, tmp_path):
    """A choice list emptied (index -1) set the property to None."""
    from PySide6.QtWidgets import QComboBox

    window.open_case(_run(tmp_path, "NHFLOW"))
    surface = next(i for i in window.session.scene if i.kind == "free_surface")
    window.properties.show_item(surface.id)
    box = window.properties.editors["colormap"]
    assert isinstance(box, QComboBox)
    before = window.session.scene.get(surface.id).properties["colormap"]
    box.clear()
    assert window.session.scene.get(surface.id).properties["colormap"] == before
